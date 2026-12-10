"""Silver annotation of Gitksan phrase-book items with Claude via `claude -p`, and the dev check of that prompt.

System prompt (fixed, so it is prompt-cached): task + silver/guides/gitksan_guide.md + every Gitksan gold example
we may use (PolyGloss train; for production also the phase_1 dev sentences). Each request carries a batch of
items (text + the English given by the source) and the Mother Tongues dictionary entries that match its words.

Usage
  dev check (dev sentences left out of the examples, scored with the official MER):
    python silver/gitksan_annotate.py --eval [--dict lookup|none] [--tag NAME]
  production:
    python silver/gitksan_annotate.py [--n 1000] [--batch 5] [--workers 4]
Output: data/silver/gitksan/annotations.jsonl (append-only; reruns skip finished ids),
        data/silver/gitksan/dev_check_<tag>.jsonl
"""
import os
import argparse, json, random, re, subprocess, sys, tempfile, threading, unicodedata
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pandas as pd

from usage_probe import Guard  # noqa: E402  (script directory is on sys.path)

GUARD = Guard()

ROOT = Path(os.environ.get("GLOSS_WORK", ".")).resolve()
DATA = ROOT / "data"
OUT = DATA / "silver" / "gitksan"
MODEL = "claude-opus-5-5"
sys.path.insert(0, str(Path(__file__).resolve().parent))
import teacher_eval as te  # noqa: E402  (load(), evaluate_gloss_list)
from gitksan_build_unlabelled import fold  # noqa: E402
LIMIT_RE = re.compile(r"(usage|rate|session|weekly|5-hour|five-hour)[ _-]?limit|limit (reached|exceeded)|hit your limit|out of extra usage", re.I)

TASK = """You are an expert field linguist annotating Gitksan (Gitxsanimx, Tsimshianic; glottocode gitx1241)
as interlinear glossed text. Follow the guide and reproduce the conventions of the examples exactly: gloss
labels, the lexical gloss used for each stem, underlying morpheme shapes, treatment of punctuation.

For each item you receive its id, the text, and an English translation. Some items are single words or short
phrases from a phrase book. Produce:
- transcription: the text in the task spelling (see the guide). If the text already uses underlined uvulars,
  copy it unchanged.
- segmentation: one word per transcription word, punctuation tokens left out, morphemes separated by "-";
- glosses: one gloss word per segmented word, each with exactly as many "-"-separated morphemes as that word;
- ok: false only if the text is not Gitksan or is too garbled to analyse; otherwise true.
Reuse the gloss an example gives for a morpheme whenever that morpheme appears. Where a morpheme is not in the
examples, use the dictionary entries supplied with the request and the translation; keep lexical glosses short
(one or two English words joined by "."), never a whole definition.

Answer with a JSON array only, one object per item in the same order:
{"id": ..., "transcription": ..., "segmentation": ..., "glosses": ..., "ok": ...}
No prose and no code fences.

"""


def parts(word):
    return re.split(r"[-=]", word)


def words(text):
    """Transcription tokens that are words (punctuation tokens and quote marks are not glossed)."""
    return [w for w in text.split() if re.search(r"[^\W_]", w)]


def check(o, source_text):
    """Structural validity of one annotation against the text it was made from."""
    t = words(str(o.get("transcription", "")))
    s, g = (str(o.get(k, "")).split() for k in ("segmentation", "glosses"))
    if not t or not s or not g:
        return "empty"
    if not (len(t) == len(s) == len(g)):
        return "word_count"
    for sw, gw in zip(s, g):
        if len(parts(sw)) != len(parts(gw)) or "" in parts(sw) or "" in parts(gw):
            return "morpheme_count"
    if fold(o["transcription"]) != fold(source_text):   # only underline and apostrophes may differ
        return "transcription_changed"
    return ""


def fmt_gold(r):
    s = f"transcription: {r.transcription}\nsegmentation: {r.segmentation}\nglosses: {r.glosses}\n"
    return s + (f"translation: {r.translation}\n" if r.translation else "")


def system_prompt(examples, guide_file="gitksan_guide.md"):
    guide = (Path(__file__).resolve().parent / "guides" / guide_file).read_text()
    main = examples[examples.source == "sigmorphon_st"]
    other = examples[examples.source != "sigmorphon_st"]
    s = TASK + guide + "\n\n# Examples in the target conventions\n\n<examples>\n"
    s += "\n".join(fmt_gold(r) for r in main.itertuples(index=False)) + "</examples>\n"
    if len(other):
        s += ("\n# Further glossed sentences, from linguistics papers\n\nThese use other conventions (tabs, "
              "\"=\" for clitics, punctuation kept, a few typos). Use them for vocabulary and stem glosses "
              "only; do not copy their formatting or labels.\n\n<other_examples>\n")
        s += "\n".join(fmt_gold(r) for r in other.itertuples(index=False)) + "</other_examples>\n"
    return s


class Dictionary:
    def __init__(self):
        d = pd.read_parquet(DATA / "unlabelled" / "gitksan_dictionary.parquet")
        self.by = {}
        for r in d.itertuples(index=False):
            for k in {r.key, fold(r.plural)} - {""}:
                self.by.setdefault(k, []).append(r)

    def lookup(self, texts, per_word=4):
        """Entries whose headword (ignoring underline and apostrophes) equals a word of the batch, or is
        contained in one (longest first; at least 3 letters), plus multi-word headwords found in the text."""
        lines, seen = [], set()

        def add(k):
            for r in self.by.get(k, []):
                if r.entry_id not in seen:
                    seen.add(r.entry_id)
                    extra = "; ".join(x for x in (r.pos, f"plural {r.plural}" if r.plural else "") if x)
                    lines.append(f"{r.word}\t{r.definition}" + (f"\t({extra})" if extra else ""))

        for t in texts:
            ft = " " + " ".join(fold(w) for w in words(t)) + " "
            for k in self.by:
                if " " in k and f" {k} " in ft:
                    add(k)
            for w in ft.split():
                if w in self.by:
                    add(w)
                subs = sorted((k for k in self.by if 3 <= len(k) < len(w) and " " not in k and k in w),
                              key=len, reverse=True)[:per_word]
                for k in subs:
                    add(k)
        return "\n".join(lines)


def request(batch, dict_block):
    body = "\n".join(f"id: {i}\ntext: {t}\ntranslation: {tr}\n" for i, t, tr in batch)
    d = ""
    if dict_block:
        d = ("Dictionary entries that may be relevant (headword, tab, definition; from Hindle & Rigsby's "
             "dictionary, in the task spelling). They were matched ignoring underlines and apostrophes, and "
             "also by substring, so some are chance look-alikes: use an entry only if it fits the translation."
             f"\n\n<dictionary>\n{dict_block}\n</dictionary>\n\n")
    return f"{d}<items>\n{body}</items>"


def call(system_file, prompt, cwd):
    cmd = ["claude", "-p", "--model", MODEL, "--system-prompt-file", system_file, "--tools", "",
           "--strict-mcp-config", "--no-session-persistence", "--output-format", "json"]
    err = ""
    for _ in range(3):
        try:
            r = subprocess.run(cmd, input=prompt, capture_output=True, text=True, timeout=1800, cwd=cwd)
            env = json.loads(r.stdout)
            GUARD.update(env)
            if isinstance(env, list):
                env = [e for e in env if e.get("type") == "result"][-1]
            if env.get("is_error"):
                raise RuntimeError(str(env.get("result"))[:300])
            m = re.search(r"\[.*\]", env["result"], re.S)
            return json.loads(m.group(0)), env
        except Exception as e:
            err = f"{type(e).__name__}: {e}"[:300]
            if LIMIT_RE.search(err):   # not "delimiter" (JSON errors)
                break
    return None, {"error": err}


def score(recs):
    recs = [r for r in recs if r.get("gold_gloss")]
    s = te.evaluate_gloss_list([r["glosses"] for r in recs], [r["gold_gloss"] for r in recs])
    seg = sum(r["segmentation"].split() == r["gold_seg"].split() for r in recs) / len(recs)
    return (f"n={len(recs)} MER={s['MER']:.3f} morph_acc={s['Morpheme accuracy']['micro']:.3f} "
            f"word_acc={s['Word accuracy']['micro']:.3f} seg_exact={seg:.3f} "
            f"empty={sum(not r['glosses'] for r in recs)}")


def main():
    global MODEL
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=100000)
    ap.add_argument("--batch", type=int, default=5)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--model", default=MODEL)
    ap.add_argument("--dict", default="lookup", choices=["lookup", "none"])
    ap.add_argument("--eval", action="store_true", help="dev check instead of production")
    ap.add_argument("--tag", default="")
    ap.add_argument("--guide", default="", help="guide file in data/guides (default: pool-only variant for --eval, full guide otherwise)")
    ap.add_argument("--input", default="phrases", choices=["phrases", "sentences", "papers"],
                    help="phrases = the two phrase books; sentences = gitksan_sentences_unlabelled.parquet")
    ap.add_argument("--quality", default="A,B", help="quality tiers to take from the sentence table")
    ap.add_argument("--min-words", type=int, default=4, help="minimum words, sentence table only")
    ap.add_argument("--max-5h", type=float, default=0.80, help="stop (or wait) at this share of the five-hour window")
    ap.add_argument("--max-week", type=float, default=0.90)
    ap.add_argument("--wait-reset", action="store_true", help="sleep until the five-hour window resets instead of stopping")
    a = ap.parse_args()
    MODEL = a.model
    GUARD.max_5h, GUARD.max_week, GUARD.wait = a.max_5h, a.max_week, a.wait_reset
    GUARD.update_from_probe()
    print("usage at start:", GUARD.win, flush=True)

    OUT.mkdir(parents=True, exist_ok=True)
    cwd = tempfile.mkdtemp(prefix="gitksan_")
    devs, pools = te.load()          # pool = PolyGloss train minus every dev/test transcription
    dev, pool = devs["git"], pools["git"]
    dic = Dictionary() if a.dict == "lookup" else None

    if a.eval:
        examples = pool
        out_f = OUT / f"dev_check_{a.tag or a.dict}.jsonl"
        rows = [(str(r.id), r.transcription, r.translation, r) for r in dev.itertuples(index=False)]
    else:
        examples = pd.concat([pool, dev]).reset_index(drop=True)
        if a.input == "papers":   # paper examples with the linguists' glosses and segmentation stripped
            out_f = OUT / "annotations_papers.jsonl"
            ph = pd.read_parquet(DATA / "unlabelled" / "gitksan_papers_unglossed.parquet")
        elif a.input == "sentences":
            out_f = OUT / "annotations_sentences.jsonl"
            ph = pd.read_parquet(DATA / "unlabelled" / "gitksan_sentences_unlabelled.parquet")
            ph = ph[ph.quality.isin(a.quality.split(",")) & (ph.n_words >= a.min_words)]
            ph = ph.sort_values("quality", kind="stable")   # tier A first
        else:
            out_f = OUT / "annotations.jsonl"
            ph = pd.read_parquet(DATA / "unlabelled" / "gitksan_phrases.parquet")
        rows = [(r.id, r.text, r.translation, r) for r in ph.itertuples(index=False)]
    sysf = Path(cwd) / "system.txt"
    # the full guide lists morpheme-label pairs seen in the dev sentences, so the dev check must not use it
    guide = a.guide or ("gitksan_guide_poolonly.md" if a.eval else "gitksan_guide.md")
    sysf.write_text(system_prompt(examples, guide))
    done = {json.loads(l)["id"] for l in out_f.read_text().splitlines()} if out_f.exists() else set()
    rows = [r for r in rows if r[0] not in done][:a.n]
    batches = [rows[i:i + a.batch] for i in range(0, len(rows), a.batch)]
    print(f"{len(examples)} examples in the system prompt ({len(sysf.read_text())} chars); {len(done)} already "
          f"done; annotating {len(rows)} in {len(batches)} calls with {MODEL}, dict={a.dict}, guide={guide}", flush=True)
    stop = threading.Event()

    def run(batch):
        if stop.is_set() or not GUARD.check():
            return []
        db = dic.lookup([t for _, t, _, _ in batch]) if dic else ""
        res, env = call(str(sysf), request([b[:3] for b in batch], db), cwd)
        if res is None:   # failed call: record nothing, so a rerun retries these items
            if LIMIT_RE.search(env.get("error", "")):
                stop.set()
            print("call failed:", env.get("error", ""), flush=True)
            return []
        by = {str(o.get("id")): o for o in res if isinstance(o, dict)}
        u = env.get("usage") or {}
        out = []
        for i, text, tr, r in batch:
            o = by.get(str(i), {})
            rec = {"id": i, "text": text, "translation": tr,
                   "transcription": str(o.get("transcription", "")), "segmentation": str(o.get("segmentation", "")),
                   "glosses": str(o.get("glosses", "")), "ok": bool(o.get("ok", False)),
                   "model": MODEL, "models_used": list((env.get("modelUsage") or {}).keys()),
                   "dict": a.dict, "dict_lines": db.count("\n") + 1 if db else 0,
                   "cost": (env.get("total_cost_usd") or 0) / len(batch),
                   "cache_read": u.get("cache_read_input_tokens", 0) / len(batch),
                   "cache_write": u.get("cache_creation_input_tokens", 0) / len(batch),
                   "in_tok": u.get("input_tokens", 0) / len(batch), "out_tok": u.get("output_tokens", 0) / len(batch)}
            rec["invalid"] = check(rec, text) if rec["ok"] else "not_ok"
            if a.eval:
                rec.update(gold_seg=r.segmentation, gold_gloss=r.glosses)
            else:
                g = lambda k: getattr(r, k, "")
                rec.update(text_original=g("text_original") or text, kind=g("kind"), section=g("section"),
                           source=r.source, file=g("file"), citation=g("citation"), licence=g("licence"),
                           quality=g("quality"), ref=g("ref"), glottocode="gitx1241")
            out.append(rec)
        return out

    with ThreadPoolExecutor(a.workers) as ex, out_f.open("a") as f:
        for i, out in enumerate(ex.map(run, batches), 1):
            for rec in out:
                f.write(json.dumps(rec, ensure_ascii=False) + "\n")
            f.flush()
            print(f"done {i}/{len(batches)} wrote {len(out)}", flush=True)

    if GUARD.stop.is_set():
        print("stopped early by the usage guard:", GUARD.reason)
    if stop.is_set():
        print("stopped early: usage limit reached; rerun later to continue")
    recs = [json.loads(l) for l in out_f.read_text().splitlines()]
    print("total", len(recs), "| validity:", dict(Counter(r["invalid"] or "valid" for r in recs)),
          "| cost", round(sum(r["cost"] for r in recs), 2), "| models", dict(Counter(m for r in recs for m in r["models_used"])))
    if a.eval and recs:
        print("all dev:", score(recs))
        d30 = [r for r in dev.itertuples(index=False) if r.glosses != ""]
        ids = {str(r.id) for r in random.Random(1).sample(d30, min(30, len(d30)))}   # teacher_eval's sample
        print("teacher_eval's 30:", score([r for r in recs if r["id"] in ids]))


if __name__ == "__main__":
    main()
