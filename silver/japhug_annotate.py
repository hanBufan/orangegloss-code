"""Silver annotation of Japhug (Pangloss, unglossed) with Claude via `claude -p`, and the dev measurement that
chose the prompt design.

Input   data/unlabelled/japhug_pangloss.parquet (built by japhug_build_unlabelled.py; test/dev/train overlap removed)
Output  data/silver/japhug/annotations.jsonl (append-only; reruns skip finished ids), or the file given by --out

Gold used in the prompt: ST2027 Japhug train (+ dev in production) and the Japhug rows of PolyGloss train that are
not already in those files. Never the phase_3 test files, never the PolyGloss test split.

Prompt design (set by --fixed / --glossary / --k):
  --fixed N     N gold examples chosen greedily for morpheme/gloss coverage, in the system prompt (cached)
  --glossary    morpheme -> gloss table extracted from all gold, in the system prompt (cached)
  --k K         K gold examples retrieved per sentence (BM25 on character trigrams + words), in the user prompt

Each sentence is sent with its Pangloss hyphenation as a segmentation hint and, when Pangloss has one, the
French/Chinese translation. The model returns segmentation, glosses and an English translation.

Usage
  measure : python silver/japhug_annotate.py --eval 80 --tag both --fixed 300 --k 8
  annotate: nohup python silver/japhug_annotate.py --n 5000 --fixed 300 --k 8 \
                > data/silver/logs/japhug_annotate.log 2>&1 &
  redo a list of ids with another model, into another file (annotations.jsonl is not touched):
            nohup python silver/japhug_annotate.py --ids-file IDS.txt --out data/silver/japhug/annotations_fable.jsonl \
                --model claude-fable-5-2 --n 3000 --fixed 300 --k 4 --workers 2 --max-5h 0.80 --max-week 0.90 --wait-reset \
                >> data/silver/japhug/logs/japhug_fable.log 2>&1 &
"""
import argparse, json, os, random, re, subprocess, sys, tempfile, threading
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pandas as pd

import sys as _sys
_sys.path.insert(0, str(Path(__file__).resolve().parent))
import usage_probe  # noqa: E402
from usage_probe import Guard  # noqa: E402

# This script's calls go to the subscription (ANTHROPIC_API_KEY is removed from the child's environment in call()).
# Guard.check() lets every call through while usage_probe's API key is active for other scripts, so tell the Guard of
# this process that it is not; otherwise these subscription calls would run unguarded.
usage_probe.api_active = lambda: False

GUARD = Guard()
EFFORT = ""          # --effort: "" inherits CLAUDE_EFFORT from the launching shell (some shells export "high")

sys.path.insert(0, str(Path(__file__).resolve().parent))
from teacher_eval import Index, clean, evaluate_gloss_list  # noqa: E402
LIMIT_RE = re.compile(r"(usage|rate|session|weekly|5-hour|five-hour)[ _-]?limit|limit (reached|exceeded)|hit your limit|out of extra usage", re.I)

ROOT = Path(os.environ.get("GLOSS_WORK", ".")).resolve()
DATA = ROOT / "data"
OUT = DATA / "silver" / "japhug"
MODEL = "claude-opus-5-5"

TASK = """You are an expert field linguist annotating Japhug (Gyalrongic, Sino-Tibetan; Kamnyu variety) as interlinear
glossed text, in the conventions of Guillaume Jacques' *A grammar of Japhug*. The gold material below defines the
conventions: follow it exactly (gloss labels, the lexical gloss used for each stem, how words are segmented).

For each sentence you receive:
- transcription: the words to gloss (IPA, no punctuation);
- hyphenated: the same words as hyphenated by the transcriber. It is a hint: its boundaries are almost always
  right, but it often leaves derivational prefixes (causative sɯ-/ɕɯ-/z-, autive nɯ-, reflexive ʑɣɤ-, antipassive
  rɤ-/sɤ-, passive/reciprocal a-/ɤ-, denominal, tropative nɤ-), reduplication and possessive prefixes unsplit.
  Add those boundaries when the gold material segments the same word or stem that way;
- sometimes a French or Chinese translation.

Produce for each sentence:
- segmentation: the same words in the same order, morphemes separated by "-". Removing the hyphens from a
  segmented word must give back the transcription word exactly;
- glosses: one gloss word per segmented word, with one gloss per morpheme joined by "-" (a reduplicant's gloss is
  joined to the next gloss by "~", as in the examples). Reuse the exact gloss the gold material gives a morpheme;
  where a stem is not attested there, infer its meaning from the context, the translation if given, Tibetan and
  Chinese loans, and related forms, and gloss it in lowercase English with "." between words;
- translation: a natural English translation of the sentence (translate from the Japhug; use the French or
  Chinese translation when one is given). Many sentences are fragments of a narrative: translate the fragment.

Answer with a JSON array only, one object per sentence, in the same order:
{"id": ..., "segmentation": ..., "glosses": ..., "translation": ...}
No prose and no code fences.

"""


# ---------------------------------------------------------------- gold pool
def key(s):
    return re.sub(r"[\W_]+", "", str(s).lower())


def tidy_pg(df):
    """PolyGloss (IMTVault) rows: tab-separated words, punctuation tokens, source labels in the translation."""
    df = df.copy()
    for c in ("transcription", "segmentation", "glosses"):
        df[c] = df[c].str.replace("\t", " ").str.replace(r"\s[,.;:!?…]+(?=\s|$)", " ", regex=True)
        df[c] = df[c].str.split().str.join(" ")
    df["translation"] = (df.translation.str.replace(r"<.*$", "", regex=True)
                         .str.replace(r"\s*\([^()]*\)\s*$", "", regex=True).str.strip(" '"))
    return df


def structurally_ok(r):
    t, s, g = r.transcription.split(), r.segmentation.split(), r.glosses.split()
    if not t or not (len(t) == len(s) == len(g)):
        return False
    if re.search(r"[\\${}<>^_]", r.glosses + r.segmentation):
        return False
    return all(a.replace("-", "") == w for a, w in zip(s, t))


def load_gold(with_dev):
    d = ROOT / "ST2027" / "data"
    train = clean(pd.read_csv(d / "phase_2" / "japhug" / "train_japhug.csv"))
    dev = clean(pd.read_csv(d / "phase_2" / "japhug" / "dev_japhug.csv"))
    test = pd.read_csv(d / "phase_3" / "new_set" / "new_set_test.csv")
    pg = clean(pd.read_parquet(ROOT / "hf_data" / "polygloss-corpus" / "data" / "train-00000-of-00001.parquet"))
    pg = tidy_pg(pg[pg.glottocode == "japh1234"])
    banned = set(dev.transcription.map(key)) | set(test.transcription.map(key))
    parts = [train, pg[~pg.transcription.map(key).isin(set(train.transcription.map(key)) | banned)]]
    if with_dev:
        parts.insert(1, dev)
    pool = pd.concat(parts)[["transcription", "segmentation", "glosses", "translation"]]
    pool["translation"] = pool.translation.str.strip(" '")
    pool = pool[pool.apply(structurally_ok, axis=1)].drop_duplicates("transcription").reset_index(drop=True)
    return pool, dev


def morph_pairs(r):
    out = []
    for s, g in zip(r.segmentation.split(), r.glosses.split()):
        sm, gm = s.split("-"), re.split(r"[-~]", g) if s.count("-") != g.count("-") else g.split("-")
        if len(sm) == len(gm):
            out += list(zip(sm, gm))
        else:
            out.append((s, g))
    return out


def pick_fixed(pool, n):
    """Greedy cover of (morpheme, gloss) pairs, rarer pairs first; ties to shorter sentences."""
    rows = [r for r in pool.itertuples(index=False) if 3 <= len(r.transcription.split()) <= 20]
    pairs = [set(morph_pairs(r)) for r in rows]
    freq = Counter(p for ps in pairs for p in ps)
    seen, chosen, left = set(), [], set(range(len(rows)))
    while len(chosen) < n and left:
        best = max(left, key=lambda i: (sum(min(freq[p], 20) ** 0.5 for p in pairs[i] - seen)
                                        / (len(rows[i].transcription.split()) + 3), -i))
        chosen.append(best)
        seen |= pairs[best]
        left.discard(best)
    return [rows[i] for i in chosen]


def glossary(pool):
    c = defaultdict(Counter)
    for r in pool.itertuples(index=False):
        for m, g in morph_pairs(r):
            c[m][g] += 1
    lines = []
    for m in sorted(c, key=lambda m: (-sum(c[m].values()), m)):
        gl = [f"{g} ({n})" if len(c[m]) > 1 else g for g, n in c[m].most_common(4)]
        lines.append(f"{m}\t{'; '.join(gl)}")
    return "\n".join(lines)


def fmt(r):
    s = f"transcription: {r.transcription}\nsegmentation: {r.segmentation}\nglosses: {r.glosses}\n"
    return s + (f"translation: {r.translation}\n" if r.translation else "")


def system_prompt(pool, n_fixed, with_glossary):
    s = TASK + "<conventions>\n" + (Path(__file__).resolve().parent / "guides" / "japhug_guide.md").read_text() + "</conventions>\n\n"
    if with_glossary:
        s += ("Glossary extracted from all the gold sentences: morpheme or word, tab, the glosses it received "
              "(with counts when there are several). A form listed with a hyphen-less multi-morpheme gloss is a "
              "word the gold did not align.\n\n<glossary>\n" + glossary(pool) + "\n</glossary>\n\n")
    if n_fixed:
        s += ("Gold examples:\n\n<examples>\n" + "\n".join(fmt(r) for r in pick_fixed(pool, n_fixed))
              + "</examples>\n")
    return s


def user_prompt(batch, retrieved):
    s = ""
    if retrieved:
        s += ("Gold examples retrieved for these sentences (same conventions; they often contain the same words):\n\n"
              "<retrieved_examples>\n" + "\n".join(fmt(r) for r in retrieved) + "</retrieved_examples>\n\n")
    s += "<sentences>\n"
    for r in batch:
        s += f"id: {r['id']}\ntranscription: {r['transcription']}\nhyphenated: {r['seg_hint']}\n"
        if r.get("translation_fr"):
            s += f"French translation: {r['translation_fr']}\n"
        if r.get("translation_zh"):
            s += f"Chinese translation: {r['translation_zh']}\n"
        s += "\n"
    return s + "</sentences>"


# ---------------------------------------------------------------- model call and checks
def check(o):
    """Structural validity: equal word counts, segmentation spells the transcription, equal morpheme counts
    (a reduplicant glossed with ~ counts as its own morpheme)."""
    t, s, g = (str(o.get(k, "")).split() for k in ("transcription", "segmentation", "glosses"))
    if not t or not (len(t) == len(s) == len(g)):
        return "word_count"
    for tw, sw in zip(t, s):
        if sw.replace("-", "") != tw:
            return "seg_spelling"
    for sw, gw in zip(s, g):
        n = len(sw.split("-"))
        if n != len(gw.split("-")) and n != len(re.split(r"[-~]", gw)):
            return "morpheme_count"
    return ""


def call(system_file, prompt, cwd):
    cmd = ["claude", "-p", "--model", MODEL, "--system-prompt-file", system_file, "--tools", "",
           "--strict-mcp-config", "--no-session-persistence", "--output-format", "json", "--verbose"]
    # --verbose: from CLI 2.1.337 `--output-format json` alone prints only the result object; the event list with
    # the rate_limit_event the usage Guard reads comes only with --verbose.
    cenv = {k: v for k, v in os.environ.items() if k != "ANTHROPIC_API_KEY"}
    if EFFORT:       # explicit effort: do not depend on the shell's CLAUDE_EFFORT (see japhug_teacher_check.py)
        cmd += ["--effort", EFFORT]
        cenv.pop("CLAUDE_EFFORT", None)
    err = ""
    for _ in range(3):
        try:
            r = subprocess.run(cmd, input=prompt, capture_output=True, text=True, timeout=1800, cwd=cwd, env=cenv)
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


# ---------------------------------------------------------------- main
def eval_rows(dev, n):
    """Dev sentences found verbatim in Pangloss, so that the real Pangloss hyphenation is the hint."""
    gm = pd.read_parquet(DATA / "unlabelled" / "japhug_pangloss_goldmatch.parquet")
    gm = gm[(gm.set == "dev") & (gm.best_ratio == 100)].set_index("id")
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    from japhug_build_unlabelled import norm
    rows = []
    for r in dev.itertuples(index=False):
        if r.id not in gm.index or not r.glosses:
            continue
        hint = norm(gm.loc[r.id, "pangloss_text"])
        if hint.replace("-", "").split() != r.transcription.split() or not 3 <= len(hint.split()) <= 30:
            continue
        rows.append({"id": r.id, "transcription": r.transcription, "seg_hint": hint, "gold_seg": r.segmentation,
                     "gold_gloss": r.glosses, "gold_translation": r.translation})
    return random.Random(1).sample(rows, min(n, len(rows)))


def main():
    global MODEL, EFFORT
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=50, help="sentences to annotate in this run")
    ap.add_argument("--batch", type=int, default=10)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--fixed", type=int, default=300)
    ap.add_argument("--glossary", action="store_true")
    ap.add_argument("--k", type=int, default=8)
    ap.add_argument("--min-words", type=int, default=3)
    ap.add_argument("--max-words", type=int, default=30)
    ap.add_argument("--model", default=MODEL)
    ap.add_argument("--eval", type=int, default=0, help="measure on this many dev sentences instead of annotating")
    ap.add_argument("--tag", default="")
    ap.add_argument("--effort", default="", choices=["", "low", "medium", "high", "xhigh"],
                    help="pass --effort to claude -p and ignore the shell's CLAUDE_EFFORT (default: inherit the shell)")
    ap.add_argument("--out", default="", help="annotation output file (default data/silver/japhug/annotations.jsonl)")
    ap.add_argument("--ids-file", default="", help="annotate only the unlabelled sentences whose id is in this file "
                                                   "(one per line), in that order")
    ap.add_argument("--max-5h", type=float, default=0.80, help="stop (or wait) at this share of the five-hour window")
    ap.add_argument("--max-week", type=float, default=0.90)
    ap.add_argument("--wait-reset", action="store_true", help="sleep until the five-hour window resets instead of stopping")
    a = ap.parse_args()
    GUARD.max_5h, GUARD.max_week, GUARD.wait = a.max_5h, a.max_week, a.wait_reset
    GUARD.update_from_probe()
    print("usage at start:", GUARD.win, flush=True)
    MODEL, EFFORT = a.model, a.effort
    a.workers = min(a.workers, 4)
    design = a.tag or f"fixed{a.fixed}{'+glossary' if a.glossary else ''}+k{a.k}"

    OUT.mkdir(parents=True, exist_ok=True)
    cwd = tempfile.mkdtemp(prefix="japhug_")
    pool, dev = load_gold(with_dev=not a.eval)

    if a.eval:
        rows = eval_rows(dev, a.eval)
        out_f = DATA / "runs" / "japhug_eval" / f"preds_{design}.jsonl"
        out_f.parent.mkdir(parents=True, exist_ok=True)
        # hold out of the examples anything close to an evaluated sentence
        from rapidfuzz import fuzz, process
        import numpy as np
        sim = process.cdist([key(r["transcription"]) for r in rows], pool.transcription.map(key).tolist(),
                            scorer=fuzz.ratio, workers=-1, dtype=np.uint8)
        pool = pool[sim.max(axis=0) < 85].reset_index(drop=True)
    else:
        df = pd.read_parquet(DATA / "unlabelled" / "japhug_pangloss.parquet")
        df = df[df.clean & df.n_words.between(a.min_words, a.max_words)].copy()
        df["transcription"] = df.text_norm
        # sentences with a French/Chinese translation first, then a fixed random order over all recordings
        df["has_tr"] = (df.translation_fr != "") | (df.translation_zh != "")
        df = df.sample(frac=1, random_state=0).sort_values("has_tr", ascending=False, kind="stable")
        if a.ids_file:
            want = [l.strip() for l in Path(a.ids_file).read_text().splitlines() if l.strip()]
            pos = {i: n for n, i in enumerate(dict.fromkeys(want))}
            df = df[df.id.isin(pos)]
            df = df.iloc[df.id.map(pos).argsort(kind="stable").to_numpy()]
            print(f"ids file: {len(pos)} ids, {len(df)} found among the clean {a.min_words}-{a.max_words}-word sentences",
                  flush=True)
        out_f = Path(a.out) if a.out else OUT / "annotations.jsonl"
        out_f.parent.mkdir(parents=True, exist_ok=True)
        rows = df.to_dict("records")
    done = {json.loads(l)["id"] for l in out_f.read_text().splitlines()} if out_f.exists() else set()
    rows = [r for r in rows if r["id"] not in done][:a.n if not a.eval else None]

    sysf = Path(cwd) / "system.txt"
    sysf.write_text(system_prompt(pool, a.fixed, a.glossary))
    prow = list(pool.itertuples(index=False))
    idx = Index([r.transcription for r in prow]) if a.k else None
    batches = [rows[i:i + a.batch] for i in range(0, len(rows), a.batch)]
    print(f"design {design} | model {MODEL} | effort {EFFORT or 'shell:' + os.environ.get('CLAUDE_EFFORT', '')} | gold pool {len(pool)} | system prompt {len(sysf.read_text())} chars | "
          f"{len(done)} already done | {len(rows)} sentences in {len(batches)} calls", flush=True)

    stop = threading.Event()   # set when the subscription limit is hit, so remaining calls are skipped

    def run(batch):
        if stop.is_set() or not GUARD.check():
            return []
        retrieved, seen = [], set()
        if idx:
            for r in batch:
                for j in idx.top(r["transcription"], a.k):
                    if j not in seen:
                        seen.add(j)
                        retrieved.append(prow[j])
        res, env = call(str(sysf), user_prompt(batch, retrieved), cwd)
        if res is None:   # failed call: record nothing, so a rerun retries these sentences
            if LIMIT_RE.search(env.get("error", "")):
                stop.set()
            print("call failed:", env.get("error", ""), flush=True)
            return []
        by = {str(o.get("id")): o for o in res if isinstance(o, dict)}
        u = env.get("usage") or {}
        out = []
        for r in batch:
            o = by.get(r["id"], {})
            rec = {"id": r["id"], "transcription": r["transcription"], "seg_hint": r["seg_hint"],
                   "segmentation": str(o.get("segmentation", "")).strip(), "glosses": str(o.get("glosses", "")).strip(),
                   "translation": str(o.get("translation", "")).strip(), "model": MODEL, "design": design,
                   "effort": EFFORT or "shell:" + os.environ.get("CLAUDE_EFFORT", ""),
                   "cost": (env.get("total_cost_usd") or 0) / len(batch),
                   "in_tok": u.get("input_tokens", 0) / len(batch), "out_tok": u.get("output_tokens", 0) / len(batch),
                   "cache_read": u.get("cache_read_input_tokens", 0) / len(batch),
                   "cache_write": u.get("cache_creation_input_tokens", 0) / len(batch)}
            if a.eval:
                rec.update({k: r[k] for k in ("gold_seg", "gold_gloss", "gold_translation")})
            else:
                rec.update({"language": "Japhug", "glottocode": "japh1234", "recording": r["recording"],
                            "text": r["text"], "translation_fr": r["translation_fr"],
                            "translation_zh": r["translation_zh"], "source": r["source"], "licence": r["licence"],
                            "citation": r["citation"]})
            rec["invalid"] = check(rec)
            out.append(rec)
        return out

    with ThreadPoolExecutor(a.workers) as ex, out_f.open("a") as f:
        for i, out in enumerate(ex.map(run, batches), 1):
            for rec in out:
                f.write(json.dumps(rec, ensure_ascii=False) + "\n")
            f.flush()
            print(f"done {i}/{len(batches)} wrote {len(out)} | 5h {GUARD.win.get('five_hour', {}).get('utilization')} "
                  f"7d {GUARD.win.get('seven_day', {}).get('utilization')}", flush=True)

    if GUARD.stop.is_set():
        print("stopped early by the usage guard:", GUARD.reason)
    if stop.is_set():
        print("stopped early: usage limit reached; rerun later to continue")
    recs = [json.loads(l) for l in out_f.read_text().splitlines()] if out_f.exists() else []
    print("total", len(recs), "| validity:", dict(Counter(r["invalid"] or "valid" for r in recs)),
          "| cost", round(sum(r["cost"] for r in recs), 2))
    if a.eval and recs:
        s = evaluate_gloss_list([r["glosses"] for r in recs], [r["gold_gloss"] for r in recs])
        seg = sum(r["segmentation"].split() == r["gold_seg"].split() for r in recs) / len(recs)
        hint = sum(r["seg_hint"].split() == r["gold_seg"].split() for r in recs) / len(recs)
        tok = {k: round(sum(r[k] for r in recs) / len(recs)) for k in ("in_tok", "out_tok", "cache_read", "cache_write")}
        print(f"EVAL {design}: n={len(recs)} MER={s['MER']:.3f} morph_acc={s['Morpheme accuracy']['micro']:.3f} "
              f"word_acc={s['Word accuracy']['micro']:.3f} seg_exact={seg:.3f} (hint alone {hint:.3f}) "
              f"cost/sentence=${sum(r['cost'] for r in recs) / len(recs):.4f} tokens/sentence={tok}")


if __name__ == "__main__":
    main()
