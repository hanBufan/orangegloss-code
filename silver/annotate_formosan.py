"""Silver annotation of unlabelled Amis / Tsou sentences (FormosanBank) with Claude via `claude -p`.

Prompt design follows what was measured in teacher_eval.py: all gold examples for the language (PolyGloss train +
the official dev story) sit in the cached system prompt; for Amis, dictionary entries for the words of each batch
are pasted into the request (this lowered the error rate on the dev story; for Tsou it did not, so it is off).

Usage: python silver/annotate_formosan.py --lang ami --n 5000 [--batch 8] [--workers 5]
       python silver/annotate_formosan.py --lang ami --ids-file data/silver/ami/more_ids.txt
With --ids-file the sentences are the listed pool ids (one per line, in that order) instead of the default ranking;
the pool filters stay the same, and --n then limits the run to the first n listed ids.
Output: data/silver/<lang>/annotations.jsonl (append-only; reruns skip finished ids, failed calls write nothing)
--out NAME writes to data/silver/<lang>/NAME instead; the ids to skip are then read from that file only, so ids that
are already in annotations.jsonl can be annotated again (re-annotation with another model) with --ids-file.
--examples converted puts the PolyGloss examples through convention_map.convert_gold first (official label
conventions; rows it cannot convert are dropped), as measured in formosan_teacher_check.py; such rows carry
"examples": "converted".
"""
import os
import argparse, json, re, subprocess, sys, tempfile, threading, time
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import teacher_eval as te  # noqa: E402  (data loading, dictionary lookup, example formatting)

sys.path.insert(0, str(Path(__file__).resolve().parent))
from usage_probe import Guard  # noqa: E402
import usage_probe  # noqa: E402
LIMIT_RE = re.compile(r"(usage|rate|session|weekly|5-hour|five-hour)[ _-]?limit|limit (reached|exceeded)|hit your limit|out of extra usage", re.I)

ROOT = Path(os.environ.get("GLOSS_WORK", ".")).resolve()
GUARD = Guard()
DATA = ROOT / "data"
MODEL = "claude-fable-5-2"
NAMES = {"ami": "Amis", "tsu": "Tsou"}
SPELLING = {
    "ami": "The sentences come from teaching materials in the standard spelling. The target corpus writes u where "
           "the standard writes o (ko → ku, to → tu, no → nu, kako → kaku); the transcription you are given has "
           "already been converted and lowercased, so keep it as it is.",
    "tsu": "The transcription you are given is lowercased; keep it as it is.",
}

TASK = """You are an expert field linguist producing interlinear glossed text for {name}, in the conventions of the
NTU Corpus of Formosan Languages. The glossed examples below define those conventions exactly: the gloss labels, the
lexical gloss used for each stem, how morphemes are separated (-, =, ~, <>, .), and how punctuation attached to a
word is carried into the segmentation line and ignored in the gloss line.

{spelling}

For each sentence you receive the transcription and a translation (English, Chinese, or both). Produce:
- segmentation: the same whitespace-separated words, with morpheme boundaries;
- glosses: exactly one gloss word per transcription word, with as many morphemes as the segmented word. Reuse the
  exact gloss the examples give for a morpheme; otherwise infer it from the translation and from related forms;
- translation: natural English (keep the given English translation if there is one);
- ok: false if the sentence is unusable (not {name}, a bare list of names, garbled), true otherwise.

Answer with a JSON array only, one object per sentence in the same order:
{{"id": ..., "segmentation": ..., "glosses": ..., "translation": ..., "ok": ...}}
No prose and no code fences.

<examples>
{examples}</examples>
"""


def normalise(text, lang):
    t = re.sub(r"\s+", " ", str(text)).strip().lower()
    return t.replace("o", "u") if lang == "ami" else t


def bare(w):
    return re.sub(r"[^\w'ʉ]+|_", "", w.lower())


def check(tr, seg, gl):
    t, s, g = tr.split(), seg.split(), gl.split()
    if not t or not (len(t) == len(s) == len(g)):
        return "word_count"
    for sw, gw in zip(s, g):
        if "<" in sw or "<" in gw:
            continue
        if len(re.split(r"[-=~]", sw.strip("-=~"))) != len(re.split(r"[-=~]", gw.strip("-=~"))):
            return "morpheme_count"
    for tw, sw in zip(t, s):
        if bare(tw) != bare(sw):
            return "seg_spelling"
    return ""


def select(lang, n, ids_file=None):
    u = pd.read_parquet(DATA / "unlabelled" / "formosan_unlabelled.parquet")
    u = u[(u.lang == lang) & (u.words >= 3) & (u.words <= 30) & (u.corpus != "MontgomeryTexts")].copy()
    u["id"] = lang + "_" + u.corpus + "_" + u.file.str.replace(r"\W+", "_", regex=True).str[-40:] + "_" + u.sid.astype(str)
    if ids_file:        # an explicit list of pool ids, kept in the order of the file
        ids = list(dict.fromkeys(l.strip() for l in Path(ids_file).read_text().splitlines() if l.strip()))
        if n:
            ids = ids[:n]
        u = u.drop_duplicates("id").set_index("id", drop=False)
        missing = [i for i in ids if i not in u.index]
        if missing:
            print(f"{len(missing)} listed ids are not in the pool and are skipped, e.g. {missing[:3]}", flush=True)
        return u.loc[[i for i in ids if i in u.index]].reset_index(drop=True)
    n = n or 5000
    if lang == "ami":   # the NTU Amis stories are a Coastal variety: Coastal first, then sentences with English
        rank = (u.dialect != "Coastal") * 2 + (u.translation_en == "") * 1
    else:               # running text from ePark first, dictionary examples after
        rank = (u.corpus != "ePark") * 1
    u = u.assign(rank=rank).sample(frac=1, random_state=0).sort_values("rank", kind="stable")
    return u.drop_duplicates("id").head(n)


def call(system_file, prompt, cwd):
    cmd = ["claude", "-p", "--model", MODEL, "--system-prompt-file", system_file, "--tools", "",
           "--strict-mcp-config", "--no-session-persistence", "--output-format", "json", "--verbose"]
    # --verbose: newer CLI versions print only the result object without it, and the usage guard needs
    # the rate_limit_event of the full event list
    err = ""
    for _ in range(2):
        try:
            cenv, used_api = usage_probe.call_env()          # optional API key (usage_probe) while its credit lasts, then the CLI login
            r = subprocess.run(cmd, input=prompt, capture_output=True, text=True, timeout=1800, cwd=cwd, env=cenv)
            if usage_probe.api_done(used_api, r.stdout, r.returncode, "formosan"):
                continue                                     # credit used up: repeat this call on the subscription
            env = json.loads(r.stdout)
            if not used_api:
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


def read_windows():
    """The usage windows from one tiny Haiku call with --verbose (newer CLI versions print no
    rate_limit_event without --verbose). Returns {five_hour: {...}, seven_day: {...}} or None."""
    from usage_probe import rate_info
    cmd = ["claude", "-p", "--model", "claude-haiku-5-5", "--tools", "", "--strict-mcp-config",
           "--no-session-persistence", "--output-format", "json", "--verbose"]
    try:
        r = subprocess.run(cmd, input="say ok", capture_output=True, text=True, timeout=300, cwd=tempfile.gettempdir())
        return rate_info(json.loads(r.stdout))
    except Exception:
        return None


def main():
    global MODEL
    ap = argparse.ArgumentParser()
    ap.add_argument("--lang", required=True, choices=["ami", "tsu"])
    ap.add_argument("--n", type=int, default=None, help="total target (default 5000); with --ids-file, the first n ids")
    ap.add_argument("--ids-file", default=None, help="annotate these pool ids (one per line) instead of the default ranking")
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--workers", type=int, default=5)
    ap.add_argument("--model", default=MODEL)
    ap.add_argument("--out", default="annotations.jsonl", help="output file name inside data/silver/<lang>/; "
                    "finished ids are read from this file")
    ap.add_argument("--examples", default="raw", choices=["raw", "converted"], help="PolyGloss examples as they are, "
                    "or rewritten to the official conventions with convention_map.convert_gold")
    ap.add_argument("--max-5h", type=float, default=0.80, help="stop (or wait) at this share of the five-hour window")
    ap.add_argument("--max-week", type=float, default=0.90)
    ap.add_argument("--wait-reset", action="store_true", help="sleep until the five-hour window resets instead of stopping")
    a = ap.parse_args()
    MODEL = a.model
    GUARD.max_5h, GUARD.max_week, GUARD.wait = a.max_5h, a.max_week, a.wait_reset
    GUARD.update_from_probe()
    if not GUARD.win:
        GUARD.win.update(read_windows() or {})
    print("usage at start:", GUARD.win, flush=True)
    lang = a.lang

    out_dir = DATA / "silver" / lang
    out_dir.mkdir(parents=True, exist_ok=True)
    if Path(a.out).name != a.out or not a.out.endswith(".jsonl"):
        ap.error("--out is a .jsonl file name inside data/silver/<lang>/, not a path")
    out_f = out_dir / a.out
    cwd = tempfile.mkdtemp(prefix=f"{lang}_")

    devs, pools = te.load()   # PolyGloss train (held-out transcriptions removed) + official dev story
    if a.examples == "converted":   # as in formosan_teacher_check.py: converted PolyGloss rows, then the dev story
        import convention_map as cm
        conv = [d for d, _ in (cm.convert_gold(r) for r in pools[lang].itertuples(index=False)) if d]
        gold = pd.concat([pd.DataFrame(conv), devs[lang].drop_duplicates("transcription")])
    else:
        gold = pd.concat([pools[lang], devs[lang]]).drop_duplicates("transcription")
    examples = "\n".join(te.fmt(r) for r in gold.itertuples(index=False))
    sysf = Path(cwd) / "system.txt"
    sysf.write_text(TASK.format(name=NAMES[lang], spelling=SPELLING[lang], examples=examples))
    dic = te.load_dict(lang) if lang == "ami" else None
    print(f"{lang}: {len(gold)} gold examples ({a.examples}) in the system prompt ({len(sysf.read_text())} chars); "
          f"output {out_f.relative_to(ROOT)}", flush=True)

    sel = select(lang, a.n, a.ids_file)
    done = {json.loads(l)["id"] for l in out_f.read_text().splitlines()} if out_f.exists() else set()
    todo = sel[~sel.id.isin(done)]
    rows = list(todo.itertuples(index=False))
    batches = [rows[i:i + a.batch] for i in range(0, len(rows), a.batch)]
    print(f"target {len(sel)}; {len(done)} already done; annotating {len(rows)} in {len(batches)} calls", flush=True)
    stop = threading.Event()

    def run(batch):
        if stop.is_set() or not GUARD.check():
            return []
        items = []
        for r in batch:
            tr = normalise(r.text, lang)
            s = f"id: {r.id}\ntranscription: {tr}\n"
            if r.translation_en:
                s += f"translation (English): {r.translation_en}\n"
            if r.translation_zh:
                s += f"translation (Chinese): {r.translation_zh}\n"
            items.append(s)
        prompt = "<sentences>\n" + "\n".join(items) + "</sentences>"
        if dic is not None:
            class T:  # dict_lookup reads .transcription; look words up in the standard spelling
                def __init__(self, t): self.transcription = t
            entries = te.dict_lookup(dic, lang, [T(str(r.text)) for r in batch])
            if entries:
                prompt = (f"Dictionary entries that may be relevant (headword in the standard spelling, tab, definition). "
                          f"Use them to identify stems and meanings; gloss wording follows the examples, in English.\n"
                          f"<dictionary>\n{entries}\n</dictionary>\n\n") + prompt
        res, env = call(str(sysf), prompt, cwd)
        if res is None:
            if LIMIT_RE.search(env.get("error", "")):
                stop.set()
            print("call failed:", env.get("error", ""), flush=True)
            return []
        by = {str(o.get("id")): o for o in res}
        u = env.get("usage") or {}
        out = []
        for r in batch:
            o = by.get(r.id)
            if o is None:
                continue
            tr = normalise(r.text, lang)
            rec = {"id": r.id, "lang": lang, "glottocode": r.glottocode, "dialect": r.dialect, "corpus": r.corpus,
                   "file": r.file, "sid": r.sid, "original": r.text, "transcription": tr,
                   "segmentation": str(o.get("segmentation", "")), "glosses": str(o.get("glosses", "")),
                   "translation": str(o.get("translation", "")), "translation_given_en": r.translation_en,
                   "translation_given_zh": r.translation_zh, "licence": r.licence, "citation": r.citation,
                   "ok": bool(o.get("ok", False)), "model": MODEL,
                   "cost": (env.get("total_cost_usd") or 0) / len(batch),
                   "cache_read": u.get("cache_read_input_tokens", 0) / len(batch)}
            if a.examples != "raw":
                rec["examples"] = a.examples
            rec["invalid"] = check(tr, rec["segmentation"], rec["glosses"]) if rec["ok"] else "not_ok"
            out.append(rec)
        return out

    with ThreadPoolExecutor(a.workers) as ex, out_f.open("a") as f:
        for i, out in enumerate(ex.map(run, batches), 1):
            for rec in out:
                f.write(json.dumps(rec, ensure_ascii=False) + "\n")
            f.flush()
            if i % 10 == 0 or not out:
                print(f"{time.strftime('%m-%d %H:%M:%S')} done {i}/{len(batches)} wrote {len(out)}", flush=True)

    if stop.is_set():
        print("stopped early: usage limit reached; rerun later to continue")
    if GUARD.stop.is_set():
        print("stopped early by the usage guard:", GUARD.reason)
    recs = [json.loads(l) for l in out_f.read_text().splitlines()]
    print("total", len(recs), "| validity:", dict(Counter(r["invalid"] or "valid" for r in recs)),
          "| cost", round(sum(r["cost"] for r in recs), 2))


if __name__ == "__main__":
    main()
