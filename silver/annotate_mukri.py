"""Silver annotation of transliterated Mukri Kurdish (CORDI Mahabad) with Claude via `claude -p`.

For each utterance the model sees the Arabic-script original and the automatic Latin draft, and returns the
corrected transcription in the shared-task spelling, the segmentation, the glosses and an English translation.
The guide and the two official dev sentences sit in the system prompt, so they are cached across calls.

Usage: python silver/annotate_mukri.py --n 50 [--batch 5] [--workers 3] [--dialect Mahabad]
Output: data/silver/mukri/annotations.jsonl (append-only; reruns skip finished ids)
"""
import os
import argparse, json, re, subprocess, sys, tempfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from usage_probe import Guard  # noqa: E402
LIMIT_RE = re.compile(r"(usage|rate|session|weekly|5-hour|five-hour)[ _-]?limit|limit (reached|exceeded)|hit your limit|out of extra usage", re.I)

ROOT = Path(os.environ.get("GLOSS_WORK", ".")).resolve()
GUARD = Guard()
DATA = ROOT / "data"
OUT = DATA / "silver" / "mukri"
MODEL = "claude-fable-5-2"

TASK = """You are an expert field linguist annotating Mukri Kurdish (the Mahabad variety of Central Kurdish) as
interlinear glossed text. Follow the guide below; where it is silent, use your knowledge of Central Kurdish
grammar and keep to the conventions of the two official examples.

For each utterance you receive the Arabic-script original and an automatic Latin draft. The draft is unreliable
about the short vowel i (Arabic script does not write it), about w/u and y/ī, and it may carry standard-Sorani
spellings. Produce:
- transcription: the utterance in the spelling described in the guide, lowercase, no punctuation, same words
  in the same order as the original;
- segmentation: the same words with morpheme boundaries (- for affixes, = for clitics);
- glosses: one gloss word per segmented word, with exactly as many morphemes as that word;
- translation: natural English;
- ok: false if the utterance is not usable (not Kurdish, garbled, only interjections or names), true otherwise.

Answer with a JSON array only, one object per utterance in the same order:
{"id": ..., "transcription": ..., "segmentation": ..., "glosses": ..., "translation": ..., "ok": ...}
No prose and no code fences.

"""


def parts(word):
    return [p for p in re.split(r"[-=]", word)]


def check(o):
    """Structural validity: equal word counts, equal morpheme counts, segmentation spells the transcription."""
    t, s, g = (str(o.get(k, "")).split() for k in ("transcription", "segmentation", "glosses"))
    if not t or not (len(t) == len(s) == len(g)):
        return "word_count"
    for sw, gw in zip(s, g):
        if len(parts(sw)) != len(parts(gw)):
            return "morpheme_count"
    for tw, sw in zip(t, s):
        if re.sub(r"[-=]", "", sw) != tw:
            return "seg_spelling"
    return ""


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


def main():
    global MODEL
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=50)
    ap.add_argument("--batch", type=int, default=5)
    ap.add_argument("--workers", type=int, default=3)
    ap.add_argument("--dialect", default="Mahabad")
    ap.add_argument("--min-words", type=int, default=4)
    ap.add_argument("--model", default=MODEL)
    ap.add_argument("--max-5h", type=float, default=0.80, help="stop (or wait) at this share of the five-hour window")
    ap.add_argument("--max-week", type=float, default=0.90)
    ap.add_argument("--wait-reset", action="store_true", help="sleep until the five-hour window resets instead of stopping")
    a = ap.parse_args()
    MODEL = a.model
    GUARD.max_5h, GUARD.max_week, GUARD.wait = a.max_5h, a.max_week, a.wait_reset
    GUARD.update_from_probe()
    print("usage at start:", GUARD.win, flush=True)

    OUT.mkdir(parents=True, exist_ok=True)
    cwd = tempfile.mkdtemp(prefix="mukri_")
    guide = (Path(__file__).resolve().parent / "guides" / "mukri_guide.md").read_text()

    sysf = Path(cwd) / "system.txt"
    sysf.write_text(TASK + guide)
    df = pd.read_parquet(DATA / "unlabelled" / "mukri_cordi.parquet")
    df = df[df.dialect.str.startswith(a.dialect) & (df.draft.str.split().str.len() >= a.min_words)]
    df["id"] = "cordi_" + df.episode.astype(str) + "_" + df.utterance.astype(str)
    out_f = OUT / "annotations.jsonl"
    done = {json.loads(l)["id"] for l in out_f.read_text().splitlines()} if out_f.exists() else set()
    todo = df[~df.id.isin(done)].sample(frac=1, random_state=0).head(a.n)
    rows = list(todo.itertuples(index=False))
    batches = [rows[i:i + a.batch] for i in range(0, len(rows), a.batch)]
    print(f"{len(done)} already done; annotating {len(rows)} in {len(batches)} calls", flush=True)

    import threading
    stop = threading.Event()   # set when the subscription limit is hit, so remaining calls are skipped

    def run(batch):
        if stop.is_set() or not GUARD.check():
            return []
        body = "\n".join(f"id: {r.id}\narabic: {r.arabic}\nlatin draft: {r.draft}\n" for r in batch)
        res, env = call(str(sysf), f"<utterances>\n{body}</utterances>", cwd)
        if res is None:   # failed call: record nothing, so a rerun retries these sentences
            if LIMIT_RE.search(env.get("error", "")):
                stop.set()
            print("call failed:", env.get("error", ""), flush=True)
            return []
        by = {str(o.get("id")): o for o in res or []}
        u = env.get("usage") or {}
        out = []
        for r in batch:
            o = by.get(r.id, {})
            rec = {"id": r.id, "arabic": r.arabic, "draft": r.draft, "dialect": r.dialect,
                   "transcription": o.get("transcription", ""), "segmentation": o.get("segmentation", ""),
                   "glosses": o.get("glosses", ""), "translation": o.get("translation", ""),
                   "ok": bool(o.get("ok", False)), "model": MODEL, "error": env.get("error", ""),
                   "cost": (env.get("total_cost_usd") or 0) / len(batch),
                   "cache_read": u.get("cache_read_input_tokens", 0) / len(batch)}
            rec["invalid"] = check(rec) if rec["ok"] else "not_ok"
            out.append(rec)
        return out

    with ThreadPoolExecutor(a.workers) as ex, out_f.open("a") as f:
        for i, out in enumerate(ex.map(run, batches), 1):
            for rec in out:
                f.write(json.dumps(rec, ensure_ascii=False) + "\n")
            f.flush()
            print(f"done {i}/{len(batches)} wrote {len(out)}", flush=True)

    if stop.is_set():
        print("stopped early: usage limit reached; rerun later to continue")
    if GUARD.stop.is_set():
        print("stopped early by the usage guard:", GUARD.reason)
    recs = [json.loads(l) for l in out_f.read_text().splitlines()]
    from collections import Counter
    print("total", len(recs), "| validity:", dict(Counter(r["invalid"] or "valid" for r in recs)),
          "| cost", round(sum(r["cost"] for r in recs), 2))


if __name__ == "__main__":
    main()
