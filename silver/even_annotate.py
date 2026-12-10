"""Silver annotation of Even with Claude via `claude -p` (same design as annotate_mukri.py).

For each sentence the model sees the Cyrillic original, the automatic Latin draft from even_build_selected.py and,
when there is one, the Russian translation. It returns the corrected transcription in the shared-task spelling,
the segmentation, the glosses and an English translation. The guide (with the two official dev sentences) is the
system prompt, so it is cached across calls. No gold exists for Even: nothing here is scored.

Usage: python silver/even_annotate.py --n 150 --pilot      (stratified sample over the tiers)
       python silver/even_annotate.py --total 3000          (selection order, until 3000 exist)
       python silver/even_annotate.py --selection even_selected2.parquet --out annotations_pool2.jsonl --total N
Output: data/silver/even/annotations.jsonl or --out (append-only; reruns skip finished ids; failed calls write nothing)
"""
import os
import argparse, json, re, subprocess, tempfile, threading
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pandas as pd

import sys as _sys
_sys.path.insert(0, str(Path(__file__).resolve().parent))
from usage_probe import Guard  # noqa: E402
import usage_probe  # noqa: E402
LIMIT_RE = re.compile(r"(usage|rate|session|weekly|5-hour|five-hour)[ _-]?limit|limit (reached|exceeded)|hit your limit|out of extra usage", re.I)

GUARD = Guard()

ROOT = Path(os.environ.get("GLOSS_WORK", ".")).resolve()
DATA = ROOT / "data"
OUT = DATA / "silver" / "even"
MODEL = "claude-fable-5-2"
ALLOWED = set("abdefgijklmnoprstuvwxzŋɟɲʃɕəɨʐʲ͡∅ ")   # dev/test inventory (lowercase) minus rare ɣ q ɵ, plus x for Russian loans

TASK = """You are an expert field linguist annotating Even (Tungusic; glottocode even1260) as interlinear glossed
text. Follow the guide below; where it is silent, use your knowledge of Even grammar and keep to the conventions
of the two official examples.

For each sentence you receive the Cyrillic original, an automatic Latin draft and sometimes a Russian translation.
The draft is mechanical: it turns every с into ʃ and every в into w (wrong inside Russian loans and names), it
guesses between u and o for ө, and it cannot tell Russian words from Even ones. Produce:
- transcription: the sentence in the spelling described in the guide, lowercase, no punctuation, the same words
  in the same order as the original;
- segmentation: the same words with morpheme boundaries (- for affixes, = for clitics);
- glosses: one gloss word per segmented word, with exactly as many morphemes as that word;
- translation: natural English (use the Russian translation as the meaning when it is given);
- ok: false if the sentence is not usable (not Even, mostly Russian, garbled, a bare list of names, a heading or
  a grammar term rather than a sentence or phrase of the language), true otherwise.

Answer with a JSON array only, one object per sentence in the same order:
{"id": ..., "transcription": ..., "segmentation": ..., "glosses": ..., "translation": ..., "ok": ...}
No prose and no code fences.

"""


def parts(word):
    return re.split(r"[-=]", word)


def check(o):
    """Structural validity: equal word counts, equal morpheme counts, segmentation spells the transcription,
    no empty morpheme, only characters of the shared-task inventory."""
    t, s, g = (str(o.get(k, "")).split() for k in ("transcription", "segmentation", "glosses"))
    if not t or not (len(t) == len(s) == len(g)):
        return "word_count"
    for sw, gw in zip(s, g):
        if len(parts(sw)) != len(parts(gw)):
            return "morpheme_count"
        if "" in parts(sw) or "" in parts(gw):
            return "empty_morpheme"
    for tw, sw in zip(t, s):
        if re.sub(r"[-=]", "", sw) != tw:
            return "seg_spelling"
    if set(" ".join(t)) - ALLOWED:
        return "charset"
    return ""


def call(system_file, prompt, cwd):
    cmd = ["claude", "-p", "--model", MODEL, "--system-prompt-file", system_file, "--tools", "",
           "--strict-mcp-config", "--no-session-persistence", "--output-format", "json", "--verbose"]
    err = ""
    for _ in range(3):
        try:
            cenv, used_api = usage_probe.call_env()          # optional API key (usage_probe) while its credit lasts, then the CLI login
            r = subprocess.run(cmd, input=prompt, capture_output=True, text=True, timeout=1800, cwd=cwd, env=cenv)
            if usage_probe.api_done(used_api, r.stdout, r.returncode, "even"):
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


def main():
    global MODEL
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=0, help="annotate this many new sentences")
    ap.add_argument("--total", type=int, default=0, help="or: annotate until this many records exist")
    ap.add_argument("--pilot", action="store_true", help="stratified random sample instead of selection order")
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--model", default=MODEL)
    ap.add_argument("--max-5h", type=float, default=0.80, help="stop (or wait) at this share of the five-hour window")
    ap.add_argument("--max-week", type=float, default=0.90)
    ap.add_argument("--selection", default="even_selected.parquet", help="selection file in data/unlabelled/")
    ap.add_argument("--keep-order", action="store_true", help="annotate in selection order (no shuffle)")
    ap.add_argument("--out", default="annotations.jsonl", help="output file in data/silver/even/")
    ap.add_argument("--wait-reset", action="store_true", help="sleep until the five-hour window resets instead of stopping")
    a = ap.parse_args()
    GUARD.max_5h, GUARD.max_week, GUARD.wait = a.max_5h, a.max_week, a.wait_reset
    GUARD.update_from_probe()
    print("usage at start:", GUARD.win, flush=True)
    MODEL = a.model
    assert a.workers <= 4

    OUT.mkdir(parents=True, exist_ok=True)
    cwd = tempfile.mkdtemp(prefix="even_")
    sysf = Path(cwd) / "system.txt"
    sysf.write_text(TASK + (Path(__file__).resolve().parent / "guides" / "even_guide.md").read_text())
    df = pd.read_parquet(DATA / "unlabelled" / a.selection).sort_values("order")
    out_f = OUT / a.out
    done = {json.loads(l)["id"] for l in out_f.read_text().splitlines()} if out_f.exists() else set()
    todo = df[~df.id.isin(done)]
    if a.pilot:
        pool = df.head(3000)
        pool = pool[~pool.id.isin(done)]
        frac = a.n / len(pool)
        todo = pd.concat([g.sample(max(1, round(len(g) * frac)), random_state=0)
                          for _, g in pool.groupby("tier")]).head(a.n)
    else:
        todo = todo.head(a.n or max(a.total - len(done), 0))
    if not a.keep_order:
        todo = todo.sample(frac=1, random_state=0)   # mix tiers inside a batch
    rows = list(todo.itertuples(index=False))
    batches = [rows[i:i + a.batch] for i in range(0, len(rows), a.batch)]
    print(f"{len(done)} already done; annotating {len(rows)} in {len(batches)} calls with {MODEL}", flush=True)
    stop = threading.Event()   # set when the subscription limit is hit, so remaining calls are skipped

    def run(batch):
        if stop.is_set() or not GUARD.check():
            return []
        body = "\n".join(f"id: {r.id}\ncyrillic: {r.text}\nlatin draft: {r.draft}\n"
                         + (f"russian: {r.translation_ru}\n" if r.translation_ru else "") for r in batch)
        res, env = call(str(sysf), f"<sentences>\n{body}</sentences>", cwd)
        if res is None:   # failed call: record nothing, so a rerun retries these sentences
            if LIMIT_RE.search(env.get("error", "")):
                stop.set()
            print("call failed:", env.get("error", ""), flush=True)
            return []
        by = {str(o.get("id")): o for o in res or [] if isinstance(o, dict)}
        u = env.get("usage") or {}
        out = []
        for r in batch:
            o = by.get(r.id)
            if o is None:      # sentence missing from the answer: leave it for a rerun
                continue
            rec = {"id": r.id, "cyrillic": r.text, "draft": r.draft, "translation_ru": r.translation_ru,
                   "tier": int(r.tier), "tier_label": r.tier_label, "corpus": r.corpus, "file": r.file,
                   "dialect": r.dialect, "licence": r.licence, "citation": r.citation,
                   "transcription": str(o.get("transcription", "")), "segmentation": str(o.get("segmentation", "")),
                   "glosses": str(o.get("glosses", "")), "translation": str(o.get("translation", "")),
                   "ok": bool(o.get("ok", False)), "model": MODEL,
                   "cost": (env.get("total_cost_usd") or 0) / len(batch),
                   "cache_read": u.get("cache_read_input_tokens", 0) / len(batch)}
            rec["invalid"] = check(rec) if rec["ok"] else "not_ok"
            rec["words_changed"] = len(rec["transcription"].split()) != len(r.draft.split())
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
          "| cost", round(sum(r["cost"] for r in recs), 2))


if __name__ == "__main__":
    main()
