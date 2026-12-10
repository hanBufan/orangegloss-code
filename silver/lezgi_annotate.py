"""Silver annotation of unlabelled Lezgi sentences with Claude via `claude -p` (pilot: 1,000 sentences).

Setup = the best one measured by lezgi_eval.py ("all+guide"): the convention guide and every gold sentence we may
use (PolyGloss train `lez` without held-out transcriptions + the official phase_1 dev, 640 sentences) sit in the
system prompt, which is cached across calls. The request carries the sentences and, where the source has one, a
Russian or Azerbaijani translation.

Usage: nohup python silver/lezgi_annotate.py --n 1000 > data/silver/logs/lezgi_annotate.log 2>&1 &
Output: data/silver/lezgi/annotations.jsonl (append-only; reruns skip finished ids, failed calls write nothing)
"""
import argparse, json, subprocess, re, tempfile, threading
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pandas as pd

import sys as _sys
_sys.path.insert(0, str(Path(__file__).resolve().parent))
from usage_probe import Guard  # noqa: E402

GUARD = Guard()

import lezgi_common as lc
LIMIT_RE = re.compile(r"(usage|rate|session|weekly|5-hour|five-hour)[ _-]?limit|limit (reached|exceeded)|hit your limit|out of extra usage", re.I)

OUT = lc.DATA / "silver" / "lezgi"
MODEL = lc.MODEL
# share of each source in the selection. Russian exists only for Bible/Quran rows; the Qusar book (Azerbaijani
# Lezgi, Azerbaijani translation) and literary prose are closer to the gold genre. alam.txt has many glued words.
SHARE = {"qusar": 0.35, "lit_dag": 0.35, "bible": 0.25, "quran": 0.05}

EXTRA = """
The sentences to annotate now come from written Lezgi (a book about Qusar, a literary magazine, Bible and Quran
translations), not from the spoken corpus. Apply the same conventions. Also return:
- translation: a natural English translation of the sentence (translate the given Russian or Azerbaijani one when
  it fits the Lezgi; otherwise translate the Lezgi);
- ok: false if the sentence is unusable (not Lezgi, garbled, words glued together, a bare list of names), else true.
The JSON objects therefore are {"id": ..., "segmentation": ..., "glosses": ..., "translation": ..., "ok": ...}.
"""


def select(n):
    u = pd.read_parquet(lc.DATA / "unlabelled" / "lezgi_unlabelled.parquet")
    u = u[(u.gold_cov >= 0.4) & (u.words >= 5)]
    picks = []
    for src, share in SHARE.items():
        d = u[u.source == src]
        if src in ("bible", "quran"):
            d = d[d.has_ru]
        elif src == "qusar":
            d = d[d.has_az]
        picks.append(d.sample(frac=1, random_state=0).head(round(n * share)))
    sel = pd.concat(picks)
    # interleave the sources so that a partial run is still a balanced sample
    sel = sel.assign(_o=sel.groupby("source").cumcount() / sel.groupby("source").source.transform("size"))
    return sel.sort_values("_o", kind="stable").drop(columns="_o").head(n)


def call(system_file, prompt, cwd):
    cmd = ["claude", "-p", "--model", MODEL, "--system-prompt-file", system_file, "--tools", "",
           "--strict-mcp-config", "--no-session-persistence", "--output-format", "json"]
    err = ""
    for _ in range(2):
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
    ap.add_argument("--n", type=int, default=1000)
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--model", default=MODEL)
    ap.add_argument("--max-5h", type=float, default=0.80, help="stop (or wait) at this share of the five-hour window")
    ap.add_argument("--max-week", type=float, default=0.90)
    ap.add_argument("--wait-reset", action="store_true", help="sleep until the five-hour window resets instead of stopping")
    a = ap.parse_args()
    GUARD.max_5h, GUARD.max_week, GUARD.wait = a.max_5h, a.max_week, a.wait_reset
    GUARD.update_from_probe()
    print("usage at start:", GUARD.win, flush=True)
    MODEL = a.model
    a.workers = min(a.workers, 4)

    OUT.mkdir(parents=True, exist_ok=True)
    out_f = OUT / "annotations.jsonl"
    cwd = tempfile.mkdtemp(prefix="lezgi_")
    gold = lc.all_gold()
    sysf = Path(cwd) / "system.txt"
    sysf.write_text(lc.system_prompt(gold, guide=True).replace(lc.ANSWER, EXTRA + lc.ANSWER.replace(
        '{"id": ..., "segmentation": ..., "glosses": ...}',
        '{"id": ..., "segmentation": ..., "glosses": ..., "translation": ..., "ok": ...}')))
    print(f"{len(gold)} gold examples + guide in the system prompt ({len(sysf.read_text())} chars)", flush=True)

    sel = select(a.n)
    done = {json.loads(l)["id"] for l in out_f.read_text().splitlines()} if out_f.exists() else set()
    rows = list(sel[~sel.id.isin(done)].itertuples(index=False))
    batches = [rows[i:i + a.batch] for i in range(0, len(rows), a.batch)]
    print(f"target {len(sel)} {dict(sel.source.value_counts())}; {len(done & set(sel.id))} already done; "
          f"annotating {len(rows)} in {len(batches)} calls", flush=True)
    stop = threading.Event()

    def run(batch):
        if stop.is_set() or not GUARD.check():
            return []
        items = []
        for r in batch:
            s = f"id: {r.id}\ntranscription: {r.text}\n"
            if r.translation_ru:
                s += f"translation (Russian): {r.translation_ru}\n"
            elif r.translation_az:
                s += f"translation (Azerbaijani): {r.translation_az}\n"
            items.append(s)
        res, env = call(str(sysf), "<sentences>\n" + "\n".join(items) + "</sentences>", cwd)
        if res is None:   # failed call: write nothing, a rerun retries these sentences
            if LIMIT_RE.search(env.get("error", "")):
                stop.set()
            print("call failed:", env.get("error", ""), flush=True)
            return []
        by = {str(o.get("id")): o for o in res if isinstance(o, dict)}
        u = env.get("usage") or {}
        out = []
        for r in batch:
            o = by.get(r.id)
            if o is None:     # the model skipped this sentence: leave it for a rerun
                continue
            rec = {"id": r.id, "glottocode": "lezg1247", "transcription": r.text,
                   "segmentation": str(o.get("segmentation", "")), "glosses": str(o.get("glosses", "")),
                   "translation": str(o.get("translation", "")), "ok": bool(o.get("ok", False)),
                   "source": r.source, "source_ref": r.ref, "original": r.original,
                   "translation_ru": r.translation_ru, "translation_az": r.translation_az,
                   "licence": r.licence, "citation": r.citation, "gold_cov": round(float(r.gold_cov), 3),
                   "model": ",".join((env.get("modelUsage") or {}).keys()) or MODEL, "setup": "all+guide",
                   "cost": (env.get("total_cost_usd") or 0) / len(batch),
                   "cache_read": u.get("cache_read_input_tokens", 0) / len(batch),
                   "cache_write": u.get("cache_creation_input_tokens", 0) / len(batch),
                   "out_tok": u.get("output_tokens", 0) / len(batch)}
            rec["invalid"] = lc.check(rec["transcription"], rec["segmentation"], rec["glosses"]) if rec["ok"] else "not_ok"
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
          "| by source:", dict(Counter(r["source"] for r in recs)), "| cost", round(sum(r["cost"] for r in recs), 2))


if __name__ == "__main__":
    main()
