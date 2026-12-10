"""Stage 2 of the dictionary data: turn Chinese / Russian / French definitions into short English glosses in the
style of the task's gloss line (claude -p; counts against the usage windows).

Works on unique definitions per language, not on rows: data/dictionaries/<lang>/gloss_en.jsonl (append-only) maps
{src_lang, gloss_src} -> gloss_en. `--merge` writes the glosses into dict.jsonl (gloss_method "claude").
No dev or test text is in the prompt: only the definitions themselves.

  python silver/dict_gloss_en.py --lang tsou --n 400 --max-5h 0.80 --wait-reset   # pilot
  python silver/dict_gloss_en.py --lang amis --merge
"""
import os
import argparse
import json
import re
import subprocess
import tempfile
import threading
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from usage_probe import Guard
LIMIT_RE = re.compile(r"(usage|rate|session|weekly|5-hour|five-hour)[ _-]?limit|limit (reached|exceeded)|hit your limit|out of extra usage", re.I)

ROOT = Path(os.environ.get("GLOSS_WORK", ".")).resolve()
OUT = ROOT / "data" / "dictionaries"
MODEL = "claude-opus-5-5"
GUARD = Guard()
LOCK = threading.Lock()

TASK = """You convert dictionary definitions into interlinear-gloss labels.

Each input line is `number<TAB>definition`. The definitions come from a dictionary of {language} and are written in
Chinese, Russian or French. For every line output `number<TAB>gloss`, where gloss is the short English label a
field linguist would write under that word in an interlinear glossed text:

- lowercase English, the plain basic meaning: "eat", not "to eat (something)"; "house", not "a house"
- one to three words; several words are joined with a dot: praying.mantis, older.brother, be.afraid
- a verb is given as the bare verb; a state or adjective-like verb as the adjective (big, red) or be.X only when
  English needs it
- when the definition lists several synonyms, give the most basic one; when it lists clearly different meanings,
  give the first
- drop explanations, usage notes, examples and brackets; keep the head meaning
- proper names: the usual English or romanised name (Alishan); for a bare "person's name" / "place name" write
  person.name / place.name
- grammatical words: an English function word if there is one (and, not, who, already), otherwise a short
  description (question.particle)
- if the definition is unusable (empty, garbled), output `number<TAB>?`

Output only the lines, same numbers, same order, nothing else."""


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
            return env["result"], env
        except Exception as e:
            err = f"{type(e).__name__}: {e}"[:300]
            if LIMIT_RE.search(err):   # not "delimiter" (JSON errors)
                break
    return None, {"error": err}


def load(lang):
    return [json.loads(x) for x in (OUT / lang / "dict.jsonl").read_text(encoding="utf-8").splitlines()]


def done_map(lang):
    f = OUT / lang / "gloss_en.jsonl"
    if not f.exists():
        return {}
    return {(o["src_lang"], o["gloss_src"]): o["gloss_en"] for o in map(json.loads, f.read_text().splitlines())}


def merge(lang):
    m, rows, n = done_map(lang), load(lang), 0
    for r in rows:
        g = m.get((r["src_lang"], r["gloss_src"]))
        if r["gloss_method"] in (None, "claude") and g and g != "?":
            r["gloss_en"], r["gloss_method"] = g, "claude"
            n += 1
    with open(OUT / lang / "dict.jsonl", "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    print(f"{lang}: {n} rows now carry a Claude gloss; {sum(r['gloss_en'] is None for r in rows)} still without")


def main():
    global MODEL
    ap = argparse.ArgumentParser()
    ap.add_argument("--lang", required=True, choices=["amis", "tsou", "even"])
    ap.add_argument("--n", type=int, default=400, help="number of new definitions to convert")
    ap.add_argument("--batch", type=int, default=200)
    ap.add_argument("--workers", type=int, default=3)
    ap.add_argument("--model", default=MODEL)
    ap.add_argument("--merge", action="store_true")
    ap.add_argument("--max-5h", type=float, default=0.80)
    ap.add_argument("--max-week", type=float, default=0.90)
    ap.add_argument("--wait-reset", action="store_true")
    a = ap.parse_args()
    if a.merge:
        return merge(a.lang)
    MODEL = a.model
    GUARD.max_5h, GUARD.max_week, GUARD.wait = a.max_5h, a.max_week, a.wait_reset
    GUARD.update_from_probe()
    print("usage at start:", GUARD.win, flush=True)

    done = done_map(a.lang)
    todo = list(dict.fromkeys((r["src_lang"], r["gloss_src"]) for r in load(a.lang)
                              if r["gloss_en"] is None and (r["src_lang"], r["gloss_src"]) not in done))[:a.n]
    batches = [todo[i:i + a.batch] for i in range(0, len(todo), a.batch)]
    print(f"{len(done)} done; converting {len(todo)} definitions in {len(batches)} calls", flush=True)
    cwd = tempfile.mkdtemp(prefix="dict_")
    sysf = Path(cwd) / "system.txt"
    sysf.write_text(TASK.format(language={"amis": "Amis", "tsou": "Tsou", "even": "Even"}[a.lang]))
    out_f = OUT / a.lang / "gloss_en.jsonl"
    tot = {"cost": 0.0, "ok": 0, "missing": 0}

    def run(batch):
        if not GUARD.check():
            return
        body = "\n".join(f"{i + 1}\t{d.replace(chr(9), ' ').replace(chr(10), ' ')}" for i, (_, d) in enumerate(batch))
        res, env = call(str(sysf), body, cwd)
        if res is None:
            print("call failed:", env.get("error", ""), flush=True)
            return
        got = {}
        for line in res.splitlines():
            m = re.match(r"^\s*(\d+)\t\s*(.+?)\s*$", line)
            if m and re.fullmatch(r"[A-Za-zÀ-ɏ0-9.'’\-?]+", m.group(2)):
                got[int(m.group(1))] = m.group(2)
        with LOCK:
            with open(out_f, "a", encoding="utf-8") as f:
                for i, (sl, d) in enumerate(batch):
                    if i + 1 in got:
                        f.write(json.dumps({"src_lang": sl, "gloss_src": d, "gloss_en": got[i + 1], "model": MODEL},
                                           ensure_ascii=False) + "\n")
            tot["cost"] += env.get("total_cost_usd") or 0
            tot["ok"] += len(got)
            tot["missing"] += len(batch) - len(got)
            print(f"ok {tot['ok']} missing {tot['missing']} cost ${tot['cost']:.2f} "
                  f"5h {GUARD.win.get('five_hour', {}).get('utilization')}", flush=True)

    with ThreadPoolExecutor(a.workers) as ex:
        list(ex.map(run, batches))
    print("finished" + (f" (guard: {GUARD.reason})" if GUARD.reason else ""), tot, flush=True)


if __name__ == "__main__":
    main()
