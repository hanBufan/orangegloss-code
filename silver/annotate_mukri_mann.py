"""Silver annotation of Oskar Mann's Mukri Kurdish texts (1906) with Claude via `claude -p`.

Input : data/unlabelled/mukri_mann.parquet (build_mukri_mann.py): Mann's spelling as OCRed plus a rule-based draft
        in the shared task's spelling.
Output: data/silver/mukri/annotations_mann.jsonl, append-only, same row schema as annotations.jsonl (the `arabic`
        field is empty; `mann` holds the source spelling, and source / licence / citation are carried along).
The teacher corrects the draft (OCR slips in vowel length, r/ř, the i before bound person markers), then segments,
glosses and translates. The structural check and the usage guard are those of annotate_mukri.py; the call is the
same with an optional `--effort` level.

Usage: python silver/annotate_mukri_mann.py --n 40 [--batch 8] [--workers 3] [--effort medium] [--out <jsonl>]
       nohup python silver/annotate_mukri_mann.py --total 5000 --effort medium --workers 3 --max-5h 0.80 --max-week 0.90 --wait-reset >> data/silver/logs/mukri_mann.log 2>&1 &
Effort (pilot of 40 units, teacher Fable 5.2): default $0.054 per unit and 105 s per call of 8; medium $0.020
and 42 s; low $0.014 and 29 s. Against the default run, medium agrees on 94% of transcription words and 80% of
gloss words (low: 93% / 81%); the default run repairs more OCR vowel slips and follows the "no i before -m" rule
more closely. The full run uses medium to stay inside the usage windows.
`--n` is the number of new units; they are taken in the order of `gain_rank` (most new word types against the
existing Mukri silver first). Reruns skip finished ids; a failed call writes nothing.
"""
import argparse, json, re, subprocess, sys, tempfile, threading, time
from collections import Counter
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import annotate_mukri as am  # noqa: E402
LIMIT_RE = re.compile(r"(usage|rate|session|weekly|5-hour|five-hour)[ _-]?limit|limit (reached|exceeded)|hit your limit|out of extra usage", re.I)

DATA = am.DATA
OUT = DATA / "silver" / "mukri" / "annotations_mann.jsonl"

TASK = """You are an expert field linguist annotating Mukri Kurdish (the Mahabad variety of Central Kurdish) as
interlinear glossed text. Follow the guide below; where it is silent, use your knowledge of Central Kurdish
grammar and keep to the conventions of the two official examples.

The lines come from Mukri folk tales and epic songs (beyt) that a scholar wrote down around 1903 in his own
phonetic Latin transcription. They were read from a coarse scan by OCR. For each line you receive
- original: the OCR of the 1903 transcription. Its conventions: â ê î ô û are long vowels; a, ä and a̤ are all the
  short a (written e in the task spelling); e is a shwa (task i); kh = x, sh = š, zh = ž, gh = ġ, c = č, ḥ = ħ,
  ʿ = ʕ; an acute accent marks stress (the task spelling does not write it); a͜u = ew, ä͜i = ey; û before ê is the
  rounded vowel ö; small raised letters are fleeting vowels; r stands for both r and ř; a hyphen joins a clitic or
  a compound member, which the task spelling writes together with its host.
- draft: an automatic respelling of the original into the task spelling, word for word (hyphenated parts joined).

The draft is unreliable in the following points. Correct them from your knowledge of the language:
- The OCR often confuses the stressed vowel signs: a stressed long ấ and a stressed short ä́ are swapped very
  often (so the draft may have dār for der 'out', kās for kes 'person', dekām for dekem, hār for her), likewise
  í / î́ and ú / û́ (i / ī, u / ū) and é / ế (i / ē). Unstressed vowels are mostly right. Write the real word.
- ř is not marked in the source except at the start of a word: restore it (kuř, piř, šeř, gēř).
- The source writes the vowel i before a bound person marker (shúghlim, däbím, gútin, hałgírin); the task
  spelling leaves it out after a consonant, as the guide says: šuġlm, debm, gutn, hełgirn, dezānm, kirdn. Check
  every word that ends in consonant + i + m / t / n for this.
- The source writes sandhi as heard (kirt for kird, shäreg for šeřēk). Write the usual form of the word. Keep real
  Mukri and older forms as they are (emin, eto, kutī, degeł, xułā).
- Verse lines often end in an extra -ē or -e that only carries the rhyme. Segment it and gloss it by its function
  when it has one (-ē OBL, =e COP.3SG, DEM2 or DRCT); when it has none, leave it unsegmented on its word.
- Names of persons and places are common: gloss them with the name, capitalised.

For each line produce:
- transcription: the line in the spelling described in the guide, lowercase, no punctuation, the same words in
  the same order as the draft (one word per draft word: never merge two words or split one);
- segmentation: the same words with morpheme boundaries (- for affixes, = for clitics);
- glosses: one gloss word per segmented word, with exactly as many morphemes as that word;
- translation: natural English;
- ok: false if the line is not usable (not Kurdish, e.g. an Arabic, Persian or Turkish verse; garbled beyond
  repair; only names or interjections), true otherwise.

Answer with a JSON array only, one object per line in the same order:
{"id": ..., "transcription": ..., "segmentation": ..., "glosses": ..., "translation": ..., "ok": ...}
No prose and no code fences.

"""


def call(system_file, prompt, cwd, effort=""):
    """annotate_mukri.call with an optional --effort level (lower effort = less thinking = lower cost)."""
    cmd = ["claude", "-p", "--model", am.MODEL, "--system-prompt-file", system_file, "--tools", "",
           "--strict-mcp-config", "--no-session-persistence", "--output-format", "json"]
    if effort:
        cmd += ["--effort", effort]
    err = ""
    for _ in range(3):
        try:
            r = subprocess.run(cmd, input=prompt, capture_output=True, text=True, timeout=1800, cwd=cwd)
            env = json.loads(r.stdout)
            am.GUARD.update(env)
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
    ap = argparse.ArgumentParser()
    ap.add_argument("--effort", default="", help="claude -p effort level (low, medium, high); empty = the CLI default")
    ap.add_argument("--n", type=int, default=40, help="number of new units to annotate")
    ap.add_argument("--total", type=int, default=0, help="instead of --n: stop when the output file holds this many units")
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--workers", type=int, default=3)
    ap.add_argument("--model", default=am.MODEL)
    ap.add_argument("--inp", default=str(DATA / "unlabelled" / "mukri_mann.parquet"))
    ap.add_argument("--out", default=str(OUT))
    ap.add_argument("--sample", action="store_true", help="take a random sample instead of the gain_rank order (pilots)")
    ap.add_argument("--max-5h", type=float, default=0.80, help="stop (or wait) at this share of the five-hour window")
    ap.add_argument("--max-week", type=float, default=0.90)
    ap.add_argument("--wait-reset", action="store_true", help="sleep until the five-hour window resets instead of stopping")
    a = ap.parse_args()
    am.MODEL = a.model
    a.workers = max(1, min(a.workers, 6))
    G = am.GUARD
    G.max_5h, G.max_week, G.wait = a.max_5h, a.max_week, a.wait_reset
    G.update_from_probe()
    print(time.strftime("%Y-%m-%d %H:%M:%S"), "usage at start:", G.win, flush=True)

    cwd = tempfile.mkdtemp(prefix="mukri_mann_")
    sysf = Path(cwd) / "system.txt"
    sysf.write_text(TASK + (Path(__file__).resolve().parent / "guides" / "mukri_guide.md").read_text())
    df = pd.read_parquet(a.inp).sort_values("gain_rank")
    out_f = Path(a.out)
    out_f.parent.mkdir(parents=True, exist_ok=True)
    done = set()
    if out_f.exists():
        for l in out_f.read_text().splitlines():
            try:
                done.add(json.loads(l)["id"])
            except ValueError:
                pass
    todo = df[~df.id.isin(done)]
    if a.total:
        a.n = max(0, a.total - len(done))
    todo = todo.sample(n=min(a.n, len(todo)), random_state=0) if a.sample else todo.head(a.n)
    rows = list(todo.itertuples(index=False))
    batches = [rows[i:i + a.batch] for i in range(0, len(rows), a.batch)]
    print(f"{len(done)} already done; annotating {len(rows)} of {len(df)} units in {len(batches)} calls with "
          f"{am.MODEL}, {a.workers} workers", flush=True)
    stop = threading.Event()   # set when the subscription limit is hit, so remaining calls are skipped

    def run(batch):
        if stop.is_set() or not G.check():
            return []
        body = "\n".join(f"id: {r.id}\noriginal: {r.mann}\ndraft: {r.draft}\n" for r in batch)
        res, env = call(str(sysf), f"<lines>\n{body}</lines>", cwd, a.effort)
        if res is None:   # failed call: record nothing, so a rerun retries these lines
            if LIMIT_RE.search(env.get("error", "")):
                stop.set()
            print("call failed:", env.get("error", ""), flush=True)
            return []
        by = {str(o.get("id")): o for o in res or [] if isinstance(o, dict)}
        u = env.get("usage") or {}
        out = []
        for r in batch:
            o = by.get(r.id)
            if o is None:      # the model skipped this line: leave it for a rerun
                continue
            rec = {"id": r.id, "arabic": "", "draft": r.draft, "dialect": "Mukri (Mann 1906)", "mann": r.mann,
                   "piece": r.piece, "kind": r.kind,
                   "transcription": str(o.get("transcription", "")), "segmentation": str(o.get("segmentation", "")),
                   "glosses": str(o.get("glosses", "")), "translation": str(o.get("translation", "")),
                   "ok": bool(o.get("ok", False)), "model": am.MODEL, "effort": a.effort or "default",
                   "error": env.get("error", ""), "out_tokens": u.get("output_tokens", 0) / len(batch),
                   "cost": (env.get("total_cost_usd") or 0) / len(batch),
                   "cache_read": u.get("cache_read_input_tokens", 0) / len(batch),
                   "source": r.source, "licence": r.licence, "citation": r.citation}
            rec["invalid"] = am.check(rec) if rec["ok"] else "not_ok"
            out.append(rec)
        return out

    t0 = time.time()
    from concurrent.futures import ThreadPoolExecutor
    with ThreadPoolExecutor(a.workers) as ex, out_f.open("a") as f:
        for i, out in enumerate(ex.map(run, batches), 1):
            for rec in out:
                f.write(json.dumps(rec, ensure_ascii=False) + "\n")
            f.flush()
            h = G.win.get("five_hour", {}).get("utilization")
            w = G.win.get("seven_day", {}).get("utilization")
            print(f"{time.strftime('%H:%M:%S')} done {i}/{len(batches)} wrote {len(out)} "
                  f"cost {sum(r['cost'] for r in out):.3f} 5h {h} week {w}", flush=True)

    if stop.is_set():
        print("stopped early: usage limit reached; rerun later to continue")
    if G.stop.is_set():
        print("stopped early by the usage guard:", G.reason)
    recs = [json.loads(l) for l in out_f.read_text().splitlines() if l.strip()]
    print(time.strftime("%Y-%m-%d %H:%M:%S"), "total", len(recs), "| validity:",
          dict(Counter(r["invalid"] or "valid" for r in recs)), "| cost", round(sum(r["cost"] for r in recs), 2),
          f"| {time.time() - t0:.0f}s this run", flush=True)


if __name__ == "__main__":
    main()
