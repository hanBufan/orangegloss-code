"""Silver annotation of Sakha (Yakut; surprise track) with Claude via `claude -p` (pattern of even_annotate.py).

The transcription is fixed by this script (source text minus quotation marks and sentence-final . ! ? …, as in the
official dev data); the model returns segmentation, glosses, an English translation and an `ok` flag. The guide
(with the two official dev sentences) is the system prompt, so it is cached across calls. No gold exists beyond the
two dev sentences; `--dev` glosses each of them with a guide from which that sentence has been removed.

Usage: python silver/sakha_annotate.py --n 30 --workers 4 --max-5h 0.80 --max-week 0.90 --wait-reset
       python silver/sakha_annotate.py --total 1200 --workers 4 --max-5h 0.80 --max-week 0.90 --wait-reset
       python silver/sakha_annotate.py --dev                 (sanity check on the 2 dev sentences)
Output: data/silver/sakha/annotations.jsonl (append-only; reruns skip finished ids; failed calls write nothing),
        data/silver/sakha/dev_check.jsonl for --dev
"""
import argparse, json, os, re, subprocess, tempfile, threading
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pandas as pd

import sys as _sys
_sys.path.insert(0, str(Path(__file__).resolve().parent))
from usage_probe import Guard  # noqa: E402
import usage_probe  # noqa: E402

GUARD = Guard()

ROOT = Path(os.environ.get("GLOSS_WORK", ".")).resolve()
DATA = ROOT / "data"
OUT = DATA / "silver" / "sakha"
GUIDE = Path(__file__).resolve().parent / "guides" / "sakha_guide.md"
DEV = DATA / "external" / "st2027_surprise" / "dev_sakha.csv"
MODEL = "claude-fable-5-2"
EFFORT = "low"
LIMIT_RE = re.compile(r"(usage|rate|session|weekly|5-hour|five-hour)[ _-]?limit|limit (reached|exceeded)|hit your limit|out of extra usage", re.I)

TASK = """You are an expert field linguist annotating Sakha (Yakut; Turkic; glottocode yaku1245) as interlinear
glossed text. Follow the guide below; where it is silent, use your knowledge of Sakha grammar and keep to the
conventions of the official examples.

For each sentence you receive the transcription (already in the target form: copy it, do not change it), sometimes
the original with its punctuation, and sometimes an English or Russian translation. Produce:
- segmentation: the transcription words with morpheme boundaries `-`; deleting the `-` must give the transcription;
- glosses: one gloss word per word, with exactly as many morphemes as that word, labels from the guide's inventory;
- translation: natural English (keep a given English translation; translate a given Russian one);
- ok: false if the sentence is not usable (mostly Russian, garbled, a heading or list), true otherwise.

Answer with a JSON array only, one object per sentence in the same order:
{"id": ..., "segmentation": ..., "glosses": ..., "translation": ..., "ok": ...}
No prose and no code fences.

"""


def guide_text(drop_dev=None):
    g = GUIDE.read_text()
    if drop_dev is not None:      # remove one official example block (for the dev sanity check)
        blocks = g.split("\n\n")
        g = "\n\n".join(b for b in blocks if not (b.startswith("transcription:") and drop_dev in b))
    return g


def labels_allowed():
    g = GUIDE.read_text()
    block = g.split("Allowed labels (do not invent others):", 1)[1]
    lab = set(re.findall(r"\b[0-9]?[A-Z][A-Z0-9.]*", block.split("plus any", 1)[0]))
    lab |= set(re.findall(r"[A-Z.]+\[3SG\]", block))
    return lab


def make_transcription(text):
    t = re.sub(r"[«»“”„\"]", "", text)
    t = re.sub(r"\s+", " ", t).strip()
    t = re.sub(r"[\s.!?…]+$", "", t)
    return t


def parts(word):
    return word.split("-")


def is_label(m):
    return m != "I" and bool(re.fullmatch(r"[A-Z0-9.\[\]]+", m)) and bool(re.search(r"[A-Z]", m))   # "I" = pronoun


def check(o):
    """Structural validity: equal word counts, equal morpheme counts, no empty morpheme, segmentation spells the
    transcription, no punctuation in the gloss line."""
    t, s, g = (str(o.get(k, "")).split() for k in ("transcription", "segmentation", "glosses"))
    if not t or not (len(t) == len(s) == len(g)):
        return "word_count"
    for sw, gw in zip(s, g):
        if len(parts(sw)) != len(parts(gw)):
            return "morpheme_count"
        if "" in parts(sw) or "" in parts(gw):
            return "empty_morpheme"
    for tw, sw in zip(t, s):
        if sw.replace("-", "") != tw:
            return "seg_spelling"
    if re.search(r"[,;:!?«»()]", " ".join(g)):
        return "gloss_punct"
    return ""


def bad_labels(glosses, allowed):
    return sorted({m for w in glosses.split() for m in parts(w) if is_label(m) and m not in allowed})


def call(system_file, prompt, cwd):
    cmd = ["claude", "-p", "--model", MODEL, "--effort", EFFORT, "--system-prompt-file", system_file, "--tools", "",
           "--strict-mcp-config", "--no-session-persistence", "--output-format", "json", "--verbose"]
    err = ""
    for _ in range(3):
        try:
            cenv, used_api = usage_probe.call_env()      # API key while its credit lasts (used up), then subscription
            cenv.pop("CLAUDE_EFFORT", None)               # some shells export it; --effort is explicit
            r = subprocess.run(cmd, input=prompt, capture_output=True, text=True, timeout=1800, cwd=cwd, env=cenv)
            if usage_probe.api_done(used_api, r.stdout, r.returncode, "sakha"):
                continue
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


def body_for(rid, transcription, original, en, ru):
    b = f"id: {rid}\ntranscription: {transcription}\n"
    if original and original != transcription:
        b += f"original: {original}\n"
    if en:
        b += f"english: {en}\n"
    elif ru:
        b += f"russian: {ru}\n"
    return b


def run_dev(cwd, allowed):
    """Gloss each dev sentence with a system prompt that does not contain it; compare with the gold."""
    dev = pd.read_csv(DEV)
    out_f = OUT / "dev_check.jsonl"
    for r in dev.itertuples(index=False):
        sysf = Path(cwd) / f"system_dev_{r.id}.txt"
        g = guide_text(drop_dev=r.transcription)
        assert r.transcription not in g and r.glosses not in g
        sysf.write_text(TASK + g)
        res, env = call(str(sysf), f"<sentences>\n{body_for(r.id, r.transcription, '', '', '')}</sentences>", cwd)
        if res is None:
            print("dev call failed:", env.get("error"))
            continue
        o = res[0]
        pred_s, pred_g = str(o.get("segmentation", "")), str(o.get("glosses", ""))
        gw, pw = r.glosses.split(), pred_g.split()
        word_eq = sum(a == b for a, b in zip(gw, pw))
        gm = [m for w in gw for m in parts(w)]
        pm = [m for w in pw for m in parts(w)]
        # morpheme accuracy on words whose segmentation matches the gold
        seg_eq = [(a, b) for a, b, sa, sb in zip(gw, pw, r.segmentation.split(), pred_s.split()) if sa == sb]
        m_ok = sum(x == y for a, b in seg_eq for x, y in zip(parts(a), parts(b)))
        rec = {"id": r.id, "gold_segmentation": r.segmentation, "gold_glosses": r.glosses,
               "segmentation": pred_s, "glosses": pred_g, "translation": str(o.get("translation", "")),
               "words_exact": f"{word_eq}/{len(gw)}",
               "seg_words_exact": f"{sum(a == b for a, b in zip(r.segmentation.split(), pred_s.split()))}/{len(gw)}",
               "morphemes_gold_vs_pred": f"{len(gm)} vs {len(pm)}", "morph_correct_in_same_seg_words": m_ok,
               "bad_labels": bad_labels(pred_g, allowed), "model": MODEL, "effort": EFFORT,
               "cost": env.get("total_cost_usd")}
        with out_f.open("a") as f:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
        print(json.dumps(rec, ensure_ascii=False, indent=1))


def main():
    global MODEL, EFFORT
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=0, help="annotate this many new sentences")
    ap.add_argument("--total", type=int, default=0, help="or: annotate until this many records exist")
    ap.add_argument("--dev", action="store_true", help="only the dev sanity check")
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--model", default=MODEL)
    ap.add_argument("--effort", default=EFFORT)
    ap.add_argument("--max-5h", type=float, default=0.80)
    ap.add_argument("--max-week", type=float, default=0.90)
    ap.add_argument("--wait-reset", action="store_true")
    ap.add_argument("--selection", default="sakha_selected.parquet")
    ap.add_argument("--out", default="annotations.jsonl")
    a = ap.parse_args()
    GUARD.max_5h, GUARD.max_week, GUARD.wait = a.max_5h, a.max_week, a.wait_reset
    GUARD.update_from_probe()
    print("usage at start:", GUARD.win, flush=True)
    MODEL, EFFORT = a.model, a.effort
    assert a.workers <= 8
    OUT.mkdir(parents=True, exist_ok=True)
    cwd = tempfile.mkdtemp(prefix="sakha_")
    allowed = labels_allowed()
    if a.dev:
        run_dev(cwd, allowed)
        return

    sysf = Path(cwd) / "system.txt"
    sysf.write_text(TASK + guide_text())
    df = pd.read_parquet(DATA / "unlabelled" / a.selection).sort_values("order")
    out_f = OUT / a.out
    done = {json.loads(l)["id"] for l in out_f.read_text().splitlines()} if out_f.exists() else set()
    todo = df[~df.id.isin(done)].head(a.n or max(a.total - len(done), 0))
    rows = list(todo.itertuples(index=False))
    batches = [rows[i:i + a.batch] for i in range(0, len(rows), a.batch)]
    print(f"{len(done)} already done; annotating {len(rows)} in {len(batches)} calls with {MODEL} effort {EFFORT}",
          flush=True)
    stop = threading.Event()

    def run(batch):
        if stop.is_set() or not GUARD.check():
            return []
        trs = {r.id: make_transcription(r.text) for r in batch}
        body = "\n".join(body_for(r.id, trs[r.id], r.text, r.translation_en, r.translation_ru) for r in batch)
        res, env = call(str(sysf), f"<sentences>\n{body}</sentences>", cwd)
        if res is None:
            if LIMIT_RE.search(env.get("error", "")):
                stop.set()
            print("call failed:", env.get("error", ""), flush=True)
            return []
        by = {str(o.get("id")): o for o in res or [] if isinstance(o, dict)}
        u = env.get("usage") or {}
        out = []
        for r in batch:
            o = by.get(r.id)
            if o is None:
                continue
            rec = {"id": r.id, "original": r.text, "corpus": r.corpus, "doc": r.doc, "url": r.url,
                   "contributor": r.contributor, "licence": r.licence, "citation": r.citation,
                   "translation_en_source": r.translation_en, "translation_ru": r.translation_ru,
                   "transcription": trs[r.id], "segmentation": str(o.get("segmentation", "")),
                   "glosses": str(o.get("glosses", "")),
                   "translation": r.translation_en or str(o.get("translation", "")),
                   "translation_by": "source" if r.translation_en else "model",
                   "ok": bool(o.get("ok", False)), "model": MODEL, "effort": EFFORT,
                   "cost": (env.get("total_cost_usd") or 0) / len(batch),
                   "cache_read": u.get("cache_read_input_tokens", 0) / len(batch)}
            rec["invalid"] = check(rec) if rec["ok"] else "not_ok"
            rec["bad_labels"] = bad_labels(rec["glosses"], allowed)
            out.append(rec)
        return out

    with ThreadPoolExecutor(a.workers) as ex, out_f.open("a") as f:
        for i, out in enumerate(ex.map(run, batches), 1):
            for rec in out:
                f.write(json.dumps(rec, ensure_ascii=False) + "\n")
            f.flush()
            print(f"done {i}/{len(batches)} wrote {len(out)} | usage {GUARD.win.get('five_hour', {}).get('utilization')}",
                  flush=True)

    if GUARD.stop.is_set():
        print("stopped early by the usage guard:", GUARD.reason)
    if stop.is_set():
        print("stopped early: usage limit reached; rerun later to continue")
    recs = [json.loads(l) for l in out_f.read_text().splitlines()]
    print("total", len(recs), "| validity:", dict(Counter(r["invalid"] or "valid" for r in recs)),
          "| rows with out-of-inventory labels:", sum(bool(r["bad_labels"]) for r in recs),
          "| cost", round(sum(r["cost"] for r in recs), 2))


if __name__ == "__main__":
    main()
