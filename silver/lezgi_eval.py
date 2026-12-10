"""Teacher quality for Lezgi on 80 held-out gold sentences (51 official dev + 29 held-out train), claude-opus-5-5.

Conditions (--conds, comma separated):
  retr        10 retrieved gold examples per sentence in the request
  all         all 560 remaining gold sentences in the cached system prompt
  retr+guide  retrieved examples + silver/guides/lezgi_guide.md in the system prompt
  all+guide   all gold + guide in the system prompt
Add --no-translation to hide the translation from the model (condition name gets the suffix "/notr"); most of the
unlabelled newspaper text has no translation.

Usage: python silver/lezgi_eval.py --conds retr,all,retr+guide,all+guide [--workers 4]
       python silver/lezgi_eval.py --report
Output: data/silver/lezgi/eval/preds.jsonl (append-only cache keyed by condition and id)
"""
import argparse, json, re, tempfile
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import lezgi_common as lc
import teacher_eval as te

OUT = lc.DATA / "silver" / "lezgi" / "eval"
CONFUSABLE = [{"ERG", "OBL", "DIR"}, {"AOR", "AOC"}, {"ENT", "FUT"}, {"PST", "PTP", "AOP"}, {"EL", "INELAT"},
              {"FOC", "Q", "AND"}, {"INF", "IMC", "DAT"}, {"SPSS", "SUPER"}, {"AD", "ADESS"}, {"SBSS", "SUB"}]


def is_gram(m):
    return bool(re.fullmatch(r"[A-Z0-9.]+", m)) and len(m) > 1


def breakdown(os_):
    """Count morpheme-level errors by kind. Words are compared position by position."""
    c, pairs = Counter(), Counter()
    for o in os_:
        p, g = o["pred_gloss"].split(), o["gold_gloss"].split()
        if len(p) != len(g):
            c["sentence_word_count_mismatch"] += 1
            continue
        for pw, gw in zip(p, g):
            pm, gm = pw.split("-"), gw.split("-")
            c["gold_morphemes"] += len(gm)
            if pm == gm:
                continue
            if len(pm) != len(gm):
                c["err_segmentation"] += max(len(pm), len(gm)) - sum(a == b for a, b in zip(pm, gm))
                c["words_segmentation"] += 1
                continue
            for i, (a, b) in enumerate(zip(pm, gm)):
                if a == b:
                    continue
                if i == 0 or not is_gram(b):
                    c["err_stem_wording"] += 1
                    c["err_stem_case_only"] += a.lower() == b.lower()
                else:
                    c["err_gram_label"] += 1
                    c["err_gram_confusable"] += any(a in s and b in s for s in CONFUSABLE)
                    pairs[f"{b}->{a}"] += 1
    return c, pairs


def report():
    recs = {}
    for line in (OUT / "preds.jsonl").read_text().splitlines():
        o = json.loads(line)
        recs[(o["cond"], o["id"])] = o
    groups = defaultdict(list)
    for (cond, _), o in recs.items():
        groups[cond].append(o)
    print(f"{'cond':18} {'n':>3} {'empty':>5} {'MER':>6} {'MER_dev51':>9} {'morph_acc':>9} {'word_acc':>8} {'invalid':>7} "
          f"{'$/sent':>7} {'cache_rd':>8} {'out_tok':>7}")
    for cond, os_ in sorted(groups.items()):
        s = te.evaluate_gloss_list([o["pred_gloss"] for o in os_], [o["gold_gloss"] for o in os_])
        d = [o for o in os_ if o["id"].startswith("dev_")]
        sd = te.evaluate_gloss_list([o["pred_gloss"] for o in d], [o["gold_gloss"] for o in d]) if d else {"MER": float("nan")}
        inv = sum(bool(lc.check(o["transcription"], o["pred_seg"], o["pred_gloss"])) for o in os_)
        n = len(os_)
        print(f"{cond:18} {n:3d} {sum(not o['pred_gloss'] for o in os_):5d} {s['MER']:6.3f} {sd['MER']:9.3f} "
              f"{s['Morpheme accuracy']['micro']:9.3f} {s['Word accuracy']['micro']:8.3f} {inv:7d} "
              f"{sum(o['cost'] for o in os_) / n:7.4f} {sum(o['cache_read'] for o in os_) / n:8.0f} "
              f"{sum(o['out_tok'] for o in os_) / n:7.0f}")
    for cond, os_ in sorted(groups.items()):
        c, pairs = breakdown(os_)
        tot = c["err_segmentation"] + c["err_stem_wording"] + c["err_gram_label"]
        print(f"\n{cond}: {tot} morpheme errors over {c['gold_morphemes']} gold morphemes in aligned sentences "
              f"({c['sentence_word_count_mismatch']} sentences with a different word count)")
        print(f"  stem gloss wording {c['err_stem_wording']} (of which differing only in letter case {c['err_stem_case_only']})"
              f" | grammatical label {c['err_gram_label']} (of which inside a set the gold itself mixes "
              f"{c['err_gram_confusable']}) | segmentation (morpheme count) {c['err_segmentation']} in "
              f"{c['words_segmentation']} words")
        print("  top label confusions gold->pred:", pairs.most_common(12))
    print("models:", dict(Counter(m for os_ in groups.values() for o in os_ for m in o["models"])))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--conds", default="retr,all,retr+guide,all+guide")
    ap.add_argument("--batch", type=int, default=5)
    ap.add_argument("--k", type=int, default=10)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--model", default=lc.MODEL)
    ap.add_argument("--no-translation", action="store_true")
    ap.add_argument("--report", action="store_true")
    a = ap.parse_args()
    if a.report:
        return report()

    OUT.mkdir(parents=True, exist_ok=True)
    cache_f = OUT / "preds.jsonl"
    done = set()
    if cache_f.exists():
        done = {(json.loads(l)["cond"], json.loads(l)["id"]) for l in cache_f.read_text().splitlines()}
    pool, held = lc.gold()
    if a.no_translation:
        held = held.assign(translation="")
    rows = list(held.itertuples(index=False))
    prow = list(pool.itertuples(index=False))
    idx = te.Index([r.transcription for r in prow])
    cwd = tempfile.mkdtemp(prefix="lezgi_eval_")

    jobs = []
    for cond in a.conds.split(","):
        name = cond + ("/notr" if a.no_translation else "")
        sysf = Path(cwd) / f"system_{cond.replace('+', '_')}.txt"
        sysf.write_text(lc.system_prompt(pool if cond.startswith("all") else None, guide=cond.endswith("guide")))
        print(f"{name}: system prompt {len(sysf.read_text())} chars", flush=True)
        for i in range(0, len(rows), a.batch):
            batch = [r for r in rows[i:i + a.batch] if (name, r.id) not in done]
            if not batch:
                continue
            body = "<sentences>\n" + "\n".join(f"id: {r.id}\n{te.fmt(r, gold=False)}" for r in batch) + "</sentences>"
            if cond.startswith("retr"):
                seen, ex = set(), []
                for r in batch:
                    for j in idx.top(r.transcription, a.k):
                        if j not in seen:
                            seen.add(j)
                            ex.append(prow[j])
                body = ("Glossed examples from the corpus (they define the conventions; reuse their glosses and "
                        "segmentations):\n\n<examples>\n" + "\n".join(te.fmt(r) for r in ex) + "</examples>\n\n" + body)
            jobs.append((name, batch, body, str(sysf)))
    print(f"{len(jobs)} calls to make", flush=True)

    def run(job):
        name, batch, body, sysf = job
        res, env = te.call(body, a.model, cwd, sysf)
        if res is None:
            print("call failed:", env.get("error", ""), flush=True)
            return []
        u = env.get("usage") or {}
        by = {str(o.get("id")): o for o in res}
        out = []
        for r in batch:
            o = by.get(str(r.id), {})
            out.append({"cond": name, "id": r.id, "transcription": r.transcription,
                        "pred_seg": str(o.get("segmentation", "")), "pred_gloss": str(o.get("glosses", "")),
                        "gold_seg": r.segmentation, "gold_gloss": r.glosses,
                        "models": list((env.get("modelUsage") or {}).keys()),
                        "cost": (env.get("total_cost_usd") or 0) / len(batch),
                        "cache_read": u.get("cache_read_input_tokens", 0) / len(batch),
                        "cache_write": u.get("cache_creation_input_tokens", 0) / len(batch),
                        "in_tok": u.get("input_tokens", 0) / len(batch), "out_tok": u.get("output_tokens", 0) / len(batch)})
        return out

    with ThreadPoolExecutor(a.workers) as ex, cache_f.open("a") as f:
        for n, out in enumerate(ex.map(run, jobs), 1):
            for o in out:
                f.write(json.dumps(o, ensure_ascii=False) + "\n")
            f.flush()
            print(f"done {n}/{len(jobs)} {jobs[n - 1][0]} wrote {len(out)}", flush=True)
    report()


if __name__ == "__main__":
    main()
