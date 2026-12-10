"""Word-level majority vote across systems.
Per row: the output word count is the majority count across systems (ties: the earliest system's count). Among systems with
that count, each word position takes the majority word; ties go to the earliest-listed system. So list systems best-first.
Usage: python ensemble/vote.py OUT.jsonl SYS1.jsonl SYS2.jsonl ...  (writes id, glottocode, part, gold, pred)"""
import sys, json, collections
if len(sys.argv) < 3 or sys.argv[1] in ("-h", "--help"): print(__doc__); sys.exit(0 if sys.argv[1:2] in (["-h"], ["--help"]) else 2)
out, files = sys.argv[1], sys.argv[2:]
S = [{json.loads(l)["id"]: json.loads(l) for l in open(f, encoding="utf-8")} for f in files]
ids = [i for i in S[0] if all(i in s for s in S)]
miss = len(S[0]) - len(ids)
with open(out, "w", encoding="utf-8") as f:
    for i in ids:
        preds = [str(s[i].get("pred") or "").split() for s in S]
        cnt = collections.Counter(len(p) for p in preds)
        top = max(cnt.values()); n = next(len(p) for p in preds if cnt[len(p)] == top)
        same = [p for p in preds if len(p) == n]
        words = []
        for k in range(n):
            c = collections.Counter(p[k] for p in same); best = max(c.values())
            words.append(next(p[k] for p in same if c[p[k]] == best))
        r = S[0][i]
        f.write(json.dumps({"id": i, "glottocode": r["glottocode"], "part": r.get("part"), "gold": r.get("gold", ""), "pred": " ".join(words)}, ensure_ascii=False) + "\n")
print("wrote", out, len(ids), "rows; dropped (missing in some system):", miss)
