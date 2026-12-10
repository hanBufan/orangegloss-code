"""Morpheme-level vote across systems (the submitted vote; a variant of vote.py).
Rows and word positions are handled as in vote.py (majority word count; members with another count sit out). Per word position the
word-level winner is the backbone; every member's morphemes (split at '-' and '=') are aligned to the backbone's morphemes, and each
backbone slot takes the majority morpheme (a member may also vote to drop the slot); ties keep the backbone's morpheme.
On test it lowered MER by 0.0004 on both tracks against the word vote; on dev the difference was within noise.
Usage: python ensemble/vote_morph.py OUT.jsonl SYS1.jsonl SYS2.jsonl ...  (list systems best-first)"""
import sys, re, json, collections, difflib
def split(w): p = re.split(r"([-=])", w); return p[0::2], p[1::2]
def rover(ws, backbone):
    bm, bs = split(backbone); votes = [collections.Counter() for _ in bm]
    for w in ws:
        m, _ = split(w); sm = difflib.SequenceMatcher(a=bm, b=m, autojunk=False)
        for tag, i1, i2, j1, j2 in sm.get_opcodes():
            if tag == "equal":
                for k in range(i2 - i1): votes[i1 + k][bm[i1 + k]] += 1
            elif tag == "replace" and i2 - i1 == j2 - j1:
                for k in range(i2 - i1): votes[i1 + k][m[j1 + k]] += 1
            elif tag in ("delete", "replace"):
                for k in range(i1, i2): votes[k][None] += 1
    out, seps = [], []
    for k, v in enumerate(votes):
        b = max(v.values()); win = bm[k] if v[bm[k]] == b else next(x for x in v if v[x] == b)
        if win is not None: out.append(win); seps.append(bs[k] if k < len(bs) else "")
    return "".join(a + b for a, b in zip(out, seps[:-1] + [""])) if out else backbone
def vote(preds):
    P = [p.split() for p in preds]; cnt = collections.Counter(len(p) for p in P); top = max(cnt.values())
    n = next(len(p) for p in P if cnt[len(p)] == top); same = [p for p in P if len(p) == n]; out = []
    for k in range(n):
        ws = [p[k] for p in same]; c = collections.Counter(ws); b = max(c.values()); out.append(rover(ws, next(w for w in ws if c[w] == b)))
    return " ".join(out)
if __name__ == "__main__":
    if len(sys.argv) < 3 or sys.argv[1] in ("-h", "--help"): print(__doc__); sys.exit(0 if sys.argv[1:2] in (["-h"], ["--help"]) else 2)
    out, files = sys.argv[1], sys.argv[2:]
    S = [{json.loads(l)["id"]: json.loads(l) for l in open(f, encoding="utf-8")} for f in files]
    ids = [i for i in S[0] if all(i in s for s in S)]
    with open(out, "w", encoding="utf-8") as f:
        for i in ids:
            r = S[0][i]
            f.write(json.dumps({"id": i, "glottocode": r["glottocode"], "part": r.get("part"), "gold": r.get("gold", ""), "pred": vote([str(s[i].get("pred") or "") for s in S])}, ensure_ascii=False) + "\n")
    print("wrote", out, len(ids), "rows; dropped (missing in some system):", len(S[0]) - len(ids))
