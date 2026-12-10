"""Lexicon consistency post-processing (the lexicon step). For every surface word (unit) of a row whose gloss is unambiguous in the gold
training data (all its occurrences carry the same gloss; one occurrence is enough), the predicted gloss of that word is replaced
by the training gloss. Rows whose prediction does not align one-to-one with the surface units are left unchanged.
Units: whitespace words without pure punctuation, split further at '=' clitic boundaries on both sides ('a= kor' <-> '4.A=have',
'hawean =an' <-> 'voice-POSS-exist.SG=4.S'); the prediction's own separators are kept, so only the replaced glosses change.
The lexicon is built from gold training rows only (default build/v6/train_v6all_gold.jsonl: no silver, no test rows, no Pakendorf),
without the rows of --skip-source (default imtvault_conv: 160 Gitksan rows converted from another corpus with other gloss wording,
e.g. sim = 'really' where the shared-task data has 'true').
Test rows contribute their transcription only; nothing is fitted or chosen on test.
Dev (existing-track rows of eval_v6, official MER, weighted by test rows per language): 0.1290 -> 0.1197 on the word vote. On the
new-track languages it does not help (Tsou gets worse), so the default --langs are the five existing-track languages.
Usage (paths are relative to the current directory; run from GLOSS_WORK/training or pass --lex):
  python ensemble/lexfix.py IN.jsonl OUT.jsonl --src build/test/test.jsonl      (rows: id, glottocode, pred; --src gives id -> transcription)
Options: --lex FILE [FILE ...]  --langs CODE [CODE ...]  --min N (occurrences, default 1)  --share S (top gloss share, default 1.0)
         --skip-source NAME [NAME ...]"""
import sys, json, argparse, collections, regex
PUNCT = regex.compile(r"\p{P}+")
EXISTING = ["ainu1240", "gitx1241", "lezg1247", "natu1246", "nyan1302"]

def s_units(t):
    """Surface units of a transcription line (lower-cased). 'a=' stays marked as a proclitic, '=an' as an enclitic."""
    out = []
    for w in t.replace("\t", " ").split():
        if PUNCT.fullmatch(w): continue
        parts = w.split("="); n = len(parts) - 1
        for k, p in enumerate(parts):
            if not p: continue
            if k < n: out.append(p + "=")
            elif k > 0 and not parts[k - 1]: out.append("=" + p)
            else: out.append(p)
    return [u.lower() for u in out]

def g_units(g):
    """Gloss units and the separator after each ('=' inside a word, ' ' at its end); punctuation-only words are dropped."""
    units, seps = [], []
    for w in g.split():
        if PUNCT.fullmatch(w): continue
        parts = w.split("=")
        for k, p in enumerate(parts): units.append(p); seps.append("=" if k < len(parts) - 1 else " ")
    return units, seps

def join(units, seps): return "".join(u + s for u, s in zip(units, seps)).strip()

def build(paths, langs, skip=lambda r: False):
    """(glottocode, surface unit) -> Counter of gloss units, from rows whose units align one-to-one."""
    lex = collections.defaultdict(collections.Counter); al = collections.Counter()
    for path in paths:
        for l in open(path, encoding="utf-8"):
            r = json.loads(l); g = r["glottocode"]
            if g not in langs or skip(r): continue
            t = s_units(r["transcription"]); w, _ = g_units(r["glosses"]); al[(g, len(t) == len(w))] += 1
            if len(t) == len(w):
                for a, b in zip(t, w): lex[(g, a)][b] += 1
    return lex, al

def fix(line, trans, g, lex, mn=1, share=1.0):
    """Returns (new line, changes). changes: [(position, surface unit, old gloss, new gloss, train count)]; None if the row does not align."""
    t = s_units(trans); u, sp = g_units(line)
    if len(t) != len(u) or not u: return line, None
    ch = []
    for k, a in enumerate(t):
        c = lex.get((g, a))
        if not c: continue
        top, n = c.most_common(1)[0]; tot = sum(c.values())
        if tot < mn or n / tot < share or top == u[k]: continue
        ch.append((k, a, u[k], top, tot)); u[k] = top
    return (join(u, sp) if ch else line), ch

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("inp"); ap.add_argument("out"); ap.add_argument("--src", required=True)
    ap.add_argument("--lex", nargs="+", default=["build/v6/train_v6all_gold.jsonl"]); ap.add_argument("--langs", nargs="+", default=EXISTING)
    ap.add_argument("--skip-source", nargs="*", default=["imtvault_conv"])
    ap.add_argument("--min", type=int, default=1); ap.add_argument("--share", type=float, default=1.0)
    a = ap.parse_args()
    src = {}
    for l in open(a.src, encoding="utf-8"):
        r = json.loads(l); src[r["id"]] = r["transcription"]
    lex, al = build(a.lex, a.langs, skip=lambda r: r.get("source") in a.skip_source); st = collections.defaultdict(collections.Counter)
    with open(a.out, "w", encoding="utf-8") as f:
        for l in open(a.inp, encoding="utf-8"):
            r = json.loads(l); g = r["glottocode"]
            if g in a.langs:
                st[g]["rows"] += 1; new, ch = fix(str(r.get("pred") or ""), src[r["id"]], g, lex, a.min, a.share)
                if ch is None: st[g]["rows not aligned (unchanged)"] += 1
                elif ch: st[g]["rows changed"] += 1; st[g]["words changed"] += len(ch); r["pred_before_lexfix"] = r.get("pred"); r["pred"] = new
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    print("lexicon rows (language, aligned):", dict(al))
    for g in a.langs: print(g, dict(st[g]))
    print("wrote", a.out)
