"""Official MER (and accuracies) per language. Usage: score.py preds.jsonl [preds2.jsonl ...]   rows: id, glottocode, gold, pred (gloss strings)"""
import sys, json, pandas as pd
from glossing import evaluate_glosses
def score(df):
    r = {}
    for g, d in df.groupby("glottocode"):
        p = [x if x and x.strip() else "_" for x in d.pred]           # an empty line is scored as len(gold), so never emit one
        e = evaluate_glosses(p, list(d.gold)); r[g] = {"n": len(d), "MER": e["morphemes"]["error_rate"], "morph_acc": e["morphemes"]["accuracy"]["micro"], "word_acc": e["words"]["accuracy"]["micro"]}
    return pd.DataFrame(r).T
if __name__ == "__main__":
    if len(sys.argv) < 2 or sys.argv[1] in ("-h", "--help"): print(__doc__); sys.exit(0 if sys.argv[1:2] in (["-h"], ["--help"]) else 2)
    out = {}
    for f in sys.argv[1:]:
        t = score(pd.read_json(f, lines=True, dtype={"pred": str, "gold": str})); out[f.split("/")[-1][:-6]] = t.MER
        if len(sys.argv) == 2: print(t.round(3))
    o = pd.DataFrame(out); o.loc["macro"] = o.mean(); print(o.round(3).to_string())
