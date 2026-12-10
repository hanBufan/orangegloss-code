"""Surprise track (Sakha, Shughni): training file of the submitted ByT5-large model, and its test input.
Training rows: silver rows of both batches (Shughni x2) + joined rows (2-3 silver rows of one language glued together, because
test sentences are longer than silver ones) + the 61 single-word Shughni closed-class rows + the 4 official dev rows x20.
Rows whose target does not turn back into the gloss line (bracketed words) are dropped.
Test input: the 194 test rows with brackets removed from the transcription (word count kept). Inference only.
Inputs: $GLOSS_WORK/training/build/surprise/ (build_surprise.py, build_surprise_silver.py [--batch2], silver/shughni_closed_class.py).
Output: $GLOSS_WORK/training/build/surprise/train_B2.jsonl and test_in.jsonl.   Usage: python surprise/build_data2.py"""
import json, random, os, re, sys, collections
sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "models"))
from prompt_format import clean, pg_prompt, deinterleave
S = os.path.join(os.path.abspath(os.environ.get("GLOSS_WORK", ".")), "training", "build", "surprise") + "/"; O = S
L = lambda n: [json.loads(l) for l in open(S + n, encoding="utf-8")]
MAXIN, MAXOUT = 760, 760
def fits(r): return len(pg_prompt(r["transcription"], r["language"], r.get("translation"), r.get("metalanguage")).encode()) <= MAXIN and len(r["target"].encode()) <= MAXOUT
def glue(rs, k):
    r = dict(rs[0]); r["id"] = f"join{k}_" + rs[0]["id"]; r["source"] = rs[0]["source"] + "_join"
    for f in ("transcription", "segmentation", "glosses", "translation", "target"): r[f] = " ".join(clean(x[f]) for x in rs)
    return r
out, st = [], collections.Counter()
for names, rep, npair, ntri in ((("silver_sakha.jsonl", "silver_sakha2.jsonl"), 1, 1300, 1000), (("silver_shughni.jsonl", "silver_shughni2.jsonl"), 2, 250, 0)):
    R = [r for n in names for r in L(n) if deinterleave(r["target"]) == clean(r["glosses"]) and fits(r)]; rng = random.Random(7); rng.shuffle(R)
    lang = R[0]["language"]; st[lang + " rows"] = len(R); st[lang + " rows dropped"] = sum(len(L(n)) for n in names) - len(R)
    for r in R: out += [r] * rep
    k = 0
    for size, n in ((2, npair), (3, ntri)):
        p = R[:]; rng.shuffle(p); made = 0
        for i in range(0, len(p) - size + 1, size):
            if made >= n: break
            g = glue(p[i:i + size], k); k += 1
            if fits(g): out.append(g); made += 1; st[f"{lang} joined x{size}"] += 1
cc = [r for r in L("closed_class_shughni.jsonl") if deinterleave(r["target"]) == clean(r["glosses"])]; st["Shughni closed-class rows"] = len(cc)
dev = L("dev_surprise.jsonl"); out += cc + dev * 20; random.Random(5).shuffle(out)
with open(O + "train_B2.jsonl", "w", encoding="utf-8") as f:
    for r in out: f.write(json.dumps(r, ensure_ascii=False) + "\n")
test = L("test_surprise.jsonl"); tt = {clean(r["transcription"]).lower() for r in test}
with open(O + "test_in.jsonl", "w", encoding="utf-8") as f:   # brackets off, word count kept
    for r in test: f.write(json.dumps(dict(r, transcription=re.sub(r"[()\[\]]", "", r["transcription"])), ensure_ascii=False) + "\n")
print(dict(st)); print("train_B2 rows", len(out), collections.Counter(r["language"] for r in out), "examples", 2 * len(out), "steps/epoch at 16:", 2 * len(out) // 16)
print("words/row", {l: round(sum(len(r["transcription"].split()) for r in out if r["language"] == l) / sum(r["language"] == l for r in out), 1) for l in ("Sakha", "Shughni")})
print("train rows equal to a test row:", sum(clean(r["transcription"]).lower() in tt for r in out))
