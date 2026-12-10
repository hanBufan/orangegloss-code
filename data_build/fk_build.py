"""Prompt rows for the first fusion model (the warm start of the final fusion glosser): train_v4_teststory rows (17,546; the training
file of the earlier ByT5-large) + 3 retrieved shots + gold seg_hint.
Shots: BM25 over char 3-5-grams, same language, K=3, shot output <= 700 chars, never self or identical transcription; the pool is
train_v4_teststory itself (train only; the Ainu test-document rows are not in it, the vetted add-back rows are).
seg_hint = gold morph segmentation from the interleaved target; rows without target get none.
Usage: python data_build/fk_build.py -> $GLOSS_WORK/training/build/fk/train_ctx.jsonl"""
import os, json, re, collections
from rank_bm25 import BM25Okapi
TR = os.path.join(os.path.abspath(os.environ.get("GLOSS_WORK", ".")), "training")
load = lambda p: [json.loads(l) for l in open(p, encoding="utf-8")]
train = load(f"{TR}/build/byt5l/train_v4_teststory.jsonl")
def grams(s):
    s = re.sub(r"\s+", " ", (s or "").lower()); out = []
    for w in s.split():
        w = f"#{w}#"; out += [w[i:i + n] for n in (3, 4, 5) for i in range(max(1, len(w) - n + 1))]
    return out
def shot(r): return {"transcription": r["transcription"], "translation": r.get("translation"), "output": r.get("target") or r["glosses"]}
def morphs(inter):
    out = []
    for w in str(inter).split():
        s = ""
        for i, p in enumerate(re.split(r"(?<=\))([-=])", w)):
            if i % 2: s += p; continue
            m = re.match(r"(.*)\((.*)\)", p); s += m.group(2) if m else p
        out.append(s)
    return " ".join(out)
by = collections.defaultdict(list)
for r in train:
    if len(shot(r)["output"]) <= 700: by[r["glottocode"]].append(r)
idx = {g: BM25Okapi([grams(r["transcription"]) for r in rs]) for g, rs in by.items()}
nh = 0
for n, r in enumerate(train):
    pool = by[r["glottocode"]]; sc = idx[r["glottocode"]].get_scores(grams(r["transcription"]))
    sel = []
    for i in sorted(range(len(pool)), key=lambda i: -sc[i]):
        p = pool[i]
        if p["id"] == r["id"] or p["transcription"].strip() == r["transcription"].strip(): continue
        sel.append(shot(p))
        if len(sel) == 3: break
    r["shots"] = sel
    if r.get("target"): r["seg_hint"] = morphs(r["target"]); nh += 1
    if n % 4000 == 0: print(n, flush=True)
os.makedirs(f"{TR}/build/fk", exist_ok=True)
with open(f"{TR}/build/fk/train_ctx.jsonl", "w", encoding="utf-8") as f:
    for r in train: f.write(json.dumps(r, ensure_ascii=False) + "\n")
print("DONE rows", len(train), "with seg_hint", nh, "langs", {g: len(v) for g, v in by.items()})
