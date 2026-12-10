"""Final training inputs for ByT5 and for the LLM / fusion glossers.
1. build/VER/train_TAG_ts.jsonl = build/VER/train_VER_rep.jsonl (gold physically repeated)
     minus the train rows from the five Ainu test documents (ids from build/byt5l/addback_report.json, the test-story rule)
     plus the vetted Ainu add-back (build/byt5l/addback_ainu_teststory.jsonl). Same derivation as train_v4_teststory.
2. build/fk/train_ctx_TAG.jsonl = those rows + 3 retrieved shots + gold seg_hint (fk_build.py recipe). The retrieval pool is the
     train set with one row per (language, folded transcription), so a repeated gold row cannot fill all three shots.
3. build/fk/eval_TAG_rag.jsonl, build/fk/test_TAG_rag.jsonl = eval / test rows + 3 shots from the same pool (train only).
     The seg_hint is added later from ByT5 predictions (models/fusion/fk_hints.py). Test: inputs only, no labels.
Usage: python data_build/build_v5_ts.py VER [DROP_SOURCE ...]
  VER: the build to read (v6 for the final models).
  DROP_SOURCE: `source` values to leave out of training (e.g. silver_mukri_mann); the output tag then gets the suffix "x".
  ADD=FILE (env): extra train rows in the same format, appended after the add-back; the tag then gets the suffix "s".
  TAGNAME (env): overrides the output tag.
Final builds:
  ADD=build/v5d/add_allin.jsonl TAGNAME=v6all python data_build/build_v5_ts.py v6     (ByT5 and fusion models)
  python data_build/build_v5_ts.py v6 silver_mukri_mann                                (LLM glosser, tag v6x)"""
import os, sys, json, re, collections
from rank_bm25 import BM25Okapi
TR = os.path.join(os.path.abspath(os.environ.get("GLOSS_WORK", ".")), "training")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); from common import fold
VER = sys.argv[1] if len(sys.argv) > 1 else "v5"; DROP = set(sys.argv[2:]); ADD = os.environ.get("ADD", ""); TAG = os.environ.get("TAGNAME") or VER + ("x" if DROP else "") + ("s" if ADD else "")   # TAGNAME (env) overrides the output tag
load = lambda p: [json.loads(l) for l in open(p, encoding="utf-8")]
def dump(rows, p):
    with open(p, "w", encoding="utf-8") as f:
        for r in rows: f.write(json.dumps(r, ensure_ascii=False) + "\n")

rep = json.load(open(f"{TR}/build/byt5l/addback_report.json"))["variant_teststory"]
bad = set(map(str, rep["train_v4_teststory"]["removed_ids"])); tdocs = set(rep["ainu_test_documents"])
src = [r for r in load(f"{TR}/build/{VER}/train_{VER}_rep.jsonl") if r.get("source") not in DROP]
keep = [r for r in src if not (r["glottocode"] == "ainu1240" and (str(r["id"]).split("#")[0] in bad or str(r["id"]).rsplit(".", 1)[0] in tdocs))]
add = load(f"{TR}/build/byt5l/addback_ainu_teststory.jsonl")
have = {fold(r["transcription"]) for r in keep if r["glottocode"] == "ainu1240"}
add = [r for r in add if fold(r["transcription"]) not in have]
train = keep + add + (load(ADD if os.path.isabs(ADD) else f"{TR}/{ADD}") if ADD else [])
assert not any(r["glottocode"] == "ainu1240" and str(r["id"]).rsplit(".", 1)[0] in tdocs for r in train)
dump(train, f"{TR}/build/{VER}/train_{TAG}_ts.jsonl")
print(f"train_{TAG}_ts", len(train), "dropped sources", sorted(DROP), "removed Ainu test-document rows", len(src) - len(keep), "add-back", len(add),
      dict(collections.Counter(r["glottocode"] for r in train)))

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
by, seen = collections.defaultdict(list), set()
for r in sorted(train, key=lambda r: (0 if r.get("target") else 1, 1 if str(r.get("source", "")).startswith("silver") else 0)):
    k = (r["glottocode"], fold(r["transcription"]))
    if k in seen or len(shot(r)["output"]) > 700: continue
    seen.add(k); by[r["glottocode"]].append(r)
print("pool", {g: len(v) for g, v in by.items()})
# BM25Okapi (rank_bm25 defaults: k1 1.5, b .75, negative idf -> .25 x mean idf) as one sparse matrix per language, so a query is
# a sparse dot product. Same scores as rank_bm25's get_scores; that one loops over every pool row per query n-gram in Python
# and would take hours on the v5 pools.
import numpy as np, scipy.sparse as sp
class Index:
    def __init__(self, docs):
        self.vocab = {}; rows, cols, vals, dl = [], [], [], []
        for d, toks in enumerate(docs):
            c = collections.Counter(toks); dl.append(len(toks))
            for t, n in c.items(): rows.append(d); cols.append(self.vocab.setdefault(t, len(self.vocab))); vals.append(n)
        N, V = len(docs), len(self.vocab); tf = sp.csr_matrix((vals, (rows, cols)), shape=(N, V), dtype=np.float64)
        df = np.asarray((tf > 0).sum(0)).ravel(); idf = np.log(N - df + 0.5) - np.log(df + 0.5); eps = 0.25 * idf.sum() / V
        idf[idf < 0] = eps; dl = np.array(dl, dtype=np.float64); k1, b = 1.5, 0.75
        den = tf.copy(); norm = k1 * (1 - b + b * dl / dl.mean()); den.data = den.data + np.repeat(norm, np.diff(tf.indptr))
        w = tf.copy(); w.data = tf.data * (k1 + 1) / den.data; self.W = (w @ sp.diags(idf)).tocsc()
    def scores(self, toks):
        c = collections.Counter(t for t in toks if t in self.vocab)
        if not c: return np.zeros(self.W.shape[0])
        q = sp.csc_matrix((list(c.values()), ([self.vocab[t] for t in c], [0] * len(c))), shape=(self.W.shape[1], 1), dtype=np.float64)
        return np.asarray((self.W @ q).todense()).ravel()
idx = {g: Index([grams(r["transcription"]) for r in rs]) for g, rs in by.items()}
if os.environ.get("BM25_CHECK"):   # parity with rank_bm25 on a sample
    import random; rnd = random.Random(0)
    for g, rs in by.items():
        ref = BM25Okapi([grams(r["transcription"]) for r in rs])
        for r in rnd.sample(rs, 5):
            a_, b_ = ref.get_scores(grams(r["transcription"])), idx[g].scores(grams(r["transcription"]))
            assert np.allclose(a_, b_, rtol=1e-6, atol=1e-6), (g, float(abs(a_ - b_).max()))
    print("BM25 parity ok")
def add_shots(rows, tag):
    for n, r in enumerate(rows):
        pool = by.get(r["glottocode"], []); sel = []
        if pool:
            sc = idx[r["glottocode"]].scores(grams(r["transcription"])); me = fold(r["transcription"]); base = str(r["id"]).split("#")[0]
            for i in np.argsort(-sc, kind="stable"):
                p = pool[i]
                if fold(p["transcription"]) == me or p["transcription"].strip() == r["transcription"].strip(): continue
                if tag == "train" and str(p["id"]).split("#")[0] == base and p.get("source") == r.get("source"): continue
                sel.append(shot(p))
                if len(sel) == 3: break
        r["shots"] = sel
        if n % 5000 == 0: print(tag, n, flush=True)
    return rows
os.makedirs(f"{TR}/build/fk", exist_ok=True)
tr = add_shots([dict(r) for r in train], "train"); nh = 0
for r in tr:
    if r.get("target"): r["seg_hint"] = morphs(r["target"]); nh += 1
dump(tr, f"{TR}/build/fk/train_ctx_{TAG}.jsonl"); print(f"train_ctx_{TAG}", len(tr), "with seg_hint", nh)
ev = add_shots(load(f"{TR}/build/{VER}/eval_{VER}.jsonl"), "eval"); dump(ev, f"{TR}/build/fk/eval_{TAG}_rag.jsonl")
te = add_shots(load(f"{TR}/build/test/test.jsonl"), "test"); dump(te, f"{TR}/build/fk/test_{TAG}_rag.jsonl")
# leak check: no eval/test transcription may be a shot or a train row of the same language
tf = collections.defaultdict(set)
for r in train: tf[r["glottocode"]].add(fold(r["transcription"]))
print("eval rows whose text is in train:", sum(fold(r["transcription"]) in tf[r["glottocode"]] for r in ev),
      "| test rows whose text is in train:", sum(fold(r["transcription"]) in tf[r["glottocode"]] for r in te),
      "| rows with <3 shots: eval", sum(len(r["shots"]) < 3 for r in ev), "test", sum(len(r["shots"]) < 3 for r in te))
