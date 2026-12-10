"""Ainu add-back set for ByT5-large: PolyGloss `train` rows of five existing_set languages that build_byt5l_pretrain.py
removed, vetted against the shared-task test and dev sets.
Scope: ainu1240, nyan1302, natu1246, lezg1247, gitx1241. Japhug, Amis, Tsou, Even and Mukri are out (see report).
Filters, in order (counts per language after each one go to the report):
  1. ids/row indices in data/notes/test_overlap_exclusions.csv; any GlossLM-derived sigmorphon_st id (st_*).
  2. near-duplicates of a test or dev transcription of the same language: fold() equality, char-3-gram Jaccard >= 0.8,
     or containment when the shorter string is >= 20 chars. Protected set = test (test.jsonl + ST2027 phase_3 CSVs),
     dev (eval_v4 + eval_v4_unconverted) and the official phase-1 dev CSV.
  3. documents: every PolyGloss row from a document that holds a test or eval_v4 row is dropped. Document = id prefix
     before '.' for wav2gloss (Ainu, e.g. K8010301UP.118 -> K8010301UP), the book/collection before the last '-' for
     imtvault. Books in which any row near-duplicates a test/dev row (step 2 matches, any language) are dropped too.
     odin and sigmorphon_st rows carry no document ids (see report).
  4. rows already in train_v4 (same id, or same folded transcription).
  5. rows without an interleaved target. odin / non-Japhug imtvault rows are first converted with convention_map
     exactly as build_v4.py does (source kept as *_conv in pg_orig), or dropped.
The variant used for training is the test-story rule (Ainu only): train_v4_teststory.jsonl = train_v4 minus the train rows
from the five Ainu test documents, plus the vetted Ainu add-back rows.
Test glosses are never read. Usage: python data_build/build_addback.py"""
import os, sys, json, glob, random, collections
import pandas as pd
TR = os.path.join(os.path.abspath(os.environ.get("GLOSS_WORK", ".")), "training")
ROOT = os.path.dirname(TR); sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "silver"))
from common import interleave, clean, fold
import convention_map as cm

SCOPE = ["ainu1240", "nyan1302", "natu1246", "lezg1247", "gitx1241"]
LANGNAME = {"ainu1240": "Hokkaido Ainu", "nyan1302": "Nyangbo", "natu1246": "Natügu", "lezg1247": "Lezgian", "gitx1241": "Gitxsan"}
B = f"{TR}/build"; OUT = f"{B}/byt5l"

def doc_of(rid, source):
    rid = str(rid)
    if source == "wav2gloss": return "w2g:" + rid.rsplit(".", 1)[0]
    if source == "imtvault": return "imt:" + rid.rsplit("-", 1)[0]
    return None

def grams(s): return {s[i:i+3] for i in range(len(s) - 2)} if len(s) >= 3 else {s}

def near(a, ga, b, gb):
    """a, b folded strings; ga, gb their 3-gram sets. Returns the rule that fired or None."""
    if a == b: return "equal"
    sh, lo = (a, b) if len(a) <= len(b) else (b, a)
    if len(sh) >= 20 and sh in lo: return "contained"
    if ga and gb:
        i = len(ga & gb)
        if i and i / len(ga | gb) >= 0.8: return "jaccard"
    return None

# ---------- data ----------
pg = pd.read_parquet(f"{ROOT}/hf_data/polygloss-corpus/data/train-00000-of-00001.parquet")
pg["row_index"] = range(len(pg))
pg_all_ours = pg[pg.glottocode.isin(SCOPE)].copy()
pg_all_ours["doc"] = [doc_of(i, s) for i, s in zip(pg_all_ours.id, pg_all_ours.source)]

prot = collections.defaultdict(list)          # glottocode -> [(kind, id, folded transcription)]
test_ids, dev_ids = collections.defaultdict(set), collections.defaultdict(set)
for l in open(f"{B}/test/test.jsonl", encoding="utf-8"):
    r = json.loads(l); prot[r["glottocode"]].append(("test", r["id"], fold(r.get("transcription") or ""))); test_ids[r["glottocode"]].add(r["id"])
for f in glob.glob(f"{ROOT}/ST2027/data/phase_3/*/*.csv"):
    t = pd.read_csv(f, usecols=["id", "transcription", "glottocode"])
    for i, s, g in zip(t.id, t.transcription, t.glottocode):
        prot[g].append(("test", i, fold(s if isinstance(s, str) else ""))); test_ids[g].add(i)
for p in ["v4/eval_v4.jsonl", "v4/eval_v4_unconverted.jsonl"]:
    for l in open(f"{B}/{p}", encoding="utf-8"):
        r = json.loads(l); prot[r["glottocode"]].append(("dev", r["id"], fold(r.get("transcription") or ""))); dev_ids[r["glottocode"]].add((r["id"], r.get("source")))
p1 = pd.read_csv(f"{ROOT}/ST2027/data/phase_1/st_phase_1_dev.csv", usecols=["id", "transcription", "glottocode"])
for i, s, g in zip(p1.id, p1.transcription, p1.glottocode): prot[g].append(("phase1_dev", i, fold(s if isinstance(s, str) else "")))
prot = {g: [(k, i, t, grams(t)) for k, i, t in v if t] for g, v in prot.items()}

ex = pd.read_csv(f"{ROOT}/data/notes/test_overlap_exclusions.csv")
ex_rows = set(ex[ex.corpus == "polygloss_train"].row_index.astype(int)); ex_ids = set(ex.id.astype(str))

t4 = pd.read_json(f"{B}/v4/train_v4.jsonl", lines=True)
t4_ids = set(t4.id.astype(str)); t4_fold = {fold(s) for s in t4.transcription if isinstance(s, str)}

rep = {"scope": SCOPE, "stages": collections.defaultdict(dict), "drops": collections.defaultdict(collections.Counter)}
def stage(name, d):
    rep["stages"][name] = {g: int((d.glottocode == g).sum()) for g in SCOPE} | {"total": len(d)}

# ---------- stage 0: what build_byt5l_pretrain.py removed for these languages ----------
d = pg_all_ours.copy()
stage("0_removed_by_pretrain_filter", d)

# ---------- 1. exclusion csv + GlossLM sigmorphon_st ----------
m1 = d.row_index.isin(ex_rows) | d.id.astype(str).isin(ex_ids) | d.id.astype(str).str.startswith("st_")
for g in d[m1].glottocode: rep["drops"]["1_exclusion_csv"][g] += 1
d = d[~m1]; stage("1_after_exclusion_csv", d)

# ---------- 2. near-duplicates of test/dev ----------
near_examples, near_docs = [], collections.Counter()
keep = []
for r in d.itertuples(index=False):
    ft = fold(r.transcription or ""); gt = grams(ft); hit = None
    if not ft: keep.append(False); rep["drops"]["2_empty_transcription"][r.glottocode] += 1; continue
    for k, pid, pt, pgm in prot.get(r.glottocode, []):
        why = near(ft, gt, pt, pgm)
        if why: hit = (k, pid, pt, why); break
    if hit:
        keep.append(False); rep["drops"][f"2_near_{hit[0]}_{hit[3]}"][r.glottocode] += 1
        if isinstance(r.doc, str) and r.doc.startswith("imt:"): near_docs[r.doc] += 1   # an imtvault book holding a test/dev sentence
        near_examples.append({"glottocode": r.glottocode, "pg_id": r.id, "pg_folded": ft[:120], "matched": hit[0], "matched_id": hit[1],
                              "matched_folded": hit[2][:120], "rule": hit[3]})
    else: keep.append(True)
d = d[keep]; stage("2_after_near_dup", d)
d2 = d.copy()      # kept for the test-story variant below

# ---------- 3. documents of test and dev rows ----------
bad_docs = collections.defaultdict(set)      # doc -> reasons
src_of = dict(zip(pg.id.astype(str), pg.source))
for g in SCOPE:
    for i in test_ids[g]:
        if g == "ainu1240": bad_docs["w2g:" + str(i).rsplit(".", 1)[0]].add("test_doc")
    for i, s in dev_ids[g]:
        s0 = (s or "").replace("_conv", "")
        dd = doc_of(i, s0)
        if dd: bad_docs[dd].add("dev_doc")
for dd in near_docs: bad_docs[dd].add("book_holds_test_or_dev_sentence")
m3 = d.doc.isin(bad_docs.keys())
for g in d[m3].glottocode: rep["drops"]["3_document"][g] += 1
rep["documents_dropped"] = {dd: {"reasons": sorted(bad_docs[dd]), "pg_train_rows_in_scope": int((pg_all_ours.doc == dd).sum()),
                                 "rows_reaching_stage3": int((d.doc == dd).sum())}
                            for dd in sorted(bad_docs) if (pg_all_ours.doc == dd).any()}
d = d[~m3]; stage("3_after_document_filter", d)

# ---------- 4 + 5 as functions (shared with the test-story variant) ----------
def drop_in_train_v4(d, drops):
    m4 = d.id.astype(str).isin(t4_ids) | d.transcription.map(lambda s: fold(s or "")).isin(t4_fold)
    for g in d[m4].glottocode: drops["4_in_train_v4"][g] += 1
    d = d[~m4]
    return d[~d.transcription.map(lambda s: fold(s or "")).duplicated()]     # no internal duplicates

def off_convention(source, glottocode): return source == "odin" or (source == "imtvault" and glottocode != "japh1234")
def finalize(d, drops):
    """Convert (v4 conventions) and interleave; returns train_v4-format rows."""
    out = []
    for r in d.itertuples(index=False):
        t, s, gl, tr, src = clean(r.transcription), clean(r.segmentation), clean(r.glosses), clean(r.translation), r.source
        if off_convention(r.source, r.glottocode):
            c, why = cm.convert_gold(pd.Series({"id": r.id, "source": r.source, "glottocode": r.glottocode, "transcription": t,
                                                "segmentation": s, "glosses": gl, "translation": tr}))
            if not c: drops["5_conversion_failed"][r.glottocode] += 1; continue
            t, s, gl, tr, src = c["transcription"], c["segmentation"], c["glosses"], c["translation"] or tr, r.source + "_conv"
        tgt = interleave(s, gl) if t and s and gl else None
        if not tgt: drops["5_no_interleaved_target"][r.glottocode] += 1; continue
        if fold(t) in t4_fold: drops["5_converted_equals_train_v4"][r.glottocode] += 1; continue
        out.append({"id": r.id, "source": "polygloss_addback", "transcription": t, "segmentation": s, "glosses": gl, "translation": tr,
                    "glottocode": r.glottocode, "language": LANGNAME[r.glottocode], "metalanguage": r.metalanguage or "English",
                    "pg_part": "pg_addback", "pg_orig": f"train/{src}", "target": tgt, "licence": None})
    return out

d = drop_in_train_v4(d, rep["drops"]); stage("4_after_train_v4_and_dedup", d)
out = finalize(d, rep["drops"])
stage("5_final_with_target", pd.DataFrame(out, columns=["glottocode"]))
with open(f"{OUT}/addback_existing.jsonl", "w", encoding="utf-8") as f:
    for r in out: f.write(json.dumps(r, ensure_ascii=False) + "\n")

rep["final_by_lang_source"] = {f"{g}|{s}": n for (g, s), n in sorted(collections.Counter((r["glottocode"], r["pg_orig"]) for r in out).items())}
random.seed(0)
rep["near_dup_examples"] = random.sample(near_examples, min(25, len(near_examples)))
rep["near_dup_total"] = len(near_examples)
rep["drops"] = {k: dict(v) for k, v in rep["drops"].items()}; rep["stages"] = dict(rep["stages"])
rep["notes"] = [
    "Ainu (wav2gloss): eval_v4 holds 250 pt_holdout rows drawn from 34 of the 37 PolyGloss-train documents, so the dev-document rule removes almost all Ainu rows.",
    "Ainu test rows come from 5 documents (K7803231UP, K7807151UP, K8106231UP, OI990317UP, OI990423KY); PolyGloss train holds 144 other sentences of them. All dropped here. NB train_v4 already contains 30 Ainu rows from these test documents (not changed by this script).",
    "sigmorphon_st rows (gitx/lezg/natu/nyan) carry no document ids; GlossLM and PolyGloss ids give no story boundaries. They are the organisers' own train split; only sentence-level near-dup filtering applies, and nearly all are already in train_v4.",
    "odin rows have no document ids; sentence-level filtering only.",
    "Japhug excluded: 3525 of its 3534 PolyGloss-train rows are imtvault langsci295 (the Japhug grammar), the same book as all 250 Japhug eval_v4 rows, so the dev-document rule drops it; the other 9 rows are quotes in cross-linguistic books whose source story cannot be checked against the test story.",
    "Amis, Tsou, Even, Mukri excluded by scope (new_set overlap rule).",
]

# ---------- variant used for training: TEST-STORY rule (Ainu only) ----------
# Ainu rows only; every row of the 5 Ainu test documents dropped; dev documents KEPT (their dev sentences and near-dups
# were already removed in step 2); exclusion CSV, train_v4 dedupe and v4 target as above.
# Also writes train_v4_teststory.jsonl = train_v4 minus its rows from the Ainu test documents, plus this add-back.
TEST_DOCS = sorted(dd for dd, why in bad_docs.items() if "test_doc" in why)
vrep = {"rule": "Ainu only; drop all rows of the Ainu test documents; keep other rows of dev documents; sentence-level test/dev near-dup filter",
        "ainu_test_documents": [x.split(":", 1)[1] for x in TEST_DOCS], "stages": {}, "drops": collections.defaultdict(collections.Counter)}
vrep["stages"]["0_removed_by_pretrain_filter"] = int((pg_all_ours.glottocode == "ainu1240").sum())
vrep["stages"]["1_after_exclusion_csv"] = rep["stages"]["1_after_exclusion_csv"]["ainu1240"]
v = d2[d2.glottocode == "ainu1240"]; vrep["stages"]["2_after_near_dup"] = len(v)
mt = v.doc.isin(TEST_DOCS); vrep["drops"]["3_test_document"]["ainu1240"] = int(mt.sum())
v = v[~mt]; vrep["stages"]["3_after_test_document_filter"] = len(v)
v = drop_in_train_v4(v, vrep["drops"]); vrep["stages"]["4_after_train_v4_and_dedup"] = len(v)
vout = finalize(v, vrep["drops"]); vrep["stages"]["5_final_with_target"] = len(vout)
assert not any(r["id"].rsplit(".", 1)[0] in {x.split(":", 1)[1] for x in TEST_DOCS} for r in vout)
with open(f"{OUT}/addback_ainu_teststory.jsonl", "w", encoding="utf-8") as f:
    for r in vout: f.write(json.dumps(r, ensure_ascii=False) + "\n")
tdoc_ids = {x.split(":", 1)[1] for x in TEST_DOCS}
t4_rows = [json.loads(l) for l in open(f"{B}/v4/train_v4.jsonl", encoding="utf-8")]
t4_removed = [r for r in t4_rows if r["glottocode"] == "ainu1240" and str(r["id"]).rsplit(".", 1)[0] in tdoc_ids]
t4_keep = [r for r in t4_rows if not (r["glottocode"] == "ainu1240" and str(r["id"]).rsplit(".", 1)[0] in tdoc_ids)]
merged = t4_keep + vout
with open(f"{OUT}/train_v4_teststory.jsonl", "w", encoding="utf-8") as f:
    for r in merged: f.write(json.dumps(r, ensure_ascii=False) + "\n")
vrep["train_v4_teststory"] = {"train_v4_rows": len(t4_rows), "removed_ainu_test_document_rows": len(t4_removed),
                              "removed_ids": sorted(r["id"] for r in t4_removed), "addback_appended": len(vout), "total": len(merged),
                              "ainu_rows_before": sum(r["glottocode"] == "ainu1240" for r in t4_rows),
                              "ainu_rows_after": sum(r["glottocode"] == "ainu1240" for r in merged)}
vrep["drops"] = {k: dict(x) for k, x in vrep["drops"].items()}
rep["variant_teststory"] = vrep
json.dump(rep, open(f"{OUT}/addback_report.json", "w", encoding="utf-8"), indent=1, ensure_ascii=False)
print(json.dumps(vrep, indent=1, ensure_ascii=False)[:3000])
print(json.dumps({"stages": rep["stages"], "drops": rep["drops"], "final": rep["final_by_lang_source"], "docs": len(rep["documents_dropped"])}, indent=1, ensure_ascii=False))
