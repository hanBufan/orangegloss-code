"""PolyGloss pretraining data for ByT5 (stage 1a): PolyGloss `train` split minus every row of our 10 languages.
Removes:
  1. rows whose glottocode is one of the 10 shared-task languages;
  2. rows of closely related / umbrella glottocodes that could hold the same text
     (ainu1252 Ainu, ainu1251, cent1972 Central Kurdish, kurd1259 Kurdish);
  3. ids listed in data/notes/test_overlap_exclusions.csv;
  4. any row whose folded transcription equals the folded transcription of a test, dev (eval_v4) or train_v4 row
     (catches 'Unknown'-language imtvault rows that are really one of our languages).
Writes build/byt5l/pretrain_pg.jsonl in the train_v4 row format (target = interleaved when segmentation aligns),
and build/byt5l/pretrain_report.json with counts.
Usage: python data_build/build_byt5l_pretrain.py"""
import os, sys, json, collections
import pandas as pd
TR = os.path.join(os.path.abspath(os.environ.get("GLOSS_WORK", ".")), "training")
ROOT = os.path.dirname(TR); sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import interleave, clean, fold

OURS = {"gitx1241", "ainu1240", "lezg1247", "natu1246", "nyan1302", "amis1246", "even1260", "japh1234", "mukr1239", "tsou1248"}
RELATED = {"ainu1252", "ainu1251", "cent1972", "kurd1259"}
d = pd.read_parquet(f"{ROOT}/hf_data/polygloss-corpus/data/train-00000-of-00001.parquet")
rep = {"polygloss_train": len(d)}
m_ours = d.glottocode.isin(OURS); rep["drop_our_10_languages"] = int(m_ours.sum())
rep["drop_our_10_by_lang"] = d[m_ours].glottocode.value_counts().to_dict()
m_rel = d.glottocode.isin(RELATED); rep["drop_related_glottocodes"] = d[m_rel].glottocode.value_counts().to_dict()
ex = pd.read_csv(f"{ROOT}/data/notes/test_overlap_exclusions.csv")
exids = set(ex.id.astype(str)); m_ex = d.id.astype(str).isin(exids) & ~m_ours & ~m_rel
rep["drop_exclusion_csv_ids_remaining"] = int(m_ex.sum())
d = d[~(m_ours | m_rel | m_ex)]
protect = set()
for p in ["build/test/test.jsonl", "build/v4/eval_v4.jsonl", "build/v4/train_v4.jsonl"]:
    for l in open(f"{TR}/{p}", encoding="utf-8"):
        t = fold(json.loads(l).get("transcription") or "")
        if len(t) >= 8: protect.add(t)
ft = d.transcription.map(lambda s: fold(s or ""))
m_tx = ft.isin(protect); rep["drop_transcription_match_test_dev_train"] = int(m_tx.sum())
rep["drop_transcription_match_by_lang"] = d[m_tx].glottocode.value_counts().to_dict()
d = d[~m_tx]
d = d[d.transcription.fillna("").str.strip().ne("") & d.glosses.fillna("").str.strip().ne("")]
rep["kept_nonempty"] = len(d)
os.makedirs(f"{TR}/build/byt5l", exist_ok=True)
n_int = 0
with open(f"{TR}/build/byt5l/pretrain_pg.jsonl", "w", encoding="utf-8") as f:
    for r in d.itertuples(index=False):
        seg = clean(r.segmentation) if isinstance(r.segmentation, str) else ""
        tgt = interleave(seg, clean(r.glosses)) if seg else None
        n_int += tgt is not None
        f.write(json.dumps({"id": r.id, "source": r.source, "transcription": clean(r.transcription), "glosses": clean(r.glosses),
                            "translation": r.translation, "glottocode": r.glottocode, "language": r.language,
                            "metalanguage": r.metalanguage, "pg_part": "pg_train", "target": tgt}, ensure_ascii=False) + "\n")
rep["with_interleaved_target"] = n_int
rep["languages"] = int(d.glottocode.nunique())
json.dump(rep, open(f"{TR}/build/byt5l/pretrain_report.json", "w"), indent=1)
print(json.dumps(rep, indent=1))
