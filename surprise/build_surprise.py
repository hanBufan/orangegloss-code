"""Files for the optional surprise track (Sakha yaku1245, Shughni shug1248).

  python surprise/build_surprise.py      ->  $GLOSS_WORK/training/build/surprise/

Inputs: the organisers' files (copy the repo's data/surprise/ into $GLOSS_WORK/data/external/st2027_surprise/) and
PolyGloss train (`train` split only). The test sets are never annotated; test rows are written
with empty glosses for inference only, and are used here for the overlap filter.

  dev_surprise.jsonl    4 gold dev rows (2 per language), with target
  test_surprise.jsonl   194 test rows in the format of training/build/test/test.jsonl, track "surprise"
  gold_sakha_pg.jsonl   Sakha rows of PolyGloss train (ODIN, IMTVault): Latin or IPA transcription and the papers'
                        own labels, so NOT the convention of the test set (not used for the submitted model)
  aux_dolgan.jsonl      Dolgan rows of PolyGloss train (closest relative of Sakha), as an auxiliary language (not used)"""
import os
import collections, json
from pathlib import Path
import pandas as pd
import sys; sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "data_build"))
from common import clean, fold, interleave

R = Path(os.environ.get("GLOSS_WORK", ".")).resolve(); S = R / "data/external/st2027_surprise"; O = R / "training/build/surprise"; O.mkdir(exist_ok=True)
NAME = {"yaku1245": "Sakha", "shug1248": "Shughni"}
dev = pd.concat([pd.read_csv(S / "dev_sakha.csv"), pd.read_csv(S / "dev_shughni.csv")])
test = pd.concat([pd.read_csv(S / "sakha_test.csv"), pd.read_csv(S / "shughni_test.csv")])
bad = {fold(t) for t in list(dev.transcription) + list(test.transcription)}

def dump(name, rows):
    with open(O / name, "w", encoding="utf-8") as f:
        for r in rows: f.write(json.dumps(r, ensure_ascii=False) + "\n")
    print(name, len(rows))

rows = []
for r in dev.itertuples():
    t, s, g = clean(r.transcription), clean(r.segmentation), clean(r.glosses)
    rows.append({"id": r.id, "source": "surprise_dev", "transcription": t, "segmentation": s, "glosses": g, "translation": clean(r.translation),
                 "glottocode": r.glottocode, "language": NAME[r.glottocode], "metalanguage": r.metalanguage, "pg_part": "dev", "pg_orig": "official_dev",
                 "target": interleave(s, g), "repeat": 1, "licence": "shared task data"})
dump("dev_surprise.jsonl", rows)
dump("test_surprise.jsonl", [{"id": r.id, "track": "surprise", "transcription": clean(r.transcription), "translation": clean(r.translation),
                              "glottocode": r.glottocode, "language": NAME[r.glottocode], "language_test": NAME[r.glottocode],
                              "metalanguage": r.metalanguage, "glosses": "", "pg_part": "test"} for r in test.itertuples()])

pg = pd.read_parquet(R / "hf_data/polygloss-corpus/data/train-00000-of-00001.parquet")
for gc, lang, name, src in (("yaku1245", "Sakha", "gold_sakha_pg.jsonl", "pg_sakha"), ("dolg1241", "Dolgan", "aux_dolgan.jsonl", "pg_aux_dolgan")):
    rep, out, seen = collections.Counter(), [], set()
    for r in pg[(pg.glottocode == gc)].itertuples():
        rep["read"] += 1
        if r.metalang_glottocode != "stan1293": rep["not_english"] += 1; continue
        t, s, g = clean(r.transcription), clean(r.segmentation), clean(r.glosses)
        if not t or not s or not g: rep["missing_tier"] += 1; continue
        if fold(t) in bad: rep["equals_test_or_dev"] += 1; continue
        tgt = interleave(s, g)
        if not tgt: rep["no_interleave"] += 1; continue
        if (t, g) in seen: rep["duplicate"] += 1; continue
        seen.add((t, g)); rep["kept"] += 1
        out.append({"id": f"pgsur_{r.id}", "source": src, "transcription": t, "segmentation": s, "glosses": g, "translation": clean(r.translation),
                    "glottocode": gc, "language": lang, "metalanguage": "English", "pg_part": "train", "pg_orig": r.source,
                    "target": tgt, "repeat": 1, "licence": "PolyGloss train; training only"})
    assert len({x["id"] for x in out}) == len(out)
    dump(name, out); print("   ", dict(rep), dict(collections.Counter(x["pg_orig"] for x in out)))
