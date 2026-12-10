"""Rebuild the 90/10 split PolyGloss used for pretraining (train+dev merged, train_test_split(0.1, seed=0)).
Output: build/pg_split.parquet with the id / source row and the column `pg_part` (pt_train | pt_holdout) and `pg_orig`.
Usage: python data_build/pg_split.py"""
import os
import datasets, pandas as pd
from pathlib import Path
R = Path(os.environ.get("GLOSS_WORK", ".")).resolve()
P = R / "hf_data/polygloss-corpus/data"
ds = datasets.load_dataset("parquet", data_files={"train": str(P/"train-00000-of-00001.parquet"), "dev": str(P/"dev-00000-of-00001.parquet"), "test": str(P/"test-00000-of-00001.parquet")})
ds = ds.filter(lambda x: x["transcription"] is not None and x["glosses"] is not None)
def tag(s):
    return ds[s].add_column("pg_orig", [s]*len(ds[s])).add_column("pg_row", list(range(len(ds[s]))))
full = datasets.concatenate_datasets([tag("train"), tag("dev")])
sp = full.train_test_split(test_size=0.1, seed=0)
out = []
for k, v in (("pt_train", sp["train"]), ("pt_holdout", sp["test"])):
    d = v.to_pandas(); d["pg_part"] = k; out.append(d)
o = pd.concat(out); print(o.groupby(["pg_orig","pg_part"]).size())
T = ["gitx1241","ainu1240","lezg1247","natu1246","nyan1302","japh1234","tsou1248","amis1246","even1260"]
print(o[o.glottocode.isin(T)].groupby(["glottocode","pg_orig","pg_part"]).size().unstack(fill_value=0))
o.to_parquet(R/"training/build/pg_split.parquet")
