"""Gold training and evaluation rows (leak-filtered).
train  = PolyGloss pt_train rows of the target languages + Japhug official train, minus anything matching the eval or test sets
eval   = PolyGloss pt_holdout rows of the target languages (max 250 per language) + official Amis/Tsou/Even/Mukri dev
Test transcriptions/translations are read only to exclude overlaps; test glosses are never read.
Needs build/pg_split.parquet from pg_split.py. Usage: python data_build/build_gold.py"""
import os
import pandas as pd, glob
from pathlib import Path
from common import *
R = Path(os.environ.get("GLOSS_WORK", ".")).resolve(); B = R/"training/build"
full = pd.read_parquet(B/"pg_split.parquet")
excl = pd.read_csv(R/"data/notes/test_overlap_exclusions.csv")
bad_ids = set(excl[excl.corpus == "polygloss_train"].id)
te = pd.concat([pd.read_csv(f) for f in glob.glob(str(R/"ST2027/data/phase_3/*/*.csv"))])
te_t = {g: set(d.transcription.map(fold)) for g, d in te.groupby("glottocode")}
te_tr = {g: {x for x in d.translation.dropna().map(fold) if len(x) > 15} for g, d in te.groupby("glottocode")}
CONT = {"tsou1248", "amis1246", "even1260", "gitx1241", "ainu1240", "lezg1247", "natu1246", "nyan1302", "japh1234"}
pg = full[full.glottocode.isin(CONT) & full.glosses.notna()].copy()
pg = pg[~pg.id.isin(bad_ids)]
jt = pd.read_csv(R/"ST2027/data/phase_2/japhug/train_japhug.csv"); jt["pg_part"] = "official"; jt["pg_orig"] = "jtrain"
new_dev = pd.concat([pd.read_csv(R/f"ST2027/data/phase_2/{p}") for p in ("amis/dev_amis.csv","tsou/dev_tsou.csv","even/dev_even.csv","mukri_kurdish/dev_mukri.csv")])
new_dev["pg_part"] = "official_dev"; new_dev["pg_orig"] = "dev"
ev = pd.concat([pg[pg.pg_part == "pt_holdout"].sample(frac=1, random_state=0).groupby("glottocode").head(250), new_dev], ignore_index=True)
ev = ev[ev.glosses.notna() & ev.transcription.notna()]
def overlaps_test(d):
    ft, fr = d.transcription.map(fold), d.translation.map(fold)
    return [(f in te_t.get(g, ())) or (f in te_t_seg.get(g, ())) or (r in te_tr.get(g, ())) for f, r, g in zip(ft, fr, d.glottocode)]
te_t_seg = te_t
ev = ev[~pd.Series(overlaps_test(ev), index=ev.index)]
ev_keys = {(g, fold(t)) for g, t in zip(ev.glottocode, ev.transcription)}
tr = pd.concat([pg[pg.pg_part == "pt_train"], jt], ignore_index=True)
n0 = len(tr)
k = [(g, fold(t)) for g, t in zip(tr.glottocode, tr.transcription)]
tr = tr[[x not in ev_keys for x in k]]; n1 = len(tr)
tr = tr[~pd.Series(overlaps_test(tr), index=tr.index)]; n2 = len(tr)
tr = tr.drop_duplicates(["glottocode", "transcription", "glosses"])
print("train rows: before", n0, "after eval-overlap", n1, "after test-overlap", n2, "after dedup", len(tr))
cols = ["id","source","transcription","segmentation","glosses","translation","glottocode","language","metalanguage","pg_part","pg_orig"]
for name, d in (("train", tr), ("eval", ev)):
    d = d[cols].copy(); d["target"] = [interleave(clean(s), clean(g)) if isinstance(s, str) and s.strip() else None for s, g in zip(d.segmentation, d.glosses)]
    d.to_json(B/f"gold_{name}.jsonl", orient="records", lines=True, force_ascii=False)
    print(name); print(pd.DataFrame({"n": d.groupby("glottocode").size(), "with_target": d[d.target.notna()].groupby("glottocode").size()}))
