"""Rows of GlossLM / PolyGloss that must not be trained on because they match shared-task test rows.

A row is excluded if, within the same glottocode, its folded transcription OR its folded translation
(length > 15) equals that of a test row (GlossLM also carries segmented copies of test sentences, which only
the translation or the hyphen-insensitive fold catches). For the four SIGMORPHON languages ALL GlossLM
sigmorphon_st rows are excluded too: that split mixes train, dev and test; PolyGloss train is the clean copy.
Reads test transcriptions and translations only; writes ids only, never glosses.
Usage: python -I silver/build_glosslm_exclusions.py
Output: data/notes/test_overlap_exclusions.csv  (corpus, row_index, id, glottocode, reason)
"""
import os
import re, unicodedata
from pathlib import Path
import pandas as pd

ROOT = Path(os.environ.get("GLOSS_WORK", ".")).resolve()
n = lambda s: re.sub(r"[\W_]+", "", "".join(c for c in unicodedata.normalize("NFD", str(s).lower()) if not unicodedata.combining(c)))
te = pd.concat(pd.read_csv(ROOT / "ST2027/data/phase_3" / f) for f in ("existing_set/existing_set_test.csv", "new_set/new_set_test.csv"))
SIG = {"gitx1241", "lezg1247", "natu1246", "nyan1302"}
out = []
for corpus, f in (("glosslm", "glosslm-corpus/train.parquet"), ("polygloss_train", "polygloss-corpus/data/train-00000-of-00001.parquet")):
    D = pd.read_parquet(ROOT / "hf_data" / f)
    D = D[D.glottocode.isin(set(te.glottocode))]
    for gc, t in te.groupby("glottocode"):
        d = D[D.glottocode == gc]
        ts = set(t.transcription.map(n)) - {""}
        tr = {x for x in t.translation.dropna().map(n) if len(x) > 15}
        a, b = d.transcription.map(n).isin(ts), d.translation.map(n).isin(tr)
        c = (d.source == "sigmorphon_st") & (corpus == "glosslm") & (gc in SIG)
        for i in d.index[a | b | c]:
            out.append((corpus, i, d.id[i], gc, "transcription" if a[i] else "translation" if b[i] else "glosslm_sigmorphon_st_split_mixed"))
o = pd.DataFrame(out, columns=["corpus", "row_index", "id", "glottocode", "reason"])
o.to_csv(ROOT / "data/notes/test_overlap_exclusions.csv", index=False)
print(o.groupby(["corpus", "glottocode", "reason"]).size().to_string())
