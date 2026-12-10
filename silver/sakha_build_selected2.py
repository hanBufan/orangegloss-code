"""Second Sakha selection: sentences not in sakha_selected.parquet, from the larger FineWeb2 fetch
(sakha_fetch_fineweb.py) and from the Tatoeba sentences the first selection left out. Same cleaning, Pear-Story and
dev/test overlap filters as sakha_build_selected.py (imported, not copied). The test file is read for the overlap
filter only; sentences are not chosen or ranked by test vocabulary. Ids are stable (document id + text hash),
unlike the first selection's running counter.

Run with: python -I silver/sakha_build_selected2.py
Output: data/unlabelled/sakha_selected2.parquet (column `order` = annotation order; sources interleaved)
"""
import hashlib, re, sys, unicodedata
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))   # -I drops the script directory
import pandas as pd
import sakha_build_selected as b1

OUT = b1.ROOT / "data" / "unlabelled" / "sakha_selected2.parquet"
PER_DOC = 2
CAP = 6000


def main():
    first = pd.read_parquet(b1.OUT)
    seen = set(first.text.map(b1.norm))
    tat, fw = b1.load_tatoeba(), b1.load_fineweb()
    df = pd.concat([tat, fw], ignore_index=True)
    df["text"] = df.text.map(lambda s: unicodedata.normalize("NFC", re.sub(r"\s+", " ", s)).strip())
    df = df[df.text.map(b1.clean_ok)]
    df = df[(df.corpus == "tatoeba") | df.text.str.lower().map(lambda s: bool(set(s) & b1.SAKHA_ONLY))]
    df = df[(df.corpus == "tatoeba") | df.text.map(
        lambda s: sum(bool(set(w.lower()) & b1.SAKHA_ONLY) for w in s.split()) / len(s.split()) >= .2)]
    print("after cleaning:", df.corpus.value_counts().to_dict(), "| fineweb docs", df[df.corpus == "fineweb2"].doc.nunique())
    pear = df.text.str.contains(b1.PEAR)
    print("dropped as Pear-Story-like:", int(pear.sum()))
    df = df[~pear]

    dev = pd.read_csv(b1.SUR / "dev_sakha.csv")
    test = pd.read_csv(b1.SUR / "sakha_test.csv")
    st = list(dev.transcription) + list(test.transcription)
    banned = {b1.norm(s) for s in st}
    sk = [b1.grams(b1.skeleton(s)) for s in st]
    df["overlap"] = df.text.map(lambda d: max(len(b1.grams(b1.skeleton(d)) & x) / min(len(b1.grams(b1.skeleton(d))), len(x))
                                              for x in sk))
    exact = df.text.map(b1.norm).isin(banned)
    print("dropped as dev/test overlap: exact", int(exact.sum()), "| fuzzy", int((~exact & (df.overlap >= .8)).sum()))
    df = df[~exact & (df.overlap < .8)]
    df["key"] = df.text.map(b1.norm)
    df = df.drop_duplicates("key")
    old = df.key.isin(seen)
    print("already in the first selection:", int(old.sum()))
    df = df[~old]

    first_docs = set(first.doc)
    fw = df[(df.corpus == "fineweb2") & ~df.doc.isin(first_docs)].sample(frac=1, random_state=1)
    fw = fw.groupby("doc", sort=False).head(PER_DOC)
    tat = df[df.corpus == "tatoeba"].sample(frac=1, random_state=1)
    fw = fw.head(max(0, CAP - len(tat)))
    print("selected: tatoeba", len(tat), "| fineweb2", len(fw), "from", fw.doc.nunique(), "docs")
    a, b = list(tat.index), list(fw.index)
    order, ia, ib = [], 0, 0
    while ia < len(a) or ib < len(b):
        if ib >= len(b) or (ia < len(a) and ia / max(len(a), 1) <= ib / max(len(b), 1)):
            order.append(a[ia]); ia += 1
        else:
            order.append(b[ib]); ib += 1
    sel = df.loc[order].reset_index(drop=True)
    fwm = sel.corpus == "fineweb2"
    sel.loc[fwm, "id"] = [f"fw2b_{d}_{hashlib.md5(k.encode()).hexdigest()[:8]}"
                          for d, k in zip(sel.doc[fwm], sel.key[fwm])]
    assert sel.id.is_unique and not set(sel.id) & set(first.id)
    sel["order"] = range(len(sel))
    sel["n_words"] = sel.text.str.split().str.len()
    sel = sel.drop(columns=["key"])
    sel.to_parquet(OUT, index=False)
    print("wrote", OUT, len(sel), "| with English", int((sel.translation_en != "").sum()),
          "| Russian only", int(((sel.translation_en == "") & (sel.translation_ru != "")).sum()),
          "| no translation", int(((sel.translation_en == "") & (sel.translation_ru == "")).sum()),
          "| mean words", round(sel.n_words.mean(), 1))


if __name__ == "__main__":
    main()
