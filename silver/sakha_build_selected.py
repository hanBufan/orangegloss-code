"""Build the Sakha (Yakut) selection for silver annotation (surprise track).

Sources (both downloaded into their own directories under data/external/, read as untrusted data):
- Tatoeba Sakha sentences with their Russian / English translations (CC BY 2.0 FR), data/external/tatoeba_sakha/;
- a 600-document slice of FineWeb2 sah_Cyrl (ODC-By 1.0) fetched via the HF datasets-server rows API,
  data/external/fineweb2_sakha/rows_*.json.

Filters: 3-14 words, Cyrillic Sakha only (no Latin letters, at most one digit token), deduplicated; FineWeb
sentences must contain a Sakha-specific letter (ҕ ҥ ө һ ү) and at most two are taken per document. Dropped:
anything equal or nearly equal to a dev or test transcription (same rule as even_build_selected.py: normalised
exact match, or 3-gram containment of the consonant skeleton >= .8), and anything that looks like a Pear Story
retelling (pears, bicycle, basket, goat). The test file is read for this filter only. Sentences are NOT chosen or
ranked by overlap with the test vocabulary.

Run with: python -I silver/sakha_build_selected.py
Output: data/unlabelled/sakha_selected.parquet (column `order` = annotation order, sources interleaved)
"""
import os
import bz2, json, random, re, unicodedata
from pathlib import Path

import pandas as pd

ROOT = Path(os.environ.get("GLOSS_WORK", ".")).resolve()
EXT = ROOT / "data" / "external"
TAT = EXT / "tatoeba_sakha"
FW = EXT / "fineweb2_sakha"
SUR = EXT / "st2027_surprise"
OUT = ROOT / "data" / "unlabelled" / "sakha_selected.parquet"
TARGET = 1500
FW_SHARE = 650          # at most this many FineWeb sentences

SAKHA_ONLY = set("ҕҥөһү")
PEAR = re.compile(r"груш|гурууса|гуруша|гурушa|билэсипэт|бэлэсипэт|велосипед|лисапыат|корзин|козёл|коза\b|goat|pear",
                  re.I)


def norm(s):
    return re.sub(r"[\W_]+", "", unicodedata.normalize("NFC", str(s)).lower())


def skeleton(s):
    """Spelling-insensitive key: drop vowels, soft/hard signs and й, collapse doubled letters."""
    s = norm(s)
    s = re.sub(r"[аеёиоуыэюяөүьъй]", "", s)
    return re.sub(r"(.)\1+", r"\1", s)


def grams(s, n=3):
    return {s[i:i + n] for i in range(max(len(s) - n + 1, 1))}


def clean_ok(s):
    s = s.strip()
    w = s.split()
    if not 3 <= len(w) <= 14:
        return False
    if re.search(r"[A-Za-z]", s) or re.search(r"https?|www|@|©|#|\||_|\[|\]|\{|\}|<|>", s):
        return False
    if sum(bool(re.search(r"\d", x)) for x in w) > 1:
        return False
    if not re.search(r"[а-яёҕҥөһү]", s.lower()):
        return False
    if len(re.findall(r"[^\w\s,.!?:;\"«»„“”'’()\-–—…]", s)):
        return False
    # '-' is the morpheme separator: no hyphenated words; no free-standing punctuation tokens (— – ...)
    if re.search(r"\w[-–]\w", s) or any(not re.search(r"\w", x) for x in w):
        return False
    return True


def tsv(path):
    return [l.rstrip("\n").split("\t") for l in path.read_text(encoding="utf-8").splitlines() if l.strip()]


def load_tatoeba():
    sah = {r[0]: r[2] for r in tsv(TAT / "sah_sentences.tsv")}
    detailed = {r[0]: r for r in tsv(TAT / "sah_sentences_detailed.tsv")}
    links = {}
    for name in ("sah-rus_links.tsv", "sah-eng_links.tsv"):
        for a, b in tsv(TAT / name):
            links.setdefault(a, []).append(b)
    want = {b for v in links.values() for b in v}
    trans = {}
    for lang in ("rus", "eng"):
        with bz2.open(TAT / f"{lang}_sentences.tsv.bz2", "rt", encoding="utf-8") as f:
            for line in f:
                i, _, t = line.rstrip("\n").split("\t", 2)
                if i in want:
                    trans[i] = (lang, t)
    rows = []
    for i, t in sah.items():
        en = [trans[b][1] for b in links.get(i, []) if b in trans and trans[b][0] == "eng"]
        ru = [trans[b][1] for b in links.get(i, []) if b in trans and trans[b][0] == "rus"]
        d = detailed.get(i, [])
        rows.append({"id": f"tatoeba_{i}", "corpus": "tatoeba", "text": t, "doc": f"tatoeba_{i}",
                     "translation_en": en[0] if en else "", "translation_ru": ru[0] if ru else "",
                     "contributor": d[3] if len(d) > 3 else "",
                     "url": f"https://tatoeba.org/en/sentences/show/{i}",
                     "licence": "CC BY 2.0 FR",
                     "citation": "Tatoeba (https://tatoeba.org), Sakha sentences, export of 8 Dec 2026"})
    return pd.DataFrame(rows)


def load_fineweb():
    rows = []
    for p in sorted(FW.glob("rows_*.json")):
        d = json.loads(p.read_text(encoding="utf-8"))
        for r in d.get("rows", []):
            row = r["row"]
            doc = row.get("id", f"{p.stem}_{r['row_idx']}")
            for para in str(row.get("text", "")).split("\n"):
                for k, s in enumerate(re.split(r"(?<=[.!?…])\s+", para.strip())):
                    rows.append({"id": f"fw2_{doc}_{len(rows)}", "corpus": "fineweb2", "text": s.strip(), "doc": doc,
                                 "translation_en": "", "translation_ru": "", "contributor": "",
                                 "url": str(row.get("url", "")), "licence": "ODC-By 1.0 (FineWeb2); underlying web text: original rights holders",
                                 "citation": "Penedo et al. 2025, FineWeb2 (HuggingFaceFW/fineweb-2, config sah_Cyrl)"})
    return pd.DataFrame(rows)


def main():
    tat, fw = load_tatoeba(), load_fineweb()
    print("raw: tatoeba", len(tat), "| fineweb sentences", len(fw), "from", fw.doc.nunique(), "docs")
    df = pd.concat([tat, fw], ignore_index=True)
    df["text"] = df.text.map(lambda s: unicodedata.normalize("NFC", re.sub(r"\s+", " ", s)).strip())
    df = df[df.text.map(clean_ok)]
    df = df[(df.corpus == "tatoeba") | df.text.str.lower().map(lambda s: bool(set(s) & SAKHA_ONLY))]
    # Russian-looking FineWeb sentences: no Sakha letter in most words
    df = df[(df.corpus == "tatoeba") | df.text.map(
        lambda s: sum(bool(set(w.lower()) & SAKHA_ONLY) for w in s.split()) / len(s.split()) >= .2)]
    print("after cleaning:", df.corpus.value_counts().to_dict())

    pear = df.text.str.contains(PEAR)
    print("dropped as Pear-Story-like:", int(pear.sum()))
    df = df[~pear]

    dev = pd.read_csv(SUR / "dev_sakha.csv")
    test = pd.read_csv(SUR / "sakha_test.csv")
    st = list(dev.transcription) + list(test.transcription)
    banned = {norm(s) for s in st}
    sk = [grams(skeleton(s)) for s in st]

    def fuzzy(d):
        g = grams(skeleton(d))
        return max(len(g & x) / min(len(g), len(x)) for x in sk)

    df["overlap"] = df.text.map(fuzzy)
    exact = df.text.map(norm).isin(banned)
    print("dropped as dev/test overlap: exact", int(exact.sum()), "| fuzzy", int((~exact & (df.overlap >= .8)).sum()),
          "| max overlap kept", round(df.overlap[df.overlap < .8].max(), 2))
    df = df[~exact & (df.overlap < .8)]
    df["key"] = df.text.map(norm)
    df = df.drop_duplicates("key")

    rnd = random.Random(0)
    fw = df[df.corpus == "fineweb2"].sample(frac=1, random_state=0)
    fw = fw.groupby("doc", sort=False).head(2).head(FW_SHARE)
    tat = df[df.corpus == "tatoeba"].sample(frac=1, random_state=0).head(TARGET - len(fw))
    print("selected: tatoeba", len(tat), "| fineweb2", len(fw), "from", fw.doc.nunique(), "docs")
    # interleave the two sources in proportion
    a, b = list(tat.index), list(fw.index)
    order, ia, ib = [], 0, 0
    while ia < len(a) or ib < len(b):
        if ib >= len(b) or (ia < len(a) and ia / max(len(a), 1) <= ib / max(len(b), 1)):
            order.append(a[ia]); ia += 1
        else:
            order.append(b[ib]); ib += 1
    sel = df.loc[order].reset_index(drop=True)
    sel["order"] = range(len(sel))
    sel["n_words"] = sel.text.str.split().str.len()
    sel = sel.drop(columns=["key"])
    OUT.parent.mkdir(parents=True, exist_ok=True)
    sel.to_parquet(OUT, index=False)
    print("wrote", OUT, len(sel), "| with English", int((sel.translation_en != "").sum()),
          "| Russian only", int(((sel.translation_en == "") & (sel.translation_ru != "")).sum()),
          "| no translation", int(((sel.translation_en == "") & (sel.translation_ru == "")).sum()))
    print("words per sentence:", sel.n_words.describe().round(1).to_dict())
    for c in ("tatoeba", "fineweb2"):
        print(f"--- sample {c}")
        for t in sel[sel.corpus == c].text.head(8):
            print("  ", t)
    _ = rnd


if __name__ == "__main__":
    main()
