"""Build the unlabelled Amis / Tsou sentence table from FormosanBank XML (text only).

- Excludes the NTU Corpus of Formosan Languages (already glossed; source of the shared-task dev/test).
- Drops any sentence whose text matches a shared-task dev or test transcription.
- Also prints which NTU stories the dev/test rows come from, for the record.

Usage: python silver/build_formosan_unlabelled.py
Output: data/unlabelled/formosan_unlabelled.parquet
"""
import os
import re, unicodedata
import xml.etree.ElementTree as ET
from collections import Counter
from pathlib import Path

import pandas as pd

ROOT = Path(os.environ.get("GLOSS_WORK", ".")).resolve()  # work directory (GLOSS_WORK)
DATA = ROOT / "data"
FB = DATA / "external" / "FormosanBank" / "Corpora"
LANG = {"ami": ("Amis", "amis1246"), "tsu": ("Tsou", "tsou1248")}


def norm(s):
    return re.sub(r"[\W_]+", "", unicodedata.normalize("NFKC", str(s)).lower())


def sentences(path):
    root = ET.parse(path).getroot()
    meta = root.attrib
    for s in root.iter("S"):
        forms = {f.get("kindOf"): (f.text or "").strip() for f in s.findall("FORM")}
        tr = {t.get("{http://www.w3.org/XML/1998/namespace}lang"): (t.text or "").strip() for t in s.findall("TRANSL")}
        yield meta, s.get("id"), forms, tr, s.find("W") is not None


def main():
    st = ROOT / "ST2027" / "data"
    held = {}
    for name, f in [("ami_dev", st / "phase_2/amis/dev_amis.csv"), ("tsu_dev", st / "phase_2/tsou/dev_tsou.csv")]:
        held[name] = set(pd.read_csv(f).transcription.map(norm))
    test = pd.read_csv(st / "phase_3/new_set/new_set_test.csv")
    held["ami_test"] = set(test[test.glottocode == "amis1246"].transcription.map(norm))
    held["tsu_test"] = set(test[test.glottocode == "tsou1248"].transcription.map(norm))
    banned = set().union(*held.values())

    print("== NTU stories vs shared-task rows (verbatim matches on the 'original' tier)")
    for code, (name, _) in LANG.items():
        found = Counter()
        for p in sorted((FB / "NTUFormosanCorpus/XML/Stories" / name).glob("*.xml")):
            ns = [norm(f.get("original", "")) for _, _, f, _, _ in sentences(p)]
            d = sum(n in held[f"{code}_dev"] for n in ns)
            t = sum(n in held[f"{code}_test"] for n in ns)
            found["dev"] += d
            found["test"] += t
            print(f"  {p.stem:45} sents={len(ns):4d} dev={d:3d} test={t:3d}")
        print(f"  {name}: matched dev {found['dev']}/{len(held[code+'_dev'])}, test {found['test']}/{len(held[code+'_test'])}")

    rows = []
    for p in sorted(FB.rglob("*.xml")):
        rel = p.relative_to(FB)
        if rel.parts[0] == "NTUFormosanCorpus":
            continue
        root_attr = ET.parse(p).getroot().attrib
        lang = root_attr.get("{http://www.w3.org/XML/1998/namespace}lang")
        if lang not in LANG:
            continue
        for meta, sid, forms, tr, has_words in sentences(p):
            text = forms.get("original") or forms.get("standard") or ""
            if not text:
                continue
            rows.append({
                "lang": lang, "language": LANG[lang][0], "glottocode": LANG[lang][1],
                "dialect": meta.get("dialect", ""), "corpus": rel.parts[0],
                "file": str(rel), "sid": sid, "text": text, "text_standard": forms.get("standard", ""),
                "translation_en": tr.get("eng", ""), "translation_zh": tr.get("zho", ""),
                "licence": meta.get("copyright", ""), "citation": meta.get("citation", ""),
                "has_word_tier": has_words,
            })
    df = pd.DataFrame(rows)
    df["n"] = df.text.map(norm)
    df["words"] = df.text.str.split().str.len()
    print(f"\nraw sentences: {len(df)}")
    hit = df.n.isin(banned)
    print(f"dropped as matching a dev/test transcription: {hit.sum()}")
    df = df[~hit & (df.n != "")].drop_duplicates(["lang", "n"])
    print(f"after dedupe: {len(df)}")
    g = df.groupby(["lang", "corpus"]).agg(sents=("text", "size"), words=("words", "sum"),
                                         multiword=("words", lambda w: (w >= 3).sum()),
                                         with_en=("translation_en", lambda s: (s != "").sum()),
                                         with_zh=("translation_zh", lambda s: (s != "").sum()),
                                         word_tier=("has_word_tier", "sum"),
                                         licence=("licence", lambda s: "|".join(sorted(set(s)))))
    print(g.to_string())
    print(df.groupby(["lang", "dialect"]).size().to_string())
    out = DATA / "unlabelled"
    out.mkdir(parents=True, exist_ok=True)
    df.drop(columns=["n"]).to_parquet(out / "formosan_unlabelled.parquet", index=False)
    print("wrote", out / "formosan_unlabelled.parquet")


if __name__ == "__main__":
    main()
