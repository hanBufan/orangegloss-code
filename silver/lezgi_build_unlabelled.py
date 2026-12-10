"""Build data/unlabelled/lezgi_unlabelled.parquet from the public Lezgi text in data/external/lezgi/.

Sources (downloaded anonymously from Hugging Face on 2026-11-25):
  AlidarAsvarov/lezgi-rus-azer-corpus  parallel/train.csv + test.csv  (Bible, Quran: lez-ru-az; Qusar book: lez-az)
  AlidarAsvarov/lezgi-periodicals      lit_dag.txt (literary magazine), alam.txt (Baku magazine)

Normalisation follows the gold (PolyGloss train `lez` + phase_1 dev): palochka written as U+04CF, punctuation split
off as separate tokens with adjacent punctuation marks glued together (", . » ?» », ..."), case kept, hyphenated
words kept whole. Sentences have 4-20 words (punctuation tokens not counted), are deduplicated, and are dropped if
they repeat or nearly repeat a dev, test or gold-train transcription.

Usage: python -I silver/lezgi_build_unlabelled.py
"""
import os
import re, sys, unicodedata
from collections import Counter
from pathlib import Path

import pandas as pd

ROOT = Path(os.environ.get("GLOSS_WORK", ".")).resolve()
EXT = ROOT / "data" / "external" / "lezgi"
OUT = ROOT / "data" / "unlabelled" / "lezgi_unlabelled.parquet"
G = "lezg1247"

CYR = "а-яёА-ЯЁ"
PAL = "\u04c0"  # the uppercase palochka, which the gold uses in every position
PUNCT = r",.?!:;«»\"()…—"
LICENCE = {
    "bible": "HF tag mit (uploader's); Lezgi Bible text parsed from bible.com, translator's rights not addressed",
    "quran": "HF tag mit (uploader's); parsed from quranacademy.org, translator's rights not addressed",
    "qusar": "HF tag mit (uploader's); from S. Kerimova, 'Qusar, qusarılar' (book), author's rights not addressed",
    "lit_dag": "HF tag mit (uploader's); scraped from litdag.ru, the magazine's rights not addressed",
    "alam": "HF tag mit (uploader's); scraped from alamjurnal.com, the magazine's rights not addressed",
}
CITE = {
    "bible": "Asvarov & Grabovoy 2024, arXiv:2410.05472 (AlidarAsvarov/lezgi-rus-azer-corpus)",
    "quran": "Asvarov & Grabovoy 2024, arXiv:2410.05472 (AlidarAsvarov/lezgi-rus-azer-corpus)",
    "qusar": "Asvarov & Grabovoy 2024, arXiv:2410.05472 (AlidarAsvarov/lezgi-rus-azer-corpus)",
    "lit_dag": "AlidarAsvarov/lezgi-periodicals (Hugging Face), split lit_dag",
    "alam": "AlidarAsvarov/lezgi-periodicals (Hugging Face), split alam",
}


def normalise(s):
    s = unicodedata.normalize("NFC", str(s)).replace("́", "").replace("\xa0", " ").replace("­", "")
    # palochka written as Latin I / l, digit 1, | or Cyrillic І after a consonant that takes it
    s = re.sub(r"(?<=[кптцчКПТЦЧ])[Il1|\u0406\u04c0\u04cf]", PAL, s)
    s = s.replace("\u04cf", PAL)
    s = s.replace("“", "«").replace("”", "»").replace("„", "«").replace("–", "—").replace("...", "…")
    s = re.sub(rf"\s*([{PUNCT}]+)\s*", r" \1 ", s)       # split punctuation runs off the words
    s = re.sub(r"(?<!\S)-(?!\S)", "—", s)                    # a free-standing hyphen is a dash
    s = s.replace("…", "...")
    return re.sub(r"\s+", " ", s).strip()


def split_sentences(par):
    par = re.sub(r"\s+", " ", str(par)).strip()
    return [x.strip() for x in re.split(r"(?<=[.?!…])[»\"”]?\s+(?=[—–\-«\"“]?\s?[А-ЯЁ])", par) if x.strip()]


def key(s):
    return re.sub(r"[\W_]+", "", unicodedata.normalize("NFKC", s).lower())


def words(s):
    return [w for w in s.split() if re.search(r"\w", w)]


def usable(s):
    ws = words(s)
    if not 4 <= len(ws) <= 20:
        return False
    if re.search(rf"[^{CYR}{PAL}{re.escape(PUNCT)}.\s\-]", s):      # Latin, digits, other alphabets, odd symbols
        return False
    if any(len(w) > 22 for w in ws):                                 # words glued together by the scraper
        return False
    if sum(w.isupper() and len(w) > 1 for w in ws) > 1:              # headings in capitals
        return False
    if sum(w[0].isupper() for w in ws[1:]) > 3:                      # verse lines, lists of names
        return False
    if s.split()[-1][-1] not in ".?!»\"":                            # cut-off fragments
        return False
    return True


def main():
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    import teacher_eval as te
    devs, pools = te.load()
    dev, pool = devs["lez"], pools["lez"]
    pool = pool[pool.source != "imtvault"]
    test = pd.read_csv(ROOT / "ST2027" / "data" / "phase_3" / "existing_set" / "existing_set_test.csv")
    test = test[test.glottocode == G]
    gold_vocab = Counter(w.lower() for t in list(pool.transcription) + list(dev.transcription) for w in words(t))

    rows = []
    for f in ("parallel_train.csv", "parallel_test.csv"):
        p = pd.read_csv(EXT / "rus_azer_corpus" / f).fillna("")
        for i, r in enumerate(p.itertuples(index=False)):
            sents = split_sentences(r.lez)
            whole = len(sents) == 1     # a translation is only trusted when the row is a single sentence
            for j, s in enumerate(sents):
                rows.append((r.source, f"{f}:{i}:{j}", s, r.ru if whole else "", r.az if whole else ""))
    for name in ("lit_dag", "alam"):
        text = (EXT / "periodicals" / f"{name}.txt").read_text(encoding="utf8", errors="replace")
        for i, line in enumerate(text.split("\n")):
            if "* * *" in line or "�" in line:
                continue
            for j, s in enumerate(split_sentences(line)):
                rows.append((name, f"{name}.txt:{i}:{j}", s, "", ""))
    df = pd.DataFrame(rows, columns=["source", "ref", "original", "translation_ru", "translation_az"])
    print("raw sentences:", len(df), dict(df.source.value_counts()))

    df["text"] = df.original.map(normalise)
    df["text"] = df.text.str.replace(r"^— ", "", regex=True)      # dialogue dash at the start of a line
    df = df[df.text.map(usable)].copy()
    df["key"] = df.text.map(key)
    df = df.drop_duplicates("key")
    print("after filters and dedup:", len(df), dict(df.source.value_counts()))

    # overlap with held-out and gold sentences: exact (normalised) and fuzzy (word-set Jaccard >= 0.6)
    held = {"dev": dev.transcription, "test": test.transcription, "train": pool.transcription}
    banned = {key(t) for ts in held.values() for t in ts}
    hsets = [set(w.lower() for w in words(normalise(t))) for ts in held.values() for t in ts]
    hsets = [h for h in hsets if len(h) >= 3]
    inv = {}
    for n, h in enumerate(hsets):
        for w in h:
            inv.setdefault(w, []).append(n)

    def fuzzy(s):
        ws = set(w.lower() for w in words(s))
        c = Counter(n for w in ws for n in inv.get(w, ()))
        return any(k / len(ws | hsets[n]) >= 0.6 for n, k in c.items())

    ex = df.key.isin(banned)
    fz = df.text.map(fuzzy)
    print("dropped for overlap with dev/test/train: exact", int(ex.sum()), "fuzzy", int((fz & ~ex).sum()))
    df = df[~(ex | fz)].copy()

    df["words"] = df.text.map(lambda s: len(words(s)))
    df["gold_cov"] = df.text.map(lambda s: sum(w.lower() in gold_vocab for w in words(s)) / len(words(s)))
    df = df[df.gold_cov >= 0.15].copy()       # also removes non-Lezgi lines (Azerbaijani in Cyrillic, Russian)
    df["has_ru"] = df.translation_ru != ""
    df["has_az"] = df.translation_az != ""
    df["licence"] = df.source.map(LICENCE)
    df["citation"] = df.source.map(CITE)
    df["id"] = ["lez_" + s + "_" + re.sub(r"\W+", "_", r.split(":", 1)[1]) + ("t" if "test" in r else "")
                for s, r in zip(df.source, df.ref)]
    assert df.id.is_unique
    # rank inside each source: closest to the gold first (share of words already seen in gold)
    df = df.sample(frac=1, random_state=0).sort_values(["source", "gold_cov"], ascending=[True, False], kind="stable")
    df["rank_in_source"] = df.groupby("source").cumcount()
    df = df.drop(columns=["key"]).reset_index(drop=True)
    OUT.parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(OUT, index=False)
    print("written", OUT, len(df))
    print(df.groupby("source").agg(n=("id", "size"), words=("words", "mean"), gold_cov=("gold_cov", "mean"),
                                   ru=("has_ru", "sum"), az=("has_az", "sum")).round(2))

    # vocabulary overlap with dev and test (transcriptions only)
    uv = {s: set(w.lower() for t in d.text for w in words(t)) for s, d in df.groupby("source")}
    uv["ALL"] = set().union(*uv.values())
    tv = set(w.lower() for t in pool.transcription for w in words(t))
    for name, h in (("dev", dev), ("test", test)):
        toks = [w.lower() for t in h.transcription for w in words(normalise(t))]
        types = set(toks)
        line = f"{name}: {len(toks)} tokens, {len(types)} types | in gold train: types {len(types & tv) / len(types):.3f} " \
               f"tokens {sum(w in tv for w in toks) / len(toks):.3f}"
        for s, v in uv.items():
            line += f" | {s}: types {len(types & v) / len(types):.3f} tokens {sum(w in v for w in toks) / len(toks):.3f}"
        both = tv | uv["ALL"]
        line += f" | train+ALL: types {len(types & both) / len(types):.3f} tokens {sum(w in both for w in toks) / len(toks):.3f}"
        print(line)


if __name__ == "__main__":
    main()
