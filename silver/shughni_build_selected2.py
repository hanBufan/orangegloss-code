"""Second Shughni unlabelled selection (surprise track). Run with -I: it reads downloads.

New text, none of it in data/unlabelled/shughni_selected.parquet:
  jf    Jesus Film Project video pages in Shughni (data/external/shughni_jesusfilm/html/, fetched 8 Dec 2026). Only the
        few short videos that carry a Shughni transcript are used. The transcripts are in Shughni Cyrillic and are
        converted to the Latin spelling with shughni_cyr2lat.cyr2lat (checked on the IBT Luke booklet: 95.6% of
        words identical, the misses being quote marks). Subtitle lines are joined and re-split into sentences.
        Jesus Film Project copyright, informational non-commercial use; no derivative rights: training-only.
  wp    Incubator sentences the first pass could not use: a parenthesis in another script (a language's own name in
        Cyrillic or Arabic) is removed, Cyrillic ӡ inside Latin words becomes ʒ, and sentences longer than 20 words
        are split after a full stop followed by a digit or after ';'. Pieces of 3-25 words are kept. The template cap
        of 2 per sentence pattern is applied across both selections, so no further stub sentences come in.
  luke  Luke booklet sentences of 21-40 words that the first pass skipped (over 20 words); those over 30 words are cut
        at ':' or ';'.

Overlap: the same dev/test filter as shughni_build_selected.py (exact after normalising, or 3-gram containment of the
consonant skeleton >= 0.8); the test file is read for that filter only. Sentences already in the first selection
(normalised equality) are dropped too. Order: seeded shuffle, not ranked by any vocabulary.

Usage: python -I silver/shughni_build_selected2.py
Output: data/unlabelled/shughni_selected2.parquet (ids shug2_<source>_<n>), shughni_dropped_overlap2.csv
"""
import glob, html, random, re, sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import shughni_build_selected as B  # noqa: E402
from shughni_cyr2lat import cyr2lat  # noqa: E402

EXT, OUT = B.EXT, B.OUT
JF_LIC = "Jesus Film Project copyright; informational non-commercial use only, no derivative rights granted (jesusfilm.org/copyright): training-only"
JF_CIT = "Jesus Film Project, Shughni video transcripts (Do You Ever Wonder?; Why did Jesus have to die?), https://www.jesusfilm.org/watch/shughni.html, accessed 8 Dec 2026; converted from Cyrillic to Latin by rule"
SPLIT2 = r"(?<=[.!?])\s+(?=[\"«„“]?[A-ZĀĪŪŮÊΔΘǰJČŠƔŽX0-9])|(?<=;)\s+"
OTHER_SCRIPT_PAREN = re.compile(r"\s*\([^()]*[Ѐ-ӿ؀-ۿ][^()]*\)")


def jf_sentences():
    rows, seen = [], set()
    for f in sorted(glob.glob(str(EXT / "shughni_jesusfilm" / "html" / "*.html"))):
        h = Path(f).read_text(encoding="utf-8")
        m = re.search(r'data-testid="watch-subtitle-compact-text"[^>]*>(.*?)</div>', h, re.S)
        if not m:
            continue
        lines = [l.strip() for l in html.unescape(re.sub(r"<[^>]+>", "", m.group(1))).splitlines() if l.strip()]
        text = " ".join(cyr2lat(l) for l in lines)
        if text in seen:                       # the same video listed under two collections
            continue
        seen.add(text)
        doc = Path(f).name.replace("__shughni.html", "").split("__")[-1]
        for s in re.split(r"(?<=[.!?])\s+", text):
            rows.append({"text": s.strip(), "source": "jf", "doc": doc, "revid": None,
                         "licence": JF_LIC, "citation": JF_CIT})
    return rows


def wp_sentences2():
    rows = []
    for r in B.wp_sentences():
        t = OTHER_SCRIPT_PAREN.sub("", r["text"]).replace("ӡ", "ʒ")
        t = re.sub(r"\s*\(https?://[^)]*\)", "", t)     # a bare source link after the sentence
        t = re.sub(r"\s+", " ", t).strip()
        pieces = re.split(SPLIT2, t) if len(t.split()) > 20 else [t]
        for p in pieces:
            rows.append({**r, "text": p.strip()})
    return rows


def luke_long():
    rows = []
    for r in B.luke_sentences():
        n = len(r["text"].split())
        if not 21 <= n <= 40:
            continue
        pieces = re.split(r"(?<=[:;])\s+", r["text"]) if n > 30 else [r["text"]]
        rows += [{**r, "text": p.strip()} for p in pieces]
    return rows


def usable2(s):
    w = s.split()
    if s.count("(") != s.count(")"):          # a piece cut inside a parenthesis
        return False
    return 3 <= len(w) <= 25 and B.usable(" ".join(w[:20]))


def main():
    st = pd.concat([pd.read_csv(EXT / "st2027_surprise" / f) for f in ("dev_shughni.csv", "shughni_test.csv")])
    st = st.transcription.astype(str).tolist()
    banned = {B.norm(s) for s in st}
    sk = [B.grams(B.skeleton(s)) for s in st]
    first = pd.read_parquet(OUT / "shughni_selected.parquet")
    first_keys = set(first.text.map(B.norm))
    used_tkeys = first[first.source == "wp"].text.map(B.tkey).value_counts().to_dict()

    df = pd.DataFrame(jf_sentences() + wp_sentences2() + luke_long())
    print("raw pieces:", df.source.value_counts().to_dict())
    df = df[df.text.map(usable2) & ~df.text.str.contains(r"[Ѐ-ӿ؀-ۿ]")]
    df["key"] = df.text.map(B.norm)
    df = df[~df.key.isin(first_keys)].drop_duplicates("key")
    print("usable, new, unique:", df.source.value_counts().to_dict())
    df["tkey"] = df.text.map(B.tkey)
    wp = df.source == "wp"
    rank = df[wp].groupby("tkey").cumcount() + df[wp].tkey.map(used_tkeys).fillna(0)
    df = df[~wp | df.index.isin(rank[rank < B.TEMPLATE_CAP].index)]
    print("after template cap across both selections:", df.source.value_counts().to_dict())

    def fuzzy(d):
        g = B.grams(B.skeleton(d))
        return max(len(g & x) / min(len(g), len(x)) for x in sk)
    df["overlap"] = df.text.map(fuzzy)
    drop = df.key.isin(banned) | (df.overlap >= .8)
    df[drop].to_csv(OUT / "shughni_dropped_overlap2.csv", index=False)
    print("dropped as dev/test overlap:", df[drop].source.value_counts().to_dict(),
          "| max overlap kept", round(df.overlap[~drop].max(), 2))
    df = df[~drop]

    ids = list(df.index)
    random.Random(1).shuffle(ids)
    df = df.loc[ids].reset_index(drop=True)
    df["order"] = range(len(df))
    df["id"] = [f"shug2_{s}_{i:05d}" for s, i in zip(df.source, df.order)]
    df = df[["id", "order", "text", "source", "doc", "revid", "licence", "citation", "overlap"]]
    df.to_parquet(OUT / "shughni_selected2.parquet", index=False)
    print("selected:", len(df), df.source.value_counts().to_dict())


if __name__ == "__main__":
    main()
