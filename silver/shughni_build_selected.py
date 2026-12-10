"""Build the Shughni unlabelled selection for silver annotation (surprise track).

Sources (plain text only, no glosses):
  wp   Shughni test Wikipedia on the Wikimedia Incubator (Wp/sgh), all pages fetched through the MediaWiki API on
       8 Dec 2026 into data/external/shughni_wp_incubator/wp_sgh_pages.jsonl. CC BY-SA 4.0. Latin script, close to
       the shared-task spelling. Many pages are template stubs (country, element, capital), so each sentence
       pattern (digits and capitalised words masked) is kept at most TEMPLATE_CAP times.
  luke IBT "Luqo Inǰīl" (Gospel of Luke excerpts, 2001), Latin/Cyrillic parallel PDF in a legacy 8-bit font
       (data/external/shughni_ibt_luke/). CC BY-NC-ND 4.0. Only the Latin column (left half of each page, via
       pdftotext) is used; its font codes are mapped to Unicode below (read off the Latin/Cyrillic columns and the
       Wikipedia spelling of the same words). The orthography is older (á for ā, hyphenated clitics); the teacher
       rewrites it in the shared-task spelling.

Overlap: every sentence equal or near-equal to a dev or test transcription is dropped (exact after normalising,
or 3-gram containment of the consonant skeleton >= 0.8, as in even_build_selected.py). Sentences are not chosen
or ranked by test vocabulary; the order is a seeded shuffle.

Usage: python silver/shughni_build_selected.py
Output: data/unlabelled/shughni_selected.parquet (+ shughni_dropped_overlap.csv)
"""
import os
import json, random, re, subprocess, unicodedata
from collections import Counter
from pathlib import Path

import pandas as pd

ROOT = Path(os.environ.get("GLOSS_WORK", ".")).resolve()
EXT = ROOT / "data" / "external"
OUT = ROOT / "data" / "unlabelled"
CAP = 1500
TEMPLATE_CAP = 2

WP_LIC = "CC BY-SA 4.0"
WP_CIT = "Wikimedia Incubator, Shughni Wikipedia test project (Wp/sgh), https://incubator.wikimedia.org/wiki/Wp/sgh, accessed 8 Dec 2026"
LK_LIC = "CC BY-NC-ND 4.0 (IBT terms of use)"
LK_CIT = "Luqo Inǰīl (Gospel of Luke, excerpts), Shughni, tr. R. H. Dodixudoev, ed. L. R. Dodixudoeva. Moscow: Institute for Bible Translation, 2001. ISBN 5-93943-018-X. https://ibtrussia.org/shugni/bible"

# legacy TTFNewPamir font codes in the Latin column -> Unicode
LUKE_MAP = {"á": "ā", "í": "ī", "ú": "ū", "ù": "ů", "ý": "δ", "³": "ǰ", "¹": "x̌", "\x9a": "š", "è": "č",
            "ð": "ɣ̌", "ï": "ɣ", "þ": "θ", "¾": "ʒ", "\x9c": "ž", "\x8a": "Š", "£": "J̌", "¥": "Δ", "Ð": "Ɣ",
            "Á": "Ā", "Í": "Ī", "\x93": "”", "\x84": "„", "\x96": "–", "\x92": "’", "\x91": "‘", "©": ""}
CYR_MISREAD = set("àäåîòìóñëâõçãöôÿø¿¢µ÷²´ÉÌÕÄÀÒÈÑÅÊÎÏË¬\xad\x89\x99\x9f\x9d\x83\x95é")


def norm(s):
    return re.sub(r"[\W_]+", "", unicodedata.normalize("NFKD", str(s)).lower())


def skeleton(s):
    s = norm(s)
    s = re.sub(r"[aeiouyw]", "", s)
    return re.sub(r"(.)\1+", r"\1", s)


def grams(s, n=3):
    return {s[i:i + n] for i in range(max(len(s) - n + 1, 1))}


def clean_wiki(t):
    t = re.sub(r"<ref[^>]*/>|<ref.*?</ref>", "", t, flags=re.S)
    t = re.sub(r"<!--.*?-->", "", t, flags=re.S)
    for _ in range(5):
        t = re.sub(r"\{\{[^{}]*\}\}", "", t)
    t = re.sub(r"\{\|.*?\|\}", "", t, flags=re.S)
    t = re.sub(r"\[\[(?:File|Image|Category|Fayl|Surat)[^\]]*\]\]", "", t)
    t = re.sub(r"\[\[[^\]|]*\|([^\]]*)\]\]", r"\1", t)
    t = re.sub(r"\[\[([^\]]*)\]\]", r"\1", t)
    t = re.sub(r"\[https?://\S+ ?([^\]]*)\]", r"\1", t)
    t = re.sub(r"'{2,}", "", t)
    return re.sub(r"<[^>]+>", "", t)


SPLIT = r"(?<=[.!?])\s+(?=[\"«„“]?[A-ZĀĪŪŮÊΔΘǰJČŠƔŽX])"
EN = set("the is are was of and in to a as by with for its which by from that people spoken".split())


def wp_sentences():
    rows = []
    for l in (EXT / "shughni_wp_incubator" / "wp_sgh_pages.jsonl").read_text().splitlines():
        p = json.loads(l)
        for line in clean_wiki(p["wikitext"]).splitlines():
            line = line.strip()
            if not line or line[0] in "=|!*#:{}[;":
                continue
            for s in re.split(SPLIT, line):
                rows.append({"text": s.strip(), "source": "wp", "doc": p["title"], "revid": p["revid"],
                             "licence": WP_LIC, "citation": WP_CIT})
    return rows


def luke_sentences():
    pdf = EXT / "shughni_ibt_luke" / "sgh_cyrillic_Luke.pdf"
    txt = subprocess.run(["pdftotext", "-x", "0", "-y", "0", "-W", "420", "-H", "2000", str(pdf), "-"],
                         capture_output=True, text=True, encoding="utf-8").stdout
    pages = txt.split("\f")[4:]          # skip title, imprint and the introduction's first pages
    lines = []
    for pg in pages:
        for line in pg.splitlines():
            toks = line.split()
            if not toks or (len(toks) > 6 and sum(len(t) == 1 for t in toks) / len(toks) > .6):
                lines.append("<BREAK>")  # letter-spaced line: spacing unrecoverable, cut the sentence
                continue
            if re.fullmatch(r"[\d\s:\-–]+", line.strip()):
                continue                 # page numbers and passage headers
            lines.append(line.strip())
    text = " ".join(lines)
    text = re.sub(r"(?<!\S)\d{1,2}(?!\S)", " ", text)  # verse numbers
    text = re.sub(r"-\s+(?=[a-záíúùý³¹è])", "", text)  # hyphenation at line end (approximate)
    rows = []
    for chunk in text.split("<BREAK>"):
        for s in re.split(r"(?<=[.!?;])\s+", chunk):
            s = s.strip()
            if not s or set(s) & CYR_MISREAD:
                continue
            s = "".join(LUKE_MAP.get(ch, ch) for ch in s)
            rows.append({"text": re.sub(r"\s+", " ", s), "source": "luke", "doc": "Luqo Inǰīl 2001",
                         "revid": None, "licence": LK_LIC, "citation": LK_CIT})
    return rows


def tkey(s):
    s = re.sub(r"[\d.,]+", "0", s)
    s = re.sub(r"\([^)]*\)", "()", s)
    return " ".join("X" if w[:1].isupper() else w for w in s.split()[1:])


def usable(s):
    w = s.split()
    if not 3 <= len(w) <= 20:
        return False
    if re.search(r"[\u0400-\u04FF\u0600-\u06FF]", s):        # Cyrillic or Arabic script inside
        return False
    if sum(x.lower().strip(".,") in EN for x in w) >= 2:     # English sentence
        return False
    if re.search(r"https?:|=|\{|\}|\||^\w+:\S", s):
        return False
    if sum(ch.isdigit() for ch in s) > 12:
        return False
    return True


def main():
    st = pd.concat([pd.read_csv(EXT / "st2027_surprise" / f) for f in ("dev_shughni.csv", "shughni_test.csv")])
    st = st.transcription.astype(str).tolist()
    banned = {norm(s) for s in st}
    sk = [grams(skeleton(s)) for s in st]

    df = pd.DataFrame(wp_sentences() + luke_sentences())
    print("raw sentences:", df.source.value_counts().to_dict())
    df = df[df.text.map(usable)]
    df = df.drop_duplicates("text")
    print("3-20 words, clean, unique:", df.source.value_counts().to_dict())
    df["tkey"] = df.text.map(tkey)
    df = df[df.groupby("tkey").cumcount() < TEMPLATE_CAP]
    print("after template cap:", df.source.value_counts().to_dict())

    def fuzzy(d):
        g = grams(skeleton(d))
        return max(len(g & x) / min(len(g), len(x)) for x in sk)
    df["overlap"] = df.text.map(fuzzy)
    drop = df.text.map(norm).isin(banned) | (df.overlap >= .8)
    df[drop].to_csv(OUT / "shughni_dropped_overlap.csv", index=False)
    print("dropped as dev/test overlap per source:", df[drop].source.value_counts().to_dict(),
          "| max overlap kept", round(df.overlap[~drop].max(), 2))
    df = df[~drop]
    df = df.drop_duplicates(subset=None if False else "text")
    df["key"] = df.text.map(norm)
    df = df.drop_duplicates("key")

    ids = list(df.index)
    random.Random(0).shuffle(ids)
    df = df.loc[ids].head(CAP).reset_index(drop=True)
    df["order"] = range(len(df))
    df["id"] = [f"shug_{s}_{i:05d}" for s, i in zip(df.source, df.order)]
    df = df[["id", "order", "text", "source", "doc", "revid", "licence", "citation", "overlap"]]
    df.to_parquet(OUT / "shughni_selected.parquet", index=False)
    print("selected:", len(df), df.source.value_counts().to_dict())


if __name__ == "__main__":
    main()
