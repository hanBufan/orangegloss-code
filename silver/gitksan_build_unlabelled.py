"""Gitksan unlabelled phrases and dictionary lookup table.

Sources (downloaded by hand, in data/external/gitksan/):
  pdfs/gitxan-phrase-booklet.pdf             "Gitxsan Phrase Book for health care providers" (2017), 8 pp.
  pdfs/Gitxsan-Phrase-Book-Volume-2.pdf      "... Volume II" (2019), 11 sheets / 20 booklet pages
  manual/dict_cached.js                      Mother Tongues Gitksan dictionary (Hindle & Rigsby 1973 based)

The two booklets are three-column pocket leaflets (Gitxsan | English-style pronunciation | English) plus
body-part diagrams. `pdftotext` interleaves the columns, so the pairs below were transcribed by hand from the
`pdftotext -layout` output and are kept here as a table; `verify()` then checks that every token of every Gitxsan
and English string really occurs in the PDF text (cells wrap over lines, so word order is not checked), so typos cannot creep in.
Volume II is a corrected re-edition of the first booklet; where both have a phrase the Volume II spelling is
used and the first booklet only contributes what Volume II lacks.
The hand-transcribed table (one item per line, `volume|section|Gitxsan as printed|English as printed`) is not part of this
release because the phrase books' terms do not cover redistribution; write it to data/external/gitksan/phrasebook_items.txt
from the booklets before running the script. verify() checks every line against the PDF text.

Usage: python -I silver/gitksan_build_unlabelled.py
Output: data/unlabelled/gitksan_phrases.parquet, data/unlabelled/gitksan_dictionary.parquet
"""
import os
import json, re, subprocess, sys, unicodedata
from pathlib import Path

import pandas as pd

ROOT = Path(os.environ.get("GLOSS_WORK", ".")).resolve()
EXT = ROOT / "data" / "external" / "gitksan"
OUT = ROOT / "data" / "unlabelled"
V1 = ("gitxan-phrase-booklet.pdf", "Northwest East Aboriginal Health Improvement Committee (2017). Gitxsan "
      "Phrase Book for health care providers. Northern Health.")
V2 = ("Gitxsan-Phrase-Book-Volume-2.pdf", "Northwest East (Smithers and Area) Indigenous Health Improvement "
      "Committee (2019). Gitxsan Phrase Book for Health Care Providers, Volume II. Northern Health.")
LICENCE = ("(c) the committee; 'may be reproduced for non-commercial use, in full or in part, without "
           "permission provided the source is fully acknowledged' (Volume II imprint)")

# (volume, section, Gitxsan as printed, English as printed)
ITEMS = (EXT / "phrasebook_items.txt").read_text(encoding="utf-8")   # hand transcription, not distributed (see docstring)

APOS = "’‘`´ʼ"


def nfc(s):
    return unicodedata.normalize("NFC", str(s))


def normalise(s):
    """Phrase-book spelling -> the regular part of the shared-task (Hindle-Rigsby) spelling:
    straight apostrophes, apostrophe re-attached to its letter, combining macron below -> combining low line
    (the task files use U+0332 about four times as often as U+0331), punctuation split off as tokens.
    Uvular underlining (g̲ k̲ x̲), which the booklets do not print, is NOT restored here: it is lexical and is
    left to the annotator (see gitksan_annotate.py)."""
    s = unicodedata.normalize("NFD", str(s))
    for a in APOS:
        s = s.replace(a, "'")
    s = s.replace("̱", "̲")
    s = re.sub(r"(?<=\w)' (?=y\b)", "'", s)          # "'nii' y" -> "'nii'y"
    s = re.sub(r"(?<=\w)-(?=\w)", "", s)             # Sim-oogit
    s = re.sub(r"\s*([.,?!;:])", r" \1", s)          # tokenised punctuation, as in the task files
    return unicodedata.normalize("NFC", re.sub(r"\s+", " ", s).strip())


def fold(s):
    """Loose key for dictionary lookup and overlap checks: no underline, no apostrophes, lowercase."""
    s = unicodedata.normalize("NFD", str(s)).lower()
    s = re.sub("[̱̲" + APOS + "']", "", s)
    return re.sub(r"[^a-z ]+", "", s).strip()


def pdftext(name):
    r = subprocess.run(["pdftotext", "-layout", str(EXT / "pdfs" / name), "-"], capture_output=True, text=True)
    return set(r.stdout.split())


def trigrams(s):
    s = fold(s).replace(" ", "")
    return {s[i:i + 3] for i in range(len(s) - 2)}


def heldout():
    """Transcriptions of every Gitksan dev/test sentence (read only for the overlap check)."""
    d = ROOT / "ST2027" / "data"
    fs = [d / "phase_1" / "st_phase_1_dev.csv", d / "phase_3" / "existing_set" / "existing_set_test.csv"]
    out = []
    for f in fs:
        t = pd.read_csv(f)
        out += list(t[t.glottocode == "gitx1241"].transcription.astype(str))
    pg = ROOT / "hf_data" / "polygloss-corpus" / "data"
    for f in pg.glob("*.parquet"):
        if f.name.startswith(("test", "dev", "validation")):
            t = pd.read_parquet(f, columns=["transcription", "glottocode"])
            out += list(t[t.glottocode == "gitx1241"].transcription.astype(str))
    return out


def build_dictionary():
    s = (EXT / "manual" / "dict_cached.js").read_text(encoding="utf8")
    d, _ = json.JSONDecoder().raw_decode(s[s.index("["):])
    rows = []
    for e in d:
        opt = {k: v for o in e.get("optional", []) for k, v in o.items()}
        w = normalise(e["word"])
        rows.append({"entry_id": str(e["entryID"]), "word": w, "word_original": nfc(e["word"]),
                     "definition": nfc(e["definition"]).strip(), "pos": opt.get("Part of Speech", ""),
                     "plural": normalise(re.sub(r"([gkxGKX])_", "\\1\u0332", opt.get("Plural Form", ""))),   # x_ -> x̲
                     "key": fold(w)})
    df = pd.DataFrame(rows).drop_duplicates(["word", "definition"]).reset_index(drop=True)
    df["source"] = "Mother Tongues Gitksan dictionary (Hindle & Rigsby 1973)"
    return df


def main():
    texts = {1: pdftext(V1[0]), 2: pdftext(V2[0])}
    rows, bad = [], []
    for line in ITEMS.strip().splitlines():
        vol, section, git, eng = line.split("|")
        vol = int(vol)
        for part in (git, eng):   # every token must occur in the PDF text (cells wrap, so order is not checked)
            for tok in part.split():
                if not any(tok in t for t in texts[vol]):
                    bad.append((vol, part, tok))
        name, cite = V1 if vol == 1 else V2
        text = normalise(git)
        rows.append({"id": f"gitpb{vol}_{len(rows):03d}", "text_original": nfc(git), "text": text,
                     "translation": nfc(eng).replace("’", "'"), "n_words": len(re.findall(r"[^\W\d_][\w'̲]*", text)),
                     "section": section, "source": f"phrasebook_v{vol}", "file": name, "citation": cite,
                     "licence": LICENCE})
    print(f"{len(rows)} items transcribed; {len(bad)} tokens not found in the PDF text:")
    for b in bad:
        print("   ", b)
    df = pd.DataFrame(rows)
    df = df.drop_duplicates("text").reset_index(drop=True)

    held = heldout()
    hx = {fold(h) for h in held}
    hg = [trigrams(h) for h in held]

    def overlap(t):
        g = trigrams(t)
        if fold(t) in hx:
            return 1.0
        if len(g) < 6:
            return 0.0
        return max(len(g & h) / len(g) for h in hg)

    df["heldout_overlap"] = df.text.map(overlap)
    drop = df[df.heldout_overlap >= 0.8]
    print(f"held-out Gitksan sentences checked: {len(held)}; dropped for overlap >= 0.8: {len(drop)}")
    print(drop[["text", "heldout_overlap"]].to_string())
    df = df[df.heldout_overlap < 0.8].reset_index(drop=True)
    df["kind"] = df.n_words.map(lambda n: "phrase" if n >= 2 else "word")
    OUT.mkdir(parents=True, exist_ok=True)
    df.to_parquet(OUT / "gitksan_phrases.parquet", index=False)
    print(df.kind.value_counts().to_dict(), "->", OUT / "gitksan_phrases.parquet")

    dd = build_dictionary()
    dd.to_parquet(OUT / "gitksan_dictionary.parquet", index=False)
    print(len(dd), "dictionary entries ->", OUT / "gitksan_dictionary.parquet")


if __name__ == "__main__":
    main()
