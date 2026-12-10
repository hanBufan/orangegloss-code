"""Shughni Cyrillic -> Latin (shared-task spelling) by a rule table, with a check on the IBT Luke booklet.

The Luke booklet (data/external/shughni_ibt_luke/) prints the same text in a Latin and a Cyrillic column. The Cyrillic
column uses a legacy 8-bit font (TTFNewPamCyr): plain letters sit at their cp1251 positions, the Shughni letters at
other codes. LUKE_CYR_FONT maps those codes to the Unicode Cyrillic used by the Jesus Film Project transcripts
(ā δ ẙ ẋ ɣ ϑ w ê ӣ ӯ ҷ қ ғ ҳ ȝ), read off word pairs aligned between the two columns. CYR2LAT then converts that
Cyrillic to Latin. `--check` converts the whole Cyrillic column and reports the share of aligned words whose
conversion equals the Latin column word (lowercased, LUKE_MAP applied, hyphens kept on both sides).

Usage: python -I silver/shughni_cyr2lat.py --check
"""
import os
import difflib, re, subprocess, sys, unicodedata
from collections import Counter
from pathlib import Path

ROOT = Path(os.environ.get("GLOSS_WORK", ".")).resolve()
PDF = ROOT / "data" / "external" / "shughni_ibt_luke" / "sgh_cyrillic_Luke.pdf"

# Luke Cyrillic font codes (as pdftotext returns them, Latin-1 reading) -> Unicode Cyrillic
LUKE_CYR_FONT = {"\x89": "ā", "\x87": "Ā", "\xad": "w", "¬": "W", "\x99": "ẙ", "¿": "ӣ", "¯": "Ӣ", "¢": "ӯ",
                 "³": "δ", "¤": "Δ", "\x9f": "ҷ", "\x8f": "Ҷ", "\x9d": "қ", "\x8d": "Қ", "ÿ": "ê", "\x95": "ϑ",
                 "\x83": "ғ", "±": "Ғ", "´": "ȝ", "\x98": "ҳ", "µ": "ẋ", "²": "ɣ",
                 "\x93": "“", "\x84": "„", "\x96": "–", "\x91": "‘", "\x92": "’", "«": "«", "»": "»"}

CYR2LAT = {"а": "a", "б": "b", "в": "v", "г": "g", "д": "d", "е": "e", "ё": "yo", "ж": "ž", "з": "z", "и": "i",
           "й": "y", "к": "k", "л": "l", "м": "m", "н": "n", "о": "o", "п": "p", "р": "r", "с": "s", "т": "t",
           "у": "u", "ф": "f", "х": "x", "ц": "c", "ч": "č", "ш": "š", "щ": "šč", "ъ": "", "ы": "i", "ь": "",
           "э": "e", "ю": "yu", "я": "ya", "ӣ": "ī", "ӯ": "ū", "ҷ": "ǰ", "қ": "q", "ғ": "ɣ", "ҳ": "h",
           "ā": "ā", "δ": "δ", "ẙ": "ů", "ẋ": "x̌", "ɣ": "ɣ̌", "ϑ": "θ", "θ": "θ", "w": "w", "ê": "ê", "ȝ": "ʒ",
           "ӡ": "ʒ", "ʒ": "ʒ", "і": "i", "ї": "ī", "ў": "ū", "ӹ": "i",
           # combining-mark spellings of the same letters (х̌ г̌ у̊ а̄ т̌ д̌ в̌ з̌ е̂)
           "х̌": "x̌", "г̌": "ɣ̌", "у̊": "ů", "а̄": "ā", "т̌": "θ", "д̌": "δ",
           "в̌": "w", "з̌": "ʒ", "е̂": "ê"}


def cyr2lat(s):
    """Convert Shughni Cyrillic (any mix with Latin letters) to the Latin spelling; case is kept."""
    s = unicodedata.normalize("NFC", s)
    out, i = [], 0
    while i < len(s):
        two = s[i:i + 2]
        if len(two) == 2 and unicodedata.combining(two[1]) and two.lower() in CYR2LAT:
            ch, low, i = two, two.lower(), i + 2
        else:
            ch, low, i = s[i], s[i].lower(), i + 1
        lat = CYR2LAT.get(low)
        if lat is None:
            out.append(ch)
        elif ch != low and lat:
            out.append(lat[0].upper() + lat[1:])
        else:
            out.append(lat)
    return unicodedata.normalize("NFC", "".join(out))


def luke_decode(t):
    """Luke Cyrillic column (pdftotext output) -> Unicode Cyrillic."""
    out = []
    for ch in t:
        if ch in LUKE_CYR_FONT:
            out.append(LUKE_CYR_FONT[ch])
        elif "\x80" <= ch <= "ÿ":
            out.append(ch.encode("latin-1").decode("cp1251", "replace"))
        else:
            out.append(ch)
    return "".join(out)


def _column(x, w):
    return subprocess.run(["pdftotext", "-x", str(x), "-y", "0", "-W", str(w), "-H", "2000", str(PDF), "-"],
                          capture_output=True, text=True, encoding="utf-8").stdout


def check():
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    from shughni_build_selected import LUKE_MAP
    tok = re.compile(r"[^\s\d«»“”„.,;:!?()–’‘\"\[\]]+")
    lat = "\n".join(_column(0, 420).split("\f")[4:])
    cyr = "\n".join(_column(420, 900).split("\f")[4:])
    L = [unicodedata.normalize("NFC", "".join(LUKE_MAP.get(c, c) for c in w)).lower().strip("-") for w in tok.findall(lat)]
    C = [cyr2lat(luke_decode(w)).lower().strip("-") for w in tok.findall(cyr)]
    L = [w for w in L if w]
    C = [w for w in C if w]
    sm = difflib.SequenceMatcher(None, C, L, autojunk=False)
    same = sum(b.size for b in sm.get_matching_blocks())
    diffs = Counter()
    for tag, i1, i2, j1, j2 in sm.get_opcodes():
        if tag == "replace" and i2 - i1 == j2 - j1:
            diffs.update(zip(C[i1:i2], L[j1:j2]))
    print(f"Latin column words {len(L)}, converted Cyrillic words {len(C)}")
    print(f"word-level exact match: {same}/{len(L)} = {same / len(L):.3f} of Latin-column words")
    print("most frequent mismatches (converted, latin):", diffs.most_common(25))
    return same / len(L)


if __name__ == "__main__":
    if "--check" in sys.argv:
        check()
