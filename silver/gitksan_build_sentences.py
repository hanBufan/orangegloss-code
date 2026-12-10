"""Consolidated sentence-level Gitksan data from what is on disk (no new downloads).

Tiers:
  gold_st      PolyGloss train, source sigmorphon_st (task conventions, used as is)
  gold_dev     shared-task phase_1 dev (for final training only, not for dev scoring)
  gold_imtvault_conv  PolyGloss train imtvault rows converted BY RULE to task conventions
                      (tabs, "=", brackets, lost small-caps labels). Conversion not linguist-checked.
  silver_phrase  Claude-annotated phrase-book items of >=2 words, without QC flags (accuracy unmeasured)
Not used: GlossLM gitx1241 rows. Their sigmorphon_st part holds the dev AND test sentences with glosses.
The test file is read only for its transcriptions (overlap check).

Usage: python -I silver/gitksan_build_sentences.py
Output: data/silver/gitksan/gitksan_sentences.jsonl, gitksan_sentences_dropped.jsonl
"""
import os
import json, re, unicodedata
from pathlib import Path
import pandas as pd

ROOT = Path(os.environ.get("GLOSS_WORK", ".")).resolve()
OUT = ROOT / "data" / "silver" / "gitksan"
APOS = str.maketrans({"‘": "'", "’": "'", "`": "'", "ʼ": "'", "–": "-", "̱": "̲"})


def fold(s):
    s = unicodedata.normalize("NFD", str(s).lower())
    return re.sub(r"[^a-z0-9]+", "", "".join(c for c in s if not unicodedata.combining(c)))


def grams(s, m=3):
    return {s[i:i + m] for i in range(len(s) - m + 1)}


# ids (suffix) not converted, with the reason
DROP_SUFFIX = {"fa8e20e66e", "b41dd3", "20a73e", "24d2df", "83a039", "c498ef", "d884ed994d", "a02175"}   # last: translation subject does not match
STEM = {"hasag": "hasak̲", "hasag̲": "hasak̲", "ha'niigood": "ha'niigoot", "gub": "gup", "gupd": "gupt",
        "yugw": "yukw", "algal": "alg̲al", "bag": "bak̲", "bag̲": "bak̲"}
PREP = {"a", "e"}


def label(m, g, first):
    """Task label for morpheme m with source gloss g; None = cannot be resolved."""
    b = g.strip(".,").strip()
    lc = m.lower()
    if lc in ("hl",):
        return "CN"
    if lc == "s" and not first:
        return "PN"
    if lc == "t" and not first:
        if b in ("3", "3.II", "3.I", "1", ""):
            return "PN" if b == "" else "3.II"          # 3.I after a particle is fixed by the caller
        return "PN" if b in ("CN", "PN") else b
    if lc in ("'y", "i'y", "a'y"):
        return "1SG.II"
    if lc == "n" and not first and b.startswith("2SG"):
        return "2SG.II"
    if lc == "diit":
        return "3PL.II"
    if lc == "'nii'y":
        return "1SG.III"
    if lc == "'nit":
        return "3.III"
    fixed = {"yukw": "IPFV", "yugw": "IPFV", "dim": "PROSP", "nee": "NEG", "dii": "FOC", "ji": "IRR", "ap": "VER",
             "'nim": "DES", "imaa": "EPIS", "gi": "PR.EVID", "an": "AX"}
    if lc in fixed and (b.isupper() or b.lower() in ("verum", "want", "eat", "who", "")):
        return fixed[lc] if not (lc == "ji" and b == "PREP") else "IRR"
    if b == "3" or b == "":
        return None
    return b


def clean(x):
    x = unicodedata.normalize("NFD", str(x)).translate(APOS).replace("\t", " ").replace("_", "")
    x = re.sub(r"\(#[^()]*\)|\(\s*\)", " ", x)             # optional-but-infelicitous material
    x = re.sub(r"[\[\]()#]", "", x)
    return re.sub(r"\s+", " ", x).strip()


def convert(r):
    if r.id[-10:] in DROP_SUFFIX or r.id[-6:] in DROP_SUFFIX:
        return None, "listed"
    seg = clean(r.segmentation if isinstance(r.segmentation, str) else r.transcription)
    gl = clean(r.glosses)
    gl = re.sub(r"(\w)\s+\.(?=\s|$)", r"\1", gl)            # "3 ." / "1SG ."
    gl = re.sub(r"(?<!\S)([\w'.]+?)[.,]?=(?=\s|$)", r"\1=PN", gl)  # "eat-TR-3.= Mary": label lost
    gl = re.sub(r"=(?=\s|$)", "=PN", gl)
    sw = [w for w in re.sub(r"([.,?])(?=\s|$)", "", seg).split() if w not in ".,?"]
    gw = [w.rstrip(".,") for w in gl.split() if w not in ".,?_"]
    if len(sw) != len(gw):
        return None, f"word_count {len(sw)}/{len(gw)}"
    S, G = [], []
    for s, g in zip(sw, gw):
        sm, gm = re.split(r"[-=]", s), re.split(r"[-=]", g)
        if len(sm) != len(gm):
            return None, f"morphemes {s} / {g}"
        out = [label(m, x, i == 0) for i, (m, x) in enumerate(zip(sm, gm))]
        if any(o in (None, "") for o in out):
            return None, f"label {s} / {g}"
        if sm[0].lower() in ("dii", "ji", "dim", "nee") and sm[-1] == "t" and out[-1] == "3.II":
            out[-1] = "3.I"                                  # preverbal clitic t
        sm2 = [{"i'y": "'y", "a'y": "'y"}.get(m.lower(), m) for m in sm]
        name = any(c.isupper() for c in sm2[0][:1]) and out[0] == sm[0]
        sm2[0] = sm2[0] if name else STEM.get(sm2[0].lower(), sm2[0].lower())
        S.append("-".join(sm2)); G.append("-".join(o.lower() if o[0].isupper() and not o.isupper() and not name and not re.search(r"[A-Z]{2}|\d", o) else o for o in out))
    tr = re.sub(r"(?<=\w)-(?=\w)", "", clean(r.transcription)).replace("=", "")
    tr = re.sub(r"\s*([.,?])(?=\s|$)", r" \1", tr)
    en = re.split(r"['’]?\s*\((?:: \d|Lit|adapted|Clarisa)", r.translation)[0]
    en = re.sub(r"(?<=[.!?])\s*['’].*$", "", en).strip(" '’").split(" / ")[0]
    return {"transcription": unicodedata.normalize("NFC", re.sub(r"\s+", " ", tr).strip()), "segmentation": " ".join(S),
            "glosses": " ".join(G), "translation": en}, ""


def main():
    P = pd.read_parquet(ROOT / "hf_data/polygloss-corpus/data/train-00000-of-00001.parquet")
    P = P[P.glottocode == "gitx1241"]
    rd = lambda f: (lambda d: d[d.glottocode == "gitx1241"])(pd.read_csv(ROOT / "ST2027/data" / f))
    dev = rd("phase_1/st_phase_1_dev.csv")
    test = [fold(t) for t in rd("phase_3/existing_set/existing_set_test.csv").transcription]
    rows, dropped = [], []

    def add(tier, rid, t, s, g, en, **k):
        rows.append(dict(id=rid, tier=tier, transcription=t, segmentation=s, glosses=g, translation=en,
                         glottocode="gitx1241", **k))
    for r in P[P.source == "sigmorphon_st"].itertuples():
        add("gold_st", r.id, r.transcription, r.segmentation, r.glosses, r.translation)
    for r in dev.itertuples():
        add("gold_dev", r.id, r.transcription, r.segmentation, r.glosses, r.translation)
    for r in P[P.source == "imtvault"].itertuples():
        c, why = convert(r)
        if c:
            add("gold_imtvault_conv", r.id, *c.values(), raw_segmentation=r.segmentation, raw_glosses=r.glosses)
        else:
            dropped.append({"id": r.id, "why": why, "transcription": r.transcription, "glosses": r.glosses})
    for l in open(OUT / "gitksan_silver.jsonl"):
        d = json.loads(l)
        if d["kind"] == "phrase" and len(d["transcription"].split()) > 1 and not d["flags"]:
            add("silver_phrase", d["id"], d["transcription"], d["segmentation"], d["glosses"], d["translation"])
    seen, out = set(), []
    for r in rows:
        k = fold(r["transcription"])
        g = grams(k)
        near = max((len(g & grams(t)) / max(1, min(len(g), len(grams(t)))) for t in test), default=0)
        why = "dup" if k in seen else "exact test overlap" if k in test else \
              "near test overlap %.2f" % near if near >= .8 and r["tier"] != "gold_dev" else ""
        if why:
            dropped.append({"id": r["id"], "why": why, "transcription": r["transcription"]}); continue
        assert len(r["segmentation"].split()) == len(r["glosses"].split()) or r["tier"].startswith("gold_st") or r["tier"] == "gold_dev", r
        seen.add(k); r["max_test_containment"] = round(near, 2); out.append(r)
    with open(OUT / "gitksan_sentences.jsonl", "w") as f:
        for r in out: f.write(json.dumps({k: v for k, v in r.items() if v == v}, ensure_ascii=False) + "\n")
    with open(OUT / "gitksan_sentences_dropped.jsonl", "w") as f:
        for r in dropped: f.write(json.dumps(r, ensure_ascii=False) + "\n")
    d = pd.DataFrame(out); d["w"] = d.segmentation.str.split().str.len(); d["m"] = d.segmentation.str.count(r"[-\s]") + 1
    print(d.groupby("tier").agg(sentences=("id", "size"), words=("w", "sum"), morphemes=("m", "sum"), max_test=("max_test_containment", "max")))
    print(pd.Series([x["why"] for x in dropped]).value_counts().to_string())


main()
