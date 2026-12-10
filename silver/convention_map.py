"""Rewrite gloss labels of off-convention rows into the official ST2027 conventions.

Two uses:
- gold rows from ODIN / imtvault (PolyGloss train), whose labels follow the source papers;
- Amis and Tsou silver, where the teacher copied ODIN-style labels from its examples (Nom, Obl, R, Irr, ...).

Every mapping below is backed by the official dev sentences (same morpheme form, official label) unless marked
"case only" (the label is merely written in another letter case) or "weak" (one dev attestation).

  convert_gold(row)            -> (dict(transcription, segmentation, glosses, translation) | None, reason)
  map_glosses(lang, seg, gl)   -> gloss line with labels rewritten (segmentation untouched)

Usage as a script prints before/after label statistics:  python silver/convention_map.py
"""
import os
import re
import sys
import unicodedata
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

# labels that only differ by letter case from an official (or dominant silver) label: Nom -> NOM
CASE_OK = {"NOM", "GEN", "OBL", "LOC", "LNK", "NEG", "RED", "REC", "CAU", "CONJ", "HAB", "EXCL", "INCL", "TOP",
           "NCM", "COMP", "REL", "AUX", "FUT", "PFV", "PROG", "EVI", "EXIST", "PART", "DM", "FIL", "ACC", "PL", "SG"}

PERSON = {"1S": "1SG", "2S": "2SG", "3S": "3SG", "1P": "1PL", "2P": "2PL", "3P": "3PL",
          "1Sg": "1SG", "2Sg": "2SG", "3Sg": "3SG", "1Pl": "1PL", "2Pl": "2PL", "3Pl": "3PL"}

# voice labels: the papers use AV/PV/LV (actor/patient/locative voice), NTU uses AF/PF/LF (focus)
VOICE = {"AV": "AF", "NAV": "NAF", "PV": "PF", "LV": "LF", "ACT": "AF", "NACT": "NAF"}

TSU = {**PERSON, **VOICE, "Rl": "REL", "Rel": "REL", "AuX": "AUX", "Aux": "AUX", "Cau": "CAU", "CAUS": "CAU",
       "Perf": "PFV", "IRR": "AUX.FUT", "Irr": "AUX.FUT", "IR": "AUX.FUT"}          # te: AUX.FUT (weak)
TSU_REALIS = {"R", "Rea", "REA"}                                                    # mo AUX.AF, i AUX.NAF in dev
TSU_AF_AUX = {"mo", "mi", "moso", "mio", "moh", "mioh", "mi'o", "mito", "mimia", "mihin'i", "moh", "mo'u"}
TSU_NAF_AUX = {"i", "os", "o", "oh", "os'o", "osi", "oh", "i'o", "oh'u", "ohta", "i'u"}
TSU_ASP = {"cu": "PFV", "c'u": "PFV", "n'a": "PROG", "na'a": "PROG"}                # dev: cu PFV, n'a PROG

AMI = {**PERSON, **VOICE, "Ncm": "NCM", "NMZ": "NMLZ", "Cau": "CAU", "CAUS": "CAU",
       "1s": "1SG", "2s": "2SG", "3s": "3SG", "1p": "1PL", "2p": "2PL", "3p": "3PL", "1PI": "1PL.INCL", "Poss": "POSS"}
EVEN = {"NONFUT": "NFUT", "POS": "POSS"}
TABLE = {"tsu": TSU, "ami": AMI, "even": EVEN}
GC = {"tsou1248": "tsu", "amis1246": "ami", "even1260": "even", "gitx1241": "git"}


def _piece(lang, p, form):
    t = TABLE.get(lang, {})
    if lang == "tsu":
        if p in TSU_REALIS:
            return "AUX.AF" if form in TSU_AF_AUX else "AUX.NAF" if form in TSU_NAF_AUX else "AUX"
        if p == "Asp" and form in TSU_ASP:
            return TSU_ASP[form]
    if p in t:
        return t[p]
    if lang in ("tsu", "ami") and re.fullmatch(r"[A-Z][a-z]{1,4}", p) and p.upper() in CASE_OK:
        return p.upper()                                                            # case only
    return p


def _morph(lang, g, form):
    out = []
    for p in ".".join(_piece(lang, p, form) for p in g.split(".")).split("."):
        if p and (not out or out[-1] != p):
            out.append(p)
    for i in range(len(out) - 1):                         # "1" + "pl" -> "1PL"
        if re.fullmatch(r"[123](st|nd|rd)", out[i]) and out[i + 1].lower() in ("sg", "pl"):   # 1st.pl -> 1PL
            out[i:i + 2] = [out[i][0] + out[i + 1].upper()]
            break
    if "AUX" in out and len(out) > 1:                    # "AF.AUX" / "AUX.AF.AF" -> "AUX.AF"
        out = ["AUX"] + list(dict.fromkeys(p for p in out if p != "AUX"))
    return ".".join(out) if out else g


def map_glosses(lang, seg, gl):
    """Rewrite the labels of a gloss line; morpheme forms from seg condition a few Tsou mappings."""
    if lang not in TABLE:
        return gl
    sw, gw = str(seg).split(), str(gl).split()
    res = []
    for i, g in enumerate(gw):
        gm = re.split(r"([-=~])", g)
        sm = re.split(r"[-=~]", sw[i]) if i < len(sw) and len(sw) == len(gw) else []
        forms = [re.sub(r"[^\w']", "", m.lower()) for m in sm] if len(sm) == (len(gm) + 1) // 2 else [""] * len(gm)
        res.append("".join(x if j % 2 else _morph(lang, x, forms[j // 2]) for j, x in enumerate(gm)))
    return " ".join(res)


# ---- Tsou silver: label consistency ------------------------------------------------------------------------------
# The Tsou teacher drifts between conventions for the same morpheme: os-'o is AUX.NAF-1SG.GEN in the official dev
# rows, but the silver also has AUX.NAF-1SG, AUX.NAF-1st and AUX.NAF-I; ho is CONJ in all 14 dev tokens, the silver has
# "and"/"when" in 12%; mi-'o is AUX.AF-1SG.NOM in dev style, the silver sometimes splits it m-i-'o AF-AUX.NAF-I.
# Dev evidence: i-si / o-si AUX.NAF-3SG.GEN (9), os-'o AUX.NAF-1SG.GEN (2), i-he AUX.NAF-3PL.GEN (2),
# mo-'u AUX.AF-1SG.NOM (1), ho CONJ (14). FUT against AUX.FUT is left alone: the dev rows themselves use both.
TSU_PERS = {"1st": "1SG", "I": "1SG", "2nd": "2SG", "you": "2SG", "3rd": "3SG"}
TSU_BOUND = {"'o", "'u", "ko", "su", "si", "ta", "to", "mu", "he", "hin'i", "mza"}
_BARE = re.compile(r"[123](SG|PL)")
_NAFV = re.compile(r"(^|[-.])(PF|LF|BF|BV|NAF)($|[-.])")
_AFV = re.compile(r"(^|[-.])AF($|[-.])")
_VOICE_END = re.compile(r"^(.*)\.(AF|PF|LF|BF|NAF)$")


def _form(m):
    return re.sub(r"[^\w']", "", m.lower())


def tsu_silver_fix(seg, gl):
    """(segmentation, glosses) -> the same pair with pronoun labels, ho and m-i- auxiliaries made consistent."""
    sw, gw = str(seg).split(), str(gl).split()
    if len(sw) != len(gw):
        return seg, gl
    for i in range(len(sw)):
        sm, gm = re.split(r"([-=])", sw[i]), re.split(r"([-=])", gw[i])
        if len(sm) != len(gm):
            continue
        if len(sm) >= 3 and _form(sm[0]) == "m" and _form(sm[2]) == "i" and gm[0] == "AF" and gm[2] in ("AUX.NAF", "AUX"):
            sm = [sm[0] + sm[2]] + sm[3:]                                   # m-i-'o AF-AUX.NAF-I -> mi-'o AUX.AF-1SG.NOM
            gm = ["AUX.AF"] + gm[3:]
        for j in range(0, len(gm), 2):
            f = _form(sm[j])
            gm[j] = ".".join(TSU_PERS.get(x, x) for x in gm[j].split("."))
            if f == "ho" and gm[j] in ("and", "when"):
                gm[j] = "CONJ"
            if j >= 2 and f in TSU_BOUND and _BARE.fullmatch(gm[j]):
                before = gm[:j:2]
                if any(x.startswith("AUX.NAF") for x in before):
                    gm[j] += ".GEN"
                elif any(x.startswith("AUX.AF") for x in before):
                    gm[j] += ".NOM"
                else:                                                       # te-, ta-, la-: the main verb decides
                    for nxt in gw[i + 1:i + 4]:
                        if _AFV.search(nxt):
                            gm[j] += ".NOM"
                            break
                        if _NAFV.search(nxt):
                            gm[j] += ".GEN"
                            break
        sw[i], gw[i] = "".join(sm), "".join(gm)
    return " ".join(sw), " ".join(gw)


def tsu_voice_table(pairs):
    """pairs: iterable of (segmentation, glosses). Tsou verb forms carry their voice (the official glosses write go.AF,
    say.PF); the teacher sometimes leaves it off. Returns {(form, bare gloss): voiced gloss} for unsegmented words
    whose voiced gloss is clearly the usual one: at least 5 tokens, 1.5 times the bare count, one voice in 80%."""
    import collections as C
    c = C.defaultdict(C.Counter)
    for seg, gl in pairs:
        sw, gw = str(seg).split(), str(gl).split()
        if len(sw) != len(gw):
            continue
        for s, g in zip(sw, gw):
            if not re.search(r"[-=]", s) and not re.search(r"[-=]", g):
                c[_form(s)][g] += 1
    table = {}
    for f, d in c.items():
        by = C.defaultdict(C.Counter)
        for g, n in d.items():
            m = _VOICE_END.match(g)
            if m:
                by[m.group(1)][g] += n
        for base, v in by.items():
            bare, tot = d.get(base, 0), sum(v.values())
            top, n = v.most_common(1)[0]
            if bare and tot >= 5 and tot >= 1.5 * bare and n >= 0.8 * tot:
                table[(f, base)] = top
    return table


def tsu_apply_voice(seg, gl, table):
    sw, gw = str(seg).split(), str(gl).split()
    if len(sw) != len(gw):
        return gl
    return " ".join(table.get((_form(s), g), g) for s, g in zip(sw, gw))


_GB = None


def _gitksan():
    """The Gitksan rule converter (gitksan_build_sentences.py). Its file calls main() at import (which rewrites its outputs), so the
    source is loaded without that last line."""
    global _GB
    if _GB is None:
        import types
        f = Path(__file__).resolve().parent / "gitksan_build_sentences.py"
        src = re.sub(r"\nmain\(\)\s*$", "\n", f.read_text())
        _GB = types.ModuleType("gitksan_build_sentences_noexec")
        _GB.__file__ = str(f)
        exec(compile(src, str(f), "exec"), _GB.__dict__)
    return _GB


def _tidy(x):
    x = unicodedata.normalize("NFC", str(x)).replace("\t", " ")
    x = re.sub(r"[\[\]()]", " ", x)
    return re.sub(r"\s+", " ", x).strip()


def _attach_punct(line):
    """ODIN writes sentence punctuation as its own token; the official data attaches it to the word before."""
    out = []
    for w in line.split():
        if re.fullmatch(r"[.,?!;:]+", w) and out:
            out[-1] += w
        elif not re.fullmatch(r"[.,?!;:]+", w):
            out.append(w)
    return " ".join(out)


def convert_gold(r):
    """r: row with id, source, glottocode, transcription, segmentation, glosses, translation."""
    lang = GC.get(r.glottocode)
    if lang is None:
        return None, "language not converted (script or source too different)"
    if lang == "git":
        return _gitksan().convert(r)
    seg, gl, tr = _tidy(r.segmentation), _tidy(r.glosses), _tidy(r.transcription)
    if seg in ("", "nan"):
        return None, "no segmentation"
    if ":" in gl or "/" in seg:
        return None, "unparsable source notation"
    seg, tr = _attach_punct(seg), _attach_punct(tr)
    gl = " ".join(w for w in gl.split() if not re.fullmatch(r"[.,?!;:]+", w))
    if lang in ("tsu", "ami"):
        seg, tr = seg.lower(), tr.lower()                                           # official transcriptions are lowercase
    sw, gw = seg.split(), gl.split()
    if len(sw) != len(gw) or len(tr.split()) != len(sw):
        return None, f"word_count {len(tr.split())}/{len(sw)}/{len(gw)}"
    for s, g in zip(sw, gw):
        if len(re.split(r"[-=~]", s)) != len(re.split(r"[-=~]", g)):
            return None, f"morphemes {s} / {g}"
    return {"transcription": tr, "segmentation": seg, "glosses": map_glosses(lang, seg, gl),
            "translation": _tidy(r.translation)}, ""


def main():
    import collections as C
    import json
    root = Path(os.environ.get("GLOSS_WORK", ".")).resolve()
    for lang in ("tsu", "ami"):
        rows = [json.loads(x) for x in (root / "data" / "silver" / lang / "annotations.jsonl").read_text().splitlines()]
        rows = [r for r in rows if not r["invalid"]]
        changed, before, after = 0, C.Counter(), C.Counter()
        for r in rows:
            new = map_glosses(lang, r["segmentation"], r["glosses"])
            changed += new != r["glosses"]
            a, b = C.Counter(re.split(r"[\s\-=~.]+", r["glosses"])), C.Counter(re.split(r"[\s\-=~.]+", new))
            before.update(a - b)
            after.update(b - a)
        print(f"{lang} silver: {changed}/{len(rows)} rows changed; labels rewritten:", dict(before.most_common(25)),
              "->", dict(after.most_common(25)))


if __name__ == "__main__":
    main()
