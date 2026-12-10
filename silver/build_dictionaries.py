"""Build headword -> meaning tables for dictionary pretraining (phase 1 of the two-phase training idea).

Only headwords and their definitions are read. Example sentences are never taken: the Formosan example files are
not opened for content (only compared against the test sets), multi-word Even rows are skipped, and everything
after a colon in a Thackston entry (his usage examples) is cut.

Output: data/dictionaries/<lang>/dict.jsonl, one row per sense:
  entry_id, headword (task spelling), headword_orig, stem (when the source or a safe rule gives one), pos,
  gloss_en (None until stage 2 for zh/ru/fr sources), gloss_method, gloss_src, src_lang, source, licence
and data/dictionaries/coverage.json (share of gold / silver stems found as headwords).

Usage (downloads are read, so run isolated):  python -I silver/build_dictionaries.py
"""
import os
import collections as C
import html
import json
import re
import subprocess
import sys
import unicodedata
from pathlib import Path

import pandas as pd

ROOT = Path(os.environ.get("GLOSS_WORK", ".")).resolve()
sys.path.insert(0, str(Path(__file__).resolve().parent))
EXT = ROOT / "data" / "external"
FB = EXT / "FormosanBank" / "Corpora"
OUT = ROOT / "data" / "dictionaries"
ST = ROOT / "ST2027" / "data"


def nfc(s):
    return unicodedata.normalize("NFC", str(s))


def fold(s):
    s = "".join(c for c in unicodedata.normalize("NFD", str(s).lower()) if not unicodedata.combining(c))
    return re.sub(r"[\W_]+", "", s)


# ---------------------------------------------------------------- English definition -> corpus-style gloss
def en_gloss(d):
    """'to carry on the shoulders' -> 'carry.on.shoulders'. Returns (gloss, method)."""
    d = re.sub(r"\([^)]*\)|\[[^\]]*\]", " ", d.lower())
    d = re.sub(r"^\s*(to|a|an|the)\s+", "", d.strip())
    w = [x for x in re.findall(r"[a-z0-9']+", d) if x not in ("a", "an", "the")]
    if not w:
        return None, None
    return ".".join(w), "rule" if len(w) <= 4 else "rule_long"


# ---------------------------------------------------------------- Formosan (FormosanBank XML)
S_RE = re.compile(r'<S id="([^"]+)">(.*?)</S>', re.S)
FORM_RE = re.compile(r'<FORM kindOf="(\w+)"(?: notes="([^"]*)")?>(.*?)</FORM>', re.S)
TR_RE = re.compile(r'<TRANSL xml:lang="(\w+)"((?: \w+="[^"]*")*)>(.*?)</TRANSL>', re.S)
ZH_POS = {"名詞": "n", "動詞": "v", "否定詞": "neg", "疑問詞": "q", "助動詞": "aux", "連接詞": "conj", "代名詞": "pron",
          "限定詞": "det", "形容詞": "adj", "副詞": "adv", "數詞": "num", "事證情態詞": "evid"}
SRC_LANG = {"eng": "en", "zho": "zh", "fra": "fr"}


def ami_spell(w):
    """Standard Amis spelling -> the NTU spelling of the task data (u for o, ' for ^, lowercase)."""
    return nfc(w).lower().replace("o", "u").replace("^", "'").replace("’", "'").strip()


def tsu_spell(w):
    return nfc(w).lower().replace("’", "'").replace("^", "'").strip()


def formosan(path, source, licence, spell, want=("eng", "zho", "fra")):
    rows = []
    txt = path.read_text(encoding="utf-8")
    for sid, body in S_RE.findall(txt):
        forms = {k: (html.unescape(n or ""), html.unescape(t)) for k, n, t in FORM_RE.findall(body)}
        if "standard" not in forms and "original" not in forms:
            continue
        notes = forms.get("original", ("", ""))[0]
        orig = (forms.get("standard") or forms["original"])[1].strip()
        m = re.search(r"Stem: ([^|]+)", notes)
        stem = spell(m.group(1)) if m else None
        k = 0
        for lang, attrs, t in TR_RE.findall(body):
            if lang not in want:
                continue
            t = html.unescape(t).strip()
            tn = dict(re.findall(r'(\w+)="([^"]*)"', attrs)).get("notes", "")
            pos = ";".join(dict.fromkeys(ZH_POS[p.strip()] for p in tn.split(";") if p.strip() in ZH_POS)) or None
            for sense in (re.split(r"\s+\*\s+|;\s*", t) if lang == "eng" else [t]):
                sense = sense.strip(" .。")
                if not sense:
                    continue
                g, meth = en_gloss(sense) if lang == "eng" else (None, None)
                if lang == "eng" and not g:
                    continue
                k += 1
                rows.append(dict(entry_id=f"{source}:{sid}:{k}", headword=spell(orig), headword_orig=orig, stem=stem,
                                 pos=pos, gloss_en=g, gloss_method=meth, gloss_src=sense, src_lang=SRC_LANG[lang],
                                 source=source, licence=licence))
    return rows


def example_forms(path):
    return [html.unescape(t) for _, body in S_RE.findall(path.read_text(encoding="utf-8"))
            for k, _, t in FORM_RE.findall(body)]


# ---------------------------------------------------------------- Even (Kanyukova / reverse dictionary / cards)
def even_rows():
    from even_build_selected import convert
    d = pd.read_parquet(EXT / "even" / "rus_corpus" / "train.parquet")
    names = {0: "educational_cards", 1: "kanyukova_dictionary", 2: "reverse_dictionary", 3: "sharina_phrasebook"}
    rows, skipped = [], C.Counter()
    for i, r in enumerate(d.itertuples(index=False)):
        ev, ru = nfc(r.even).strip(), nfc(r.russian).strip()
        src = names[int(r.source)]
        if len(ev.split()) != 1 or re.search(r"[.?!,;:]", ev) or not ru:
            skipped[src + ": not a single word (phrase or example)"] += 1
            continue
        low = ev.lower()
        if not re.fullmatch(r"[а-яёөӫӈңҥһԓҕүӣӯɵ\-]+", low):
            skipped[src + ": non-Even characters"] += 1
            continue
        stem = None
        parts = low.split("-")
        if src == "kanyukova_dictionary" and len(parts) >= 2:        # бул-ра-н: stem, NFUT, 3SG
            stem, pos = parts[0], "v"
        else:
            m = re.fullmatch(r"(.{2,})[дт](?:ай|эй|ой|өй)", low)        # infinitive (purposive) citation form
            stem, pos = (m.group(1), "v") if m else (None, None)
        head = convert(low)
        if not head:
            continue
        rows.append(dict(entry_id=f"even_rus_corpus:{i}", headword=head, headword_orig=ev,
                         stem=convert(stem) if stem else None, pos=pos, gloss_en=None, gloss_method=None,
                         gloss_src=ru, src_lang="ru", source="even_rus_corpus/" + src, licence="CC BY-NC 4.0"))
    return rows, skipped


# ---------------------------------------------------------------- Mukri (Thackston's Sorani vocabulary)
TH_PDF = EXT / "thackston_sorani" / "Thackston_2006.pdf"
TH_FIRST, TH_LAST = 171, 250
ARAB = re.compile(r"[؀-ۿݐ-ݿﭐ-﷿ﹰ-﻿‌-‏‪-‮]")
TH_MAP = [("ch", "č"), ("sh", "š"), ("zh", "ž"), ("kh", "x"), ("gh", "ġ"), ("ḥ", "ħ"), ("‘", "ʕ"), ("`", "ʕ"),
          ("’", ""), ("'", "")]
TH_V = {"a": "e", "á": "e", "à": "e", "â": "ā", "e": "ē", "é": "ē", "è": "ē", "ê": "ē", "i": "i", "í": "i", "ì": "i",
        "î": "ī", "o": "o", "ó": "o", "u": "u", "ú": "u", "û": "ū"}


def th_spell(w):
    """Thackston's Latin -> the task's Mukri spelling (a -> e, â -> ā, e -> ē, î -> ī, û -> ū, ch -> č ...)."""
    w = nfc(w).lower()
    for a, b in TH_MAP:
        w = w.replace(a, b)
    return "".join(TH_V.get(c, c) for c in w)


def th_columns():
    """Entries of the vocabulary, column by column, from the PDF text layer (word boxes)."""
    entries = []
    for p in range(TH_FIRST, TH_LAST + 1):
        x = subprocess.run(["pdftotext", "-f", str(p), "-l", str(p), "-bbox", str(TH_PDF), "-"],
                           capture_output=True, text=True).stdout
        words = [(float(a), float(b), html.unescape(t)) for a, b, t in
                 re.findall(r'<word xMin="([\d.]+)" yMin="([\d.]+)"[^>]*>(.*?)</word>', x)]
        words = [w for w in words if 90 < w[1] < 720                         # drop running head and page number
                 and w[2] not in ("SORANI", "KURDISH", "VOCABULARY") and not re.fullmatch(r"\d{3}", w[2])]
        if not words:
            continue
        hist = C.Counter(int(w[0]) for w in words)
        split = min(range(270, 345), key=lambda v: (sum(hist[u] for u in range(v - 12, v + 1)), abs(v - 306)))
        for col in ([w for w in words if w[0] < split - 6], [w for w in words if w[0] >= split - 6]):
            if not col:
                continue
            lines = C.defaultdict(list)
            for xm, ym, t in col:
                lines[round(ym / 4)].append((xm, t))
            keys = sorted(lines)
            merged = []                                                       # baseline jitter: join close rows
            for k in keys:
                if merged and k - merged[-1][0] <= 1:
                    merged[-1][1].extend(lines[k])
                else:
                    merged.append([k, list(lines[k])])
            left = min(xm for _, ws in merged for xm, _ in ws)
            for _, ws in merged:
                ws.sort()
                text = th_strip_arabic(" ".join(t for _, t in ws))
                if ws[0][0] - left < 5 or not entries:
                    entries.append(text)
                else:
                    entries[-1] += (" " if not entries[-1].endswith("-") else "") + text
    return entries


TH_SMALL = {"a", "an", "to", "of", "in", "on", "at", "by", "or", "be", "is", "it", "as", "up", "no", "so", "go",
            "do", "he", "me", "my", "we", "us", "i", "if", "=", "~", "ba", "be~", "ba~", "la", "i.e."}
AR = "\u27e6A\u27e7"


def th_strip_arabic(line):
    """Replace Arabic-script words, and the stray glyphs the PDF font leaves next to them, by one marker."""
    toks = [AR if ARAB.search(t) else t for t in line.split()]
    out = []
    for i, t in enumerate(toks):
        if t == AR:
            if not out or out[-1] != AR:
                out.append(AR)
            continue
        near = AR in toks[max(0, i - 2):i + 3]
        junk = (len(t) <= 2 and t.lower() not in TH_SMALL and not re.fullmatch(r"[a-zâêîû]{2}[,;]?", t)
                and not re.fullmatch(r"\w[,;.:]", t)) or not re.search(r"[\w~=…]", t)
        if near and junk and not re.fullmatch(r"[;,:.()]+", t):
            continue
        out.append(t)
    return " ".join(out)


TH_POS = r"(?:v\.t\.|v\.i\.|v\.p\.|adj\.|pron\.|imprs\.|pl\.|sing\.)"


def th_clean_def(d):
    d = d.replace(AR, " ")
    d = re.split(r":", d)[0]                                                  # usage examples follow a colon
    d = re.sub(r"\([^)]*\)", " ", d)
    return re.sub(r"\s+", " ", d).strip(" ,;.=/")


def mukri_rows():
    rows, bad = [], 0
    for n, e in enumerate(th_columns()):
        e = nfc(e).replace("ﬁ", "fi").replace("ﬂ", "fl").replace("ﬀ", "ff")
        e = re.sub(r"(\w)- (?=[a-zâêîûřł])", r"\1", e)                       # line-break hyphenation
        m = re.match(r"^(-?[A-Za-zÀ-ɏḥḤřłŘŁ’‘'|…\-]+(?:\d)?(?:,? [A-Za-zÀ-ɏḥřł’‘'\-]+)?)\s+(?=.*)", e)
        if not m or not (AR in e[:80]):
            bad += 1
            continue
        first_ar = e.index(AR)
        head_raw = e[:first_ar].strip(" ,")
        if not head_raw or len(head_raw.split()) > 3 or re.search(r"[.:;()]", head_raw):
            bad += 1
            continue
        base = re.sub(r"\d$", "", head_raw.split(",")[0].strip())
        tilde_base = base.split("|")[0].replace("…", "").strip()
        base = base.replace("|", "")
        k = 0
        for piece in e[first_ar:].split(";"):
            piece = piece.strip()
            sub = re.match(r"^((?:[a-zâêîûřłḥ]+)?~[^\s]*)\s+(.*)$", piece.replace(AR, " ").strip())
            if sub:
                head, body = sub.group(1).replace("~", tilde_base), sub.group(2)
            else:
                head, body = base, piece
            body = re.sub(r"\s+", " ", body.replace(AR, " ")).strip()
            pres = re.match(r"^\s*([a-zâêîûřłḥ’‘']+)-\s+", body)             # present stem of a verb: 'gaz- v.t.'
            if pres:
                body = body[pres.end():]
            pm = re.match(rf"^\s*({TH_POS}(?:\s*{TH_POS})*)\s*", body)
            pos = pm.group(1) if pm else None
            if pm:
                body = body[pm.end():]
            d = th_clean_def(body)
            if not d or d.startswith("see ") or re.match(r"^[a-zâêîû]+$", d) and "=" in piece:
                continue
            for sense in d.split(","):
                sense = re.sub(r"(?<=[a-z])-(?=[a-z])", "", sense)            # hyphenation inside a line
                sense = re.sub(r"\bs\.(th|o)\.", " ", sense)
                if re.search(r"[~=…|]|\bv\.[tip]\b|\bvar\.|\bdial\.", sense) or \
                        any(len(t) == 1 and t not in "aI" for t in re.findall(r"[^\W\d]+", sense)):
                    continue
                g, meth = en_gloss(sense)
                if not g or len(g) > 60:
                    continue
                head_c = re.sub(r"^-|-$", "", head).replace("-", "")
                forms = [(th_spell(head_c), None, g)]
                if pos and pos.startswith("v") and not sub:
                    inf = th_spell(head_c)
                    past = re.sub(r"(in|n)$", "", inf)                      # past stem = infinitive minus -(i)n
                    if past != inf and len(past) > 1:
                        forms.append((inf, past, g + ".PST"))
                    if pres:
                        forms.append((inf, th_spell(pres.group(1)), g + ".PRS"))
                for hw, stem, gg in forms:
                    k += 1
                    rows.append(dict(entry_id=f"thackston:{n}:{k}", headword=stem or hw, headword_orig=head, stem=None,
                                     citation=hw if stem else None, pos=pos, gloss_en=gg, gloss_method=meth,
                                     gloss_src=sense.strip(), src_lang="en", source="thackston_2006_vocabulary",
                                     licence="not stated (free PDF from the author; training use only)"))
    return rows, bad


# ---------------------------------------------------------------- test check, coverage
def test_keys():
    t = pd.concat([pd.read_csv(ST / "phase_3" / "new_set" / "new_set_test.csv"),
                   pd.read_csv(ST / "phase_3" / "existing_set" / "existing_set_test.csv")])
    return {lang: {fold(x) for x in g.transcription} for lang, g in t.groupby("language")}


def stems(rows):
    """(form, gloss) of lexical morphemes: gloss starts with a lowercase letter."""
    out = []
    for seg, gl in rows:
        sw, gw = str(seg).split(), str(gl).split()
        if len(sw) != len(gw):
            continue
        for s, g in zip(sw, gw):
            s = re.sub(r"<[^>]*>", "", s)
            sm, gm = re.split(r"[-=~]", s), re.split(r"[-=~]", g)
            if len(sm) != len(gm):
                continue
            for a, b in zip(sm, gm):
                a = nfc(a).lower().strip(".,?!;:_\"“”()…")
                if a and re.match(r"[a-z]", b):
                    out.append((a, re.sub(r"\.(PST|PRS)$", "", b).lower()))
    return out


def loose(lang, w):
    w = "".join(c for c in unicodedata.normalize("NFD", w) if not unicodedata.combining(c))
    w = re.sub(r"['ʔ^’]", "", w)
    if lang == "amis":
        w = w.replace("o", "u")
    if lang == "even":
        w = w.replace("ə", "e").replace("͡", "")
    return w


def coverage(lang, language, rows):
    heads, hl, gl_by = set(), set(), C.defaultdict(set)
    for r in rows:
        for h in (r["headword"], r.get("stem")):
            if h:
                heads.add(h)
                hl.add(loose(lang, h))
                if r["gloss_en"]:
                    gl_by[loose(lang, h)].add(re.sub(r"\.(PST|PRS)$", "", r["gloss_en"]))
    tr = pd.read_json(ROOT / "training" / "build" / "v4" / "train_v4.jsonl", lines=True)
    tr = tr[tr.language == language]
    dev = [f for f in (ST / "phase_2").glob("*/dev_*.csv")] + [ST / "phase_1" / "st_phase_1_dev.csv"]
    dv = pd.concat([pd.read_csv(f) for f in dev])
    dv = dv[dv.language == language]
    sets = {"official_dev": dv, "train_v4_gold": tr[~tr.source.str.startswith("silver")],
            "train_v4_silver": tr[tr.source.str.startswith("silver")]}
    rep = {}
    for name, d in sets.items():
        st = stems(zip(d.segmentation, d.glosses))
        if not st:
            rep[name] = {"rows": len(d), "stem_tokens": 0}
            continue
        types = {a for a, _ in st}
        ex_t = sum(a in heads for a, _ in st)
        lo_t = sum(loose(lang, a) in hl for a, _ in st)
        r = {"rows": len(d), "stem_tokens": len(st), "stem_types": len(types),
             "token_cov_exact": round(ex_t / len(st), 3), "token_cov_loose": round(lo_t / len(st), 3),
             "type_cov_exact": round(sum(a in heads for a in types) / len(types), 3),
             "type_cov_loose": round(sum(loose(lang, a) in hl for a in types) / len(types), 3)}
        if gl_by:
            hit = [(a, b) for a, b in st if loose(lang, a) in gl_by]
            if hit:
                r["gloss_agree_of_matched_with_en"] = round(sum(b in gl_by[loose(lang, a)] for a, b in hit) / len(hit), 3)
                r["matched_with_en_tokens"] = len(hit)
        rep[name] = r
    return rep


def main():
    tk = test_keys()
    report = {}
    amis = []
    amis += formosan(FB / "Virginia_Fey_Dictionary/XML/Amis/Amis_headwords.xml", "fey_1986", "CC BY-NC 3.0",
                     ami_spell, want=("eng",))
    amis += formosan(FB / "ILRDF_Dicts/XML/Amis/Amis_dictionary.xml", "ilrdf_amis", "CC BY-NC 4.0", ami_spell)
    amis += formosan(FB / "Safolu-Amis-Dictionary/XML/Amis/Safolu/amis_safolu_headwords.xml", "safolu",
                     "CC BY-NC-SA 3.0 TW", ami_spell)
    for f in sorted((FB / "Cuerq-Pourrias-Poinsot-Amis-Dictionary/XML/Amis").glob("*_headwords.xml")):
        amis += formosan(f, "cuerq_pourrias_poinsot", "CC BY-NC 4.0", ami_spell)
    tsou = formosan(FB / "ILRDF_Dicts/XML/Tsou/Tsou_dictionary.xml", "ilrdf_tsou", "CC BY-NC 4.0", tsu_spell)
    even, even_skipped = even_rows()
    mukri, mukri_bad = mukri_rows()

    ex = {"amis": [FB / "Virginia_Fey_Dictionary/XML/Amis/Amis.xml", FB / "ILRDF_Dicts/XML/Amis/Amis.xml",
                   FB / "Safolu-Amis-Dictionary/XML/Amis/Safolu/amis_safolu_examples.xml"]
          + sorted((FB / "Cuerq-Pourrias-Poinsot-Amis-Dictionary/XML/Amis").glob("*_examples.xml")),
          "tsou": [FB / "ILRDF_Dicts/XML/Tsou/Tsou.xml"]}
    names = {"amis": "Amis", "tsou": "Tsou", "even": "Even", "mukri": "Mukri Kurdish"}
    for lang, rows in (("amis", amis), ("tsou", tsou), ("even", even), ("mukri", mukri)):
        keys = tk.get(names[lang], set())
        n0 = len(rows)
        rows = [r for r in rows if not re.search(r"[A-Z]{3}", r["headword_orig"])]
        rows = [r for r in rows if r["headword"] and fold(r["headword_orig"]) not in keys
                and fold(r["headword"]) not in keys]
        n_test = n0 - len(rows)
        seen, uniq = set(), []
        for r in rows:                                                       # identical sense repeated in a source
            k = (r["headword"], r["gloss_src"], r["source"])
            if k not in seen:
                seen.add(k)
                uniq.append(r)
        rows = uniq
        (OUT / lang).mkdir(parents=True, exist_ok=True)
        with open(OUT / lang / "dict.jsonl", "w", encoding="utf-8") as f:
            for r in rows:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")
        rep = {"rows": len(rows), "dropped_headword_equals_test_sentence": n_test,
               "headwords": len({r["headword"] for r in rows}),
               "by_source": dict(C.Counter(r["source"] for r in rows)),
               "by_src_lang": dict(C.Counter(r["src_lang"] for r in rows)),
               "with_gloss_en": sum(r["gloss_en"] is not None for r in rows),
               "gloss_method": dict(C.Counter(str(r["gloss_method"]) for r in rows)),
               "coverage": coverage(lang, names[lang], rows)}
        if lang in ex:
            forms = [x for p in ex[lang] for x in example_forms(p)]
            rep["example_sentences_matching_test (examples are not used)"] = sum(fold(x) in keys for x in forms)
        report[lang] = rep
    report["even"]["skipped"] = dict(even_skipped)
    report["mukri"]["unparsed_entries"] = mukri_bad
    (OUT / "coverage.json").write_text(json.dumps(report, ensure_ascii=False, indent=1))
    print(json.dumps(report, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
