"""Build data/unlabelled/mukri_mann.parquet from the OCR of Oskar Mann, "Die Mundart der Mukri-Kurden", Teil I (1906).

Input : data/unlabelled/mann_1906_ocr.jsonl (one row per page, written by mann_ocr.py)
Output: data/unlabelled/mukri_mann.parquet, one row per sentence (prose) or verse line, with
        id (mann_<book page>_<n>), book_page, pdf_page, piece, kind, mann (Mann's spelling as OCRed),
        draft (rule-based respelling into the shared task's Mukri spelling), n_words, n_lex_fixed, flags,
        new_types, gain_rank, source, licence, citation
        data/unlabelled/mukri_mann_dropped_overlap.csv (units removed because they equal or nearly equal a
        Mukri test or dev sentence)
Usage : python silver/build_mukri_mann.py [--ocr <jsonl>] [--out <parquet>] [--stats-only]

Units. Prose is joined over line and page breaks (a line-end hyphen is dropped) and cut at . ? ! and, when a
piece is long enough, at ; : and commas. A verse line with its indented continuation lines is one unit; verse
lines of fewer than four words are joined to the next line. Units have 3 to about 14 words (the test sentences
have 2 to 11). Headings, footnotes, page numbers and margin line counters are left out.

Respelling map, Mann 1906 -> task spelling (Mann's key: pp. XXXVI-XLII of the same volume)
  consonants   kh -> x   sh -> š   zh -> ž   gh -> ġ   c -> č   ḥ -> ħ   ʿ (spiritus asper) -> ʕ
               ʾ (spiritus lenis) dropped   ñ -> n   ł kept   b p t j d r z s f q k g l m n w h y kept
               word-initial r -> ř, rr -> ř (Mann does not mark the trilled r elsewhere; the teacher restores it)
               double consonants are written single (ʿabbâs -> ʕebās)
  long vowels  â -> ā   ê -> ē   î -> ī   ô -> o   û -> ū
  short vowels a, ä, a̤ (three shades of short a) -> e   e (shwa, mostly the prefix be-) -> i   i -> i   o -> o
               u -> u
  stress       the acute accent is dropped
  rounding     û/u/ü̂ + ê -> ö (kûêstân -> köstān, sûênd -> sönd, gûê -> gö)
  glides       a͜u, au -> ew;  â/ê/î + û -> āw/ēw/īw;  û + â -> wā;  î/i + long vowel -> y + vowel (kutîân -> kutyān)
               ä͜î, ai -> eī at the end of a word (ezafe, oblique, 3SG: the task writes eweī, qiseī), ey elsewhere;
               âî -> āī at the end of a word, āy elsewhere; ôî -> oī at the end, oy elsewhere
  final i      a word-final short i after a consonant -> ī (the task spelling has no such final i except či; in the
               scan the circumflex of a stressed final î is often lost)
  raised       small raised vowels: ⁱ/ᵉ dropped before a vowel (kⁱêw -> kēw), otherwise i; ᵘ -> u; ᵃ -> e; ʸ dropped
               before a vowel (pʸênj -> pēnj)
  hyphens      dropped, the parts written together (ʿabbâsî-dâ -> ʕebāsīdā), as the task writes clitics
Lexicon check. The scan is coarse (about 1,270 px across the type area) and the OCR cannot tell the stressed
short and long vowel signs apart reliably: most stressed a's come out as ấ whether the print has ấ (long) or ä́
(short), and í / î́, ú / û́, é / ế are confused now and then. So, for a word with an accented vowel:
  - if its literal respelling is not in the vocabulary of the existing Mukri silver plus the official dev
    sentences, but the form with the other length of one accented vowel is, that form is taken;
  - for an OCR ấ the short reading is also taken when both forms are in that vocabulary, the long one is rare
    (under 5 occurrences) and the short one at least five times as frequent (hấr -> her);
  - failing the silver vocabulary, Mann's own text decides: vowels without a stress accent are read well, so a
    form attested there without an accent (därwêsh) settles the reading of an accented one (dấrwêsh).
  - a word still unknown is given one of the changes that Mann's notation cannot show, when that yields a word
    found at least twice in the silver: r -> ř or l -> ł at one place, the i dropped before a final bound -m / -t
    (shúghlim -> šuġlm), final -rt -> -rd (kirt -> kird).
`n_lex_fixed` counts the words changed in any of these ways. The test file is never used for this. The teacher
(annotate_mukri_mann.py) sees Mann's spelling next to the draft and corrects what is left.

Validation. The script prints the share of respelled word forms that also occur in the existing Mukri silver and
the official dev sentences (tokens and types), for the literal map and after the lexicon check, and the same
share with the two known gaps of the map neutralised (r/ř, and the i that Mann writes before a bound -m/-t).
The Mukri test transcriptions are read for two things only: the overlap filter and a coverage count.
"""
import os
import argparse, json, re, sys, unicodedata
from collections import Counter
from pathlib import Path

import pandas as pd
from rapidfuzz import fuzz, process

ROOT = Path(os.environ.get("GLOSS_WORK", ".")).resolve()
DATA = ROOT / "data"
OCR = DATA / "unlabelled" / "mann_1906_ocr.jsonl"
OUT = DATA / "unlabelled" / "mukri_mann.parquet"
SOURCE = "Mann 1906, Die Mundart der Mukri-Kurden, Teil I (archive.org bub_gb_9tFjAAAAMAAJ)"
LICENCE = "public domain (author died 1917; archive.org: Public Domain Mark 1.0); OCR and respelling machine-made"
CITATION = ("Mann, Oskar. 1906. Die Mundart der Mukri-Kurden. Teil I: Grammatische Skizze, Texte in phonetischer "
            "und persischer Umschrift. Kurdisch-persische Forschungen, Abt. IV, Bd. III. Berlin: Georg Reimer.")

CIRC, ACUTE, GRAVE, DIAER, DIAER_BELOW, DOT_BELOW, TILDE, TIE = "̂", "́", "̀", "̈", "̤", "̣", "̃", "͜"
RAISED = {"ⁱ": "i", "ᵉ": "i", "ᵘ": "u", "ᵃ": "e", "ᵒ": "o", "ʸ": "y", "ᵊ": "i"}
ASPER = "ʿʻ‘`"      # spiritus asper and the look-alikes an OCR may give
LENIS = "ʾ’'ʼ"
VOWELS = set("aeiouāēīūö")


def tokens(word):
    """NFD letters with their marks: list of [base, set(marks)]."""
    out = []
    for ch in unicodedata.normalize("NFD", word.lower()):
        if unicodedata.combining(ch) or ch == TIE:
            if out:
                out[-1][1].add(ch)
        else:
            out.append([ch, set()])
    return out


def respell(word, flip=None):
    """Mann's spelling of one word -> task spelling. `flip` = index (among accented vowels) whose length is inverted.
    Returns (spelling, kinds of the accented vowels)."""
    toks = tokens(word)
    seq = []
    n_acc = 0
    kinds = []        # one entry per accented vowel: "ấ" for a stressed â (the sign the OCR over-produces), else "x"
    i = 0
    while i < len(toks):
        b, m = toks[i]
        nxt = toks[i + 1][0] if i + 1 < len(toks) else ""
        if b in "aeiou":
            long = CIRC in m
            if ACUTE in m or GRAVE in m:
                kinds.append("ấ" if (b == "a" and long) else "x")
                if flip == n_acc:
                    long = not long
                n_acc += 1
            if b == "a":
                seq.append("ā" if long else "e")
            elif b == "e":
                seq.append("ē" if long else "i")
            elif b == "i":
                seq.append("ī" if long else "i")
            elif b == "o":
                seq.append("o")
            else:
                seq.append("Ü" if (DIAER in m) else ("ū" if long else "u"))
        elif b in RAISED:
            nb = nxt if nxt in "aeiou" else ""
            if b in "ⁱᵉᵊʸ" and nb:
                pass
            else:
                seq.append(RAISED[b])
        elif b in ASPER:
            seq.append("ʕ")
        elif b in LENIS:
            pass
        elif b == "h" and DOT_BELOW in m:
            seq.append("ħ")
        elif b in "kszg" and nxt == "h" and DOT_BELOW not in toks[i + 1][1]:
            seq.append({"k": "x", "s": "š", "z": "ž", "g": "ġ"}[b])
            i += 1
        elif b == "c":
            seq.append("č")
        elif b == "ł" or (b == "l" and (TILDE in m or "̵" in m or "̴" in m or "̶" in m)):
            seq.append("ł")
        elif b == "ñ" or b == "n":
            seq.append("n")
        elif b.isalpha() or b == "-":
            seq.append(b)             # the hyphen stays until the end so that n-n is not taken for a geminate
        i += 1
    s = "".join(seq)
    s = re.sub(r"[uūÜ]ē", "ö", s).replace("Ü", "ö")
    s = re.sub(r"([āēī])[uū]", r"\1w", s)          # âû -> āw
    s = re.sub(r"e[uū](?![āēīo])", "ew", s)        # a͜u -> ew
    s = re.sub(r"[uū]ā", "wā", s)                  # sûâr -> swār
    s = re.sub(r"(?<=.)[iī]([āēoū])", r"y\1", s)    # kutîân -> kutyān
    s = re.sub(r"^[iī]([āo])", r"y\1", s)
    s = re.sub(r"e[iī]$", "eī", s)
    s = re.sub(r"e[iī](?=.)", "ey", s)
    s = re.sub(r"ā[iī]$", "āī", s)
    s = re.sub(r"ā[iī](?=.)", "āy", s)
    s = re.sub(r"o[iī]$", "oī", s)
    s = re.sub(r"o[iī](?=.)", "oy", s)
    s = re.sub(r"(?<=[^aeiouāēīūö])i$", "ī", s)     # final i after a consonant: the circumflex was lost in the scan
    s = re.sub(r"rr", "ř", s)
    s = re.sub(r"^r", "ř", s)
    s = re.sub(r"([^aeiouāēīūö])\1", r"\1", s)     # geminates written single
    return s.replace("-", ""), kinds


def respell_lex(word, vocab, reliable):
    """Literal respelling, or the variant with one accented vowel of the other length when that is the known word.
    Known = in the silver/dev vocabulary, or, failing that, attested in Mann's own text without a stress accent
    (`reliable`: unaccented vowels are read well, so därwêsh settles the reading of dấrwêsh).
    A stressed ấ is the sign the OCR writes for most stressed a's, long or short, so for it the short reading also
    wins when both forms are known, the long one rare and the short one five times as frequent (hấr -> her)."""
    lit, kinds = respell(word)
    if not lit or not kinds:
        return lit, False
    alts = [(respell(word, k)[0], kinds[k]) for k in range(len(kinds))]
    alts = [(c, kd) for c, kd in alts if c != lit]
    if lit in vocab:
        amb = [c for c, kd in alts if kd == "ấ" and vocab[lit] < 5 and vocab.get(c, 0) >= 5 * vocab[lit]]
        return (max(amb, key=lambda c: vocab[c]), True) if amb else (lit, False)
    cands = [c for c, _ in alts if c in vocab]
    if cands:
        return max(cands, key=lambda c: vocab[c]), True
    amb = [c for c, kd in alts if kd == "ấ" and reliable.get(c, 0) >= 2 * reliable.get(lit, 0) and c in reliable]
    if amb:
        return max(amb, key=lambda c: reliable[c]), True
    if lit in reliable:
        return lit, False
    cands = [c for c, _ in alts if c in reliable]
    if cands:
        return max(cands, key=lambda c: reliable[c]), True
    # the known gaps of Mann's notation against the task spelling: one change, taken when it gives a silver/dev word
    gaps = set()
    for m in re.finditer(r"[rl]", lit):
        gaps.add(lit[:m.start()] + {"r": "ř", "l": "ł"}[m.group()] + lit[m.end():])
    gaps.add(re.sub(r"(?<=[^aeiouāēīūö])i(?=[mt]$)", "", lit))     # shúghlim -> šuġlm
    gaps.add(re.sub(r"rt$", "rd", lit))                             # kirt -> kird (final devoicing written by Mann)
    cands = [c for c in gaps if c != lit and vocab.get(c, 0) >= 2]
    if cands:
        return max(cands, key=lambda c: vocab[c]), True
    return lit, False


# ---------------------------------------------------------------- page parsing

MARK_RE = re.compile(r"\{\d+\}|[¹²³⁴⁵⁶⁷⁸⁹⁰*†]+\)?|\b\d+\)")
CLAUSE_RE = re.compile(r"([.?!;:,])")


def clean_line(line):
    line = line.replace("[?]", "¤").replace("[...]", "§").replace("[arab]", "§")   # kept away from the sentence splitter
    line = MARK_RE.sub(" ", line)
    line = line.replace("¶", " ")
    return re.sub(r"\s+", " ", line).strip()


def parse_pages(path):
    """Yield (pdf_page, book_page, kind, payload) events in reading order: ('h', text), ('prose', [lines]),
    ('verse', [lines]) where a verse line is (text, is_continuation) and None marks a stanza break."""
    recs = {}
    for l in Path(path).read_text().splitlines():
        if l.strip():
            r = json.loads(l)
            recs[r["pdf_page"]] = r
    for p in sorted(recs):
        r = recs[p]
        state, buf = None, []
        for raw in r["text"].splitlines():
            s = raw.strip()
            m = re.match(r"<h>(.*)</h>$", s)
            if m:
                if state in ("prose", "verse") and buf:
                    yield p, r["book_page"], state, buf
                    buf = []
                yield p, r["book_page"], "h", m.group(1).strip()
                continue
            m = re.match(r"<(/?)(prose|verse|fn|page)\b[^>]*>$", s)
            if m:
                if state in ("prose", "verse") and buf:
                    yield p, r["book_page"], state, buf
                buf = []
                state = None if m.group(1) or m.group(2) == "page" else m.group(2)
                continue
            if state == "prose" and s:
                buf.append(s)
            elif state == "verse":
                buf.append(None if not s else (s, raw.lstrip().startswith("¶")))
        if state in ("prose", "verse") and buf:
            yield p, r["book_page"], state, buf


def split_units(text, line_end_closes=False):
    """Cut a cleaned stretch of text into units of 3 to about 14 words at punctuation."""
    parts = CLAUSE_RE.split(text)
    clauses = []
    for k in range(0, len(parts), 2):
        c = parts[k].strip()
        d = parts[k + 1] if k + 1 < len(parts) else ("." if line_end_closes else "")
        if c:
            clauses.append((c, d))
        elif clauses and d in ".?!":
            clauses[-1] = (clauses[-1][0], d)
    units, cur, n = [], [], 0
    for c, d in clauses:
        w = len(c.split())
        if cur and n >= 3 and n + w > 14:
            units.append(" ".join(cur))
            cur, n = [], 0
        cur.append(c + d)
        n += w
        if (d in ".?!" and n >= 3) or (d in ";:" and n >= 5) or (d == "," and n >= 9):
            units.append(" ".join(cur))
            cur, n = [], 0
    if cur:
        if units and n < 3:
            units[-1] += " " + " ".join(cur)
        else:
            units.append(" ".join(cur))
    return units


def build_units(path):
    """All units in reading order: dicts with pdf_page, book_page, piece, kind, mann."""
    out = []
    sect, num, title = "", "", ""
    prose = []       # pending prose lines (text, pdf, book)
    verse = []       # pending verse lines of one unit under construction

    def piece():
        return " ".join(x for x in (sect, num, title) if x)

    def flush_prose():
        nonlocal prose
        if not prose:
            return
        text = ""
        marks = []    # (character offset, pdf, book)
        for t, p, b in prose:
            marks.append((len(text), p, b))
            text = text[:-1] + t if text.endswith("-") else (text + " " + t if text else t)
        pos = 0
        for u in split_units(text):
            at = text.find(u[:12], pos)
            pos = at if at >= 0 else pos
            pg = [m for m in marks if m[0] <= pos][-1]
            out.append({"pdf_page": pg[1], "book_page": pg[2], "piece": piece(), "kind": "prose", "mann": u})
        prose = []

    def flush_verse():
        nonlocal verse
        if not verse:
            return
        text = ""
        for t, _, _ in verse:      # a verse broken with a hyphen at the line end is joined like prose
            text = text[:-1] + t if text.endswith("-") else (text + " " + t if text else t)
        for u in split_units(text, line_end_closes=True):
            out.append({"pdf_page": verse[0][1], "book_page": verse[0][2], "piece": piece(), "kind": "verse", "mann": u})
        verse = []

    for p, b, kind, payload in parse_pages(path):
        if kind == "h":
            flush_prose(); flush_verse()
            h = re.sub(r"\{\d+\}", "", payload).strip()
            m = re.match(r"([IVXL]+)\.\s+(\S.*)$", h)
            if re.match(r"[ABC]\.\s", h):
                sect, num, title = h.split(".")[0] + ".", "", ""
            elif re.match(r"[IVXL]+\.?$", h):
                num, title = h.rstrip("."), ""
            elif m:
                num, title = m.group(1), m.group(2).rstrip(".")
            else:
                title = h.rstrip(".")
        elif kind == "prose":
            flush_verse()
            for s in payload:
                if "¶" in s[:3]:
                    flush_prose()          # a new paragraph starts a new sentence
                c = clean_line(s)
                if c:
                    prose.append((c, p, b))
        else:
            flush_prose()
            for item in payload:
                if item is None:
                    flush_verse()
                    continue
                s, cont = item
                c = clean_line(s)
                if not c:
                    continue
                c = re.sub(r"^\d+\.\s*", "", c)         # stanza numbers in the lyric section
                if cont and verse:
                    verse.append((c, p, b))             # continuation of a long verse
                    continue
                n = sum(len(t.split()) for t, _, _ in verse)
                if verse and n >= 4:
                    flush_verse()
                verse.append((c, p, b))
    flush_prose(); flush_verse()
    return out


def norm(s):
    return " ".join(re.sub(r"[^\w\s]", " ", str(s).lower()).split())


def loose(w):
    """Neutralise the two known gaps of the map: r/ř and the i before a final bound -m/-t."""
    w = w.replace("ř", "r")
    return re.sub(r"(?<=[^aeiouāēīūö])i(?=[mt]$)", "", w)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ocr", default=str(OCR))
    ap.add_argument("--out", default=str(OUT))
    ap.add_argument("--stats-only", action="store_true")
    a = ap.parse_args()

    # vocabulary of the existing Mukri silver (structurally valid rows) and the official dev sentences
    vocab = Counter()
    for l in (DATA / "silver" / "mukri" / "annotations.jsonl").read_text().splitlines():
        try:
            r = json.loads(l)
        except ValueError:
            continue
        if r.get("ok") and not r.get("invalid"):
            vocab.update(r["transcription"].split())
    n_silver_types = len(vocab)
    st = ROOT / "ST2027" / "data"
    dev = pd.read_csv(st / "phase_2" / "mukri_kurdish" / "dev_mukri.csv")
    for t in dev.transcription:
        vocab.update(norm(t).split())
    test = pd.read_csv(st / "phase_3" / "new_set" / "new_set_test.csv")
    test = test[test.language.str.contains("Mukri")]
    print(f"vocabulary: {n_silver_types} silver types, {len(vocab)} with dev; test sentences {len(test)}, dev {len(dev)}")

    units = build_units(a.ocr)
    PUNCT = r"[„“”\"«»()\[\]—–.,;:?!…]"
    reliable = Counter()      # respellings of Mann's words that carry no stress accent
    for u in units:
        for w in re.sub(PUNCT, " ", u["mann"].replace("¤", "")).split():
            lit, kinds = respell(w)
            if lit and not kinds:
                reliable[lit] += 1
    rows, lit_tok, lex_tok = [], [], []
    for u in units:
        flags = []
        text = u["mann"]
        if "§" in text:
            flags.append("unreadable")
        if "¤" in text:
            flags.append("uncertain")
            text = text.replace("¤", "")
        words = [w for w in re.sub(PUNCT, " ", text).split() if re.search(r"[^\W\d]", w)]
        lit = [respell(w)[0] for w in words]
        lex = [respell_lex(w, vocab, reliable) for w in words]
        keep = [k for k, w in enumerate(lit) if w]
        draft = [lex[k][0] for k in keep]
        if "unreadable" in flags or len(draft) < 3 or len(draft) > 22:
            continue
        lit_tok += [lit[k] for k in keep]
        lex_tok += draft
        rows.append({**u, "mann": re.sub(r"\s+", " ", u["mann"].replace("¤", "[?]")).strip().lstrip("“” ").strip(), "draft": " ".join(draft),
                     "n_words": len(draft), "n_lex_fixed": sum(lex[k][1] for k in keep), "flags": ",".join(flags)})
    df = pd.DataFrame(rows)
    print(f"pages {df.pdf_page.nunique()}, units {len(units)}, usable (3-22 words, readable) {len(df)}: "
          f"prose {int((df.kind == 'prose').sum())}, verse {int((df.kind == 'verse').sum())}; words {int(df.n_words.sum())}")

    # ---- validation of the map
    def share(toks, v, f=lambda x: x):
        vs = {f(w) for w in v}
        c = Counter(toks)
        return (sum(n for w, n in c.items() if f(w) in vs) / max(1, sum(c.values())),
                sum(1 for w in c if f(w) in vs) / max(1, len(c)), len(c))
    for name, toks in (("literal map", lit_tok), ("after lexicon check", lex_tok)):
        t, ty, n = share(toks, vocab)
        t2, ty2, _ = share(toks, vocab, loose)
        print(f"{name}: {t:.1%} of tokens, {ty:.1%} of {n} types occur in silver+dev; "
              f"with r/ř and -im/-m neutralised {t2:.1%} / {ty2:.1%}")
    print("most frequent forms not in silver+dev:", [w for w, _ in Counter(w for w in lex_tok if w not in vocab).most_common(40)])

    # ---- overlap with test and dev (exact or near-equal)
    ref = [norm(t) for t in list(test.transcription) + list(dev.transcription)]
    ref = [r for r in ref if r]
    drop = []
    for k, d in enumerate(df.draft):
        m = process.extractOne(d, ref, scorer=fuzz.ratio, score_cutoff=85)
        if m or d in ref:
            drop.append((k, m[0] if m else d, m[1] if m else 100))
    if drop:
        dd = df.iloc[[k for k, _, _ in drop]].copy()
        dd["matched"], dd["score"] = [m for _, m, _ in drop], [s for _, _, s in drop]
        if not a.stats_only:
            dd.to_csv(Path(a.out).parent / "mukri_mann_dropped_overlap.csv", index=False)
        df = df.drop(df.index[[k for k, _, _ in drop]]).reset_index(drop=True)
    print(f"dropped for test/dev overlap (ratio >= 85): {len(drop)}; kept {len(df)}")

    # duplicates (refrains) are kept once
    before = len(df)
    df = df.drop_duplicates("draft").reset_index(drop=True)
    print(f"exact duplicate units removed: {before - len(df)}; kept {len(df)}")

    # ---- ids and vocabulary gain against the existing silver (greedy: most not-yet-covered new word types first)
    df["id"] = [f"mann_{b:03d}_{k:02d}" for b, k in zip(df.book_page, df.groupby("book_page").cumcount() + 1)]
    seen = set(vocab)
    ann = DATA / "silver" / "mukri" / "annotations_mann.jsonl"      # Mann units glossed already count as covered
    if ann.exists():
        for l in ann.read_text().splitlines():
            try:
                seen.update(json.loads(l).get("draft", "").split())
            except ValueError:
                pass
    freq = Counter(w for d in df.draft for w in d.split())
    sets = [set(d.split()) - seen for d in df.draft]
    df["new_types"] = [len(s) for s in sets]
    order, covered = [], set()
    import heapq

    def gain(k):       # a form found only once in all of Mann counts half: more likely an OCR slip, less likely to recur
        return sum(1.0 if freq[w] > 1 else 0.5 for w in sets[k] - covered)
    heap = [(-gain(k), k) for k in range(len(sets))]
    heapq.heapify(heap)
    while heap:
        neg, k = heapq.heappop(heap)
        g = gain(k)
        if g < -neg and heap and -heap[0][0] > g:
            heapq.heappush(heap, (-g, k))     # stale score: re-insert with the current gain
            continue
        order.append(k)
        covered |= sets[k]
    rank = [0] * len(df)
    for r, k in enumerate(order):
        rank[k] = r
    df["gain_rank"] = rank
    df["source"], df["licence"], df["citation"] = SOURCE, LICENCE, CITATION

    # ---- coverage counts (the test transcriptions are used for this count and the overlap filter only)
    test_tok = [w for t in test.transcription for w in norm(t).split()]
    mann_types = set(" ".join(df.draft).split())
    for name, v in (("silver+dev", set(vocab)), ("silver+dev+Mann drafts", set(vocab) | mann_types)):
        hit = sum(1 for w in test_tok if w in v)
        print(f"test word-form coverage by {name}: {hit / len(test_tok):.1%} of {len(test_tok)} tokens")
    print("words per unit:", df.n_words.describe().round(1).to_dict())
    if not a.stats_only:
        cols = ["id", "book_page", "pdf_page", "piece", "kind", "mann", "draft", "n_words", "n_lex_fixed", "flags",
                "new_types", "gain_rank", "source", "licence", "citation"]
        df[cols].to_parquet(a.out, index=False)
        print("wrote", a.out, len(df), "units")


if __name__ == "__main__":
    main()
