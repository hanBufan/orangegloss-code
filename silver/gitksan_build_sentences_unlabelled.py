"""Unglossed Gitksan-English sentence pairs -> data/unlabelled/gitksan_sentences_unlabelled.parquet
quality: A born-digital or linguist-spelled, paired by layout; B hand-transcribed scan (one pass, by Claude);
         C tesseract OCR of typewritten textbooks (uvular underlines lost, OCR errors remain, pairing by rule).
Filter: exact or 3-gram containment >= .8 against held-out Gitksan transcriptions (dev + test) is dropped.
Usage: python -I silver/gitksan_build_sentences_unlabelled.py
"""
import os
import html, re, subprocess, unicodedata
from collections import Counter
from pathlib import Path
import pandas as pd
ROOT = Path(os.environ.get("GLOSS_WORK", ".")).resolve(); X = ROOT / "data/external/gitksan"
AP = str.maketrans({"‘": "'", "’": "'", "`": "'", "ʼ": "'", "“": '"', "”": '"', "̱": "̲"})
norm = lambda s: " ".join(unicodedata.normalize("NFD", s).translate(AP).split())
fold = lambda s: re.sub(r"[^a-z0-9]+", "", "".join(c for c in unicodedata.normalize("NFD", s.lower()) if not unicodedata.combining(c)))
grams = lambda s: {s[i:i + 3] for i in range(len(s) - 2)}
run = lambda *c: subprocess.run([str(x) for x in c], capture_output=True, text=True).stdout
EN = set("""the a an of to and is was are were be in on for with that this it its it's you your i i'm my me we our us he she his her they
 their them not but so from who all do does did don't can will have has had at by as if what how when where there one two very
 man woman boy girl people house dog go going come came eat eating see saw want like said says good big little no yes or out up
 down he's she's we're they're you're isn't aren't didn't doesn't won't i'll you'll let's these those some any many tomorrow yesterday today now
 amen father lord god thank bless give help lead mother brother sister child children old new day night words word""".split())
wd = lambda s: re.findall(r"[a-z'^]+", norm(s).lower())
def eng(s): w = wd(s); return sum(x in EN for x in w) / max(1, len(w))
GITSEQ = re.compile(r"hl\b|hl[aeiou]|xw|'[ywmn]\b|\b'[nw]i|aa|ii\b|ts'|k'|t'|'nii|dim\b|diit|\bneedi|gy|ky", re.I)
def gitty(s): w = wd(s); return sum(bool(GITSEQ.search(x)) for x in w) / max(1, len(w))
rows = []
def add(src, q, git, en, ref=""):
    git, en = norm(git).strip(" ."), norm(en)
    git = re.sub(r"\s+([,.?!])", r"\1", git)
    if len(git.split()) > 1 and en: rows.append((src, q, ref, git, en))

# ---- SFU stories: Gitxsan is in capitals, so label each token by case and split into alternating runs
for f in sorted((X / "sfu").glob("sec_SN*.html")):
    s = f.read_text(); s = s[s.find("Gitxsan translation by"):]
    ps = [" ".join(html.unescape(re.sub(r"<[^>]+>", "", p)).split()) for p in re.findall(r'<(?:p|div class="para)[^>]*>(.*?)</(?:p|div)>', s, re.S)]
    toks, lab = [], []
    for p in [p for p in ps if p and "PreTeXt" not in p and not re.match(r"(Written|Illustrated|Gitxsan translation)", p)]:
        toks += norm(p).split()
    paren = 0
    for t in toks:
        a = [c for c in t if c.isalpha()]
        opens = t.startswith(("(", '"(')); paren = 1 if opens else paren
        u = "?" if not a or t.strip('".,!?') in ("I", "A") else "G" if all(c.isupper() for c in a) else "E"
        lab.append("E" if paren else u)
        if ")" in t: paren = 0
    for i, l in enumerate(lab):          # undecided tokens follow the previous label, "I"/"A" the next
        if l == "?": lab[i] = (next((x for x in lab[i + 1:] if x != "?"), "E") if toks[i].strip('".,!?') in ("I", "A") else (lab[i - 1] if i else "E"))
    runs = []
    for t, l in zip(toks, lab):
        if runs and runs[-1][0] == l: runs[-1][1].append(t)
        else: runs.append([l, [t]])
    i = 0                                 # smooth 1-token Gitxsan runs inside English (emphasis) and vice versa
    while i < len(runs):
        if 0 < i < len(runs) - 1 and len(runs[i][1]) == 1 and not (runs[i][0] == "G" and runs[i][1][0][-1] in ".!?"):
            runs[i - 1][1] += runs[i][1] + runs[i + 1][1]; del runs[i:i + 2]
        else: i += 1
    for k in range(len(runs) - 1):
        if runs[k][0] == "G" and runs[k + 1][0] == "E":
            add("sfu_small_number", "A", " ".join(runs[k][1]).lower(), " ".join(runs[k + 1][1]), f.stem)

# ---- Prayers: pdftohtml keeps font style; English is italic, titles bold
pdf = next((X / "simalgyax").glob("church*.pdf"))
for pg in re.findall(r'<page number="(\d+)".*?>(.*?)</page>', run("pdftohtml", "-xml", "-stdout", "-i", pdf), re.S):
    if int(pg[0]) < 4: continue
    lines = {}
    for top, left, t in re.findall(r'<text top="(\d+)" left="(-?\d+)"[^>]*>(.*?)</text>', pg[1], re.S):
        k = next((k for k in lines if abs(k - int(top)) <= 4), int(top)); lines.setdefault(k, []).append((int(left), t))
    git, en = [], []
    def flush():
        if git and en: add("church_prayers", "A", " ".join(git), " ".join(en), "p" + pg[0])
        git.clear(); en.clear()
    for k in sorted(lines):
        raw = "".join(t for _, t in sorted(lines[k], key=lambda z: z[0])); txt = norm(html.unescape(re.sub(r"<[^>]+>", "", raw)))
        if not txt or txt.isdigit() or "...." in txt: continue
        if "<b>" in raw: flush(); continue
        if "<i>" in raw and eng(txt) >= .15 or eng(txt) >= .4 and gitty(txt) < .4:
            if git: en.append(txt)
        elif eng(txt) >= .3: flush()                       # English prose in roman type (back matter)
        else:
            if en: flush()
            git.append(txt)
    flush()

# ---- small handouts
t = " ".join(run("pdftotext", X / "simalgyax/parent_language_pocket_book.pdf", "-").split())
for g, e in re.findall(r"([^()]{4,90}?)\s*\(([^()]{3,120})\)", t):
    add("parent_pocket_book", "A", re.sub(r"^.*(?:Dressing|Washing Up|Going to School|Getting Kids to Eat|Chores|Bedtime|Bathroom)\s", "", g), e)
tx = lambda f: run("textutil", "-convert", "txt", "-stdout", X / "simalgyax" / f)
for l in tx("basic_commands_booklet.docx").split("\n"):
    p = re.split(r"\s+[–-]\s+", l.strip(), maxsplit=1)
    if len(p) == 2: add("basic_commands", "A", *p)
for l in tx("gitxsanimx_wkbook_for_families_digital.docx").split("\n"):
    p = [c for c in re.split(r"\t+|\s{3,}", l.strip()) if c.strip()]
    if len(p) == 2 and eng(p[0]) < .25: add("family_workbook", "A", *p)
for name, q in (("forbes_pronouns_2019", "A"), ("hawahl", "B")):
    for l in (X / "transcribed" / f"{name}.tsv").read_text().splitlines():
        n, g, e = l.split("\t"); add(name, q, re.sub(r"([gkxGKX])_", "\\1\u0332", g), e, n)

# ---- typewritten textbooks (OCR): "Gitksan sentence" + English on the same line or on the next line
def fix(s):
    s = norm(s); s = re.sub(r"^[\W_]*(?:\(?[0-9a-z]{1,2}[.,)]\s+)?", "", s) if not s.startswith("'") else s
    for a, b in ((r"'n(?:i?lt|it|1it|i1|fi)y\b", "'nii'y"), (r"'nity\b", "'nii'y"), (r"\bnuu'm\b", "'nuu'm"), (r"''+", "'"), (r"(?<=\w) ?'? ?wh1\b", "whl"), (r"h1\b", "hl"), (r"(?<=\w)h!", "hl"), (r"\b(a)h!(?=\s)", r"\1hl"), (r"\bhigu", "hlgu"), (r"\bHigu", "Hlgu"), (r"\bAmbhl\b", "Amhl"), (r"tk'ihi[xk]", "tk'ihlx"), (r"tk'ihlk(?=[wu])", "tk'ihlx")):
        s = re.sub(a, b, s)
    return s.strip(" |_~*-.;:")
ENFIX = [(r"\bts\b", "is"), (r"\bdtd\b", "did"), (r"\b(?:htm|Htm)\b", "him"), (r"\bthts\b", "this"), (r"\bThts\b", "This"), (r"(\w)tng\b", r"\1ing"), (r"\bhts\b", "his"), (r"\bwtll\b", "will"), (r"\btt\b", "it"), (r"\bave\b", "are"), (r"\bwhtte\b", "white"), (r"\bts(n't)", r"is\1")]
def efix(s):
    for a, b in ENFIX: s = re.sub(a, b, s)
    return s.strip(" |_~*-—;:")
BAD = re.compile(r"\b(notice|pattern|above|below|sentence|example|translate|adding|ending|vote that|remember|page|using|following|words?|singular|plural|subject|object|column|look at what|we will|here are|spell|write|read)\b", re.I)
def sents(s): return [x for x in re.findall(r"[^.?!]+[.?!]*", s) if x.strip()]
def add_ocr(g, e, ref):
    e = efix(e)
    if BAD.search(e) or re.search(r"[A-Z]{3,}", g) or JUNK.search(e.replace("/", "").replace("(", "").replace(")", "")): return
    if not re.search(r"[.?!]$", e) or not e[:1].isupper(): return
    G, E = sents(g), sents(e)
    if len(G) != len(E): return
    for a, b in zip(G, E):
        a, b = a.strip(" ,"), b.strip()
        if gitty(a) >= .25 and eng(b) >= .2 and len(b.split()) <= 3 * len(a.split()) + 4 and ("?" in a) <= ("?" in b): add("textbook_ocr", "C", a, b, ref)
JUNK = re.compile(r"[\[\]{}<>=|\\/_~«»@#$%^&*+0-9()]")
def is_g(s): return len(s.split()) >= 2 and eng(s) <= .2 and gitty(s) >= .34 and not JUNK.search(s)
def is_e(s): return len(s.split()) >= 2 and eng(s) >= .34 and gitty(s) <= .34
def lab(l):
    n = norm(l); e, g = eng(n), gitty(n)
    return "G" if len(n) > 3 and g >= .3 and e <= .25 else "E" if e >= .25 and g < .3 else "?"
for f in sorted((X / "ocr/gitxsanimx_teacher").glob("*.txt")):   # alternating lines; some pages are Gitxsan-first, some English-first
    L = [l.strip() for l in f.read_text().split("\n") if len(l.strip()) > 2]; lb = [lab(l) for l in L]
    rs, i = [], 0                                    # maximal strictly alternating runs
    while i < len(L):
        j = i
        while j + 1 < len(L) and lb[j] != "?" and lb[j + 1] != "?" and lb[j + 1] != lb[j]: j += 1
        if lb[i] != "?" and j - i >= 3: rs.append((i, j))
        i = j + 1
    v = Counter()
    for i, j in rs:
        if (j - i) % 2 == 1: v[lb[i]] += j - i + 1   # even length: starts with the page's first language
    if not v or (len(v) == 2 and max(v.values()) < 2 * min(v.values())): continue
    first = v.most_common(1)[0][0]
    for i, j in rs:
        k = i if lb[i] == first else i + 1
        while k + 1 <= j:
            g, e = (L[k], L[k + 1]) if first == "G" else (L[k + 1], L[k])
            g, e = fix(g), efix(re.sub(r"^[\W_]+", "", norm(e)))
            if not JUNK.search(g) and not re.search(r"[A-Z]{3,}", g) and len(g.split()) <= 3 * len(e.split()) + 3 and not BAD.search(e):
                add("teacher_ocr", "C", g, e, f"gitxsanimx_teacher:{f.stem}")
            k += 2
for b in sorted(p for p in (X / "ocr").iterdir() if p.is_dir() and p.name != "gitxsanimx_teacher"):
    for f in sorted(b.glob("*.txt")):
        L = [l.strip() for l in f.read_text().split("\n") if l.strip()]
        ref = f"{b.name}:{f.stem}"
        for i, l in enumerate(L):
            n = norm(l)
            if n.lstrip(" .,:;|-")[:1] == "[": continue
            cut = None                    # same line: longest Gitksan prefix + English suffix
            w = re.sub(r"^[\W_]*\(?[0-9a-z]{1,2}[.,)]\s+", "", n).split()
            for c in range(2, len(w) - 1):
                g, e = " ".join(w[:c]), " ".join(w[c:])
                if is_g(fix(g)) and is_e(e) and eng(w[c - 1]) == 0 and (w[c - 1][-1] in ".?!,\"" or w[c][:1].isupper() or w[c][:1] in "\"'(-"): cut = (fix(g), e); break
            if cut: add_ocr(cut[0], re.sub(r"^[\W_]+", "", cut[1]), ref); continue
            g = fix(n)
            if is_g(g):
                for m in L[i + 1:i + 3]:
                    m = norm(m)
                    if m.lstrip(" .,:;|-")[:1] == "[": continue
                    if is_e(m) and abs(len(m.split()) - len(g.split())) <= 2 + len(g.split()): add_ocr(g, re.sub(r"^[\W_]+", "", m), ref)
                    break

d = pd.DataFrame(rows, columns=["source", "quality", "ref", "text", "translation"])
d["text"] = [(t[0].upper() + t[1:]) if t and t[0] not in "'\"" else t for t in d.text]
d["key"] = d.text.map(fold); n0 = len(d); d = d[d.key.str.len() > 3].drop_duplicates("key")
rd = lambda f: (lambda x: x[x.glottocode == "gitx1241"].transcription)(pd.read_csv(ROOT / "ST2027/data" / f))
held = [grams(fold(t)) for t in pd.concat([rd("phase_1/st_phase_1_dev.csv"), rd("phase_3/existing_set/existing_set_test.csv")])]
d["overlap"] = [round(max(len(grams(k) & h) / max(1, min(len(grams(k)), len(h))) for h in held), 2) for k in d.key]
print("raw", n0, "unique", len(d), "dropped for dev/test overlap", int((d.overlap >= .8).sum()))
d[d.overlap >= .8].to_csv(ROOT / "data/unlabelled/gitksan_sentences_dropped_overlap.csv", index=False)
d = d[d.overlap < .8].drop(columns="key"); d["n_words"] = d.text.str.split().str.len(); d["glottocode"] = "gitx1241"
d.insert(0, "id", [f"gitu_{i:04d}" for i in range(len(d))])
d.to_parquet(ROOT / "data/unlabelled/gitksan_sentences_unlabelled.parquet", index=False)
print(d.groupby(["quality", "source"]).agg(items=("id", "size"), words=("n_words", "sum"), ge4=("n_words", lambda s: int((s >= 4).sum()))))
print("TOTAL", len(d), int(d.n_words.sum()), int((d.n_words >= 4).sum()))
