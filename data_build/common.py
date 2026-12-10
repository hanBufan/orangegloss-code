"""Shared helpers: folding, interleaved target format, official MER, prompt."""
import re, unicodedata
from glossing.igt import gloss_string_to_word_glosses

LANGS = {"gitx1241":"Gitksan","ainu1240":"Hokkaido Ainu","lezg1247":"Lezgian","natu1246":"Natügu","nyan1302":"Nyangbo",
         "amis1246":"Amis","even1260":"Even","japh1234":"Japhug","mukr1239":"Mukri Kurdish","tsou1248":"Tsou"}

def fold(s):
    s = "".join(c for c in unicodedata.normalize("NFD", str(s).lower()) if not unicodedata.combining(c))
    return re.sub(r"[\W_]+", "", s)

def clean(s):
    return " ".join(str(s).split()) if isinstance(s, str) else ""

def interleave(seg, gl):
    """'gloss(seg)-gloss(seg)' per word, or None when the two tiers do not align."""
    sw, gw = gloss_string_to_word_glosses(seg), gloss_string_to_word_glosses(gl)
    if len(sw) != len(gw) or not gw: return None
    out = []
    for s, g in zip(sw, gw):
        ss, gg = re.split("-|=", s), re.split("-|=", g)
        if len(ss) != len(gg): return None
        div = re.findall("-|=", g) + [""]
        out.append("".join(f"{a}({b}){d}" for a, b, d in zip(gg, ss, div)))
    return " ".join(out)

def deinterleave(x):
    seg, glo = [], []
    for w in str(x).split():
        parts = re.split(r"(?<=\))([-=])", w)          # boundaries only after ')': a '-' inside a gloss is not split
        s, g = "", ""
        for i, p in enumerate(parts):
            if i % 2: s += p; g += p; continue
            m = re.match(r"(.*)\((.*)\)", p)
            if m: g += m.group(1); s += m.group(2)
            else: g += p
        seg.append(s); glo.append(g)
    return " ".join(seg), " ".join(glo)

def pg_prompt(transcription, lang, translation=None, metalang=None, interleaved=True):
    t = clean(translation); t = t if t and t != "Unknown" else "None"
    m = (metalang or "English") if t != "None" else "English"
    head = "Predict the glosses and morphological segmentation (in parentheses)" if interleaved else "Predict the glosses"
    return f"{head} for the following text in {lang}.\n\nText in {lang}: {clean(transcription)}\nTranslation in {m}: {t}\n\n{'Output' if interleaved else 'Glosses'}: "
