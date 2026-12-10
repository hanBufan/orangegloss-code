"""Select Even sentences for silver annotation and give each a Latin draft in the shared-task spelling.

Input: data/unlabelled/even_mukri_unlabelled.parquet (built by build_lowres_unlabelled.py; not modified here).
The shared-task Even data (2 dev + 102 test sentences) is a phonetic Latin transcription of elicited sentences in
what looks like the Bystraja (Kamchatka) dialect: no h at all, ʃ where literary Even has medial с, no vowel
length, ə/e variation. The existing `text_translit` keeps h and vowel length, so this script has its own
converter (`draft`). The draft is only a starting point: the annotation step corrects it against the Cyrillic.

Converter rules (Cyrillic -> task spelling):
  х/һ word-initial -> dropped (хуррин -> urrin, хунадь -> unad-); elsewhere -> ʃ (Yakutian биһин -> biʃin)
  с -> ʃ (бисин -> biʃin; the teacher restores s in Russian loans and names)
  ө/ӫ -> u when the next syllable has i/u (Bystraja raising, Aralova 2015: 30-31; өкэнь is ukeɲ in the test),
         and in гөн- 'say' -> gun-, дөр 'two' -> ɟur; otherwise o (test: mo, koje-, tore-)
  doubled vowels -> single (the test writes no length)
  дь, д+е/ё/ю/я -> ɟ; нь, н+е/ё/ю/я -> ɲ; ч -> t͡ɕ; ӈ/ң/ҥ -> ŋ; в -> w; й -> j
  я/ё/ю after another consonant -> ia/io/iu (гяки -> giaki); word-initially or after a vowel -> ja/jo/ju
  ы -> i in written sources, -> ə in the HSE speech transcripts (which use ы for the reduced vowel)

Selection order: closest dialect and most sentence-like first (tiers below); 3-20 words (2-20 for the HSE
transcripts, since the test has 2-word sentences); Russian/Evenki/OCR noise filtered; dev/test overlap removed.

Usage: python silver/even_build_selected.py
Output: data/unlabelled/even_selected.parquet
"""
import os
import re, unicodedata
from collections import Counter
from pathlib import Path
from urllib.parse import urlparse

import pandas as pd

ROOT = Path(os.environ.get("GLOSS_WORK", ".")).resolve()
DATA = ROOT / "data"
ST = ROOT / "ST2027" / "data"

BASE = {"а": "a", "б": "b", "в": "w", "г": "g", "д": "d", "ж": "ʐ", "з": "z", "и": "i", "й": "j", "к": "k", "л": "l",
        "м": "m", "н": "n", "ӈ": "ŋ", "ң": "ŋ", "ҥ": "ŋ", "о": "o", "ө": "o", "ӫ": "o", "п": "p", "р": "r", "с": "ʃ",
        "т": "t", "у": "u", "ф": "f", "ц": "ts", "ч": "t͡ɕ", "ш": "ʃ", "щ": "ʃ", "ъ": "", "э": "e", "ԓ": "l",
        "ҕ": "g", "ү": "u", "ӣ": "i", "ӯ": "u", "ɵ": "o"}
IOT = {"е": "e", "ё": "o", "ю": "u", "я": "a"}
PAL = {"д": "ɟ", "н": "ɲ"}
VOW = "аоуыэиеёюяөӫ"


def word(w, y):
    w = re.sub(r"^[хһ]", "", w)
    w = re.sub(r"[өӫ]+(?=[^аоуыэиеёюяөӫ]*[иуыю])", "у", w)      # ө raised before a high vowel
    out, i = [], 0
    while i < len(w):
        c, n, prev = w[i], w[i + 1:i + 2], w[i - 1:i]
        if c in PAL and n and (n == "ь" or n in IOT):
            out.append(PAL[c]); i += 1
            if n == "ь":
                i += 1
            else:
                out.append(IOT[n]); i += 1
            continue
        if c in IOT:
            if not prev or prev in VOW or prev in "ьъ":
                out.append("j" + IOT[c])
            elif c == "е":
                out.append("e")
            else:
                out.append("i" + IOT[c])
        elif c in "хһ":
            out.append("ʃ")
        elif c == "ы":
            out.append(y)
        elif c == "ь":
            out.append("ʲ")
        else:
            out.append(BASE.get(c, c))
        i += 1
    s = "".join(out)
    s = re.sub(r"([aeiouə])\1+", r"\1", s)          # no vowel length in the task spelling
    s = re.sub(r"^gon", "gun", s)                    # гөн- 'say'
    s = re.sub(r"^ɟor(?=$|[bdtmlw])", "ɟur", s)      # дөр 'two'
    return s


def convert(text, hse=False):
    t = unicodedata.normalize("NFC", str(text)).lower()
    t = re.sub(r"(?<=\w)-(?=\w)", "", t)             # particles written with a hyphen form one word in the test
    t = re.sub(r"[^\w\s]|[\d_]", " ", t)
    return " ".join(word(w, "ə" if hse else "i") for w in t.split())


def norm(s):
    return re.sub(r"[\W_]+", "", unicodedata.normalize("NFKD", str(s)).lower())


def skeleton(s):
    """Spelling-insensitive key: drop vowels, h and length, merge s/ʃ, w/v, g/ɣ."""
    s = norm(s).replace("t͡ɕ", "c").replace("ʃ", "s").replace("v", "w").replace("ɣ", "g")
    s = re.sub(r"[aeiouəɵɨhʲ͡]", "", s)
    return re.sub(r"(.)\1+", r"\1", s)


def grams(s, n=3):
    return {s[i:i + n] for i in range(max(len(s) - n + 1, 1))}


RU = set("и в на с по из для не что как это от до при или его их она они он был была было были есть также который "
         "которые года году лет язык языка детей так вот ну уже же когда значит тоже это".split())
RU_END = r"(ого|ему|ться|ется|ются|ний|ной|ных|ными|ости|ение|ения|ский|ская|ские|ской|щий|ает|ают|ный|ная|ные|ов)$"
EVK = set("нуӈан нуңан нуӈартын нуӈанман бичэн бидерэн упкат экун экума эвэнкил илэл дуннэ дуннэду тыкэн сэвэки "
          "гунэн гунчэн бэел бэеду биксэ хутэ".split())

# (tier, label): lower tier = selected first
def tier(r):
    c, f, yak = r.corpus, r.file, r.yak
    dom = urlparse(f).netloc if f.startswith("http") else ""
    if c == "even_speech_hse": return 0, "Bystraja speech transcripts"
    if c == "even-russian-corpus":
        return (1, "phrasebook/dictionary sentences with Russian") if f != "source1" else (5, "grammar-term phrases")
    if dom == "mounb.ru": return 2, "Magadan prose (eastern literary)"
    if c == "IBT_Parables": return 2, "literary Even, parables"
    if dom in ("rus4all.ru", "rsr-olymp.ru") and not yak: return 2, "literary Even tales / school texts"
    if c == "GlotCC" and not yak: return 2, "literary Even stories"
    if c == "IBT_BibleStories": return 3, "Lamunkhin Even, Bible stories"
    if c.startswith("FineWeb2") and not yak: return 3, "web text, literary spelling"
    if c.startswith("FineWeb2") or c == "GlotCC": return 4, "web text, Yakutian spelling"
    if c == "IBT_Bible": return 4, "literary Even, Luke/Ruth/Jonah"
    return 5, "other"


CAP = {0: 10000, 1: 10000, 2: 1100, 3: 500, 4: 300, 5: 0}   # per-tier ceiling; total target about 3,400


def clean(r):
    w = re.findall(r"[^\W\d_]+", r.text.lower())
    if not w: return "empty"
    lo = 2 if r.corpus == "even_speech_hse" else 3
    if not lo <= len(w) <= 20: return "length"
    if re.search(r"[\d*_=<>\[\]{}|/\\@#№%]|[a-z]", r.text.lower()): return "digits_latin_symbols"
    if sum(bool(re.fullmatch(r"[а-яёөӫӈңҥһԓҕүɵ]+", x)) for x in w) / len(w) < 1: return "non_cyrillic"
    ru = sum(x in RU for x in w) + sum(bool(re.search(RU_END, x)) for x in w)
    if ru / len(w) >= .2: return "russian"
    if sum(x in EVK for x in w): return "evenki"
    if sum(len(x) == 1 for x in w) / len(w) > .34: return "fragments"
    if r.text.isupper(): return "heading"
    if r.corpus != "even_speech_hse" and r.corpus != "even-russian-corpus" and not re.search(r"[.!?…»”\"]\s*$", r.text):
        return "no_sentence_end"
    if sum(x[0].isupper() for x in re.findall(r"[^\W\d_]+", r.text)) / len(w) > .5 and r.corpus != "even-russian-corpus":
        return "names_or_title"
    return ""


def main():
    df = pd.read_parquet(DATA / "unlabelled" / "even_mukri_unlabelled.parquet")
    df = df[df.lang == "eve"].copy()
    print("Even sentences in the input table:", len(df))
    df["yak"] = df.text.str.contains(r"[һҥ]|дь[эауоө]|аа|ээ|оо|уу|ии|өө")   # Yakutian-style spelling
    df["reject"] = [clean(r) for r in df.itertuples()]
    print("rejected:", df.reject[df.reject != ""].value_counts().to_dict())
    df = df[df.reject == ""].copy()
    tl = [tier(r) for r in df.itertuples()]
    df["tier"], df["tier_label"] = [t[0] for t in tl], [t[1] for t in tl]
    df["draft"] = [convert(r.text, r.corpus == "even_speech_hse") for r in df.itertuples()]
    df["old_translit"] = df.text_translit
    df = df[df.draft.str.split().str.len() >= 2]

    test = pd.read_csv(ST / "phase_3" / "new_set" / "new_set_test.csv")
    test = test[test.glottocode == "even1260"]
    dev = pd.read_csv(ST / "phase_2" / "even" / "dev_even.csv")
    st = list(dev.transcription) + list(test.transcription)

    # overlap with dev/test: exact (normalised) and fuzzy (3-gram containment of the consonant skeleton >= .8)
    banned = {norm(s) for s in st}
    sk = [grams(skeleton(s)) for s in st]
    def fuzzy(d):
        g = grams(skeleton(d))
        return max(len(g & x) / min(len(g), len(x)) for x in sk)
    df["overlap"] = df.draft.map(fuzzy)
    exact = df.draft.map(norm).isin(banned)
    print("dropped as dev/test overlap: exact", int(exact.sum()), "| fuzzy", int((df.overlap >= .8).sum()),
          "| max overlap kept", round(df.overlap[df.overlap < .8].max(), 2))
    df = df[~exact & (df.overlap < .8)]
    df = df.drop_duplicates("draft")

    # how close is the spelling? word types of the dev+test transcriptions found in our text (inputs only)
    def toks(s): return re.findall(r"[^\W\d_]+(?:͡[^\W\d_]+)*", unicodedata.normalize("NFC", s).lower())
    theirs = Counter(w for s in st for w in toks(s.replace(".", "")))
    def cover(col, sub):
        ours = {w for s in sub[col] for w in toks(s.replace("-", ""))}
        f = [w for w in theirs if w in ours]
        return f"{len(f)}/{len(theirs)} types, {sum(theirs[w] for w in f)}/{sum(theirs.values())} tokens"
    print("dev+test word types found, old text_translit:", cover("old_translit", df))
    print("dev+test word types found, new draft:        ", cover("draft", df))
    ours = {w for s in df.draft for w in s.split()}
    print("frequent dev/test words not in the draft:", [w for w, _ in theirs.most_common(120) if w not in ours][:50])
    inv = set("".join(st).lower())
    for col in ("old_translit", "draft"):
        ch = Counter("".join(df[col]).lower())
        print(f"characters of {col} outside the dev/test inventory:",
              {c: n for c, n in ch.most_common() if c not in inv and not c.isspace()})

    # selection: tiers in order, each capped, sentence-like and translated first inside a tier
    df["has_ru"] = df.translation_ru.str.len() > 0
    df["n_words"] = df.draft.str.split().str.len()
    picked = []
    for t, g in df.groupby("tier"):
        g = g.sample(frac=1, random_state=0).sort_values(["has_ru"], ascending=False, kind="stable")
        picked.append(g.head(CAP[t]))
    sel = pd.concat(picked).reset_index(drop=True)
    sel["order"] = range(len(sel))
    sel["id"] = "even_" + sel.sid.astype(str)
    assert sel.id.is_unique
    keep = ["id", "order", "tier", "tier_label", "corpus", "file", "sid", "dialect", "text", "draft", "old_translit",
            "translation_ru", "n_words", "overlap", "licence", "citation"]
    sel[keep].to_parquet(DATA / "unlabelled" / "even_selected.parquet", index=False)
    print("selected", len(sel), "sentences,", int(sel.n_words.sum()), "words; with Russian:", int(sel.has_ru.sum()))
    print(sel.groupby(["tier", "tier_label", "corpus"]).agg(n=("id", "size"), words=("n_words", "mean")).round(1).to_string())
    print("dev+test word types found in the selection:", cover("draft", sel))
    for r in sel.groupby("tier").sample(3, random_state=1).itertuples():
        print(f"  [{r.tier}] {r.text}\n      -> {r.draft}   | {r.translation_ru}")


if __name__ == "__main__":
    main()
