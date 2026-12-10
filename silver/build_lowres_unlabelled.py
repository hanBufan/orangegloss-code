"""Even and Mukri Kurdish unlabelled sentence table (same schema as formosan_unlabelled.parquet, plus text_translit/translation_ru).

Keeps the source text in `text`; `text_translit` is an approximate mapping to the shared-task transcription.
Drops exact matches (after mapping) with Even/Mukri dev or test. Only Cyrillic->Latin and Arabic->Latin mappings are
rule based; Mukri short i is not written in Arabic script, so it is missing from text_translit.
Usage: python -I silver/build_lowres_unlabelled.py
Output: data/unlabelled/even_mukri_unlabelled.parquet
"""
import os
import re, subprocess, unicodedata, zipfile, html
from pathlib import Path
import pandas as pd

ROOT = Path(os.environ.get("GLOSS_WORK", ".")).resolve()
X = ROOT / "data/external"
ST = ROOT / "ST2027/data"


def norm(s):
    return re.sub(r"[\W_]+", "", unicodedata.normalize("NFKD", str(s)).lower())


E = {"а":"a","б":"b","в":"w","г":"g","д":"d","ж":"ʐ","з":"z","и":"i","й":"j","к":"k","л":"l","м":"m","н":"n","ӈ":"ŋ","ң":"ŋ","ҥ":"ŋ",
     "о":"o","ө":"ɵ","ӫ":"ɵ","п":"p","р":"r","с":"s","һ":"h","т":"t","у":"u","ф":"f","х":"h","ц":"ts","ч":"t͡ɕ","ш":"ʃ","щ":"ʃ","ъ":"","ы":"i","э":"e","ԓ":"l"}
SOFT = {"е":"e","ё":"o","ю":"u","я":"a","и":"i"}
PAL = {"д":"ɟ","н":"ɲ"}


def even(s):
    s = unicodedata.normalize("NFC", str(s).lower()).replace("ё", "ё")
    out, i = [], 0
    while i < len(s):
        c, n = s[i], s[i+1:i+2]
        if c in PAL and n and (n == "ь" or n in "еёюя"):
            out.append(PAL[c]); i += 1
            if n == "ь": i += 1; continue
            out.append(SOFT[n]); i += 1; continue
        if c in SOFT and c != "и":
            prev = s[i-1:i]
            out.append(("j" if (not prev or not prev.isalpha() or prev in "аоуыэиеёюяөьъ") else "") + SOFT[c])
        elif c == "ь": out.append("ʲ")
        else: out.append(E.get(c, c))
        i += 1
    return "".join(out)


K = {"ا":"ā","ە":"e","ێ":"ē","ۆ":"o","ب":"b","پ":"p","ت":"t","ج":"j","چ":"č","ح":"ħ","خ":"x","د":"d","ر":"r","ڕ":"ř","ز":"z","ژ":"ž",
     "س":"s","ش":"š","ع":"ʕ","غ":"x","ف":"f","ڤ":"v","ق":"q","ک":"k","ك":"k","گ":"g","ل":"l","ڵ":"ł","م":"m","ن":"n","ه":"h","ھ":"h",
     "ئ":"","ص":"s","ط":"t","ذ":"z","ض":"z","ظ":"z","ث":"s","أ":"ā","آ":"ā","ة":"e"}
VOW = set("āeēoīūu")


def mukri(s):
    s = unicodedata.normalize("NFC", str(s)).replace("‌", "").replace("ي", "ی").replace("ى", "ی").replace("وو", "ۇ")
    w2 = []
    for w in s.split():
        o = []
        for i, c in enumerate(w):
            n = w[i+1:i+2]
            if c == "ۇ": o.append("ū")
            elif c in "وی":
                glide = i == 0 or (n and n in "اەێۆ") or (c == "و" and w[i-1:i] in tuple("اەێۆ"))
                o.append(("w" if c == "و" else "y") if glide else ("u" if c == "و" else "ī"))
            else: o.append(K.get(c, c))
        w2.append("".join(o))
    return re.sub(r"\s+([.,!?؟،])", r"\1", " ".join(w2))


SENT = re.compile(r"(?<=[.!?…»])\s+(?=[«\"А-ЯЁӨӇҢҤ—–-])")


def sents(t):
    for line in re.split(r"[\n\r]+", t):
        for s in SENT.split(re.sub(r"\s+", " ", line).strip()):
            if s: yield s


# Even-vs-neighbours filter: token-level marker words (function words that differ between the languages)
EVEN_M = set("нян нан бисни бисин биси ноӈан ноҥан ноңан эрэк эрэгэр тарак таракам ноӈартан ноҥартан өмэн хоя һоя хо һо бэй бэил эди мут көсчин гөнни гөөнни гөндин одни один төр төөр төрлэ төрэнь төөрэн тиникэн тиниву эвэды эвэн эвэсэл хөрэм хоннэ дюла дьулби дюгулин дьугулин дукун".split())
EVK_M = set("нуӈан нуңан нуӈартын нуӈанман бичэ̄н бичэн бидерэн упкат экун экума эвэнкил эвэды̄ эвэнки илэл дуннэ дуннэду тыкэн тарэ сэвэки гунэн гунчэн бэел бэеду биксэ хутэ аӈани анӈаниду".split())


def even_score(s):
    t = re.findall(r"[^\W\d_]+", s.lower())
    return sum(w in EVEN_M for w in t), sum(w in EVK_M for w in t), len(t)


RU = set("и в на с по из для не что как это от до при или его их она они был была было были есть также который которые наша года году лет язык языка языков детей".split())


def keep_sent(w):
    """Sentence-level filter for crawled text: reject Russian and mostly-Evenki sentences."""
    w = [x.lower() for x in w]
    ru = sum(x in RU for x in w) + sum(bool(re.search(r"(ого|ему|ться|ется|ются|ний|ной|ных|ными|ости|ение|ения|ский|ская|ские|ской|щий|ает|ают)$", x)) for x in w)
    return ru / len(w) < .2 and not sum(x in EVK_M for x in w) > sum(x in EVEN_M for x in w)


def row(lang, corpus, file, sid, text, licence, citation, dialect="", ru="", en=""):
    name, g = {"eve": ("Even", "even1260"), "ckb": ("Mukri Kurdish", "mukr1239")}[lang]
    return dict(lang=lang, language=name, glottocode=g, dialect=dialect, corpus=corpus, file=file, sid=sid, text=text,
                text_standard="", text_translit=(even if lang == "eve" else mukri)(text), translation_en=en, translation_zh="",
                translation_ru=ru, licence=licence, citation=citation, has_word_tier=False)


def main():
    R = []
    # --- Even
    h = pd.read_csv(X / "even/hse_speech/metadata.csv")
    for f, t in zip(h.file_name, h.transcription):
        R.append(row("eve", "even_speech_hse", f, Path(f).stem, t, "not stated", "tbkazakova/even_speech_hse (HF)", "Bystraja"))
    r = pd.read_parquet(X / "even/rus_corpus/train.parquet")
    for i, (t, ru, src) in enumerate(zip(r.even, r.russian, r.source)):
        if len(str(t).split()) >= 2:
            R.append(row("eve", "even-russian-corpus", f"source{src}", f"erc_{i}", t, "CC BY-NC 4.0", "DaniilMako/even-russian-corpus (HF)", ru=ru))
    z = zipfile.ZipFile(X / "even/ibt/ruth-jonah-luke.epub")
    for n in z.namelist():
        if re.search(r"ch_(Ruth|Jonah|Luke)_\d+\.html$", n):
            t = re.sub(r"<(style|head|sup)[^>]*>.*?</\1>", " ", z.read(n).decode("utf8"), flags=re.S)
            t = html.unescape(re.sub(r"</?(p|div|h\d|br)[^>]*>", "\n", t)); t = re.sub(r"<[^>]+>", " ", t).replace("*", " ")
            for i, s in enumerate(sents(re.sub(r"(?<!\w)\d+(?!\w)", " ", t))):
                R.append(row("eve", "IBT_Bible", Path(n).name, f"{Path(n).stem}_{i}", s, "© Institute for Bible Translation (free download)", "Institute for Bible Translation, Even Ruth/Jonah/Luke, ibt.org.ru"))
    # IBT Bible stories: clean text from the HF speech set (the PDF in even/manual loses vowels); merge audio lines into sentences
    b = pd.read_csv(X / "even/biblical_speech/metadata.csv").dropna(subset=["transcription"])
    for g, sub in b.groupby(b.file_name.str.extract(r"biblical_(\d+)")[0]):
        buf, k = [], 0
        rows = list(sub.transcription.str.strip())
        for j, l in enumerate(rows):
            buf.append(l)
            if re.search(r"[.!?…:»\"]$", l) or j == len(rows) - 1:
                t = " ".join(buf); buf = []
                R.append(row("eve", "IBT_BibleStories", f"story_{g}", f"ibtstories_{g}_{k}", t, "(c) Institute for Bible Translation 2018, free download", "ISBN 978-5-93943-246-7; tbkazakova/even_speech_biblical (HF)", "Lamunkhin")); k += 1
    # IBT parables: PDF downloaded by hand
    t = subprocess.run(["pdftotext", str(X / "even/manual/eve_cyrillic_gospel_parables.pdf"), "-"], capture_output=True, text=True).stdout
    t = re.sub("\u00ad\\n?|\u2010\\n", "", t).replace("\f", "\n")
    t = re.sub(r"(?m)^\s*\d+\s*$\n?", "", t)
    t = re.sub(r"(?m)^([А-ЯЁӨӇ])\n+(?=[а-яёөӫӈ])", r"\1", t)
    body = t[t.find("Дюлэг төрэн"):]
    for para in re.split(r"\n\s*\n", body):
        for i, x in enumerate(sents(re.sub(r"\s+", " ", para))):
            w = re.findall(r"[^\W\d_]+", x)
            if len(w) >= 3 and keep_sent(w):
                R.append(row("eve", "IBT_Parables", "eve_cyrillic_gospel_parables.pdf", f"parables_{len(R)}", x, "(c) Institute for Bible Translation 2019, free download", "ISBN 978-5-93943-268-9", ""))
    for corp, f, tc, uc in [("FineWeb2", "fineweb2/train", "text", "url"), ("FineWeb2", "fineweb2/test", "text", "url"),
                            ("FineWeb2-removed", "fineweb2/removed", "text", "url"), ("GlotCC", "glotcc/eve", "content", "warc-target-uri"),
                            ("FinePDFs", "finepdfs/train", "text", "url")]:
        d = pd.read_parquet(X / f"even/{f}.parquet")
        for k, (t, u) in enumerate(zip(d[tc], d[uc])):
            t = re.sub(r"\s*-\n", "", t) if corp == "FinePDFs" else t
            e, v, n = even_score(t)
            if "iea.ras.ru" in u or n < 8 or e < 2 or e <= 2 * v or e / n < 0.01:
                continue
            for i, s in enumerate(sents(t)):
                w = re.findall(r"[^\W\d_]+", s)
                if not 3 <= len(w) <= 60 or sum(bool(re.fullmatch(r"[а-яёөӫӈңҥһԓ]+", x.lower())) for x in w) / len(w) < .9 or not keep_sent(w): continue
                R.append(row("eve", corp, u, f"{f}_{k}_{i}", s, "web crawl; see source site", corp))
    # --- Mukri
    c = pd.read_csv(X / "mukri/cordi/CORDI_merged.tsv", sep="\t", header=None, quoting=3)
    for d, name in [("Mehabad", "Mahabad"), ("Serdeşt", "Sardasht")]:
        m = c[c[6] == d]
        for f, u, t in zip(m[0], m[1], m[4]):
            if isinstance(t, str): R.append(row("ckb", "CORDI", str(f), f"cordi_{f}_{u}", t, "CC BY-SA 4.0", "Ahmadi et al. 2024, LREC-COLING (CORDI)", name))
    df = pd.DataFrame(R); df["text"] = df.text.str.strip(); df["words"] = df.text.str.split().str.len()
    df["n"] = df.text_translit.map(norm)
    held = {}
    te = pd.read_csv(ST / "phase_3/new_set/new_set_test.csv")
    for g, p in [("even1260", "even/dev_even"), ("mukr1239", "mukri_kurdish/dev_mukri")]:
        held[g] = set(te[te.glottocode == g].transcription.map(norm)) | set(pd.read_csv(ST / f"phase_2/{p}.csv").transcription.map(norm))
    hit = df.apply(lambda x: x.n in held[x.glottocode], axis=1)
    FOLD = str.maketrans({"ʃ": "s", "š": "s", "h": "s", "ɲ": "n", "ɟ": "d", "ɕ": "", "v": "b", "w": "b", "q": "k", "ɣ": "g", "ʐ": "z", "ž": "z", "ř": "r", "ł": "l", "ħ": "s", "j": ""})
    skel = lambda s: re.sub("[iɨeəɵoyuaāēīū]", "", norm(s.translate(FOLD)).translate(FOLD))
    grams = lambda s: {s[i:i+3] for i in range(len(s) - 2)}
    hs = {g: [(q, skel(q), grams(skel(q))) for q in v if len(skel(q)) >= 5] for g, v in held.items()}
    def best(x):
        k = skel(x.n); a = grams(k); b = (0, "")
        for q, sk, gr in hs[x.glottocode]:
            if sk == k: return 1.0, q
            if len(gr) >= 5 and len(a) >= 5: b = max(b, (len(gr & a) / min(len(gr), len(a)), q))
        return b
    bb = df.apply(best, axis=1); df["ov"], df["ovq"] = bb.str[0], bb.str[1]
    near = df.ov >= 0.8
    print("exact overlap", int(hit.sum()), "| folded-skeleton overlap >=.8 (dropped)", int(near.sum()))
    print(df.sort_values("ov", ascending=False).head(14)[["corpus", "ov", "n", "ovq"]].to_string())
    print("max overlap per corpus", df.groupby("corpus").ov.max().round(2).to_dict())
    df = df.drop(columns=["ov", "ovq"])
    df = df[~hit & ~near & (df.n != "")].drop_duplicates(["lang", "n"])
    print(df.groupby(["lang", "corpus"]).agg(sents=("text", "size"), words=("words", "sum"), w3=("words", lambda w: (w >= 3).sum())).to_string())
    (ROOT / "data/unlabelled").mkdir(exist_ok=True)
    df.drop(columns="n").to_parquet(ROOT / "data/unlabelled/even_mukri_unlabelled.parquet", index=False)
    # --- format check against the local test transcriptions
    for g in held:
        tt = set(w for s in te[te.glottocode == g].transcription for w in re.findall(r"[^\W\d_]+(?:͡[^\W\d_]+)*", s.lower()))
        tc = set("".join(te[te.glottocode == g].transcription.str.lower()))
        for c, x in df[df.glottocode == g].groupby("corpus"):
            ws = pd.Series([w for s in x.text_translit for w in re.findall(r"[^\W\d_]+(?:͡[^\W\d_]+)*", s.lower())])
            bad = pd.Series([ch for w in ws for ch in w if ch not in tc]).value_counts()
            print(g, c, "test word types seen:", len(tt & set(ws)), "/", len(tt), "| chars outside test inventory:", f"{bad.sum()/max(1,ws.str.len().sum()):.3%}", bad.head(8).to_dict())
        print(df[df.glottocode == g].groupby("corpus").sample(3, random_state=3)[["corpus", "text", "text_translit"]].to_string())


if __name__ == "__main__":
    main()
