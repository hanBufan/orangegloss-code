"""Second Even selection: the pool sentences not yet in data/silver/even/annotations.jsonl, in priority order.

Same transliteration (`convert` from even_build_selected.py, unchanged), same dev/test overlap filter, same
columns as even_selected.parquet. Differences from the first selection:
  - length 2-16 words for the phrasebook/dictionary items of even-russian-corpus and the HSE transcripts,
    3-16 for everything else (the first selection allowed up to 20 and no 2-word phrasebook items);
  - stricter Russian filter (Russian-word share >= .15 instead of .2), plus garbled-OCR and list filters;
  - exact and near duplicates (rapidfuzz ratio >= 90 on the draft) of annotated sentences and inside the pool removed;
  - order: corpora are interleaved by weight so the Bible does not dominate; inside each group a lazy greedy pick
    prefers sentences whose stems are new to the silver (stems from the silver segmentations, stem identity from the
    dictionary data/dictionaries/even/lexicon.tsv), and short sentences (2-10 words).
The shared-task test inputs are used only for the overlap filter, never for ranking.

Usage: python silver/even_build_selected2.py
Output: data/unlabelled/even_selected2.parquet
"""
import os
import heapq, json, re, unicodedata
from collections import Counter
from pathlib import Path
from urllib.parse import urlparse

import pandas as pd
from rapidfuzz import fuzz, process

import sys as _sys
_sys.path.insert(0, str(Path(__file__).resolve().parent))
from even_build_selected import convert, norm, skeleton, grams, tier, RU, RU_END, EVK  # noqa: E402

ROOT = Path(os.environ.get("GLOSS_WORK", ".")).resolve()
DATA = ROOT / "data"
ST = ROOT / "ST2027" / "data"
INV = set("abdefgijklmnoprstuvwxzŋɟɲʃɕəɨʐʲ͡ ")

# interleaving groups: (label, weight). Higher weight = more of the early rows.
GROUPS = {"phrasebook": 3, "dict_phrase": 2, "speech": 3, "web_literary": 2.5, "pdf": 1.5, "web_yakutian": 1.2,
          "bible_stories": 1, "bible": .6, "grammar_terms": .4}


def group(r):
    c, f = r.corpus, r.file
    if c == "even_speech_hse": return "speech"
    if c == "even-russian-corpus":
        return {"source1": "grammar_terms", "source2": "dict_phrase"}.get(f, "phrasebook")
    if c == "FinePDFs": return "pdf"
    if c in ("IBT_BibleStories", "IBT_Parables"): return "bible_stories"
    if c == "IBT_Bible": return "bible"
    return "web_yakutian" if r.yak else "web_literary"


LOAN = re.compile(r"[фцщъ]|^[бвгджзклмнпрстфхцчшщ]{2}|ческ|ция|ции|ций|изм|ство")


LOAN_LAT = re.compile(r"f|ts|ʐ|z|^[bwgdɟklmnprstʃ]{2}|t͡ɕeʃk|izm|ʃtw")   # the same, on the Latin draft


RU2 = set("во время мало очень только можно нужно надо где здесь там был ещё еще все всё меня мне тебя".split())


def loanish(x):
    """Russian-looking word: letters Even lacks, a word-initial consonant cluster (Even has none), or a Russian
    derivational ending. Such words are not counted as new stems and decide the code-switch filter."""
    return bool(LOAN.search(x))


def clean(r):
    w = re.findall(r"[^\W\d_]+", r.text.lower())
    if not w: return "empty"
    short_ok = r.corpus in ("even_speech_hse", "even-russian-corpus")
    if len(w) > 16: return "too_long"
    if len(w) < (2 if short_ok else 3): return "too_short"
    if re.search(r"[\d*_=<>\[\]{}|/\\@#№%]|[a-z]", r.text.lower()): return "digits_latin_symbols"
    if sum(bool(re.fullmatch(r"[а-яёөӫӈңҥһԓҕүɵӣӯ]+", x)) for x in w) / len(w) < 1: return "non_cyrillic"
    ru = sum(x in RU or x in RU2 for x in w) + sum(bool(re.search(RU_END, x)) for x in w)
    if ru / len(w) >= .15: return "russian_or_codeswitched"
    if sum(map(loanish, w)) / len(w) > .34: return "russian_loans"
    if re.search(r"\([^)]*[^\W\d_][^)]*\)", r.text) or r.text.count("(") != r.text.count(")"): return "parenthetical"
    if sum(x in EVK for x in w): return "evenki"
    if sum(len(x) == 1 for x in w) / len(w) > .34: return "fragments"
    if max(map(len, w)) > 24 or re.search(r"(.)\1\1\1", r.text.lower()) or re.search(r"\w-\s|\s-\w", r.text):
        return "garbled"
    if len(w) >= 4 and r.text.count(",") + r.text.count(";") >= len(w) / 2: return "list"
    if r.text.isupper() and len(w) > 1: return "heading"
    if not short_ok and not re.search(r"[.!?…»”\"]\s*$", r.text): return "no_sentence_end"
    if sum(x[0].isupper() for x in re.findall(r"[^\W\d_]+", r.text)) / len(w) > .5 and not short_ok:
        return "names_or_title"
    return ""


def main():
    df = pd.read_parquet(DATA / "unlabelled" / "even_mukri_unlabelled.parquet")
    df = df[df.lang == "eve"].copy()
    df["id"] = "even_" + df.sid.astype(str)
    recs = [json.loads(l) for l in (DATA / "silver" / "even" / "annotations.jsonl").read_text().splitlines()]
    done = {r["id"] for r in recs}
    print("Even pool:", len(df), "| already annotated:", int(df.id.isin(done).sum()))
    df = df[~df.id.isin(done)].copy()
    counts = {"pool_not_annotated": len(df)}

    df["yak"] = df.text.str.contains(r"[һҥ]|дь[эауоө]|аа|ээ|оо|уу|ии|өө")
    df["reject"] = [clean(r) for r in df.itertuples()]
    rej = df.reject[df.reject != ""].value_counts().to_dict()
    print("rejected by the text filters:", rej)
    counts.update(rej)
    df = df[df.reject == ""].copy()
    tl = [tier(r) for r in df.itertuples()]
    df["tier"], df["tier_label"] = [t[0] for t in tl], [t[1] for t in tl]
    df["draft"] = [convert(r.text, r.corpus == "even_speech_hse") for r in df.itertuples()]
    df["old_translit"] = df.text_translit
    df["n_words"] = df.draft.str.split().str.len()
    bad = df.draft.map(lambda d: bool(set(d) - INV)) | (df.n_words < 2)
    print("dropped: draft outside the test character inventory or < 2 words:", int(bad.sum()))
    counts["draft_chars_or_short"] = int(bad.sum())
    df = df[~bad]

    # dev/test overlap, exactly as in even_build_selected.py
    test = pd.read_csv(ST / "phase_3" / "new_set" / "new_set_test.csv")
    test = test[test.glottocode == "even1260"]
    dev = pd.read_csv(ST / "phase_2" / "even" / "dev_even.csv")
    st = list(dev.transcription) + list(test.transcription)
    banned = {norm(s) for s in st}
    sk = [grams(skeleton(s)) for s in st]
    df["overlap"] = df.draft.map(lambda d: max(len(grams(skeleton(d)) & x) / min(len(grams(skeleton(d))), len(x))
                                               for x in sk))
    ov = df.draft.map(norm).isin(banned) | (df.overlap >= .8)
    print("dropped as dev/test overlap:", int(ov.sum()))
    counts["dev_test_overlap"] = int(ov.sum())
    df = df[~ov]

    # duplicates of annotated sentences (exact on draft/transcription, near: ratio >= 90 on the draft)
    ann = [r["draft"] for r in recs] + [r["transcription"] for r in recs]
    ex = df.draft.isin(set(ann))
    near = pd.Series(False, index=df.index)
    m = process.cdist(df.draft.tolist(), [r["draft"] for r in recs], scorer=fuzz.ratio, score_cutoff=90, workers=-1)
    near[:] = m.max(axis=1) >= 90
    d = ex | near
    print("dropped as duplicates of annotated sentences: exact", int(ex.sum()), "| near", int((near & ~ex).sum()))
    counts["dup_of_annotated_exact"], counts["dup_of_annotated_near"] = int(ex.sum()), int((near & ~ex).sum())
    df = df[~d].reset_index(drop=True)
    # inside the pool: keep the first of each near-duplicate cluster (shorter corpus groups win by order below)
    n0 = len(df)
    df = df.drop_duplicates("draft").reset_index(drop=True)
    m = process.cdist(df.draft.tolist(), df.draft.tolist(), scorer=fuzz.ratio, score_cutoff=90, workers=-1)
    drop = set()
    for i in range(len(df)):
        if i in drop: continue
        for j in m[i].nonzero()[0]:
            if j > i: drop.add(int(j))
    df = df.drop(index=sorted(drop)).reset_index(drop=True)
    print("dropped as duplicates inside the pool:", n0 - len(df))
    counts["dup_inside_pool"] = n0 - len(df)

    # known stems: first morpheme of each valid silver word; stem identity via the dictionary
    known = {w.split("-")[0].split("=")[0] for r in recs if not r["invalid"] for w in r["segmentation"].split()}
    known_long = sorted({k for k in known if len(k) >= 3}, key=len, reverse=True)
    lex = pd.read_csv(DATA / "dictionaries" / "even" / "lexicon.tsv", sep="\t", header=None, quoting=3, dtype=str, keep_default_na=False)[0]
    heads = {re.sub(r"(?<=[aeiouə])j$", "", h) for h in lex if len(h) >= 2}
    heads = {h for h in heads if len(h) >= 3}
    byfirst = {}
    for h in heads:
        byfirst.setdefault(h[:3], []).append(h)
    for v in byfirst.values():
        v.sort(key=len, reverse=True)
    kfirst = {}
    for k in known_long:
        kfirst.setdefault(k[:3], []).append(k)

    def stem(w):
        """('known'|'dict'|'unk', key)"""
        if LOAN_LAT.search(w):
            return None
        if w in known or any(w.startswith(k) for k in kfirst.get(w[:3], [])):
            return None
        for h in byfirst.get(w[:3], []):
            if w.startswith(h):
                return h if h not in known else None
        return "?" + w[:5] if len(w) >= 4 else None

    df["stems"] = [{s for s in map(stem, d.split()) if s} for d in df.draft]
    df["group"] = [group(r) for r in df.itertuples()]

    def len_score(n):
        return 1.5 if 2 <= n <= 10 else -0.15 * (n - 10)

    def gain(stems, covered):
        return sum(1 if not s.startswith("?") else .5 for s in stems - covered)

    # lazy greedy per group, interleaved by weight
    covered = set()
    heaps = {}
    for g, sub in df.groupby("group"):
        h = [(-(min(gain(r.stems, covered), 4) + len_score(r.n_words)), i) for i, r in sub.iterrows()]
        heapq.heapify(h)
        heaps[g] = h
    taken = {g: 0 for g in heaps}
    order = []
    while any(heaps.values()):
        g = min((g for g in heaps if heaps[g]), key=lambda g: taken[g] / GROUPS[g])
        h = heaps[g]
        while True:
            negp, i = heapq.heappop(h)
            r = df.loc[i]
            p = min(gain(r.stems, covered), 4) + len_score(r.n_words)
            if not h or p >= -h[0][0] - 1e-9:
                break
            heapq.heappush(h, (-p, i))
        order.append(i)
        covered |= r.stems
        taken[g] += 1
    sel = df.loc[order].reset_index(drop=True)
    sel["order"] = range(len(sel))
    assert sel.id.is_unique and not sel.id.isin(done).any()
    keep = ["id", "order", "tier", "tier_label", "corpus", "file", "sid", "dialect", "text", "draft", "old_translit",
            "translation_ru", "n_words", "overlap", "licence", "citation"]
    sel[keep].to_parquet(DATA / "unlabelled" / "even_selected2.parquet", index=False)

    newst = [len(s) for s in sel.stems]
    print(f"selected {len(sel)} sentences, {int(sel.n_words.sum())} words, mean {sel.n_words.mean():.1f} words;"
          f" with Russian translation {int((sel.translation_ru.str.len() > 0).sum())}")
    print("new dictionary stems (not in silver) covered:", len({s for x in sel.stems for s in x if not s.startswith('?')}),
          "| unmatched word prefixes:", len({s for x in sel.stems for s in x if s.startswith('?')}))
    print("by group:", sel.group.value_counts().to_dict())
    for k in (500, 1000, 2000):
        print(f"first {k}:", sel.head(k).group.value_counts().to_dict())
    print("counts:", counts)
    for r in sel.head(15).itertuples():
        print(f"  [{r.group}] {r.text}\n      -> {r.draft}   | {r.translation_ru}")


if __name__ == "__main__":
    main()
