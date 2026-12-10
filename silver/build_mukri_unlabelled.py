"""Build the unlabelled Mukri Kurdish table from CORDI (Mahabad utterances, Arabic script).

Each utterance is transliterated to Latin with KLPT, then remapped towards the spelling used in the
shared-task Mukri files (Öpengin-style: ā ē ī ū č š ž ř ł ħ ʕ ö). The result is a *draft*: Arabic-script
Kurdish does not write the short vowel i, and the glide/vowel choice for و and ی is heuristic, so the
annotation step is expected to correct the draft against the Arabic original.

Usage: python silver/build_mukri_unlabelled.py
Output: data/unlabelled/mukri_cordi.parquet
"""
import os
import csv, re, unicodedata
from collections import Counter
from pathlib import Path

import pandas as pd
from klpt.transliterate import Transliterate

ROOT = Path(os.environ.get("GLOSS_WORK", ".")).resolve()
DATA = ROOT / "data"
SRC = DATA / "external" / "cordi" / "CORDI_merged.tsv"
DIALECTS = {"Mehabad": "Mahabad (Mukri)", "Serdeşt": "Sardasht"}

# KLPT Latin (Hawar-style) -> shared-task spelling. Order matters: c -> j must not re-map the j -> ž output.
CHAR_MAP = [("j", "ž"), ("c", "j"), ("ç", "č"), ("ş", "š"), ("a", "ā"), ("ê", "ē"), ("î", "ī"), ("û", "ū"),
            ("ḧ", "ħ"), ("ẍ", "ġ"), ("'", "ʕ"), ("’", "ʕ"), ("ë", "ʕ")]
CONS = "bčdfgġhħjklłmnpqrřsštvxzžʕ"


def remap(s):
    s = s.lower()
    out = []
    table = dict(CHAR_MAP)
    for ch in s:
        out.append(table.get(ch, ch))
    s = "".join(out)
    # Mukri ö corresponds to standard wê after a consonant (kwêr -> kör, gwê -> gö)
    s = re.sub(rf"(?<=[{CONS}])wē", "ö", s)
    # the shared-task files carry no punctuation
    s = re.sub(r"[^\w\s_]", " ", s)
    return re.sub(r"\s+", " ", s).strip()


def norm(s):
    return re.sub(r"[\W_]+", "", unicodedata.normalize("NFKC", str(s)).lower())


def main():
    csv.field_size_limit(10 ** 9)
    rows = []
    with open(SRC, encoding="utf-8") as f:
        for r in csv.reader(f, delimiter="\t"):
            if len(r) >= 7 and r[6] in DIALECTS:
                rows.append({"episode": r[0], "utterance": r[1], "gender": r[2], "age": r[3],
                             "arabic": re.sub(r"\s+", " ", r[4]).strip(), "dialect": DIALECTS[r[6]]})
    df = pd.DataFrame(rows)
    print("utterances by dialect:", df.dialect.value_counts().to_dict())
    df["n_words"] = df.arabic.str.split().str.len()
    df = df[(df.n_words >= 3) & (df.n_words <= 25)].drop_duplicates("arabic")
    print("after length filter (3-25 words) and dedupe:", df.dialect.value_counts().to_dict())

    tr = Transliterate("Sorani", "Arabic", target_script="Latin")
    def safe(text):
        """KLPT raises on some tokens; fall back to word-by-word and give up on the sentence if that fails."""
        try:
            return tr.transliterate(text)
        except Exception:
            out = []
            for w in text.split():
                try:
                    out.append(tr.transliterate(w))
                except Exception:
                    return ""
            return " ".join(out)

    df["klpt_latin"] = df.arabic.map(safe)
    df["draft"] = df.klpt_latin.map(remap)
    bad = (df.klpt_latin == "") | df.draft.str.contains(r"[\u0600-\u06FF]")
    print("dropped because transliteration failed or left Arabic letters:", int(bad.sum()))
    df = df[~bad]
    digits = df.draft.str.contains(r"\d")
    print("dropped for containing digits:", int(digits.sum()))
    df = df[~digits]
    df = df[df.draft.str.split().str.len() >= 3]

    # nothing here may coincide with a shared-task sentence
    st = ROOT / "ST2027" / "data"
    test = pd.read_csv(st / "phase_3" / "new_set" / "new_set_test.csv")
    test = test[test.glottocode == "mukr1239"]
    dev = pd.read_csv(st / "phase_2" / "mukri_kurdish" / "dev_mukri.csv")
    banned = set(test.transcription.map(norm)) | set(dev.transcription.map(norm))
    hit = df.draft.map(norm).isin(banned)
    print("dropped as matching a dev/test transcription:", int(hit.sum()))
    df = df[~hit]

    # how close is the draft spelling to the shared-task spelling? (inputs only, no labels involved)
    ours = Counter(w for s in df.draft for w in s.split())
    theirs = Counter(w for s in list(dev.transcription) + list(test.transcription) for w in s.replace("_", " ").split())
    found = [w for w in theirs if w in ours]
    print(f"shared-task word types also in the draft corpus: {len(found)}/{len(theirs)} "
          f"({sum(theirs[w] for w in found)}/{sum(theirs.values())} tokens)")
    print("frequent shared-task words missing from the draft:",
          [w for w, _ in theirs.most_common(80) if w not in ours][:40])
    chars = Counter("".join(df.draft))
    print("draft characters outside the shared-task inventory:",
          {c: n for c, n in chars.most_common() if c not in set("".join(theirs)) and not c.isspace()})

    out = DATA / "unlabelled"
    out.mkdir(parents=True, exist_ok=True)
    df["licence"] = "CC BY-SA 4.0"
    df["source"] = "CORDI (Ahmadi et al. 2024)"
    df.to_parquet(out / "mukri_cordi.parquet", index=False)
    print("wrote", out / "mukri_cordi.parquet", len(df), "sentences,", int(df.draft.str.split().str.len().sum()), "words")
    for r in df.sample(6, random_state=0).itertuples():
        print("  ", r.arabic, "\n     ->", r.draft)


if __name__ == "__main__":
    main()
