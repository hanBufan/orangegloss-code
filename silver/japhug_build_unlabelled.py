"""Build the Japhug unlabelled set from Pangloss (HF Lacito/pangloss, config japh1234) and remove overlap.

Reads   data/external/pangloss_japhug/{train,validation,test}.parquet (text columns only, see
        japhug_download_pangloss.py)
Writes  data/unlabelled/japhug_pangloss.parquet           kept sentences
        data/unlabelled/japhug_pangloss_dropped.parquet   sentences removed for overlap, with the reason
        data/unlabelled/japhug_pangloss_goldmatch.parquet best Pangloss match of every train/dev/test sentence

Normalisation to the task spelling (checked on 400 train sentences found verbatim in Pangloss: 384 word-identical
after it): NFD and strip accents (Pangloss marks stress, tú-wɣ-), lowercase, h after p t k c q s ɕ ʂ -> ʰ,
punctuation/quotes removed. Pangloss hyphens are kept as `seg_hint` (95% of gold boundaries are there; gold splits
a few more derivational prefixes); `text_norm` is the same without hyphens, i.e. the task's transcription line.

Overlap rule: the shared-task test story may not be used, and train/dev sentences must not be re-annotated.
Usage: python -I silver/japhug_build_unlabelled.py
"""
import os
import re, sys, unicodedata
from pathlib import Path

import numpy as np
import pandas as pd
from rapidfuzz import fuzz, process

ROOT = Path(os.environ.get("GLOSS_WORK", ".")).resolve()
DATA = ROOT / "data"
LICENCE = "CC BY-NC-SA 4.0"
CITATION = ("Jacques, Guillaume. Japhug corpus, Pangloss Collection (CNRS-LACITO), https://pangloss.cnrs.fr/corpus/Japhug ; "
            "as packaged in the Hugging Face dataset Lacito/pangloss (config japh1234): Guillaume, Wisniewski, Macaire, "
            "Jacques, Michaud, Galliot, Coavoux, Rossato, Nguyen & Fily 2022, Fine-tuning pre-trained models for "
            "Automatic Speech Recognition: experiments on a fieldwork corpus of Japhug, ComputEL-5.")
ALPHABET = set("abcdefghijklmnopqrstuvwxyzɯɤɕʰʑɣŋʁɲβχɟɬʂʐɴɢ")
DIRTY = re.compile(r"[\d/()\[\]{}X&_|+%?]|[⺀-鿿]|\.\.\.")


def norm(s, hyphens=True):
    s = unicodedata.normalize("NFD", str(s)).replace("﻿", "").lower()
    s = re.sub(r"[̀-ͯ]", "", s)
    s = s.replace("ɡ", "g")
    s = re.sub(r"(?<=[ptkcqsɕʂ])h", "ʰ", s)
    s = re.sub(r"[^\w\s=-]|[\d_]", " ", s)
    s = " ".join(w.strip("-=") for w in s.split())
    s = " ".join(s.split())
    return s if hyphens else re.sub(r"[-=]", "", s)


def key(s):
    return re.sub(r"[\s=-]", "", norm(s))


def ngrams(ws, n):
    return {tuple(ws[i:i + n]) for i in range(len(ws) - n + 1)}


def main():
    src = DATA / "external" / "pangloss_japhug"
    d = pd.concat([pd.read_parquet(src / f"{s}.parquet") for s in ("train", "validation", "test")])
    d = d.fillna("").reset_index(drop=True)
    d["recording"] = d.path.str.extract(r"^(cocoon-[0-9a-f-]+)")[0]
    d["sent_no"] = d.path.str.extract(r"(\d+)\.wav")[0].astype(int)
    d = d.sort_values(["recording", "sent_no"]).reset_index(drop=True)
    d["id"] = "pangloss_" + d.path.str.replace(".wav", "", regex=False).str.replace("cocoon-", "", regex=False)
    d["text"] = d.sentence
    d["seg_hint"] = d.sentence.map(norm)
    d["text_norm"] = d.sentence.map(lambda s: norm(s, False))
    d["key"] = d.sentence.map(key)
    d["n_words"] = d.text_norm.str.split().str.len()
    d["clean"] = ~d.sentence.str.contains(DIRTY) & d.text_norm.map(lambda s: set(s.replace(" ", "")) <= ALPHABET)
    d["licence"], d["citation"], d["source"] = LICENCE, CITATION, "Lacito/pangloss (HF), config japh1234"
    d = d.rename(columns={"split": "hf_split"})

    st = ROOT / "ST2027" / "data"
    test = pd.read_csv(st / "phase_3" / "new_set" / "new_set_test.csv")
    gold = {"test": test[test.glottocode == "japh1234"],
            "dev": pd.read_csv(st / "phase_2" / "japhug" / "dev_japhug.csv"),
            "train": pd.read_csv(st / "phase_2" / "japhug" / "train_japhug.csv")}
    # PolyGloss train (IMTVault rows = examples of Jacques' grammar, many taken from these recordings): already gold
    pg = pd.read_parquet(ROOT / "hf_data" / "polygloss-corpus" / "data" / "train-00000-of-00001.parquet")
    pg = pg[pg.glottocode == "japh1234"].reset_index(drop=True)
    gold["polygloss"] = pg.assign(id=pg.id.astype(str) if "id" in pg else "pg_" + pg.index.astype(str))
    # thresholds: (ratio, partial_ratio for containment); the test ones are deliberately loose
    TH = {"test": (70, 85), "dev": (85, 92), "train": (85, 92), "polygloss": (85, 92)}
    MINLEN = 12  # characters, for the containment test
    pk = d.key.tolist()
    plen = d.key.str.len().to_numpy()
    d["drop"] = ""
    gm = []
    for name, g in gold.items():
        gk = [key(x) for x in g.transcription]
        glen = np.array([len(k) for k in gk])
        r = process.cdist(gk, pk, scorer=fuzz.ratio, workers=-1, dtype=np.uint8)
        p = process.cdist(gk, pk, scorer=fuzz.partial_ratio, workers=-1, dtype=np.uint8)
        ok_len = np.minimum.outer(glen, plen) >= MINLEN
        hit = (r >= TH[name][0]) | ((p >= TH[name][1]) & ok_len)
        col = hit.any(axis=0)
        best = r.argmax(axis=0)
        d[f"sim_{name}"] = r.max(axis=0)
        d.loc[col & (d["drop"] == ""), "drop"] = name
        bi = r.argmax(axis=1)
        gm.append(pd.DataFrame({"set": name, "id": g.id.values, "transcription": g.transcription.values,
                                "translation": g.translation.fillna("").values,
                                "best_ratio": r.max(axis=1), "best_partial": np.where(ok_len, p, 0).max(axis=1),
                                "n_pangloss_hits": hit.sum(axis=1), "pangloss_id": d.id.values[bi],
                                "recording": d.recording.values[bi], "pangloss_text": d.text.values[bi]}))
    # extra guard for the test story: any shared word 4-gram
    t4 = set().union(*[ngrams(norm(x, False).split(), 4) for x in gold["test"].transcription])
    share = d.text_norm.map(lambda s: bool(ngrams(s.split(), 4) & t4))
    d.loc[share & (d["drop"] == ""), "drop"] = "test_4gram"
    dup = d.duplicated("key") & (d["drop"] == "")
    d.loc[dup, "drop"] = "duplicate"
    d.loc[(d.n_words == 0) & (d["drop"] == ""), "drop"] = "empty"

    gm = pd.concat(gm)
    cols = ["id", "recording", "sent_no", "text", "text_norm", "seg_hint", "translation_fr", "translation_zh",
            "n_words", "clean", "hf_split", "sim_test", "sim_dev", "sim_train", "sim_polygloss", "source", "licence", "citation"]
    out = DATA / "unlabelled"
    d[d["drop"] == ""][cols].to_parquet(out / "japhug_pangloss.parquet", index=False)
    d[d["drop"] != ""][cols + ["drop"]].to_parquet(out / "japhug_pangloss_dropped.parquet", index=False)
    gm.to_parquet(out / "japhug_pangloss_goldmatch.parquet", index=False)

    print("pangloss sentences", len(d), "recordings", d.recording.nunique())
    print("dropped:", d["drop"].value_counts().to_dict())
    k = d[d["drop"] == ""]
    print("kept", len(k), "| clean", int(k.clean.sum()), "| clean & 3-30 words", int((k.clean & k.n_words.between(3, 30)).sum()),
          "| with fr", int((k.translation_fr != "").sum()), "| with zh", int((k.translation_zh != "").sum()))
    for name in gold:
        g = gm[gm.set == name]
        print(f"{name}: {len(g)} sentences | exact (ratio 100) {(g.best_ratio == 100).sum()} | matched by rule "
              f"{(g.n_pangloss_hits > 0).sum()} | max ratio {g.best_ratio.max()} | recordings among matches "
              f"{g[g.n_pangloss_hits > 0].recording.nunique()}")
        print("   ratio histogram:", pd.cut(g.best_ratio, [0, 50, 60, 70, 80, 90, 99, 100]).value_counts().sort_index().to_dict())


if __name__ == "__main__":
    main()
