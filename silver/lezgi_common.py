"""Shared pieces of the Lezgi silver-data pilot: gold loading, the held-out split, prompts, structural check."""
import os
import random, re, sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import teacher_eval as te  # noqa: E402

ROOT = Path(os.environ.get("GLOSS_WORK", ".")).resolve()
DATA = ROOT / "data"
GUIDE = Path(__file__).resolve().parent / "guides" / "lezgi_guide.md"
MODEL = "claude-opus-5-5"
N_HELD_TRAIN = 29   # the official dev has only 51 Lezgi sentences; 29 train sentences are held out with it -> 80


def gold():
    """Return (pool, held): pool = gold usable as examples during evaluation, held = 80 scored sentences.
    The 38 imtvault rows (Latin transliteration, other conventions) are left out of both."""
    devs, pools = te.load()
    dev = devs["lez"]
    dev = dev[dev.glosses != ""]
    train = pools["lez"]
    train = train[train.source != "imtvault"].reset_index(drop=True)
    ok = [i for i, r in enumerate(train.itertuples(index=False))
          if len(r.transcription.split()) == len(r.glosses.split()) >= 4]
    held_idx = set(random.Random(7).sample(ok, N_HELD_TRAIN))
    held_train = train[train.index.isin(held_idx)].copy()
    pool = train[~train.index.isin(held_idx)].reset_index(drop=True)
    held_train["id"] = "train_" + held_train["id"].astype(str)
    dev = dev.copy()
    dev["id"] = "dev_" + dev["id"].astype(str)
    held = pd.concat([dev, held_train]).reset_index(drop=True)
    return pool, held


def all_gold():
    """Every gold sentence we may use (train + dev), for the final annotation prompt."""
    pool, held = gold()
    return pd.concat([pool, held]).drop_duplicates("transcription").reset_index(drop=True)


TASK = """You are an expert field linguist producing interlinear glossed text for Lezgi (Lezgian; Cyrillic script, the
uppercase palochka Ӏ in every position). The target is the convention of one particular corpus of spoken Lezgi
narratives, which is idiosyncratic. Your job is to reproduce that corpus's habits, not to give the analysis a
grammar would give.

For each sentence you receive the transcription and, when there is one, a translation (English, Russian or
Azerbaijani). Produce:
- segmentation: the same whitespace-separated tokens in the same order, with morpheme boundaries marked by "-".
  Punctuation tokens are copied unchanged.
- glosses: exactly one gloss word per token, with exactly as many "-"-separated parts as the segmented token.
  Punctuation tokens are copied unchanged into the gloss line. Stems get a lowercase English gloss (several words
  joined by "."), grammatical morphemes get the corpus's uppercase labels.
"""

ANSWER = """
Answer with a JSON array only, one object per sentence in the same order:
{"id": ..., "segmentation": ..., "glosses": ...}
No prose and no code fences.
"""

EXAMPLES_HEAD = """
The glossed examples below are the corpus itself. They define the conventions: reuse the exact gloss and the exact
segmentation an example gives for a word form or morpheme whenever it appears; where the examples disagree with each
other, use the most frequent variant; where a morpheme is not attested, infer it from the translation and from
related forms.

<examples>
"""


def system_prompt(examples=None, guide=False):
    s = TASK
    if guide:
        s += "\n<guide>\n" + GUIDE.read_text() + "\n</guide>\n"
    if examples is not None:
        s += EXAMPLES_HEAD + "\n".join(te.fmt(r) for r in examples.itertuples(index=False)) + "</examples>\n"
    return s + ANSWER


def parts(w):
    return w.split("-")


def check(tr, seg, gl):
    """Structural validity of one annotation against its transcription."""
    t, s, g = tr.split(), str(seg).split(), str(gl).split()
    if not g or not (len(t) == len(s) == len(g)):
        return "word_count"
    for tw, sw, gw in zip(t, s, g):
        if not re.search(r"\w", tw):
            if sw != tw or gw != tw:
                return "punctuation"
            continue
        if len(parts(sw)) != len(parts(gw)):
            return "morpheme_count"
    return ""
