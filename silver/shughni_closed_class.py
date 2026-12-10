"""Single-word training rows for Shughni closed-class words (surprise track). No model call.

A word counts as closed-class when every morpheme of its silver gloss is a closed-class label (pronoun and
demonstrative labels, person clitics and endings, case and other clitics, particles; list CLOSED below), or when it
is a single morpheme whose segmentation is one of the adpositions, copula or existential forms the guide names
(GUIDE_WORDS). Forms are taken only from the valid silver rows (annotations.jsonl, annotations2.jsonl) and kept only if
the form also occurs in the dev transcriptions or in the original text of the first or second selection. The test
file is not read.

For each form (lowercased transcription word) the analysis (segmentation, glosses) the valid silver rows give it most
often is kept if it covers >= 70% of the form's occurrences and the form occurs >= 3 times; otherwise the form is
skipped (listed in closed_class_skipped.jsonl with the reason).

Usage: python silver/shughni_closed_class.py
Output: data/silver/shughni/closed_class_rows.jsonl (form, segmentation, glosses, count, share)
"""
import os
import json, re, sys
from collections import Counter, defaultdict
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from shughni_annotate import words, parts, is_label  # noqa: E402

ROOT = Path(os.environ.get("GLOSS_WORK", ".")).resolve()
DATA = ROOT / "data"
SIL = DATA / "silver" / "shughni"
MIN_COUNT, MIN_SHARE = 3, 0.70

CLOSED = re.compile(r"(PRN\.[12](SG|PL)(\.O)?|REFL|D[123](\.[MF])?\.(SG|PL)(\.O)?|[123](SG|PL)|PRS\.[123](SG|PL)|"
                    r"LOC|DAT|SUP|ADD[12]|COORD[12]|FUT|Q|REL|COMP|NEG|PROH|EMPH|DOWN)")
GUIDE_WORDS = {"az", "as", "tar", "pi", "qati", "xez", "ba", "dar", "bayn", "ar", "at", "ca", "idi", "idê", "mis",
               "yast", "nist", "vud", "sat", "sut"}


def closed(seg, gl):
    ms = parts(gl)
    if all(is_label(m) and CLOSED.fullmatch(m) for m in ms):
        return True
    return len(ms) == 1 and seg in GUIDE_WORDS


def main():
    recs = []
    for name in ("annotations.jsonl", "annotations2.jsonl"):
        f = SIL / name
        if f.exists():
            recs += [json.loads(l) for l in f.read_text().splitlines()]
    valid = [r for r in recs if r["ok"] and not r["invalid"]]

    attested = set()
    for t in pd.read_csv(DATA / "external" / "st2027_surprise" / "dev_shughni.csv").transcription:
        attested |= set(words(t))
    for sel in ("shughni_selected.parquet", "shughni_selected2.parquet"):
        p = DATA / "unlabelled" / sel
        if p.exists():
            for t in pd.read_parquet(p).text:
                attested |= set(words(t))

    ana = defaultdict(Counter)
    for r in valid:
        for tw, sw, gw in zip(words(r["transcription"]), r["segmentation"].split(), r["glosses"].split()):
            ana[tw][(sw, gw)] += 1

    kept, skipped = [], []
    for form, c in ana.items():
        (seg, gl), n = c.most_common(1)[0]
        if not closed(seg, gl):
            continue
        tot = sum(c.values())
        row = {"form": form, "segmentation": seg, "glosses": gl, "count": tot, "share": round(n / tot, 3)}
        if form not in attested:
            skipped.append({**row, "reason": "not in dev or selection text"})
        elif tot < MIN_COUNT:
            skipped.append({**row, "reason": f"fewer than {MIN_COUNT} occurrences"})
        elif n / tot < MIN_SHARE:
            skipped.append({**row, "reason": "silver disagrees", "analyses": [f"{s} / {g}: {k}" for (s, g), k in c.most_common(4)]})
        else:
            kept.append(row)
    kept.sort(key=lambda r: -r["count"])
    with (SIL / "closed_class_rows.jsonl").open("w") as f:
        for r in kept:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    with (SIL / "closed_class_skipped.jsonl").open("w") as f:
        for r in sorted(skipped, key=lambda r: -r["count"]):
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    print(f"valid silver rows {len(valid)} | closed-class forms kept {len(kept)}, skipped {len(skipped)}:",
          dict(Counter(r["reason"] for r in skipped)))
    for r in kept[:40]:
        print(r)


if __name__ == "__main__":
    main()
