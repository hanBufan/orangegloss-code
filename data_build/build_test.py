"""Shared-task test inputs (ST2027 phase_3, no glosses) -> training/build/test/test.jsonl in the eval row format.
Language names are mapped to the names used in training (they go into the prompt; e.g. test says 'Gitxsan', 'Lezgian').
INFERENCE ONLY: never use these rows (or predictions on them) for training; no test pseudo-labelling.
Usage: python data_build/build_test.py"""
import os, json, pandas as pd
R = os.path.abspath(os.environ.get("GLOSS_WORK", "."))
names = {}
for l in open(f"{R}/training/build/v4/train_v4.jsonl", encoding="utf-8"):
    r = json.loads(l); names.setdefault(r["glottocode"], r["language"])
out = []
for track in ("existing_set", "new_set"):
    d = pd.read_csv(f"{R}/ST2027/data/phase_3/{track}/{track}_test.csv", dtype=str, keep_default_na=False)
    for r in d.to_dict("records"):
        out.append({"id": r["id"], "track": track, "transcription": r["transcription"], "translation": r["translation"] or None,
                    "glottocode": r["glottocode"], "language": names[r["glottocode"]], "language_test": r["language"],
                    "metalanguage": r["metalanguage"] or None, "glosses": "", "pg_part": "test"})
with open(f"{R}/training/build/test/test.jsonl", "w", encoding="utf-8") as f:
    for o in out: f.write(json.dumps(o, ensure_ascii=False) + "\n")
import collections; print(len(out), collections.Counter((o["language_test"], o["language"]) for o in out))
