"""Training rows from the teacher-made silver sets of the surprise languages.

  python surprise/build_surprise_silver.py [--batch2]   ->  $GLOSS_WORK/training/build/surprise/silver_{sakha,shughni}[2].jsonl

Input: data/silver/{sakha,shughni}/annotations.jsonl (teacher: Claude, effort low, guide + the two official dev sentences).
A row is kept if it is structurally valid, marked ok, its tiers interleave, and its transcription does not equal or
nearly equal (ratio >= 88 on folded text of 15+ characters) a surprise test or dev sentence. The test set is never annotated.
Shughni rows carry the Russian translation (the test gives Russian), Sakha rows the English one.

Second batch (`--batch2`): silver_{sakha,shughni}.jsonl of the first run are left as they
are; rows annotated after it (annotations.jsonl additions and annotations2.jsonl) go through the same filters into
silver_{sakha,shughni}2.jsonl, source `silver_<lang>2`, with no text repeated from the first file."""
import os
import collections, importlib, json, sys
from pathlib import Path
import pandas as pd
from rapidfuzz import fuzz, process
sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "data_build"))
from common import clean, fold, interleave

R = Path(os.environ.get("GLOSS_WORK", ".")).resolve(); S = R / "data/external/st2027_surprise"; O = R / "training/build/surprise"
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "silver"))          # the annotators' own check() is re-run: stored `invalid` can be out of date
CFG = {"sakha": ("yaku1245", "Sakha", "English", ["dev_sakha.csv", "sakha_test.csv"]),
       "shughni": ("shug1248", "Shughni", "Russian", ["dev_shughni.csv", "shughni_test.csv"])}
B2 = "--batch2" in sys.argv
ONLY = [a for a in sys.argv[1:] if a in CFG]          # e.g. `--batch2 shughni`: build one language only
for key, (gc, lang, meta, files) in CFG.items():
    if ONLY and key not in ONLY: continue
    f = R / "data/silver" / key / "annotations.jsonl"
    if not f.exists(): print(key, "no annotations yet"); continue
    done = {}
    if B2:
        done = {x["id"]: fold(x["transcription"]) for x in map(json.loads, open(O / f"silver_{key}.jsonl", encoding="utf-8"))}
    f2 = f.with_name("annotations2.jsonl")
    lines = list(open(f, encoding="utf-8")) + (list(open(f2, encoding="utf-8")) if B2 and f2.exists() else [])
    held = [fold(t) for x in files for t in pd.read_csv(S / x).transcription]
    check = importlib.import_module(f"{key}_annotate").check
    exact, long_ = set(held), [h for h in held if len(h) >= 15]
    rep, out, ids, seen = collections.Counter(), [], set(), set(done.values())
    for line in lines:
        try: r = json.loads(line)
        except Exception: rep["unparsable"] += 1; continue
        rep["read"] += 1
        if r["id"] in ids: rep["duplicate_id"] += 1; continue
        ids.add(r["id"])
        if r["id"] in done: rep["in_first_file"] += 1; continue
        if r.get("ok") is False: rep["not_ok"] += 1; continue
        bad_ = check(r)
        if bad_: rep["invalid:" + bad_] += 1; continue
        t, s, g = clean(r.get("transcription")), clean(r.get("segmentation")), clean(r.get("glosses"))
        tgt = interleave(s, g) if t and s and g else None
        if not tgt: rep["no_interleave"] += 1; continue
        ft = fold(t)
        if ft in exact: rep["equals_test_or_dev"] += 1; continue
        if len(ft) >= 15 and process.extractOne(ft, long_, scorer=fuzz.ratio, score_cutoff=88): rep["near_test_or_dev"] += 1; continue
        if ft in seen: rep["duplicate_text"] += 1; continue
        seen.add(ft); rep["kept"] += 1
        out.append({"id": r["id"], "source": f"silver_{key}" + ("2" if B2 else ""), "transcription": t, "segmentation": s, "glosses": g,
                    "translation": clean(r.get("translation")), "glottocode": gc, "language": lang, "metalanguage": meta,
                    "pg_part": "silver", "pg_orig": r.get("model", ""), "target": tgt, "repeat": 1, "licence": r.get("licence", "")})
    with open(O / (f"silver_{key}2.jsonl" if B2 else f"silver_{key}.jsonl"), "w", encoding="utf-8") as h:
        for x in out: h.write(json.dumps(x, ensure_ascii=False) + "\n")
    print(key, dict(rep), dict(collections.Counter(x["licence"] for x in out)))
    cc = R / "data/silver" / key / "closed_class_rows.jsonl"
    if B2 and cc.exists():
        # single-word rows for closed-class forms attested 3+ times in the valid silver with one stable analysis
        # (silver/shughni_closed_class.py); no translation; optional add-on
        rows = []
        for i, x in enumerate(map(json.loads, open(cc, encoding="utf-8"))):
            w, sg, gl = clean(x["form"]), clean(x["segmentation"]), clean(x["glosses"])
            tgt = interleave(sg, gl)
            if not tgt or fold(w) in exact: continue
            rows.append({"id": f"{key}_cc_{i:03d}", "source": f"silver_{key}_cc", "transcription": w, "segmentation": sg, "glosses": gl,
                         "translation": "", "glottocode": gc, "language": lang, "metalanguage": meta, "pg_part": "silver",
                         "pg_orig": "closed_class", "target": tgt, "repeat": 1, "licence": "derived from the silver rows"})
        with open(O / f"closed_class_{key}.jsonl", "w", encoding="utf-8") as h:
            for x in rows: h.write(json.dumps(x, ensure_ascii=False) + "\n")
        print(key, "closed-class rows", len(rows))
