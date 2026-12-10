"""Check training / eval / retrieval jsonl files for Even data derived from Pakendorf's glossed collection, which the submitted
models do not use.

  python data_build/check_no_pakendorf.py FILE [FILE ...]      (exit 1 if any file is not clean)

Flags, per file:
  pak_rows    lines that mention an `even1260a` id or the source `otc_even1260a` (Pakendorf's own glosses,
              also when they sit inside a retrieval context of another row)
  v2_silver   Even `silver_even` rows whose glosses differ from the first Even silver (training/build/v6/even_rows_v6.jsonl),
              i.e. rows from annotations_v2.jsonl, whose teacher had Pakendorf glosses in its prompt
It cannot see v2 silver that was pasted into another row's context without its id."""
import os
import json, sys
from pathlib import Path

B = Path(os.environ.get("GLOSS_WORK", ".")).resolve() / "training" / "build"
OK = {}
for l in open(B / "v6" / "even_rows_v6.jsonl", encoding="utf-8"):
    r = json.loads(l); OK[r["id"]] = r["glosses"]
for l in list(open(B / "v6" / "silver_heldout.jsonl", encoding="utf-8")) + list(open(B / "v6" / "silver_all.jsonl", encoding="utf-8")):   # v6 silver: all from the old teacher
    r = json.loads(l)
    if r.get("language") == "Even": OK.setdefault(r["id"], r["glosses"])

if (B / "v6" / "even_pool2_rows.jsonl").exists():          # extra Even pool sentences glossed with the version-1 guide (no Pakendorf)
    for l in open(B / "v6" / "even_pool2_rows.jsonl", encoding="utf-8"):
        r = json.loads(l); OK[r["id"]] = r["glosses"]
bad = 0
for f in sys.argv[1:]:
    pak = v2 = n = even = 0
    for l in open(f, encoding="utf-8"):
        n += 1
        if "even1260a" in l: pak += 1; continue
        if '"Even"' not in l: continue
        r = json.loads(l)
        if r.get("language") != "Even": continue
        even += 1
        if str(r.get("source", "")).startswith("silver_even"):
            i = r["id"].split("#")[0]
            if OK.get(i) != r.get("glosses"): v2 += 1
    clean = not (pak or v2); bad += not clean
    print(f"{'clean' if clean else 'NOT CLEAN':9s} {f}  rows={n} even={even} pak_rows={pak} v2_silver={v2}")
sys.exit(1 if bad else 0)
