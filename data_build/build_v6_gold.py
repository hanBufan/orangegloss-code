"""Gold-only control set for ByT5-XL (paper ablation: what the Claude-annotated silver data adds). Also the lexicon of ensemble/lexfix.py.
build/v6/train_v6all_gold.jsonl = the rows of build/v6/train_v6all_ts.jsonl whose pg_part is not "silver", in file order, unchanged.
Checks: no silver source, no Claude- or augmentation-made row (pg_orig claude*/aug:*), no Pakendorf Even row (even1260a / otc_even1260a).
Usage: python data_build/build_v6_gold.py"""
import json, collections, os, sys
TR = os.path.join(os.path.abspath(os.environ.get("GLOSS_WORK", ".")), "training")
SRC = os.path.join(TR, "build/v6/train_v6all_ts.jsonl"); OUT = os.path.join(TR, "build/v6/train_v6all_gold.jsonl")
EXPECTED = 13635
SOURCES = {"polygloss_addback", "sigmorphon_st", "imtvault", "japhug_grammar_data", "wav2gloss", "odin_conv", "imtvault_conv"}

keep, n_in = [], 0
for line in open(SRC, encoding="utf-8"):
    n_in += 1; r = json.loads(line)
    if r.get("pg_part") == "silver": continue
    keep.append((line if line.endswith("\n") else line + "\n", r))

for line, r in keep:
    src, orig, rid = str(r.get("source") or ""), str(r.get("pg_orig") or ""), str(r.get("id") or "")
    assert not src.startswith("silver"), f"silver source in a non-silver row: {rid} {src}"
    assert not orig.startswith("claude") and not orig.startswith("aug:"), f"machine-made row: {rid} pg_orig {orig}"
    assert "even1260a" not in rid and src != "otc_even1260a", f"Pakendorf Even row: {rid} {src}"
srcs = collections.Counter(r.get("source") for _, r in keep)
assert set(srcs) <= SOURCES, f"unexpected sources: {set(srcs) - SOURCES}"
if len(keep) != EXPECTED: print(f"WARNING: {len(keep)} rows, expected {EXPECTED}", file=sys.stderr)

with open(OUT + ".tmp", "w", encoding="utf-8") as f:
    for line, _ in keep: f.write(line)
os.replace(OUT + ".tmp", OUT)
print(f"read {n_in} rows from {os.path.relpath(SRC, TR)}; wrote {len(keep)} gold rows to {os.path.relpath(OUT, TR)}")
print("per language:")
for k, v in sorted(collections.Counter(f"{r.get('language')} ({r.get('glottocode')})" for _, r in keep).items(), key=lambda x: -x[1]): print(f"  {v:6d}  {k}")
print("per source:", dict(srcs.most_common()))
print("per pg_part:", dict(collections.Counter(r.get("pg_part") for _, r in keep).most_common()))
