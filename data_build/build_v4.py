"""v4 build: gold + silver with convention mapping (silver/convention_map.py). Off-convention gold rows from ODIN and imtvault are
rewritten into the official ST2027 labels where a rule exists (Tsou, Amis, Even, Gitksan) and dropped otherwise (Lezgi: Latin
script; Ainu, Nyangbo: a handful of broken rows; rows that do not align). Amis and Tsou silver labels are rewritten the same way,
because the teacher copied ODIN-style labels (Nom, Obl, R, Irr, ...) from its examples. Converted gold has source *_conv.
Leak check against test and dev, then the silver training set and the 240 held-out silver rows (build/v4/silver_heldout.jsonl),
which later builds reuse. Reads only id/transcription/translation of the test files, never glosses.
Reads data/silver/*/annotations.jsonl read-only (append-only files; a partial last line is tolerated).
Usage: python data_build/build_v4.py"""
import os
import json, glob, collections
import pandas as pd
from pathlib import Path
from rapidfuzz import fuzz, process
from common import *
R = Path(os.environ.get("GLOSS_WORK", ".")).resolve(); B = R/"training/build"; O = B/"v4"; V = "v4"; O.mkdir(exist_ok=True)
import sys; sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "silver")); import convention_map as cm
SILVER_MAP = {"ami": "ami", "tsu": "tsu"}; silver_changed = collections.Counter(); S = R/"data/silver"
FILES = {"ami":"ami/annotations.jsonl","tsu":"tsu/annotations.jsonl","mukri":"mukri/annotations.jsonl","japhug":"japhug/annotations.jsonl",
         "even":"even/annotations.jsonl","lezgi":"lezgi/annotations.jsonl","gitksan_sent":"gitksan/annotations_sentences.jsonl","gitksan_pb":"gitksan/gitksan_silver.jsonl"}
USE = ["id","transcription","translation","glottocode"]
te = pd.concat([pd.read_csv(f, usecols=lambda c: c in USE) for f in glob.glob(str(R/"ST2027/data/phase_3/*/*.csv"))])
dv = pd.concat([pd.read_csv(f, usecols=lambda c: c in USE) for f in glob.glob(str(R/"ST2027/data/phase_2/*/dev_*.csv"))+[str(R/"ST2027/data/phase_1/st_phase_1_dev.csv")]])
ev = pd.read_json(B/"gold_eval.jsonl", lines=True)   # full eval still feeds the leak filter below
def off_convention(source, glottocode): return source == "odin" or (source == "imtvault" and glottocode != "japh1234")
bad_t, bad_r = collections.defaultdict(set), collections.defaultdict(set)
for d in (te, dv, ev):
    for g, t, r in zip(d.glottocode, d.transcription, d.translation):
        if isinstance(t, str): bad_t[g].add(fold(t))
        if isinstance(r, str) and len(fold(r)) > 15: bad_r[g].add(fold(r))
GC = {"ami":"amis1246","tsu":"tsou1248","mukri":"mukr1239","japhug":"japh1234","even":"even1260","lezgi":"lezg1247","gitksan_sent":"gitx1241","gitksan_pb":"gitx1241"}
out, report = [], {}
for key, rel in FILES.items():
    f = S/rel
    if not f.exists(): continue
    g = GC[key]; rep = collections.Counter(); ids = set(); tests = [x for x in bad_t[g] if len(x) >= 15]
    for line in open(f, encoding="utf-8"):
        try: r = json.loads(line)
        except Exception: rep["unparsable"] += 1; continue
        rep["read"] += 1
        if r.get("glottocode", g) != g: rep["glottocode_mismatch"] += 1; continue
        if r["id"] in ids: rep["duplicate_id"] += 1; continue
        ids.add(r["id"])
        if r.get("invalid"): rep["invalid"] += 1; continue
        if r.get("ok") is False: rep["not_ok"] += 1; continue
        t, s, gl = clean(r.get("transcription")), clean(r.get("segmentation")), clean(r.get("glosses"))
        if key in SILVER_MAP:
            new = cm.map_glosses(SILVER_MAP[key], s, gl); silver_changed[key] += new != gl; gl = new
        tgt = interleave(s, gl) if t and s and gl else None
        if not t or not gl: rep["empty"] += 1; continue
        if not tgt:                                   # valid row whose tiers do not interleave (Japhug reduplication): glosses-only example
            rep["glosses_only"] += 1
        ft, fr = fold(t), fold(r.get("translation") or "")
        if ft in bad_t[g]: rep["equals_test_or_dev"] += 1; continue
        if len(fr) > 15 and fr in bad_r[g]: rep["translation_equals_test_or_dev"] += 1; continue
        if len(ft) >= 15 and tests:
            m = process.extractOne(ft, tests, scorer=fuzz.ratio, score_cutoff=88)
            if m: rep["near_test_or_dev_ratio88"] += 1; continue
            if any(x in ft for x in tests): rep["contains_test_or_dev"] += 1; continue
        rep["kept"] += 1
        out.append({"id": r["id"], "source": "silver_"+key, "transcription": t, "segmentation": s, "glosses": gl, "translation": clean(r.get("translation")),
                    "glottocode": g, "language": "Gitxsan" if g=="gitx1241" else LANGS[g], "metalanguage": "English", "pg_part": "silver", "pg_orig": r.get("model"), "target": tgt,
                    "licence": str(r.get("licence") or "")})
    report[key] = dict(rep)
# deterministic held-out slice: 60 rows per language without gold dev of useful size; never trained on (student-teacher agreement, NOT gold accuracy)
import random
random.seed(1)
HO = {"amis1246","tsou1248","even1260","mukr1239"}
hold, train = [], []
for g in sorted({r["glottocode"] for r in out}):
    rs = [r for r in out if r["glottocode"] == g]; random.shuffle(rs)
    k = 60 if g in HO else 0
    # keep held-out translations/transcriptions out of train
    h = rs[:k]; hk = {fold(r["transcription"]) for r in h} | {fold(r["translation"]) for r in h if len(fold(r["translation"])) > 15}
    hold += [dict(r, pg_part="silver_heldout") for r in h]
    train += [r for r in rs[k:] if fold(r["transcription"]) not in hk and fold(r["translation"]) not in hk]
pd.DataFrame(train).to_json(O/"silver_train_pool.jsonl", orient="records", lines=True, force_ascii=False)
pd.DataFrame(hold).to_json(O/"silver_heldout.jsonl", orient="records", lines=True, force_ascii=False)
CAP = {"amis1246":1500,"tsou1248":1500,"mukr1239":1500,"japh1234":1500,"even1260":1500,"gitx1241":600,"lezg1247":0}   # lezgi: off until the with/without test
sel = []
for g, c in CAP.items(): sel += [r for r in train if r["glottocode"] == g][:c]
gold_all = [json.loads(l) for l in open(B/"gold_train_small.jsonl", encoding="utf-8")]
conv_report = collections.defaultdict(collections.Counter)
def convert_rows(rows, part):
    """Keep in-convention rows; rewrite off-convention ones or drop them. Returns (kept, dropped)."""
    keep, drop = [], []
    for r in rows:
        if not off_convention(r["source"], r["glottocode"]): keep.append(r); continue
        c, why = cm.convert_gold(pd.Series(r))
        tgt = interleave(c["segmentation"], c["glosses"]) if c else None
        k = f'{part}|{r["glottocode"]}|{r["source"]}'
        if not c or not tgt: conv_report[k]["dropped"] += 1; drop.append(r); continue
        conv_report[k]["converted"] += 1
        keep.append(dict(r, source=r["source"]+"_conv", transcription=c["transcription"], segmentation=c["segmentation"], glosses=c["glosses"],
                         translation=c["translation"] or r["translation"], target=tgt))
    return keep, drop
gold, gold_dropped = convert_rows(gold_all, "train")
mix = gold + sel; random.shuffle(mix)
pd.DataFrame(mix).to_json(O/"train_v4.jsonl", orient="records", lines=True, force_ascii=False)
ev_rows, ev_dropped = convert_rows(ev.to_dict("records"), "eval")
ev_keep, ev_drop = pd.DataFrame(ev_rows), pd.DataFrame(ev_dropped)
ev_drop.to_json(O/"eval_v4_unconverted.jsonl", orient="records", lines=True, force_ascii=False)
evh = pd.concat([ev_keep, pd.DataFrame(hold)]); evh = evh.reindex(columns=[c for c in ev.columns])
evh.to_json(O/"eval_v4.jsonl", orient="records", lines=True, force_ascii=False)
print("train_v4", len(mix), collections.Counter(r["glottocode"] for r in sel), "eval_v4", len(evh))
pd.DataFrame(out).to_json(O/"silver_all.jsonl", orient="records", lines=True, force_ascii=False)
json.dump(report, open(O/"silver_report.json", "w"), indent=1)
def cnt(rows): return {f"{g}|{s}": n for (g, s), n in sorted(collections.Counter((r["glottocode"], r["source"]) for r in rows).items())}
NOREL = {"gitx1241", "lezg1247"}
full = {"rule": "odin and non-Japhug imtvault gold rewritten to official labels (source *_conv) or dropped; Amis/Tsou silver labels rewritten",
        "conversion": {k: dict(v) for k, v in sorted(conv_report.items())}, "silver_rows_relabelled": dict(silver_changed),
        "not_for_release": "silver rows of gitx1241 and lezg1247 (source starts with silver_)",
        "silver_caps": CAP, "silver_filter_report": report,
        "train": {"gold_before": len(gold_all), "gold_after": len(gold), "gold_dropped": len(gold_all) - len(gold), "silver_selected": len(sel), "total": len(mix),
                  "gold_before_by_lang_source": cnt(gold_all), "after_by_lang_source": cnt(mix),
                  "silver_not_for_release_rows": sum(1 for r in sel if r["glottocode"] in NOREL)},
        "eval": {"before": len(ev), "dropped_off_convention": len(ev_drop), "gold_after": len(ev_keep), "silver_heldout": len(hold), "total": len(evh),
                 "dropped_by_lang_source": cnt(ev_dropped), "after_by_lang_source": cnt(evh.to_dict("records"))}}
json.dump(full, open(O/"report.json", "w"), indent=1, ensure_ascii=False)
print("gold", len(gold_all), "->", len(gold), "| eval gold", len(ev), "->", len(ev_keep), "| dropped eval rows kept in eval_v4_unconverted.jsonl")
for k, v in report.items(): print(k, v)

print("silver relabelled", dict(silver_changed))
for k, v in sorted(conv_report.items()): print(" ", k, dict(v))
