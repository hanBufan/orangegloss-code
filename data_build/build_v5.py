"""Main training-set builder (used for the final "v6" build): gold + all valid silver, convention-mapped and leak-filtered.
- silver caps: all valid rows for the languages with almost no gold (Amis, Tsou, Mukri, Even); Japhug 3,000; Gitksan all
  (phrase book, sentences, paper items); Lezgi 0 (no gain measured);
- Mukri: silver from Mann's 1906 texts (data/silver/mukri/annotations_mann.jsonl) when that file exists;
- the 240 held-out silver rows are the same ids as in v4 (read from build/v4/silver_heldout.jsonl), so scores stay comparable;
- train_VER.jsonl has each row once with a `repeat` count; train_VER_rep.jsonl has gold rows physically repeated so that gold is
  at least a third of each language's rows where possible (repeat capped at 8).
The final build is `python data_build/build_v5.py v6 --no-pakendorf`: Even gold is the shared-task data only and Even silver comes
from data/silver/even/annotations.jsonl (a teacher prompt without Pakendorf's glossed collection). Without --no-pakendorf the
script also reads Pakendorf's Even collection, which was not used for any submitted model and is not distributed here.
--fable: rows re-annotated by a second teacher run (annotations_fable.jsonl) replace the row with the same id when valid.
Reads only id/transcription/translation of the test files, never glosses."""
import os
import sys, json, glob, collections
import pandas as pd
from pathlib import Path
from rapidfuzz import fuzz, process
from common import *
R = Path(os.environ.get("GLOSS_WORK", ".")).resolve(); B = R/"training/build"; V = sys.argv[1] if len(sys.argv) > 1 else "v5b"; O = B/V; assert V != "v5" or "--force" in sys.argv, "build/v5 is frozen; pass another tag"; O.mkdir(exist_ok=True)
import sys; sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "silver")); import convention_map as cm
SILVER_MAP = {"ami": "ami", "tsu": "tsu"}; silver_changed = collections.Counter(); S = R/"data/silver"
FILES = {"ami":"ami/annotations.jsonl","tsu":"tsu/annotations.jsonl","mukri":"mukri/annotations.jsonl","japhug":"japhug/annotations.jsonl",
         "even":"even/annotations_v2.jsonl" if (S/"even/annotations_v2.jsonl").exists() and "--no-pakendorf" not in sys.argv else "even/annotations.jsonl","even_otc":"even/annotations_otc_regloss.jsonl","even_pool2":"even/annotations_pool2.jsonl","lezgi":"lezgi/annotations.jsonl","gitksan_sent":"gitksan/annotations_sentences.jsonl","gitksan_pb":"gitksan/gitksan_silver.jsonl","gitksan_papers":"gitksan/annotations_papers.jsonl","mukri_mann":"mukri/annotations_mann.jsonl"}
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
GC = {"ami":"amis1246","tsu":"tsou1248","mukri":"mukr1239","japhug":"japh1234","even":"even1260","lezgi":"lezg1247","gitksan_sent":"gitx1241","gitksan_pb":"gitx1241","gitksan_papers":"gitx1241","mukri_mann":"mukr1239","even_otc":"even1260","even_pool2":"even1260"}
out, report = [], {}
# --fable: rows re-annotated by a second teacher run (data/silver/<lang>/annotations_fable.jsonl) replace the row with the same id when valid
OV = {}
if "--fable" in sys.argv:
    for k in ("ami", "tsu", "japhug"):
        ff = S/k/"annotations_fable.jsonl"
        if ff.exists():
            OV[k] = {}
            for line in open(ff, encoding="utf-8"):
                try: x = json.loads(line)
                except Exception: continue
                if not x.get("invalid") and x.get("ok") is not False: OV[k][x["id"]] = x
for key, rel in FILES.items():
    f = S/rel
    if not f.exists(): continue
    g = GC[key]; rep = collections.Counter(); ids = set(); tests = [x for x in bad_t[g] if len(x) >= 15]
    for line in open(f, encoding="utf-8"):
        try: r = json.loads(line)
        except Exception: rep["unparsable"] += 1; continue
        rep["read"] += 1
        if r.get("id") in OV.get(key, {}): r = OV[key][r["id"]]; rep["fable_overlay"] += 1
        if r.get("glottocode", g) != g: rep["glottocode_mismatch"] += 1; continue
        if r["id"] in ids: rep["duplicate_id"] += 1; continue
        ids.add(r["id"])
        if r.get("invalid"): rep["invalid"] += 1; continue
        if r.get("ok") is False: rep["not_ok"] += 1; continue
        t, s, gl = clean(r.get("transcription")), clean(r.get("segmentation")), clean(r.get("glosses"))
        if key in SILVER_MAP:
            s0, g0 = s, gl
            gl = cm.map_glosses(SILVER_MAP[key], s, gl)
            if key == "tsu" and s and gl: s, gl = cm.tsu_silver_fix(s, gl)       # pronoun labels, ho, m-i-
            silver_changed[key] += (s, gl) != (s0, g0)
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
tsu_rows = [r for r in out if r["source"] == "silver_tsu"]                  # Tsou verbs glossed without their voice
VT = cm.tsu_voice_table((r["segmentation"], r["glosses"]) for r in tsu_rows); nv = 0
for r in tsu_rows:
    g2 = cm.tsu_apply_voice(r["segmentation"], r["glosses"], VT)
    if g2 != r["glosses"]: nv += 1; r["glosses"] = g2; r["target"] = interleave(r["segmentation"], g2)
report["tsu_voice_fix"] = {"forms": len(VT), "rows_changed": nv}; print("tsu voice fix", report["tsu_voice_fix"])
# deterministic held-out slice: 60 rows per language without gold dev of useful size; never trained on (student-teacher agreement, NOT gold accuracy)
import random
random.seed(1)
hold_v4 = [json.loads(l) for l in open(B/"v4"/"silver_heldout.jsonl", encoding="utf-8")]     # same held-out rows as v4
HOLD_IDS = {r["id"] for r in hold_v4}
hold, train = [], []
for g in sorted({r["glottocode"] for r in out} | {r["glottocode"] for r in hold_v4}):
    rs = [r for r in out if r["glottocode"] == g and r["id"] not in HOLD_IDS]; random.shuffle(rs)
    h = [r for r in hold_v4 if r["glottocode"] == g]; hk = {fold(r["transcription"]) for r in h} | {fold(r["translation"]) for r in h if len(fold(r["translation"])) > 15}
    hold += h
    train += [r for r in rs if fold(r["transcription"]) not in hk and fold(r["translation"]) not in hk]
pd.DataFrame(train).to_json(O/"silver_train_pool.jsonl", orient="records", lines=True, force_ascii=False)
pd.DataFrame(hold).to_json(O/"silver_heldout.jsonl", orient="records", lines=True, force_ascii=False)
ALL = 10**9
CAP = {"amis1246":ALL,"tsou1248":ALL,"mukr1239":ALL,"japh1234":3000,"even1260":ALL,"gitx1241":ALL,"lezg1247":0}   # lezgi: measured, no gain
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
def otc(name, part):
    f = S/"even"/name
    if not f.exists(): return []
    rows = []
    for l in open(f, encoding="utf-8"):
        r = json.loads(l); tgt = interleave(r["segmentation"], r["glosses"])
        if not tgt: continue
        rows.append({"id": r["id"], "source": "otc_even1260a", "transcription": r["transcription"], "segmentation": r["segmentation"], "glosses": r["glosses"],
                     "translation": clean(r.get("translation")), "glottocode": "even1260", "language": "Even", "metalanguage": "English",
                     "pg_part": part, "pg_orig": r.get("dialect"), "target": tgt})
    return rows
NO_PAK = "--no-pakendorf" in sys.argv   # final build: no Pakendorf glosses. Then: no otc gold, no otc dev rows, and the Even
#   silver made WITHOUT Pakendorf examples in the teacher prompt (annotations.jsonl); Pakendorf's text may come back only as silver that a teacher
#   glossed without seeing its glosses (even/annotations_otc_regloss.jsonl, key even_otc).
otc_train, otc_dev = ([], []) if NO_PAK else (otc("otc_even1260a_train.jsonl", "gold"), otc("otc_even1260a_dev.jsonl", "otc_dev"))
dev_keys = {fold(r["transcription"]) for r in otc_dev}
otc_train = [r for r in otc_train if fold(r["transcription"]) not in dev_keys]
sel = [r for r in sel if not (r["glottocode"] == "even1260" and fold(r["transcription"]) in dev_keys)]
gold += otc_train
ng, ns = collections.Counter(r["glottocode"] for r in gold), collections.Counter(r["glottocode"] for r in sel)
REP = {g: max(1, min(8, -(-ns[g] // (2 * ng[g])))) for g in ng}                    # gold x repeat >= silver / 2
for r in gold: r["repeat"] = REP[r["glottocode"]]
for r in sel: r["repeat"] = 1
mix = gold + sel; random.shuffle(mix)
pd.DataFrame(mix).to_json(O/f"train_{V}.jsonl", orient="records", lines=True, force_ascii=False)
rep_rows = [dict(r, id=r["id"] if k == 0 else f'{r["id"]}#r{k+1}') for r in mix for k in range(r["repeat"])]; random.shuffle(rep_rows)
pd.DataFrame(rep_rows).to_json(O/f"train_{V}_rep.jsonl", orient="records", lines=True, force_ascii=False)
ev_rows, ev_dropped = convert_rows(ev.to_dict("records"), "eval")
ev_rows += otc_dev
ev_keep, ev_drop = pd.DataFrame(ev_rows), pd.DataFrame(ev_dropped)
ev_drop.to_json(O/f"eval_{V}_unconverted.jsonl", orient="records", lines=True, force_ascii=False)
evh = pd.concat([ev_keep, pd.DataFrame(hold)]); evh = evh.reindex(columns=[c for c in ev.columns])
evh.to_json(O/f"eval_{V}.jsonl", orient="records", lines=True, force_ascii=False)
print("train_v5", len(mix), collections.Counter(r["glottocode"] for r in sel), "eval_v5", len(evh), "| with repeats", len(rep_rows), "| gold repeat", REP)
pd.DataFrame(out).to_json(O/"silver_all.jsonl", orient="records", lines=True, force_ascii=False)
json.dump(report, open(O/"silver_report.json", "w"), indent=1)
def cnt(rows): return {f"{g}|{s}": n for (g, s), n in sorted(collections.Counter((r["glottocode"], r["source"]) for r in rows).items())}
NOREL = {"gitx1241", "lezg1247"}
full = {"rule": "odin and non-Japhug imtvault gold rewritten to official labels (source *_conv) or dropped; Amis/Tsou silver labels rewritten",
        "conversion": {k: dict(v) for k, v in sorted(conv_report.items())}, "silver_rows_relabelled": dict(silver_changed),
        "not_for_release": "silver rows of gitx1241 and lezg1247 (source starts with silver_)",
        "silver_caps": {k: ("all" if v == ALL else v) for k, v in CAP.items()}, "gold_repeat": REP, "rows_with_repeats": len(rep_rows),
        "even_silver_file": FILES["even"], "otc_even": {"train": len(otc_train), "dev": len(otc_dev)}, "silver_filter_report": report,
        "train": {"gold_before": len(gold_all), "gold_after": len(gold), "gold_dropped": len(gold_all) - len(gold), "silver_selected": len(sel), "total": len(mix),
                  "gold_before_by_lang_source": cnt(gold_all), "after_by_lang_source": cnt(mix),
                  "silver_not_for_release_rows": sum(1 for r in sel if r["glottocode"] in NOREL)},
        "eval": {"before": len(ev), "dropped_off_convention": len(ev_drop), "gold_after": len(ev_keep), "silver_heldout": len(hold), "total": len(evh),
                 "dropped_by_lang_source": cnt(ev_dropped), "after_by_lang_source": cnt(evh.to_dict("records"))}}
json.dump(full, open(O/"report.json", "w"), indent=1, ensure_ascii=False)
print("gold", len(gold_all), "->", len(gold), "| eval gold", len(ev), "->", len(ev_keep), "| dropped eval rows kept in eval_v5_unconverted.jsonl")
for k, v in report.items(): print(k, v)

print("silver relabelled", dict(silver_changed))
for k, v in sorted(conv_report.items()): print(" ", k, dict(v))
