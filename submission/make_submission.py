"""Prediction jsonl -> the two shared-task submission CSVs (one per track), with validation.

Format (ST2027 README and dummy_submission/): a filled copy of each track's test CSV.
`glosses` is mandatory, `segmentation` is optional, row and column order must be kept.
Codabench expects the CSV renamed to predictions.csv and zipped on its own.

Paths are relative to the current directory; the shared-task repo is read from $GLOSS_WORK/ST2027 (default ./ST2027):
  python submission/make_submission.py build  --pred training/runs/test_vote.jsonl --members @members.txt --out out/vote
  python submission/make_submission.py dev    --pred training/runs/vote_dev.jsonl  --gold training/build/v6/eval_v6.jsonl
  python submission/make_submission.py check  --out out/vote [--dummy DIR_WITH_dummy_*.csv]

--pred     rows with `id` and `pred` (the gloss line).
--members  optional, best first: system outputs with `raw` in the interleaved gloss(morph) form. They fill `segmentation`:
           each word takes the morphs of the first member that produced exactly the submitted gloss for that word.
           '@file' reads one path per line. Without --members the segmentation column stays empty.
`dev` does the same on held-out validation rows (--gold, default training/build/v4/eval_v4.jsonl, gold parts
only) and scores the written CSV the way the organisers will (pandas default read, glossing.evaluate_glosses per language,
mean per track). The official phase-1 dev CSV is not used here: PolyGloss merges it into train, and its ids collide with
other rows (88 shared ids, 40 of them different sentences), so rows are matched on id AND gold gloss.
This script only reads test inputs and existing predictions. It never trains on or pseudo-labels test rows."""
import argparse, collections, json, os, re, sys, tempfile
import pandas as pd

ROOT = os.path.abspath(os.environ.get("GLOSS_WORK", "."))
ST = os.path.join(ROOT, "ST2027", "data")
TRACKS = ("existing_set", "new_set")
TEST = {t: os.path.join(ST, "phase_3", t, f"{t}_test.csv") for t in TRACKS}
DEV = {"existing_set": [os.path.join(ST, "phase_1", "st_phase_1_dev.csv")],
       "new_set": [os.path.join(ST, "phase_2", d, f) for d, f in (("amis", "dev_amis.csv"), ("even", "dev_even.csv"),
                   ("japhug", "dev_japhug.csv"), ("mukri_kurdish", "dev_mukri.csv"), ("tsou", "dev_tsou.csv"))]}
COLS = ["id", "source", "transcription", "segmentation", "glosses", "translation", "glottocode", "language",
        "metalang_glottocode", "metalanguage"]
N_LANG = 5
TRACK_OF = {"ainu1240": "existing_set", "gitx1241": "existing_set", "lezg1247": "existing_set", "natu1246": "existing_set",
            "nyan1302": "existing_set", "amis1246": "new_set", "even1260": "new_set", "japh1234": "new_set",
            "mukr1239": "new_set", "tsou1248": "new_set"}
GOLD_EVAL = os.path.join(ROOT, "training", "build", "v4", "eval_v4.jsonl")
EMPTY = "_"          # an empty gloss cell reads back as NaN; a placeholder keeps the row scorable


def read_str(path):
    return pd.read_csv(path, dtype=str, keep_default_na=False)


def load_jsonl(path):
    out = {}
    with open(path, encoding="utf-8") as f:
        for line in f:
            if line.strip():
                r = json.loads(line); out[r["id"]] = r
    return out


def member_paths(args_members):
    paths = []
    for m in args_members or []:
        if m.startswith("@"):
            with open(m[1:], encoding="utf-8") as f:
                paths += [x.strip() for x in f if x.strip() and not x.startswith("#")]
        else:
            paths.append(m)
    return [p if os.path.isabs(p) else os.path.join(ROOT, p) for p in paths]


def deinterleave(x):
    """'gloss(morph)-gloss(morph) ...' -> (segmentation words, gloss words). Same rule as data_build/common.py."""
    seg, glo = [], []
    for w in str(x).split():
        parts = re.split(r"(?<=\))([-=])", w)
        s, g = "", ""
        for i, p in enumerate(parts):
            if i % 2: s += p; g += p; continue
            m = re.match(r"(.*)\((.*)\)", p)
            if m: g += m.group(1); s += m.group(2)
            else: g += p
        seg.append(s); glo.append(g)
    return seg, glo


def n_morphs(word):
    return len(re.split("-|=", word))


def derive_segmentation(rid, gloss, transcription, members, stats):
    """One segmentation word per gloss word, taken from the members so that it matches the submitted gloss."""
    words = gloss.split()
    cands = []
    for m in members:
        r = m.get(rid)
        if not r or not r.get("raw"): continue
        seg, glo = deinterleave(r["raw"])
        if len(seg) == len(words): cands.append((seg, glo))
    tr = transcription.split()
    out = []
    for k, w in enumerate(words):
        pick = next((s[k] for s, g in cands if g[k] == w and s[k]), None)
        how = "same_gloss"
        if pick is None:
            pick = next((s[k] for s, g in cands if s[k] and n_morphs(s[k]) == n_morphs(w)), None); how = "same_morph_count"
        if pick is None:
            pick = next((s[k] for s, g in cands if s[k]), None); how = "any_member"
        if pick is None:
            pick = tr[k] if len(tr) == len(words) else w; how = "fallback"
        stats[how] += 1
        out.append(pick)
    return " ".join(out)


def letters(x):
    return re.sub(r"[\W_]+", "", str(x).lower())


def alignment_guard(d, label):
    """Predictions are joined on id alone. If a file was predicted from other sentences that reuse the ids, the morphs
    will not spell the transcription. Reports character similarity between the two per language."""
    from rapidfuzz import fuzz
    sim = [fuzz.ratio(letters(s_), letters(t_)) / 100 for s_, t_ in zip(d["segmentation"], d["transcription"])]
    x = d.assign(sim=sim)
    per = x.groupby("language", sort=False)["sim"].agg(["mean", lambda v: int((v < 0.5).sum())])
    print(f"[{label}] morphs vs transcription, mean similarity (rows under 0.5): "
          + ", ".join(f"{k} {m:.2f} ({n})" for k, (m, n) in per.iterrows()))
    return float(x["sim"].mean()), int((x["sim"] < 0.5).sum())


def fill(frame, preds, members, label):
    """frame: a test/dev CSV read as strings. Returns a copy with glosses (and segmentation) filled."""
    d = frame.copy()
    missing = [i for i in d["id"] if i not in preds]
    if missing:
        sys.exit(f"[{label}] {len(missing)} rows have no prediction, e.g. {missing[:3]}. A track must be complete.")
    glosses, n_empty = [], 0
    for i in d["id"]:
        g = " ".join(str(preds[i].get("pred") or "").split())     # single spaces, no newlines or tabs
        if not g: g = EMPTY; n_empty += 1
        glosses.append(g)
    d["glosses"] = glosses
    stats = collections.Counter()
    if members:
        d["segmentation"] = [derive_segmentation(i, g, t, members, stats)
                             for i, g, t in zip(d["id"], d["glosses"], d["transcription"])]
    else:
        d["segmentation"] = ""
    print(f"[{label}] filled {len(d)} rows; empty predictions replaced by '{EMPTY}': {n_empty}"
          + (f"; segmentation words by source: {dict(stats)}" if members else "; segmentation left empty"))
    if members:
        mean, low = alignment_guard(d, label)
        if mean < 0.8 or low > 0.02 * len(d):
            sys.exit(f"[{label}] predictions do not look like they belong to these sentences (id collision?). Stopping.")
    return d


def validate(out_path, ref_path, dummy_path=None):
    """Checks one submission CSV against the test CSV it must mirror. Returns a list of problems (empty = pass)."""
    bad, name = [], os.path.basename(out_path)
    ref, out = read_str(ref_path), read_str(out_path)
    if list(out.columns) != list(ref.columns): bad.append(f"columns differ: {list(out.columns)}")
    if list(ref.columns) != COLS: bad.append("the test CSV no longer has the expected columns; recheck the repo")
    if len(out) != len(ref): bad.append(f"row count {len(out)} != {len(ref)}")
    if not bad:
        if list(out["id"]) != list(ref["id"]): bad.append("row order / ids differ from the test CSV")
        for c in ref.columns:
            if c not in ("glosses", "segmentation") and not out[c].equals(ref[c]):
                bad.append(f"column '{c}' was changed in {(out[c] != ref[c]).sum()} rows")
        g = out["glosses"]
        if (g == "").any(): bad.append(f"{(g == '').sum()} empty gloss cells")
        if g.str.contains(r"[\r\n\t]").any(): bad.append("newline or tab inside a gloss cell")
        if (g != g.str.strip()).any() or g.str.contains("  ").any(): bad.append("stray whitespace in a gloss cell")
        if out["glottocode"].nunique() != N_LANG: bad.append(f"{out['glottocode'].nunique()} languages, expected {N_LANG}")
        # what the organisers' loader sees: pandas defaults turn '', 'NA', 'null', 'None', 'nan' ... into NaN
        seen = pd.read_csv(out_path)
        if seen["glosses"].isna().any():
            ids = list(seen.loc[seen["glosses"].isna(), "id"][:5])
            bad.append(f"{seen['glosses'].isna().sum()} gloss cells read back as NaN under pandas defaults, e.g. {ids}")
        if not seen["glosses"].map(lambda x: isinstance(x, str)).all(): bad.append("a gloss cell is not read as a string")
        if (out["segmentation"] != "").any():
            sw = out["segmentation"].str.split().str.len(); gw = out["glosses"].str.split().str.len()
            if (sw != gw).any(): bad.append(f"segmentation and gloss word counts differ in {(sw != gw).sum()} rows")
        if dummy_path:
            dm = read_str(dummy_path)
            if list(dm.columns) != list(out.columns) or list(dm["id"]) != list(out["id"]):
                bad.append(f"structure differs from the organisers' dummy file {os.path.basename(dummy_path)}")
    per_lang = out.groupby("language", sort=False).size().to_dict() if "language" in out else {}
    print(f"[check] {name}: {'PASS' if not bad else 'FAIL'}  rows={len(out)}  {per_lang}"
          + (f"  (dummy structure compared)" if dummy_path and not bad else ""))
    for b in bad: print("   -", b)
    return bad


def dialect_ok(ref_path):
    """True if pandas writes the untouched test CSV back byte for byte, so only the filled columns can differ."""
    with tempfile.TemporaryDirectory() as tmp:
        p = os.path.join(tmp, "rt.csv"); read_str(ref_path).to_csv(p, index=False)
        return open(p, "rb").read() == open(ref_path, "rb").read()


def cmd_build(a):
    preds = load_jsonl(a.pred); members = [load_jsonl(p) for p in member_paths(a.members)]
    os.makedirs(a.out, exist_ok=True)
    fails = 0
    for t in TRACKS:
        if not dialect_ok(TEST[t]): print(f"[{t}] note: pandas does not reproduce the test CSV byte for byte (quoting or line ends)")
        d = fill(read_str(TEST[t]), preds, members, t)
        path = os.path.join(a.out, f"{t}.csv"); d.to_csv(path, index=False)
        dummy = os.path.join(a.dummy, f"dummy_{t}.csv") if a.dummy else None
        fails += bool(validate(path, TEST[t], dummy))
    with open(os.path.join(a.out, "provenance.json"), "w", encoding="utf-8") as f:
        json.dump({"pred": os.path.relpath(a.pred, ROOT) if os.path.isabs(a.pred) else a.pred,
                   "members_for_segmentation": [os.path.relpath(p, ROOT) for p in member_paths(a.members)],
                   "files": {t: f"{t}.csv" for t in TRACKS}}, f, indent=1)
    print("wrote", a.out, "-> ALL CHECKS PASS" if not fails else f"-> {fails} file(s) FAILED")
    sys.exit(1 if fails else 0)


def cmd_check(a):
    fails = 0
    for t in TRACKS:
        dummy = os.path.join(a.dummy, f"dummy_{t}.csv") if a.dummy else None
        fails += bool(validate(os.path.join(a.out, f"{t}.csv"), TEST[t], dummy))
    sys.exit(1 if fails else 0)


def cmd_dev(a):
    from glossing import evaluate_glosses
    preds = load_jsonl(a.pred); members = [load_jsonl(p) for p in member_paths(a.members)]
    norm = lambda x: " ".join(str(x or "").split())
    gold_rows, seen = [], set()
    with open(a.gold, encoding="utf-8") as f:
        for line in f:
            r = json.loads(line)
            if r.get("pg_part") == "silver_heldout" or r["id"] not in preds or r["id"] in seen: continue
            if norm(preds[r["id"]].get("gold")) != norm(r["glosses"]): continue          # same id, another sentence
            seen.add(r["id"])
            gold_rows.append({"id": r["id"], "source": r.get("source") or "", "transcription": r["transcription"],
                              "segmentation": norm(r.get("segmentation")), "glosses": norm(r["glosses"]),
                              "translation": r.get("translation") or "", "glottocode": r["glottocode"],
                              "language": r.get("language") or "", "metalang_glottocode": "", "metalanguage": r.get("metalanguage") or ""})
    allgold = pd.DataFrame(gold_rows, columns=COLS)
    rows = []
    with tempfile.TemporaryDirectory() as tmp:
        for t in TRACKS:
            gold = allgold[allgold["glottocode"].map(TRACK_OF) == t].reset_index(drop=True)
            gold_path, sub_path = os.path.join(tmp, f"{t}_gold.csv"), os.path.join(tmp, f"{t}.csv")
            gold.to_csv(gold_path, index=False)
            fill(gold, preds, members, f"dev {t}").to_csv(sub_path, index=False)
            p, g = pd.read_csv(sub_path), pd.read_csv(gold_path)                # the organisers' view of both files
            direct = {i: norm(preds[i].get("pred")) or EMPTY for i in gold["id"]}
            for code, gi in g.groupby("glottocode", sort=False):
                pi = p.loc[gi.index]
                e = evaluate_glosses(pi["glosses"].tolist(), gi["glosses"].tolist())
                e2 = evaluate_glosses([direct[i] for i in gi["id"]], gold.loc[gi.index, "glosses"].tolist())
                r = {"track": t, "glottocode": code, "n": len(gi), "MER_csv": e["morphemes"]["error_rate"],
                     "MER_jsonl": e2["morphemes"]["error_rate"]}
                if members:
                    ok = gi["segmentation"].notna()
                    sp = pi.loc[ok, "segmentation"].astype(str).tolist(); sg = gi.loc[ok, "segmentation"].astype(str).tolist()
                    es = evaluate_glosses(sp, sg)
                    r["seg_MER"] = es["morphemes"]["error_rate"]; r["seg_word_acc"] = es["words"]["accuracy"]["micro"]
                rows.append(r)
    df = pd.DataFrame(rows)
    print(df.round(4).to_string(index=False))
    num = [c for c in df.columns if c.startswith(("MER", "seg"))]
    print("\nper-track mean (the ranking number is MER):")
    print(df.groupby("track", sort=False)[num].mean().round(4).to_string())
    print("all 10 languages:", df[num].mean().round(4).to_dict())
    same = (df["MER_csv"] - df["MER_jsonl"]).abs().max() < 1e-12
    print("\nCSV round trip changes no score:", same)
    sys.exit(0 if same else 1)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    for name, fn in (("build", cmd_build), ("dev", cmd_dev), ("check", cmd_check)):
        p = sub.add_parser(name); p.set_defaults(fn=fn)
        if name != "check":
            p.add_argument("--pred", required=True); p.add_argument("--members", nargs="*")
        if name == "dev": p.add_argument("--gold", default=GOLD_EVAL)
        if name != "dev":
            p.add_argument("--out", required=True); p.add_argument("--dummy", help="folder holding the organisers' dummy_*.csv")
    a = ap.parse_args(); a.fn(a)
