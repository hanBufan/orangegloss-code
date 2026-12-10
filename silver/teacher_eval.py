"""Measure how well Claude (via `claude -p`) glosses sentences we have gold for.

Usage: python silver/teacher_eval.py [--n 30] [--batch 5] [--k 10] [--workers 4]
           [--langs lez,git] [--conds full,two] [--model MODEL] [--smoke]

Conditions
  full : exemplars retrieved from the allowed training pool (PolyGloss train + repo data)
  two  : only two fixed exemplars, as a stand-in for Even / Mukri Kurdish
Never reads the PolyGloss test split or the phase_3 files as a source of examples.
"""
import os
import argparse, json, math, random, re, subprocess, sys, tempfile, unicodedata
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pandas as pd

ROOT = Path(os.environ.get("GLOSS_WORK", ".")).resolve()  # work directory (GLOSS_WORK)
DATA = ROOT / "data"
sys.path.insert(0, str(ROOT / "ST2027"))
from evaluation import evaluate_gloss_list  # noqa: E402

OUT = DATA / "runs" / "teacher_eval"
LANGS = {
    "git": "gitx1241", "ain": "ainu1240", "lez": "lezg1247", "ntu": "natu1246", "nyb": "nyan1302",
    "jya": "japh1234", "ami": "amis1246", "tsu": "tsou1248",
}
NAMES = {"git": "Gitksan", "ain": "Hokkaido Ainu", "lez": "Lezgi", "ntu": "Natugu", "nyb": "Nyangbo",
         "jya": "Japhug", "ami": "Amis", "tsu": "Tsou"}

SYSTEM = (
    "You are an expert field linguist producing interlinear glossed text. "
    "You answer with JSON only, no prose and no code fences."
)


AGENT_SYSTEM = (
    "You are an expert field linguist producing interlinear glossed text. The working directory holds "
    "dict.tsv, a dictionary of the language (headword, tab, definition). Before answering, look up the words "
    "and candidate stems of the sentences in it with the Grep tool (several patterns per call are fine, and "
    "you may search definitions too). Your final message is JSON only, no prose and no code fences."
)


def norm(s):
    s = unicodedata.normalize("NFKC", str(s)).lower()
    return re.sub(r"[\W_]+", "", s)


def clean(df):
    df = df.fillna("")
    for c in ("transcription", "segmentation", "glosses", "translation"):
        df[c] = df[c].astype(str).str.strip()
    return df


def load():
    d = ROOT / "ST2027" / "data"
    dev1 = clean(pd.read_csv(d / "phase_1" / "st_phase_1_dev.csv"))
    devs = {k: dev1[dev1.glottocode == g] for k, g in LANGS.items() if k in ("git", "ain", "lez", "ntu", "nyb")}
    devs["jya"] = clean(pd.read_csv(d / "phase_2" / "japhug" / "dev_japhug.csv"))
    devs["ami"] = clean(pd.read_csv(d / "phase_2" / "amis" / "dev_amis.csv"))
    devs["tsu"] = clean(pd.read_csv(d / "phase_2" / "tsou" / "dev_tsou.csv"))

    pg = clean(pd.read_parquet(ROOT / "hf_data" / "polygloss-corpus" / "data" / "train-00000-of-00001.parquet"))
    jtrain = clean(pd.read_csv(d / "phase_2" / "japhug" / "train_japhug.csv"))
    # every held-out transcription (dev and test, both tracks) is banned from the exemplar pool
    banned = set()
    for df in devs.values():
        banned |= set(df.transcription.map(norm))
    for f in (d / "phase_3").rglob("*.csv"):
        banned |= set(pd.read_csv(f).transcription.map(norm))

    pools = {}
    for k, g in LANGS.items():
        p = pg[pg.glottocode == g]
        if k == "jya":
            p = pd.concat([jtrain, p])
        p = p[(p.glosses != "") & (p.segmentation != "")]
        p = p[~p.transcription.map(norm).isin(banned)].drop_duplicates("transcription")
        pools[k] = p.reset_index(drop=True)
    return devs, pools


def grams(s):
    s = " " + unicodedata.normalize("NFKC", s).lower() + " "
    return [s[i:i + 3] for i in range(len(s) - 2)] + s.split()


class Index:
    """BM25 over character trigrams and whole words."""

    def __init__(self, texts):
        self.docs = [Counter(grams(t)) for t in texts]
        self.len = [sum(d.values()) for d in self.docs]
        self.avg = (sum(self.len) / len(self.len)) if self.docs else 1
        df = Counter(g for d in self.docs for g in d)
        n = len(self.docs)
        self.idf = {g: math.log(1 + (n - c + 0.5) / (c + 0.5)) for g, c in df.items()}
        self.post = defaultdict(list)
        for i, d in enumerate(self.docs):
            for g, c in d.items():
                self.post[g].append((i, c))

    def top(self, q, k):
        sc = defaultdict(float)
        for g in set(grams(q)):
            if g not in self.idf:
                continue
            for i, c in self.post[g]:
                sc[i] += self.idf[g] * c * 2.5 / (c + 1.5 * (0.25 + 0.75 * self.len[i] / self.avg))
        return [i for i, _ in sorted(sc.items(), key=lambda x: -x[1])[:k]]


DICTS = {
    "ami": ["ILRDF_Dicts/XML/Amis/Amis_dictionary.xml", "Virginia_Fey_Dictionary/XML/Amis/Amis_headwords.xml"],
    "tsu": ["ILRDF_Dicts/XML/Tsou/Tsou_dictionary.xml"],
}
DICT_NOTE = {
    "ami": "The dictionary uses the standard spelling, which writes o where the sentences to gloss often write u "
           "(ko/ku, to/tu, no/nu). Definitions are in Chinese and English.",
    "tsu": "Definitions are in Chinese.",
}


def dkey(w, lang):
    w = unicodedata.normalize("NFKC", w).lower()
    w = re.sub(r"[^\w'ʉ]+|_", "", w)
    return w.replace("o", "u") if lang == "ami" else w


def load_dict(lang):
    """Return {key: (headword, definitions)} from the FormosanBank dictionaries (no glossed data)."""
    import xml.etree.ElementTree as ET
    fb = DATA / "external" / "FormosanBank" / "Corpora"
    out = {}
    for rel in DICTS[lang]:
        for e in ET.parse(fb / rel).getroot().iter("S"):
            f = e.find("FORM")
            hw = (f.text or "").strip() if f is not None else ""
            defs = [(t.text or "").strip() for t in e.findall("TRANSL")]
            defs = "; ".join(dict.fromkeys(d for d in defs if d))
            k = dkey(hw, lang)
            if not k or not defs or " " in hw:
                continue
            if k in out:
                out[k] = (out[k][0], out[k][1] + "; " + defs)
            else:
                out[k] = (hw, defs)
    return out


def dict_lookup(d, lang, batch):
    """Entries whose headword equals a word of the batch or is contained in it (longest first)."""
    lines, seen = [], set()
    for r in batch:
        for w in r.transcription.split():
            k = dkey(w, lang)
            if len(k) < 2:
                continue
            hits = [k] if k in d else []
            subs = sorted((h for h in d if len(h) >= 3 and h != k and h in k), key=len, reverse=True)[:3]
            for h in hits + subs:
                if h not in seen:
                    seen.add(h)
                    lines.append(f"{d[h][0]}\t{d[h][1][:160]}")
    return "\n".join(lines)


def dict_full(d):
    return "\n".join(f"{hw}\t{defs[:160]}" for hw, defs in sorted(d.values()))


def fmt(r, gold=True):
    s = f"transcription: {r.transcription}\n"
    if gold:
        s += f"segmentation: {r.segmentation}\nglosses: {r.glosses}\n"
    if r.translation:
        s += f"translation: {r.translation}\n"
    return s


def build_prompt(lang, exemplars, batch, dict_block=""):
    ex = "\n".join(fmt(r) for r in exemplars)
    if dict_block == "AGENT":
        dict_block = (f"\nLook up words and stems in dict.tsv with Grep before glossing. {DICT_NOTE[lang]} "
                      "The gloss wording must still follow the examples' conventions, in English.\n")
    elif dict_block:
        dict_block = (f"\nDictionary entries that may be relevant (headword, tab, definition). {DICT_NOTE[lang]} "
                      "Use them to identify stems and their meanings; the gloss wording must still follow the "
                      f"examples' conventions, in English.\n\n<dictionary>\n{dict_block}\n</dictionary>\n")
    todo = "\n".join(f"id: {r.id}\n{fmt(r, gold=False)}" for r in batch)
    return f"""Language: {NAMES[lang]}

Below are glossed examples in this language. They define the conventions to follow exactly: the gloss labels, the lexical glosses used for each stem, how morphemes are separated (-, =, ~, .), and how punctuation, fillers and special tokens in the transcription are treated in the segmentation and gloss lines.

<examples>
{ex}</examples>
{dict_block}
Gloss the following sentences in the same conventions. For each sentence give the morphological segmentation and the gloss line. The gloss line must have exactly as many whitespace-separated words as the segmentation line, and each gloss word must have the same number of morphemes as its segmented word. Reuse the exact gloss an example gives for a morpheme whenever that morpheme appears; where a morpheme is not attested in the examples, infer it from the translation and from related forms.

<sentences>
{todo}</sentences>

Return a JSON array with one object per sentence, in the same order: {{"id": ..., "segmentation": ..., "glosses": ...}}"""


def call(prompt, model, cwd, system_file=None, agent=False):
    sysarg = ["--system-prompt-file", system_file] if system_file else ["--system-prompt", SYSTEM]
    tools = ["--tools", "Grep,Read", "--allowedTools", "Grep", "Read"] if agent else ["--tools", ""]
    if agent:  # the model looks words up itself in dict.tsv in its working directory
        sysarg = ["--system-prompt", AGENT_SYSTEM]
    cmd = ["claude", "-p", *sysarg, *tools, "--strict-mcp-config",
           "--no-session-persistence", "--output-format", "json"]
    if model:
        cmd += ["--model", model]
    for attempt in range(3):
        try:
            r = subprocess.run(cmd, input=prompt, capture_output=True, text=True, timeout=1800, cwd=cwd)
            env = json.loads(r.stdout)
            if isinstance(env, list):  # event list; the last 'result' event carries the answer
                env = [e for e in env if e.get("type") == "result"][-1]
            if env.get("is_error"):
                raise RuntimeError(str(env.get("result"))[:300])
            txt = env["result"]
            m = re.search(r"\[.*\]", txt, re.S)
            return json.loads(m.group(0)), env
        except Exception as e:  # retry on transport or parse failure
            err = f"{type(e).__name__}: {e}"[:300]
    return None, {"error": err}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=30)
    ap.add_argument("--batch", type=int, default=5)
    ap.add_argument("--k", type=int, default=10)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--langs", default=",".join(LANGS))
    ap.add_argument("--conds", default="full,two")
    ap.add_argument("--model", default="")
    ap.add_argument("--tag", default="default")
    ap.add_argument("--dict", default="none", choices=["none", "lookup", "full", "agent"])
    ap.add_argument("--smoke", action="store_true")
    a = ap.parse_args()
    caller = call

    OUT.mkdir(parents=True, exist_ok=True)
    cache_f = OUT / f"preds_{a.tag}.jsonl"
    cache = {}
    if cache_f.exists():
        for line in cache_f.read_text().splitlines():
            o = json.loads(line)
            cache[(o["cond"], o["lang"], o["id"])] = o

    devs, pools = load()
    cwd = tempfile.mkdtemp(prefix="teacher_")
    dicts, sysfiles = {}, {}
    if a.dict != "none":
        for lang in a.langs.split(","):
            dicts[lang] = load_dict(lang)
            print(f"dictionary {lang}: {len(dicts[lang])} headwords", flush=True)
            if a.dict == "agent":
                dd = Path(cwd) / lang
                dd.mkdir()
                (dd / "dict.tsv").write_text(dict_full(dicts[lang]) + "\n")
            if a.dict == "full":
                f = Path(cwd) / f"system_{lang}.txt"
                f.write_text(SYSTEM + f"\n\nReference dictionary for {NAMES[lang]} (headword, tab, definition). "
                             f"{DICT_NOTE[lang]} Use it to identify stems and their meanings; gloss wording must "
                             "follow the conventions of the examples given in the request, in English.\n\n"
                             f"<dictionary>\n{dict_full(dicts[lang])}\n</dictionary>\n")
                sysfiles[lang] = str(f)
    rng = random.Random(0)
    jobs = []
    for lang in a.langs.split(","):
        dev = devs[lang]
        dev = dev[dev.glosses != ""]
        rows = list(dev.itertuples(index=False))
        rng2 = random.Random(1)
        rows = rng2.sample(rows, min(a.n, len(rows)))
        pool = pools[lang]
        for cond in a.conds.split(","):
            if cond == "two" and lang in ("ami", "tsu"):
                continue
            for i in range(0, len(rows), a.batch):
                name = cond if a.dict == "none" else f"{cond}+{a.dict}"
                batch = [r for r in rows[i:i + a.batch] if (name, lang, r.id) not in cache]
                if not batch:
                    continue
                p = pool
                if lang in ("ami", "tsu"):  # leave-batch-out over the tiny dev story
                    ids = {r.id for r in batch}
                    p = pd.concat([pool, dev[~dev.id.isin(ids)]]).reset_index(drop=True)
                prow = list(p.itertuples(index=False))
                if cond == "two":
                    ex = random.Random(2).sample(prow, 2)
                elif len(prow) <= 60:
                    ex = prow
                else:
                    idx = Index([r.transcription for r in prow])
                    seen, ex = set(), []
                    for r in batch:
                        for j in idx.top(r.transcription, a.k):
                            if j not in seen:
                                seen.add(j)
                                ex.append(prow[j])
                db = dict_lookup(dicts[lang], lang, batch) if a.dict == "lookup" else ""
                if a.dict == "agent":
                    db = "AGENT"
                name = cond if a.dict == "none" else f"{cond}+{a.dict}"
                jobs.append((name, lang, batch, build_prompt(lang, ex, batch, db)))
    if a.smoke:
        jobs = jobs[:1]
        print(jobs[0][3][:3000])
    print(f"{len(jobs)} calls to make", flush=True)

    def run(job):
        cond, lang, batch, prompt = job
        if a.dict == "agent":
            res, env = call(prompt, a.model, str(Path(cwd) / lang), None, True)
        else:
            res, env = caller(prompt, a.model, cwd, sysfiles.get(lang))
        u = env.get("usage") or {}
        out = []
        by_id = {str(o.get("id")): o for o in res} if res else {}
        for pos, r in enumerate(batch):
            o = by_id.get(str(r.id)) or (res[pos] if res and len(res) == len(batch) else {})
            out.append({"cond": cond, "lang": lang, "id": r.id, "pred_seg": o.get("segmentation", ""),
                        "pred_gloss": o.get("glosses", ""), "gold_seg": r.segmentation, "gold_gloss": r.glosses,
                        "transcription": r.transcription, "models": list((env.get("modelUsage") or {}).keys()),
                        "cost": (env.get("total_cost_usd") or 0) / len(batch), "error": env.get("error", ""),
                        "cache_read": u.get("cache_read_input_tokens", 0) / len(batch),
                        "cache_write": u.get("cache_creation_input_tokens", 0) / len(batch),
                        "in_tok": u.get("input_tokens", 0) / len(batch),
                        "out_tok": u.get("output_tokens", 0) / len(batch),
                        "turns": env.get("num_turns", 0)})
        return out

    with ThreadPoolExecutor(a.workers) as ex, cache_f.open("a") as f:
        for n, out in enumerate(ex.map(run, jobs), 1):
            for o in out:
                cache[(o["cond"], o["lang"], o["id"])] = o
                f.write(json.dumps(o, ensure_ascii=False) + "\n")
            f.flush()
            print(f"done {n}/{len(jobs)} {out[0]['cond']} {out[0]['lang']} {out[0]['error']}", flush=True)

    report(cache)


def report(cache):
    groups = defaultdict(list)
    for (cond, lang, _), o in cache.items():
        groups[(cond, lang)].append(o)
    print(f"\n{'cond':12} {'lang':4} {'n':>3} {'empty':>5} {'MER':>6} {'morph_acc':>9} {'word_acc':>8} {'seg_exact':>9} {'len_ok':>6}")
    for (cond, lang), os_ in sorted(groups.items()):
        if not any(o["pred_gloss"] for o in os_):
            print(f"{cond:12} {lang:4} {len(os_):3d} all predictions empty")
            continue
        s = evaluate_gloss_list([o["pred_gloss"] for o in os_], [o["gold_gloss"] for o in os_])
        seg = sum(o["pred_seg"].split() == o["gold_seg"].split() for o in os_) / len(os_)
        ln = sum(len(o["pred_gloss"].split()) == len(o["gold_gloss"].split()) for o in os_) / len(os_)
        empty = sum(not o["pred_gloss"] for o in os_)
        print(f"{cond:12} {lang:4} {len(os_):3d} {empty:5d} {s['MER']:6.3f} {s['Morpheme accuracy']['micro']:9.3f} "
              f"{s['Word accuracy']['micro']:8.3f} {seg:9.3f} {ln:6.3f}")
    for (cond, lang), os_ in sorted(groups.items()):
        t = {k: round(sum(o.get(k, 0) for o in os_)) for k in ("in_tok", "out_tok", "cache_read", "cache_write")}
        print(f"tokens {cond:12} {lang:4} {t}  cost {sum(o['cost'] for o in os_):.2f}  turns/call {sum(o.get('turns', 0) for o in os_) / len(os_):.1f}")
    ms = Counter(m for os_ in groups.values() for o in os_ for m in o["models"])
    print("models:", dict(ms), " cost(usd-equivalent):", round(sum(o["cost"] for os_ in groups.values() for o in os_), 2))


if __name__ == "__main__":
    main()
