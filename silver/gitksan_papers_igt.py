"""Parse three-line glossed examples (text / gloss / 'translation') from Gitksan linguistics papers
downloaded by hand into data/external/gitksan/manual/<paper>/<paper>.txt (pdftotext -layout).

Output: data/silver/gitksan/gitksan_papers_igt.jsonl (+ _dropped_overlap.csv). The linguists' glosses are not used for
training: gitksan_papers_strip.py removes them, and the teacher glosses the bare text (gitksan_annotate.py --input papers).
Prints counts only.
"""
import json, os, re, unicodedata
from pathlib import Path
import pandas as pd

ROOT = Path(os.environ.get("GLOSS_WORK", ".")).resolve()
MAN = ROOT / "data/external/gitksan/manual"
OUT = ROOT / "data/silver/gitksan"
PAPERS = {  # Brown (phonetics, word lists) skipped
    "2011_Matthewson": "Matthewson, L. (2013). Gitksan modals. IJAL 79(3). (UBCWPL/ICSNL preprint 2011)",
    "Forbes_2019_ICSNL": "Forbes, C. (2019). The structure of transitivity in Gitksan. ICSNL 54, UBCWPL.",
    "ICSNL56_DavisH_Nederveen_final": "Davis, H. & Nederveen, S. (2021). Hli, focus and relativization in Gitksan. ICSNL 56, UBCWPL.",
}
TR = re.compile(r"^\s*[‘'](.+?)[’']\s*(\(.*\))?\s*$")
NUM = re.compile(r"^\s*(\(\d+\)\s*)?([a-z]\.\s+)?")
LABEL = re.compile(r"\b(?:[123](?:SG|PL)?|SG|PL|CN|PN|DM|PROSP|PREP|OBL|NEG|IRR|INSTR|TR|SX|ATTR|LOC|PROG|PFV|INCEP|ASSOC|PART|IPFV|COMP|SPT|NMLZ|PASS|ANTIP|DETR|CAUS|T|II|I|III|QUDD|FOC|REL|SUBJ|OBJ|DIST|PRO|VAL|FUT|EVID|REP|OPT|IMP|Q|YNQ)\b")
fold = lambda s: re.sub(r"[^a-z0-9]+", "", "".join(c for c in unicodedata.normalize("NFD", s.lower()) if not unicodedata.combining(c)))
grams = lambda k: {k[i:i + 3] for i in range(max(1, len(k) - 2))}


def parse(name):
    lines = (MAN / name / f"{name}.txt").read_text().splitlines()
    out = []
    for i, l in enumerate(lines):
        m = TR.match(l)
        if not m or i < 2:
            continue
        prev = [x for x in lines[max(0, i - 4):i] if x.strip()][-2:]
        if len(prev) < 2:
            continue
        txt, gl = NUM.sub("", prev[0]).strip(), prev[1].strip()
        tw, gw = txt.split(), gl.split()
        if not tw or len(tw) != len(gw) or not LABEL.search(gl) or TR.match(prev[0]) or TR.match(prev[1]):
            continue
        if any(re.search(r"[‘’]|\(\d", w) for w in gw):
            continue
        out.append(dict(source=name, citation=PAPERS[name], ref=f"line {i + 1}", text=" ".join(tw),
                        gloss=" ".join(gw), translation=m.group(1).strip(), note=(m.group(2) or "").strip("() ")))
    return out


rows = [r for p in PAPERS for r in parse(p)]
d = pd.DataFrame(rows)
d["key"] = d.text.map(fold)
n0 = len(d)
d = d.drop_duplicates("key")
held = []
for p in ["phase_1/st_phase_1_dev.csv", "phase_3/existing_set/existing_set_test.csv"]:
    t = pd.read_csv(ROOT / "ST2027/data" / p)
    if "language" in t:
        t = t[t.language.str.lower().str.startswith("git")]
    held += [grams(fold(x)) for x in t.iloc[:, [c for c, n in enumerate(t.columns) if "transcription" in n.lower()][0]].astype(str)]
d["overlap"] = [round(max(len(grams(k) & h) / max(1, min(len(grams(k)), len(h))) for h in held), 2) for k in d.key]
OUT.mkdir(parents=True, exist_ok=True)
d[d.overlap >= .8].drop(columns=["gloss", "key"]).to_csv(OUT / "gitksan_papers_igt_dropped_overlap.csv", index=False)
keep = d[d.overlap < .8].drop(columns="key")
keep["declared_to_organisers"] = False
with open(OUT / "gitksan_papers_igt.jsonl", "w") as f:
    for r in keep.to_dict("records"):
        f.write(json.dumps(r, ensure_ascii=False) + "\n")
print("parsed", n0, "unique", len(d), "dropped overlap", int((d.overlap >= .8).sum()), "kept", len(keep),
      "words", int(keep.text.str.split().str.len().sum()))
print(keep.groupby("source").size().to_string())
