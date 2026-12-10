"""Optional training file: Amis and Tsou silver rows re-rendered in the format of the shared-task test input.

The Amis and Tsou test rows are NTU spoken narratives: pause marks (",_"), commas and periods attached to words, rows of
10-12 words on average (up to 37), and disfluencies that the official dev rows gloss FIL / DM / FS. The silver is
textbook and dictionary text and has none of this. Each output row joins 1-3 silver rows of the training file and adds:
- "," and ",_" after words (",_" mostly after function words, as in dev), a "." between joined sentences;
- sometimes one filler with the forms and labels of the official dev rows (Amis e / a = FIL; Tsou eh, ehm, hau = DM,
  eh, uhh, um = FIL);
- Tsou only: sometimes a false start, the first letters of the next word, glossed FS (dev: "no,_" = FS);
- sometimes a repeated word or pair of words (dev: "ahoi moso ahoi ne moso"), glossed as the words themselves.
Glosses of the original words are unchanged. "==" and "--" are not written: they exist only in the gold segmentation line,
never in the input, and "=" would be read as a clitic boundary. No test text is used; rates come from the dev rows.

  python data_build/build_speech_aug.py v5c [rows per language, default 3000]
"""
import os
import json, random, re, sys
from pathlib import Path

R = Path(os.environ.get("GLOSS_WORK", ".")).resolve()
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "data_build"))
from common import interleave  # noqa: E402

V = sys.argv[1]
N = int(sys.argv[2]) if len(sys.argv) > 2 else 3000
rnd = random.Random(20261205)
FILL = {"Amis": [("e", "FIL")] * 2 + [("a", "FIL")],
        "Tsou": [("eh", "DM")] * 4 + [("eh", "FIL")] * 2 + [("ehm", "DM"), ("hau", "DM"), ("uhh", "FIL"), ("uhh", "FIL"), ("um", "FIL")]}
P_FILL = {"Amis": 0.15, "Tsou": 0.4}        # per joined sentence; dev has about 0.3 (Amis) and 0.8 (Tsou) per row
P_FS = {"Amis": 0.0, "Tsou": 0.06}
SRC = {"Amis": "silver_ami", "Tsou": "silver_tsu"}
PUNCT = re.compile(r"[,.?!]$|,_$")


def render(row, lang):
    t, s, g = row["transcription"].split(), row["segmentation"].split(), row["glosses"].split()
    if not (len(t) == len(s) == len(g)) or not 3 <= len(t) <= 14:
        return None
    t, s = [x.lower() for x in t], [x.lower() for x in s]
    for i in range(len(t) - 1):                                         # pauses and commas
        if PUNCT.search(t[i]):
            continue
        gram = bool(re.fullmatch(r"[A-Z0-9.]+", g[i]))
        x = rnd.random()
        mark = ",_" if x < (0.10 if gram else 0.025) else "," if x < (0.22 if gram else 0.145) else ""
        t[i] += mark; s[i] += mark
    if rnd.random() < 0.10 and len(t) >= 4:                             # repetition
        i = rnd.randrange(0, len(t) - 2); n = rnd.choice([1, 2])
        ct, cs, cg = t[i:i + n], s[i:i + n], g[i:i + n]
        ct, cs = [PUNCT.sub("", x) for x in ct], [PUNCT.sub("", x) for x in cs]
        if rnd.random() < 0.5: ct[-1] += ","; cs[-1] += ","
        t[i:i] = ct; s[i:i] = cs; g[i:i] = cg
    if rnd.random() < P_FS[lang]:                                       # false start (Tsou)
        cand = [i for i in range(1, len(t)) if not re.fullmatch(r"[A-Z0-9.]+", g[i]) and len(re.sub(r"[^\w']", "", t[i])) >= 4]
        if cand:
            i = rnd.choice(cand); w = re.sub(r"[^\w']", "", t[i]); pre = w[:rnd.choice([1, 2, 2, 3])] + rnd.choice([",_", ","])
            t.insert(i, pre); s.insert(i, pre); g.insert(i, "FS")
    if rnd.random() < P_FILL[lang]:                                     # filler
        pos = [0] + [i + 1 for i in range(len(t) - 1) if PUNCT.search(t[i])]
        i = rnd.choice(pos); f, lab = rnd.choice(FILL[lang])
        if f == "a" and i != 0: f = "e"                                 # Amis "a" is the linker everywhere else
        f += rnd.choice([",_", ",", ","])
        t.insert(i, f); s.insert(i, f); g.insert(i, lab)
    if not PUNCT.search(t[-1]):
        t[-1] += "."; s[-1] += "."
    return t, s, g


rows = [json.loads(x) for x in open(R / f"training/build/{V}/train_{V}.jsonl", encoding="utf-8")]
out = []
for lang in ("Amis", "Tsou"):
    pool = [r for r in rows if r["language"] == lang and r["source"] == SRC[lang] and r.get("target")]
    n = 0
    while n < N:
        parts = rnd.sample(pool, rnd.choice([1, 1, 2, 2, 3]))
        done = [render(p, lang) for p in parts]
        if any(d is None for d in done):
            continue
        t, s, g = (" ".join(" ".join(d[k]) for d in done) for k in range(3))
        if len(t.split()) > 36:
            continue
        tgt = interleave(s, g)
        if tgt is None:
            continue
        r0 = parts[0]
        out.append({"id": f"{SRC[lang]}_speech_{n}", "source": SRC[lang] + "_speech", "transcription": t, "segmentation": s, "glosses": g,
                    "translation": " ".join(str(p.get("translation") or "") for p in parts), "glottocode": r0["glottocode"],
                    "language": lang, "metalanguage": "English", "pg_part": "silver", "pg_orig": "aug:" + "+".join(p["id"] for p in parts),
                    "target": tgt, "repeat": 1, "licence": r0.get("licence", "")})
        n += 1
f = R / f"training/build/{V}/aug_speech_ami_tsu.jsonl"
with open(f, "w", encoding="utf-8") as h:
    for r in out:
        h.write(json.dumps(r, ensure_ascii=False) + "\n")
print("wrote", f, len(out), "rows")
for lang in ("Amis", "Tsou"):
    x = [r for r in out if r["language"] == lang]; w = [len(r["transcription"].split()) for r in x]
    tok = [a for r in x for a in r["transcription"].split()]; gl = [a for r in x for a in r["glosses"].split()]
    print(lang, "rows", len(x), "words/row", round(sum(w) / len(w), 1), "max", max(w), "| ',_'", f"{sum(a.endswith(',_') for a in tok)/len(tok):.1%}",
          "| , or .", f"{sum(bool(re.search(r'[,.]$', a)) for a in tok)/len(tok):.1%}", "| FIL", gl.count("FIL"), "DM", gl.count("DM"), "FS", gl.count("FS"))
