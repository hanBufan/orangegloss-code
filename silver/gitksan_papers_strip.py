"""Strip the linguists' glosses and segmentation from the Gitksan paper examples, leaving unglossed text.

Input:  data/silver/gitksan/gitksan_papers_igt.jsonl (three-line examples parsed from published papers)
Output: data/unlabelled/gitksan_papers_unglossed.parquet (id, source, ref, text, translation, citation, n_words)
The gloss line is not carried over, so the annotator never sees it. Examples marked ungrammatical or marginal
(*, ?, # at the start), examples the paper cites from another language, and one-word items are dropped.

Usage: python silver/gitksan_papers_strip.py
"""
import os
import json, re
from pathlib import Path

import pandas as pd

DATA = (Path(os.environ.get("GLOSS_WORK", ".")).resolve() / "data")
OTHER = re.compile(r"nisga|rullmann|st.?át|lillooet|tsimshian|sm.?algyax", re.I)


def strip(text):
    t = text.replace("’", "'").replace("‘", "'").replace("”", "").replace("…", " ")
    t = re.sub(r"[\[\]()]", "", t)                 # syntactic brackets and optional-material parentheses
    t = re.sub(r"(?<=\w)[\d,]+(?=\s|$)", "", t)     # footnote numbers glued to a word
    t = re.sub(r"[-=~+]", "", t)                    # morpheme and clitic boundaries
    t = re.sub(r"\s*/\s*", " / ", t)
    return re.sub(r"\s+", " ", t).strip()


def main():
    rows, dropped = [], {"marked": 0, "other_language": 0, "short": 0, "alternatives": 0}
    for i, l in enumerate((DATA / "silver" / "gitksan" / "gitksan_papers_igt.jsonl").read_text().splitlines()):
        r = json.loads(l)
        if re.match(r"\s*[*?#]", r["text"]) or "*" in r["text"]:
            dropped["marked"] += 1; continue
        if OTHER.search(r.get("note", "")) or "7" in r["text"]:
            dropped["other_language"] += 1; continue
        t = strip(r["text"])
        if "/" in t:
            dropped["alternatives"] += 1; continue
        if len(t.split()) < 2:
            dropped["short"] += 1; continue
        tr = re.sub(r"\s+", " ", r["translation"].replace("’", "'").replace("‘", "'")).strip(" '")
        rows.append({"id": f"gitpap_{i:03d}", "source": r["source"], "ref": r["ref"], "text": t, "translation": tr,
                     "citation": r.get("citation", ""), "n_words": len(t.split()), "glottocode": "gitx1241"})
    df = pd.DataFrame(rows).drop_duplicates("text")
    df.to_parquet(DATA / "unlabelled" / "gitksan_papers_unglossed.parquet")
    print(len(df), "kept; dropped", dropped, "| words", int(df.n_words.sum()))
    print(df.sample(8, random_state=0)[["text", "translation"]].to_string())


if __name__ == "__main__":
    main()
