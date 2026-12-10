"""Choose more Amis or Tsou sentences for the teacher by greedy vocabulary gain.

Inputs: the unlabelled pool (data/unlabelled/formosan_unlabelled.parquet, NTU stories already excluded there) and
the existing silver (data/silver/<lang>/annotations.jsonl). Nothing else: no gold, no dev, no test.

Method
- Candidates: pool rows of the language that annotate_formosan.py could take (not MontgomeryTexts, 3-30 words) and
  that are not annotated yet, narrowed to MINW-MAXW words, with a translation, without digits, slashes, brackets
  or semicolons (vocabulary-list items, verse references).
- Word key: lowercased, punctuation and ^ dropped; for Amis also o -> u (as the annotation script does) and
  v -> f (Southern spelling). A key is "known" if it occurs in a structurally valid silver row.
- Name-like keys (capitalised in most of their non-initial occurrences in the pool) never count as gain.
- Lazy greedy: repeatedly take the sentence with the highest  gain / (words + K), where gain adds 1 for each new
  key that occurs at least twice in the whole pool of the language and 0.5 for a key that occurs once (typos and
  fused words are mostly of that kind); a chosen sentence makes its keys known. A candidate is skipped as a
  near-duplicate if its key set has Jaccard >= 0.8 with a sentence that is already annotated or already chosen.
- When no sentence with a new key is left, further passes do the same for keys seen fewer than two, three, ...
  times in valid silver plus the picks so far.
- No corpus may exceed CAP of the selection, so the list is spread over the sources (set --cap 1 where the pool
  has one source left).
- --exclude-ids: ids of an earlier list. They are not candidates, and their sentences count as already chosen
  whether or not they have been annotated yet.

Usage: python silver/formosan_select_more.py --lang ami [--n 10000] [--k 4] [--write]
Output (with --write): data/silver/<lang>/<out>.txt (one id per line, in greedy order) and <out>.note.txt
"""
import os
import argparse, heapq, json, re
from collections import Counter, defaultdict
from pathlib import Path

import pandas as pd

ROOT = Path(os.environ.get("GLOSS_WORK", ".")).resolve()
DATA = ROOT / "data"
LANG = "ami"


def key(w):
    w = re.sub(r"[^\w']+|_", "", w.lower())
    w = w.strip("'") if len(w.strip("'")) < len(w) - 1 else w   # quotes used as quotation marks on both ends
    return w.replace("o", "u").replace("v", "f") if LANG == "ami" else w


def keys_of(text):
    return [k for k in (key(w) for w in str(text).split())
            if len(k) >= 2 and not re.search(r"[^\x00-\x7fʉ]", k) and not k.isdigit()]


def main():
    global LANG
    ap = argparse.ArgumentParser()
    ap.add_argument("--lang", default="ami", choices=["ami", "tsu"])
    ap.add_argument("--n", type=int, default=10000)
    ap.add_argument("--k", type=float, default=4.0, help="length offset in the score gain/(words+k)")
    ap.add_argument("--minw", type=int, default=3)
    ap.add_argument("--maxw", type=int, default=20)
    ap.add_argument("--cap", type=float, default=0.50, help="largest share of the selection one corpus may take")
    ap.add_argument("--exclude-ids", default=None, help="ids file of an earlier list: not candidates, counted as chosen")
    ap.add_argument("--out", default="more_ids", help="output name under data/silver/<lang>/")
    ap.add_argument("--write", action="store_true")
    a = ap.parse_args()
    LANG = lang = a.lang
    out_dir = DATA / "silver" / lang

    u = pd.read_parquet(DATA / "unlabelled" / "formosan_unlabelled.parquet")
    u = u[(u.lang == lang) & (u.words >= 3) & (u.words <= 30) & (u.corpus != "MontgomeryTexts")].copy()
    u["id"] = lang + "_" + u.corpus + "_" + u.file.str.replace(r"\W+", "_", regex=True).str[-40:] + "_" + u.sid.astype(str)
    u = u.drop_duplicates("id")
    assert not u.corpus.str.contains("NTU").any()

    silver = [json.loads(l) for l in (out_dir / "annotations.jsonl").read_text().splitlines()]
    done = {r["id"] for r in silver}
    earlier = set(Path(a.exclude_ids).read_text().split()) if a.exclude_ids else set()
    cnt = Counter()                                # sentences per key, in valid silver and later in the picks
    for r in silver:
        if not r["invalid"] and r["id"] not in earlier:
            cnt.update(set(keys_of(r["original"])))
    earlier_rows = u[u.id.isin(earlier)]
    for t in earlier_rows.text:
        cnt.update(set(keys_of(t)))
    known = set(cnt)
    n_known0 = len(known)
    pool_freq = Counter(k for t in u.text for k in keys_of(t))

    # name-like keys, judged on the whole pool of the language
    cap_n, low_n = Counter(), Counter()
    for t in u.text:
        for w in str(t).split()[1:]:
            k = key(w)
            if len(k) >= 2:
                (cap_n if w.lstrip("\"'“‘(")[:1].isupper() else low_n)[k] += 1
    names = {k for k in cap_n if cap_n[k] > low_n[k]}

    c = u[~u.id.isin(done | earlier)].copy()
    n_open = len(c)
    c = c[(c.words >= a.minw) & (c.words <= a.maxw)]
    c = c[(c.translation_en != "") | (c.translation_zh != "")]
    c = c[~c.text.str.contains(r"[\d/()\[\]_;]", regex=True)]
    c = c.sample(frac=1, random_state=0).reset_index(drop=True)   # random tie order
    sets = [frozenset(keys_of(t)) for t in c.text]
    gainable = [frozenset(k for k in s if k not in names) for s in sets]
    pool_new = set().union(*gainable) - known
    print(f"{lang}: not yet annotated or listed {n_open}; candidates after filters {len(c)}; known keys {n_known0}; "
          f"name-like keys {len(names)}; new keys available in candidates {len(pool_new)}")

    # near-duplicate index over annotated + listed + chosen sentences
    freq = Counter(k for s in sets for k in s)
    post = defaultdict(list)
    kept_sets = []

    def add(s):
        kept_sets.append(s)
        for k in s:
            post[k].append(len(kept_sets) - 1)

    def near_dup(s):
        if not s:
            return True
        rare = sorted(s, key=lambda k: (len(post[k]), freq[k]))[: int(0.2 * len(s)) + 1]
        for j in {j for k in rare for j in post[k]}:
            o = kept_sets[j]
            if len(s & o) / len(s | o) >= 0.8:
                return True
        return False

    for r in silver:
        if r["id"] not in earlier:
            add(frozenset(keys_of(r["original"])))
    for t in earlier_rows.text:
        add(frozenset(keys_of(t)))

    words = c.words.tolist()
    corpus = c.corpus.tolist()
    limit = int(a.cap * a.n)

    wt = {k: (1.0 if pool_freq[k] >= 2 else 0.5) for s in gainable for k in s}
    chosen, gains, passes, per = [], [], [], Counter()
    skipped = Counter()
    taken, dropped = set(), set()
    for p in range(1, 200):                        # pass p: a key still counts while fewer than p sentences have it
        def score(i):
            return sum(wt[k] for k in gainable[i] if cnt[k] < p) / (words[i] + a.k)

        heap = [(-score(i), i) for i in range(len(c)) if i not in taken and i not in dropped]
        if not heap:
            break
        heapq.heapify(heap)
        while heap and len(chosen) < a.n:
            neg, i = heapq.heappop(heap)
            s = score(i)
            if s < -neg - 1e-12:                  # stale: gains only shrink, so push back with the fresh score
                heapq.heappush(heap, (-s, i))
                continue
            if s <= 0:
                break
            if per[corpus[i]] >= limit:
                skipped["corpus_cap"] += 1
                dropped.add(i)
                continue
            if near_dup(sets[i]):
                skipped["near_duplicate"] += 1
                dropped.add(i)
                continue
            chosen.append(i)
            taken.add(i)
            gains.append(sum(cnt[k] == 0 for k in gainable[i]))
            passes.append(p)
            per[corpus[i]] += 1
            cnt.update(sets[i])
            add(sets[i])
        if len(chosen) >= a.n:
            break

    sel = c.iloc[chosen].copy()
    sel["gain"] = gains
    sel["pass_"] = passes
    by = sel.groupby("corpus").agg(sentences=("id", "size"), words=("words", "sum"), mean_words=("words", "mean"),
                                   new_keys=("gain", "sum"))
    byd = sel.groupby(["corpus", "dialect"]).agg(sentences=("id", "size"), new_keys=("gain", "sum"))
    pc = sel.pass_.value_counts().sort_index()
    lines = [
        f"selected {len(sel)} of {len(c)} candidates; words {int(sel.words.sum())} (mean {sel.words.mean():.2f})",
        f"new word keys added {int(sel.gain.sum())} of {len(pool_new)} available "
        f"(known before: {n_known0}); sentences with gain 0: {(sel.gain == 0).sum()}, 1: {(sel.gain == 1).sum()}, "
        f"2: {(sel.gain == 2).sum()}, 3+: {(sel.gain >= 3).sum()}",
        f"with English translation {(sel.translation_en != '').sum()}, Chinese only {(sel.translation_en == '').sum()}",
        "picked per pass (pass 1 = new keys, pass 2 = keys seen once, ...): "
        + ", ".join(f"{p}: {n}" for p, n in pc.items())
        + f"; new keys that occur once in the pool: {sum(pool_freq[k] < 2 for k in pool_new)} of {len(pool_new)}",
        f"skipped: {dict(skipped)}",
        "", by.round(2).to_string(), "", byd.to_string(),
    ]
    print("\n".join(lines))
    print("\nfirst 5:", *sel.text.head(5).tolist(), sep="\n  ")
    print("last 5:", *sel.text.tail(5).tolist(), sep="\n  ")
    if a.write:
        (out_dir / f"{a.out}.txt").write_text("\n".join(sel.id) + "\n")
        (out_dir / f"{a.out}.note.txt").write_text(
            f"{a.out}.txt: {lang} pool sentences chosen for a further teacher run (made {pd.Timestamp.now():%Y-%m-%d %H:%M}).\n"
            f"Made by: python silver/formosan_select_more.py --lang {lang} --n {a.n} --k {a.k} "
            f"--minw {a.minw} --maxw {a.maxw} --cap {a.cap}"
            + (f" --exclude-ids {a.exclude_ids}" if a.exclude_ids else "") + f" --out {a.out} --write\n"
            "Based on the unlabelled pool (NTU stories excluded) and the existing silver only; no gold, dev or test "
            "data was read.\n"
            "Greedy vocabulary gain: each step takes the not-yet-annotated sentence with the most word keys not yet "
            "seen in valid silver or in earlier picks (a key that occurs only once in the whole pool counts half), "
            "divided by (words + k); when new keys run out, the same for keys seen fewer than two, three, ... times. "
            "Word key = lowercased, punctuation and ^ dropped (Amis also o->u, v->f). Name-like keys (mostly "
            "capitalised inside sentences) do not count. Sentences with digits, slashes, brackets or semicolons, or "
            "without a translation, are left out. Near-duplicates (key-set Jaccard >= 0.8 with an annotated, listed "
            "or chosen sentence) are skipped. No corpus exceeds the cap.\n"
            "The file is in greedy order, best first; annotate_formosan.py --ids-file keeps that order.\n\n"
            + "\n".join(lines) + "\n")
        print("wrote", out_dir / f"{a.out}.txt")


if __name__ == "__main__":
    main()
