"""Fusion glosser, step 1: frozen ByT5 encoder states over the transcription bytes, cached (fp16).
The encoder input is the usual interleaved pg_prompt (exactly what the ByT5 model was trained and evaluated on); only the bytes of the
"Text in L: <transcription>" span are kept (ByT5 token = byte, so token index = byte index), plus each whitespace word's
byte range inside that span (words of prompt_format.clean(transcription), split on " ").
Output: OUT/<name>.f16 memmap [sum span bytes, d_model (1536 for ByT5-large, 2560 for ByT5-XL)] + OUT/<name>.json {"off","len","words": [[[s,e],...],...],"ids"}.
Usage: python models/fusion/fk_byt5_cache.py --rows build/fk/train_ctx.jsonl --name train --out CACHE_DIR --init BYT5_MODEL_DIR
--name must be train, eval or test: fk_qwen.py reads CACHE_DIR/{train,eval,test}.json."""
import os, sys, json, time, argparse, numpy as np, torch
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from prompt_format import clean, pg_prompt
from transformers import AutoTokenizer, T5EncoderModel
ap = argparse.ArgumentParser()
ap.add_argument("--rows", required=True); ap.add_argument("--name", required=True); ap.add_argument("--out", required=True)
ap.add_argument("--init", required=True); ap.add_argument("--bs", type=int, default=64)
a = ap.parse_args()
def log(*s): print(time.strftime("%H:%M:%S"), *s, flush=True)
tok = AutoTokenizer.from_pretrained("google/byt5-large")
rows = [json.loads(l) for l in open(a.rows, encoding="utf-8")]
MAXIN = 512; P, spans, words = [], [], []
for r in rows:
    pr = pg_prompt(r["transcription"], r["language"], r.get("translation"), r.get("metalanguage"), True); t = clean(r["transcription"])
    key = f"Text in {r['language']}: "; s = len(pr[:pr.index(key) + len(key)].encode("utf-8")); n = len(t.encode("utf-8"))
    n = max(0, min(n, MAXIN - 1 - s)); ws, b = [], 0
    for w in t.split(" "):
        e = b + len(w.encode("utf-8"))
        if b < n: ws.append([b, min(e, n)])
        b = e + 1
    P.append(pr); spans.append((s, n)); words.append(ws)
lens = [n for _, n in spans]; off = np.concatenate([[0], np.cumsum(lens)[:-1]]).astype(np.int64).tolist()
log("rows", len(rows), "span bytes", sum(lens), "mean", round(sum(lens) / len(lens), 1), "max", max(lens), "words mean", round(sum(map(len, words)) / len(words), 1), "truncated spans", sum(len(clean(r["transcription"]).encode()) > n for r, n in zip(rows, lens)))
model = T5EncoderModel.from_pretrained(a.init, torch_dtype=torch.bfloat16).cuda().eval()
os.makedirs(a.out, exist_ok=True); D = model.config.d_model
arr = np.memmap(f"{a.out}/{a.name}.f16", dtype=np.float16, mode="w+", shape=(max(1, sum(lens)), D))
order = sorted(range(len(rows)), key=lambda i: -len(P[i])); t0 = time.time()
with torch.no_grad():
    for k in range(0, len(order), a.bs):
        ix = order[k:k + a.bs]
        x = tok([P[i] for i in ix], return_tensors="pt", padding=True, truncation=True, max_length=MAXIN).to("cuda")
        h = model(**x).last_hidden_state.float()
        for j, i in enumerate(ix):
            s, n = spans[i]; arr[off[i]:off[i] + n] = h[j, s:s + n].half().cpu().numpy()
arr.flush()
json.dump({"off": off, "len": lens, "words": words, "ids": [r["id"] for r in rows], "D": D}, open(f"{a.out}/{a.name}.json", "w"))
log("BCACHE_DONE", a.name, "sec", round(time.time() - t0))
