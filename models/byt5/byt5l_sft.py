"""ByT5 (large or XL) glossing SFT on CUDA, resumable. Prompt/target format: prompt_format.pg_prompt, interleaved target gloss(morph).
Phases:
  1a  multilingual pretraining: --a FILE (PolyGloss train minus our 10 languages, build_byt5l_pretrain.py), capped at --a-cap rows,
      one example per row (interleaved if a target exists, else gloss-only), mixed with --b-mult copies of the Data-B examples
      (prompt_format.examples: interleaved + gloss-only per row); 1 pass.
  1b  Data B only (--b, e.g. build/v6/train_v6all_ts.jsonl), --epochs passes (Adafactor, cosine, 3% warmup).
fp32 master weights + bf16 autocast, Adafactor (no momentum), grad clip 1.0, loss = token mean over the optimizer step.
Batches: length-bucketed (chunks of 64 batches sorted by length, then shuffled), fixed by --seed, so resume = skip steps.
Checkpoint (fp32 model + optimizer + step) every --save-min minutes to OUT/ck; a bf16 copy to OUT/ck_bf16 for download.
At the end: OUT/final (fp32), OUT/final_bf16, then beam-2 prediction of --eval (and --test, inference only) -> OUT/pred_*.jsonl.
Usage: python models/byt5/byt5l_sft.py --phase 1a --init google/byt5-large --a build/byt5l/pretrain_pg.jsonl --b ... --out runs/sft1a
       python models/byt5/byt5l_sft.py --phase 1b --init runs/sft1a/final --b ... --out runs/sft1b --eval ... --test ...
Env: MAXIN (input byte limit, default 512), AMP (bf16 | none | fp16), BYT5_TOK (tokenizer path).
"""
import os, sys, json, time, math, random, argparse, shutil, datetime
import torch
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from prompt_format import clean, pg_prompt, deinterleave, load, examples
from transformers import AutoTokenizer, T5ForConditionalGeneration
from transformers.optimization import Adafactor

p = argparse.ArgumentParser()
p.add_argument("--phase", required=True, choices=["1a", "1b"]); p.add_argument("--init", required=True); p.add_argument("--out", required=True)
p.add_argument("--a", default=""); p.add_argument("--b", required=True); p.add_argument("--a-cap", type=int, default=150000)
p.add_argument("--b-mult", type=int, default=3); p.add_argument("--a-epochs", type=int, default=1); p.add_argument("--epochs", type=float, default=1.0)
p.add_argument("--lr", type=float, default=2e-4); p.add_argument("--warmup", type=float, default=0.03); p.add_argument("--min-lr-frac", type=float, default=0.0)
p.add_argument("--bs", type=int, default=32, help="examples per optimizer step"); p.add_argument("--tok", type=int, default=24000, help="padded tokens (enc+dec) per micro-batch")
p.add_argument("--gc", action="store_true"); p.add_argument("--save-min", type=float, default=45); p.add_argument("--max-steps", type=int, default=0)
p.add_argument("--eval", default=""); p.add_argument("--test", default=""); p.add_argument("--eval-limit", type=int, default=0)
p.add_argument("--ebs", type=int, default=32); p.add_argument("--beams", type=int, default=2); p.add_argument("--seed", type=int, default=0)
p.add_argument("--no-train", action="store_true")
a = p.parse_args()
MAXIN, MAXOUT = int(os.environ.get("MAXIN", "512")), 768   # MAXIN=768 for the surprise track (24 test prompts are over 512 bytes)
os.makedirs(a.out, exist_ok=True); CK = f"{a.out}/ck"
LOG = open(f"{a.out}/train.log", "a")
def log(*s):
    m = f"{datetime.datetime.now():%m-%d %H:%M:%S} " + " ".join(str(x) for x in s); print(m, flush=True); LOG.write(m + "\n"); LOG.flush()
torch.backends.cuda.matmul.allow_tf32 = True; torch.backends.cudnn.allow_tf32 = True
# AMP (env): bf16 (default), none = plain fp32 (V100: it emulates bf16, slower than fp32), fp16 (not for T5: overflows).
AMPD = {"bf16": torch.bfloat16, "fp16": torch.float16, "none": None}[os.environ.get("AMP", "bf16")]
def amp(): return torch.autocast("cuda", dtype=AMPD or torch.float16, enabled=AMPD is not None)
tok = AutoTokenizer.from_pretrained(os.environ.get("BYT5_TOK", "google/byt5-large"))   # BYT5_TOK: local tokenizer dir when the hub is unreachable
def enc_len(s): return len(s.encode("utf-8")) + 1

# ---------------- data ----------------
def build():
    rng = random.Random(a.seed)
    B = examples(load(a.b)); ex = []
    if a.phase == "1a":
        A = load(a.a); rng.shuffle(A); exA = []
        for r in A:
            if len(exA) >= a.a_cap: break
            pr = pg_prompt(r["transcription"], r["language"], r.get("translation"), r.get("metalanguage"), bool(r.get("target")))
            tg = clean(r["target"]) if r.get("target") else clean(r["glosses"])
            if enc_len(pr) > MAXIN or enc_len(tg) > MAXOUT: continue
            exA.append((pr, tg))
        ex = exA + B * a.b_mult; log("DATA 1a: A", len(exA), "B examples", len(B), "x", a.b_mult, "per pass", len(ex), "passes", a.a_epochs); epochs = [ex] * a.a_epochs
    else:
        log("DATA 1b: B examples", len(B), "epochs", a.epochs); epochs = []
        for k in range(math.ceil(a.epochs)):
            n = int(len(B) * min(1.0, a.epochs - k)); epochs.append(B[:])
            random.Random(a.seed + 7 * k).shuffle(epochs[-1]); epochs[-1] = epochs[-1][:n]
    steps = []
    for k, E in enumerate(epochs):
        idx = list(range(len(E))); random.Random(a.seed + 100 + k).shuffle(idx)
        L = [enc_len(E[i][0]) + enc_len(E[i][1]) for i in idx]
        CH = a.bs * 64; bat = []
        for c0 in range(0, len(idx), CH):
            ch = sorted(range(c0, min(len(idx), c0 + CH)), key=lambda j: L[j])
            bat += [[E[idx[j]] for j in ch[i:i + a.bs]] for i in range(0, len(ch), a.bs) if len(ch[i:i + a.bs]) == a.bs]
        random.Random(a.seed + 200 + k).shuffle(bat); steps += bat
    return steps

def micro(batch):
    batch = sorted(batch, key=lambda e: enc_len(e[0]) + enc_len(e[1])); out, cur, mi, mo = [], [], 0, 0
    for e in batch:
        li, lo = min(MAXIN, enc_len(e[0])), min(MAXOUT, enc_len(e[1]))
        ni, no = max(mi, li), max(mo, lo)
        if cur and (ni + no) * (len(cur) + 1) > a.tok: out.append(cur); cur, ni, no = [], li, lo
        cur.append(e); mi, mo = ni, no
    return out + [cur]

# ---------------- model ----------------
start = 0
init = a.init
if os.path.exists(f"{CK}/state.json"):
    start = json.load(open(f"{CK}/state.json"))["step"]; init = CK
log("PHASE", a.phase, "INIT", init, "START", start, "GPU", torch.cuda.get_device_name(0), "ARGS", vars(a))
model = T5ForConditionalGeneration.from_pretrained(init, torch_dtype=torch.float32).cuda()

def save_bf16(d):
    tmp = d + "_tmp"; shutil.rmtree(tmp, ignore_errors=True)
    sd = {n: t.detach().to(torch.bfloat16).cpu() for n, t in model.state_dict().items()}
    model.save_pretrained(tmp, state_dict=sd); del sd
    shutil.rmtree(d, ignore_errors=True); os.rename(tmp, d)

def predict(rows, out, tag):
    model.eval(); model.config.use_cache = True
    rows = sorted(rows, key=lambda r: -len(r["transcription"])); t = time.time()
    with open(out + ".tmp", "w", encoding="utf-8") as f, torch.no_grad(), amp():
        for i in range(0, len(rows), a.ebs):
            b = rows[i:i + a.ebs]
            inp = tok([pg_prompt(r["transcription"], r["language"], r.get("translation"), r.get("metalanguage")) for r in b],
                      return_tensors="pt", padding=True, truncation=True, max_length=MAXIN).to("cuda")
            g = model.generate(**inp, max_new_tokens=MAXOUT, num_beams=a.beams, do_sample=False)
            for r, s in zip(b, tok.batch_decode(g, skip_special_tokens=True)):
                f.write(json.dumps({"id": r["id"], "glottocode": r["glottocode"], "part": r.get("part") or r.get("pg_part"),
                                    "gold": clean(r.get("glosses")), "raw": s, "pred": deinterleave(s)}, ensure_ascii=False) + "\n")
    os.rename(out + ".tmp", out); log("PRED", tag, out, len(rows), f"{time.time() - t:.0f}s")

if not a.no_train and not os.path.exists(f"{a.out}/final/config.json"):
    steps = build(); total = len(steps) if not a.max_steps else min(a.max_steps, len(steps))
    log("TOTAL_STEPS", total, "examples/step", a.bs)
    if a.gc: model.gradient_checkpointing_enable(); model.config.use_cache = False
    opt = Adafactor(model.parameters(), lr=a.lr, scale_parameter=False, relative_step=False, warmup_init=False)
    if start and os.path.exists(f"{CK}/opt.pt"): opt.load_state_dict(torch.load(f"{CK}/opt.pt", map_location="cuda")); log("optimizer restored")
    warm = max(1, int(a.warmup * total))
    def lr_at(s):
        if s < warm: return a.lr * (s + 1) / warm
        c = 0.5 * (1 + math.cos(math.pi * min(1.0, (s - warm) / max(1, total - warm))))
        return a.lr * (a.min_lr_frac + (1 - a.min_lr_frac) * c)
    def save_ck(step):
        tmp = CK + "_tmp"; shutil.rmtree(tmp, ignore_errors=True)
        model.save_pretrained(tmp); torch.save(opt.state_dict(), tmp + "/opt.pt")
        json.dump({"step": step, "total": total}, open(tmp + "/state.json", "w"))
        shutil.rmtree(CK, ignore_errors=True); os.rename(tmp, CK)
        save_bf16(f"{a.out}/ck_bf16"); json.dump({"step": step, "total": total}, open(f"{a.out}/ck_bf16/state.json", "w"))
        log("CKPT", step)
    torch.manual_seed(a.seed * 1000 + start); model.train()
    t0 = time.time(); tl = time.time(); tsave = time.time(); acc_l, acc_t, nseen = 0.0, 0, 0
    for s in range(start, total):
        batch = steps[s]; mbs = micro(batch)
        ntok = sum(min(MAXOUT, enc_len(e[1])) for e in batch)
        for mb in mbs:
            x = tok([e[0] for e in mb], return_tensors="pt", padding=True, truncation=True, max_length=MAXIN).to("cuda")
            y = tok([e[1] for e in mb], return_tensors="pt", padding=True, truncation=True, max_length=MAXOUT).input_ids
            y[y == tok.pad_token_id] = -100; y = y.cuda()
            with amp():
                logits = model(input_ids=x.input_ids, attention_mask=x.attention_mask, labels=y).logits
            l = torch.nn.functional.cross_entropy(logits.float().view(-1, logits.size(-1)), y.view(-1), ignore_index=-100, reduction="sum")
            (l / ntok).backward(); acc_l += l.item(); acc_t += int((y != -100).sum())
            del logits, l
        for g in opt.param_groups: g["lr"] = lr_at(s)
        gn = torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0).item()
        opt.step(); opt.zero_grad(set_to_none=True); nseen += len(batch)
        if (s + 1) % 25 == 0 or s - start < 3:
            dt = (time.time() - tl) / (25 if (s + 1) % 25 == 0 else 1)
            log(f"step {s + 1}/{total} loss {acc_l / max(1, acc_t):.4f} gnorm {gn:.2f} lr {lr_at(s):.2e} {dt:.2f}s/step nmb {len(mbs)} "
                f"elapsed {(time.time() - t0) / 3600:.2f}h eta {(total - s - 1) * (time.time() - t0) / max(1, s + 1 - start) / 3600:.2f}h "
                f"maxmem {torch.cuda.max_memory_allocated() / 2**30:.1f}G")
            acc_l, acc_t = 0.0, 0; tl = time.time()
            if not math.isfinite(gn): log("NONFINITE"); sys.exit(3)
        if time.time() - tsave > a.save_min * 60 and s + 1 < total: save_ck(s + 1); tsave = time.time()
    log("TRAIN_SECONDS", round(time.time() - t0), "steps", total - start)
    model.gradient_checkpointing_disable()
    tmp = f"{a.out}/final_tmp"; shutil.rmtree(tmp, ignore_errors=True); model.save_pretrained(tmp); os.rename(tmp, f"{a.out}/final")
    save_bf16(f"{a.out}/final_bf16"); shutil.rmtree(CK, ignore_errors=True); shutil.rmtree(f"{a.out}/ck_bf16", ignore_errors=True)
    log("SAVED final")
elif os.path.exists(f"{a.out}/final/config.json"):
    model = T5ForConditionalGeneration.from_pretrained(f"{a.out}/final", torch_dtype=torch.float32).cuda()
if a.eval and not os.path.exists(f"{a.out}/pred_eval.jsonl"):
    rows = load(a.eval); rows = rows[:a.eval_limit] if a.eval_limit else rows
    predict(rows, f"{a.out}/pred_eval.jsonl", "eval")
if a.test and not os.path.exists(f"{a.out}/pred_test.jsonl"):
    predict(load(a.test), f"{a.out}/pred_test.jsonl", "test")   # inference only
log("DONE"); open(f"{a.out}/DONE", "w").write("ok")
