"""Qwen3.5-9B glosser with LoRA, alone (design 0, the LLM glosser) or fused with a frozen ByT5 encoder (design 2, the fusion glosser).
Prompt (llm_prompts.example / eval_prompt): 3 retrieved glossed examples + task line + sentence + segmentation hint + translation.
Target: the interleaved form gloss(morph).
ByT5 side (design 2 only): frozen ByT5 encoder states over the transcription span, cached by fk_byt5_cache.py (bytes x 1536 for
ByT5-large, x 2560 for ByT5-XL).
  d0: no ByT5 (LoRA only).
  d2: gated cross-attention (Flamingo style). After decoder layers --xlayers (default 7,15,23,31): h += tanh(a) * MHA(LN(h), K=V=LN(byte states))
      and h += tanh(b) * FFW(LN(h)) (4096->4096->4096); a = b = 0 at init. K/V width read from the cache, 16 heads. Forward hooks on the layers.
LoRA on all linear layers except lm_head (alpha 32, AdamW betas (0.9, 0.95), cosine, 3% warmup, bs 16, per-example mean NLL on answer + <|im_end|>).
Fusion blocks get AdamW at --plr, the tanh gates at --glr. Eval = greedy decoding, deinterleave(); output rows {id, glottocode, part, gold, raw, pred}.
Usage: python models/fusion/fk_qwen.py --design 2 --train build/fk/train_ctx.jsonl --bcache CACHE_DIR --out OUT_DIR [--eval ... --test ...]"""
import os, sys, json, time, math, random, argparse, re
import numpy as np, torch, torch.nn as nn, torch.nn.functional as F
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from llm_prompts import example, eval_prompt, clean, deinterleave
ap = argparse.ArgumentParser()
ap.add_argument("--design", type=int, required=True, choices=[0, 2]); ap.add_argument("--out", required=True)
ap.add_argument("--train", default=""); ap.add_argument("--eval", default=""); ap.add_argument("--test", default=""); ap.add_argument("--bcache", default="")
ap.add_argument("--model", default="Qwen/Qwen3.5-9B"); ap.add_argument("--rank", type=int, default=64); ap.add_argument("--alpha", type=int, default=32)
ap.add_argument("--lr", type=float, default=4e-4); ap.add_argument("--plr", type=float, default=1e-4); ap.add_argument("--bs", type=int, default=16)
ap.add_argument("--epochs", type=float, default=2); ap.add_argument("--warmup", type=float, default=0.03); ap.add_argument("--max-len", type=int, default=2048)
ap.add_argument("--micro", type=int, default=8192); ap.add_argument("--max-steps", type=int, default=0); ap.add_argument("--subset", type=float, default=1.0)
ap.add_argument("--xlayers", default="7,15,23,31"); ap.add_argument("--glr", type=float, default=3e-3, help="lr of the d2 tanh gates"); ap.add_argument("--ebs", type=int, default=32); ap.add_argument("--max-new", type=int, default=640)
ap.add_argument("--eval-limit", type=int, default=0); ap.add_argument("--seed", type=int, default=0); ap.add_argument("--no-train", action="store_true")
ap.add_argument("--init-from", default="", help="warm start: DIR with final/ (LoRA adapter) and extra.pt of an earlier run of the same design, rank and xlayers; ignored when a resumable checkpoint exists")
ap.add_argument("--init-lora-only", action="store_true", help="with --init-from: load only the LoRA adapter; the new modules (fusion blocks, gates) start fresh. Needed when the ByT5 encoder width differs from the earlier run (e.g. byt5-xl, 2560)")
ap.add_argument("--save-every", type=int, default=0, help="steps between resumable checkpoints in OUT/ckpt/state.pt (LoRA + extra + optimizer); a run restarted with the same args resumes from it")
a = ap.parse_args(); os.makedirs(a.out, exist_ok=True); LOG = open(f"{a.out}/train.log", "a")
def log(*s):
    m = time.strftime("%H:%M:%S ") + " ".join(str(x) for x in s); print(m, flush=True); LOG.write(m + "\n"); LOG.flush()
load = lambda p: [json.loads(l) for l in open(p, encoding="utf-8")]
from transformers import AutoTokenizer, AutoModelForCausalLM
from peft import LoraConfig, get_peft_model, PeftModel
try:   # some torchao versions make peft raise in its torchao dispatcher; torchao is not used here
    import peft.import_utils as _piu, peft.tuners.lora.torchao as _plt
    _piu.is_torchao_available = _plt.is_torchao_available = lambda: False
except Exception: pass
tok = AutoTokenizer.from_pretrained(a.model); END = tok.convert_tokens_to_ids("<|im_end|>")
PAD = tok.pad_token_id if tok.pad_token_id is not None else END
MK = ""   # placeholder marker in the prompt text; never occurs in the data
def fmt(p): return tok.apply_chat_template([{"role": "user", "content": p}], tokenize=False, add_generation_prompt=True, enable_thinking=False)

class BCache:
    def __init__(self, name):
        m = json.load(open(f"{a.bcache}/{name}.json")); self.off, self.len, self.words, self.ids, self.D = m["off"], m["len"], m["words"], m["ids"], m["D"]
        self.arr = np.memmap(f"{a.bcache}/{name}.f16", dtype=np.float16, mode="r", shape=(max(1, sum(self.len)), self.D))
    def span(self, i): return torch.from_numpy(np.asarray(self.arr[self.off[i]:self.off[i] + self.len[i]]).astype(np.float32))

def build_prompt(r, train):
    """-> (prompt text with MK placeholders, answer or None). Placeholder count = number of words in the ByT5 cache row."""
    if train: p, ans = example(r)
    else: p, ans = eval_prompt(r), None
    return p, ans

def encode(r, train, nwords):
    """token ids with nwords placeholder slots at MK; returns ids, list of slot positions, prompt length."""
    p, ans = build_prompt(r, train); f = fmt(p); parts = f.split(MK); ids, slots = [], []
    for k, part in enumerate(parts):
        if k: slots += list(range(len(ids), len(ids) + nwords)); ids += [PAD] * nwords
        ids += tok(part, add_special_tokens=False).input_ids
    pl = len(ids)
    if ans is not None: ids = (ids + tok(ans, add_special_tokens=False).input_ids + [END])[:a.max_len]
    return ids, slots, pl

model = AutoModelForCausalLM.from_pretrained(a.model, dtype=torch.bfloat16, device_map={"": 0}, attn_implementation="sdpa")
H = model.config.hidden_size; log("loaded", type(model).__name__, round(torch.cuda.memory_allocated() / 1e9, 1), "GB")
emb_rms = float(model.get_input_embeddings().weight.float().pow(2).mean().sqrt())

class XAttn(nn.Module):   # d2, one gated block
    def __init__(self, D, heads=16):
        super().__init__(); self.lq = nn.LayerNorm(H); self.lkv = nn.LayerNorm(D)
        self.att = nn.MultiheadAttention(H, heads, kdim=D, vdim=D, batch_first=True)
        self.lf = nn.LayerNorm(H); self.ff = nn.Sequential(nn.Linear(H, H), nn.GELU(), nn.Linear(H, H))
        self.ga = nn.Parameter(torch.zeros(1)); self.gf = nn.Parameter(torch.zeros(1))
    def forward(self, h, kv, kpm):
        x = h.float(); o, _ = self.att(self.lq(x), self.lkv(kv), self.lkv(kv), key_padding_mask=kpm, need_weights=False)
        x = x + torch.tanh(self.ga) * o; x = x + torch.tanh(self.gf) * self.ff(self.lf(x)); return x.to(h.dtype)

CTX = {}
XL = [int(x) for x in a.xlayers.split(",")]
# width of the cached ByT5 states: 1536 for ByT5-large, 2560 for byt5-xl; read from the cache so the blocks match the encoder
KD = next((json.load(open(f"{a.bcache}/{n_}.json"))["D"] for n_ in ("train", "eval", "test") if a.bcache and os.path.exists(f"{a.bcache}/{n_}.json")), 1536); a.kdim = KD
if a.design == 2: extra = nn.ModuleList([XAttn(KD) for _ in XL]).cuda()
else: extra = None

def add_hooks(inner):
    def mk(k):
        def hook(mod, inp, out):
            if "kv" not in CTX: return out
            h = out[0] if isinstance(out, tuple) else out
            kv, kpm = CTX["kv"], CTX["kpm"]
            if kv.size(0) != h.size(0): rep = h.size(0) // kv.size(0); kv, kpm = kv.repeat_interleave(rep, 0), kpm.repeat_interleave(rep, 0)
            h2 = extra[k](h, kv, kpm)
            return (h2,) + tuple(out[1:]) if isinstance(out, tuple) else h2
        return hook
    for k, li in enumerate(XL): inner.layers[li].register_forward_hook(mk(k))

def side(cache, ix):
    """d2: (kv, key_padding_mask) set in CTX."""
    if a.design == 2:
        sp = [cache.span(i) for i in ix]; m = max(1, max(len(s) for s in sp)); kv = torch.zeros(len(ix), m, cache.D); kpm = torch.ones(len(ix), m, dtype=torch.bool)
        for j, s in enumerate(sp): kv[j, :len(s)] = s; kpm[j, :len(s)] = False
        kpm[:, 0] = False   # never a fully masked row (empty span)
        CTX["kv"], CTX["kpm"] = kv.cuda(), kpm.cuda()
    return None

def embeds(emb_layer, ids_list, slots_list, soft, left_pad):
    m = max(len(x) for x in ids_list)
    ids = torch.tensor([([PAD] * (m - len(x)) + x) if left_pad else (x + [PAD] * (m - len(x))) for x in ids_list], device="cuda")
    att = torch.tensor([([0] * (m - len(x)) + [1] * len(x)) if left_pad else ([1] * len(x) + [0] * (m - len(x))) for x in ids_list], device="cuda")
    e = emb_layer(ids)
    if soft is not None:
        e = e.clone()
        for j, (sl, sv) in enumerate(zip(slots_list, soft)):
            if not sl: continue
            sh = (m - len(ids_list[j])) if left_pad else 0
            pos = torch.tensor([p + sh for p in sl], device="cuda"); e[j, pos] = sv[:len(sl)].to(e.dtype)
    return ids, att, e

def nwords(cache, i): return 0   # no placeholder slots in designs 0 and 2

ADIR = f"{a.out}/final"
if os.path.exists(f"{ADIR}/adapter_config.json"):
    model = PeftModel.from_pretrained(model, ADIR); a.no_train = True
    if extra is not None: extra.load_state_dict(torch.load(f"{a.out}/extra.pt")); log("loaded adapter + extra")
if a.design == 2: add_hooks(model.base_model.model.model if isinstance(model, PeftModel) else model.model)

if not a.no_train:
    for p_ in model.parameters(): p_.requires_grad_(False)
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False}); model.enable_input_require_grads(); model.config.use_cache = False
    targets = sorted({n.split(".")[-1] for n, m in model.named_modules() if isinstance(m, nn.Linear) and n.split(".")[-1] != "lm_head"})
    model = get_peft_model(model, LoraConfig(r=a.rank, lora_alpha=a.alpha, lora_dropout=0.0, target_modules=targets, task_type="CAUSAL_LM"))
    rows = load(a.train); C = BCache("train") if a.design else None
    if C: assert C.ids == [r["id"] for r in rows]
    data = [encode(r, True, nwords(C, i) if C else 0) + (i,) for i, r in enumerate(rows)]
    order = []
    for ep in range(math.ceil(a.epochs)):
        idx = list(range(len(data))); random.Random(a.seed + ep).shuffle(idx)
        idx = idx[:int(len(idx) * a.subset)]; order += idx[:int(len(idx) * min(1.0, a.epochs - ep))]
    total = len(order) // a.bs; total = min(total, a.max_steps) if a.max_steps else total; warm = max(1, int(a.warmup * total))
    def lr_at(s, base): return base * (s + 1) / warm if s < warm else base * 0.5 * (1 + math.cos(math.pi * min(1.0, (s - warm) / max(1, total - warm))))
    lp = [p_ for p_ in model.parameters() if p_.requires_grad]; xp = list(extra.parameters()) if extra is not None else []
    gp = [p_ for n_, p_ in extra.named_parameters() if n_.split(".")[-1] in ("ga", "gf")] if extra is not None else []
    op = [p_ for p_ in xp if all(p_ is not q_ for q_ in gp)]
    groups = [{"params": lp, "base": a.lr}] + ([{"params": op, "base": a.plr}] if op else []) + ([{"params": gp, "base": a.glr}] if gp else [])
    opt = torch.optim.AdamW(groups, lr=a.lr, betas=(0.9, 0.95), eps=1e-8, weight_decay=0.0)
    CK = f"{a.out}/ckpt"; start = 0
    def save_ck(step):   # atomic; trainable state only (LoRA params by name, extra blocks, optimizer)
        os.makedirs(CK, exist_ok=True)
        st = {"step": step, "lora": {n_: p_.detach().cpu() for n_, p_ in model.named_parameters() if p_.requires_grad},
              "extra": extra.state_dict() if extra is not None else None, "opt": opt.state_dict(), "args": vars(a)}
        torch.save(st, f"{CK}/state.pt.tmp"); os.replace(f"{CK}/state.pt.tmp", f"{CK}/state.pt")
        open(f"{CK}/STEP.tmp", "w").write(str(step)); os.replace(f"{CK}/STEP.tmp", f"{CK}/STEP"); log("SAVED ckpt", step)
    if os.path.exists(f"{CK}/state.pt"):
        st = torch.load(f"{CK}/state.pt", map_location="cuda"); tn = {n_: p_ for n_, p_ in model.named_parameters() if p_.requires_grad}
        assert set(st["lora"]) == set(tn), "checkpoint LoRA params do not match this model"
        with torch.no_grad():
            for n_, v_ in st["lora"].items(): tn[n_].copy_(v_)
        if extra is not None: extra.load_state_dict(st["extra"])
        opt.load_state_dict(st["opt"]); start = int(st["step"]); del st; log("RESUMED from ckpt at step", start)
    elif a.init_from:
        from peft import set_peft_model_state_dict
        from safetensors.torch import load_file
        res = set_peft_model_state_dict(model, load_file(f"{a.init_from}/final/adapter_model.safetensors"))
        nl = sum(1 for n_, p_ in model.named_parameters() if p_.requires_grad); bad_ = list(getattr(res, "unexpected_keys", []) or [])
        assert not bad_, f"init-from: {len(bad_)} unexpected adapter keys, e.g. {bad_[:3]}"
        nz = sum(1 for n_, p_ in model.named_parameters() if p_.requires_grad and "lora_B" in n_ and float(p_.detach().abs().sum()) > 0)
        nb = sum(1 for n_, p_ in model.named_parameters() if p_.requires_grad and "lora_B" in n_)
        assert nz > 0.9 * nb, f"init-from: only {nz}/{nb} lora_B tensors are non-zero after loading"
        if extra is not None and not a.init_lora_only: extra.load_state_dict(torch.load(f"{a.init_from}/extra.pt", map_location="cuda"))
        log("INIT_FROM", a.init_from, "lora only" if a.init_lora_only else "lora + extra", "kdim", KD, "trainable tensors", nl, "non-zero lora_B", nz, "/", nb)
    log("ARGS", vars(a), "rows", len(data), "steps", total, "lora params", sum(p_.numel() for p_ in lp), "extra params", sum(p_.numel() for p_ in xp),
        "mean len", round(sum(len(d[0]) for d in data) / len(data), 1), "emb_rms", round(emb_rms, 4))
    inner, head = model.base_model.model.model, model.base_model.model.lm_head; E = inner.embed_tokens
    def micro_batches(batch):
        batch = sorted(batch, key=lambda d: len(d[0])); mb, cur = [], []
        for d in batch:
            if cur and len(d[0]) * (len(cur) + 1) > a.micro: mb.append(cur); cur = []
            cur.append(d)
        return mb + [cur]
    model.train(); t0 = time.time(); mlog = open(f"{a.out}/train_log.jsonl", "a")
    for s in range(start, total):
        batch = [data[i] for i in order[s * a.bs:(s + 1) * a.bs]]; tot = 0.0
        for mb in micro_batches(batch):
            soft = side(C, [d[3] for d in mb]) if C else None
            ids, att, e = embeds(E, [d[0] for d in mb], [d[1] for d in mb], soft, False)
            hs = inner(inputs_embeds=e, attention_mask=att, use_cache=False).last_hidden_state; loss = 0.0
            for j, (x, sl, pl, _) in enumerate(mb):
                loss = loss + F.cross_entropy(head(hs[j, pl - 1:len(x) - 1]).float(), ids[j, pl:len(x)])
            (loss / a.bs).backward(); tot += float(loss); CTX.clear()
        for g in opt.param_groups: g["lr"] = lr_at(s, g["base"])
        gn = float(torch.nn.utils.clip_grad_norm_(lp, float("inf"))); xn = float(torch.nn.utils.clip_grad_norm_(xp, 1.0)) if xp else 0.0
        opt.step(); opt.zero_grad(set_to_none=True)
        rec = {"step": s + 1, "nll": round(tot / a.bs, 4), "gnorm": round(gn, 3), "xgnorm": round(xn, 3), "sec": round(time.time() - t0, 1),
               "s_step": round((time.time() - t0) / (s + 1 - start), 2), "mem": round(torch.cuda.max_memory_allocated() / 1e9, 1)}
        if a.design == 2: rec["gates"] = [round(float(torch.tanh(x.ga)), 4) for x in extra] + [round(float(torch.tanh(x.gf)), 4) for x in extra]
        mlog.write(json.dumps(rec) + "\n"); mlog.flush()
        if (s + 1) % 25 == 0 or s < 3: log(rec, "eta_h", round((total - s - 1) * (time.time() - t0) / (s + 1 - start) / 3600, 2))
        if a.save_every and (s + 1) % a.save_every == 0 and s + 1 < total: save_ck(s + 1)
        if s + 1 == total // 2:   # safety copy of the trainable state at mid-run (weights only)
            model.save_pretrained(f"{a.out}/half")
            if extra is not None: torch.save(extra.state_dict(), f"{a.out}/half/extra.pt")
            log("SAVED half", s + 1)
    log("TRAIN_SECONDS", round(time.time() - t0), "steps", total)
    model.save_pretrained(ADIR)
    if extra is not None: torch.save(extra.state_dict(), f"{a.out}/extra.pt")
    json.dump(vars(a), open(f"{a.out}/args.json", "w"), indent=1)
    log("SAVED", ADIR)

def predict(path, name, out):
    rows = load(path); C = BCache(name) if a.design else None
    if C: assert C.ids == [r["id"] for r in rows]
    n = a.eval_limit if (a.eval_limit and name == "eval") else len(rows)
    model.eval(); model.config.use_cache = True
    for m in (model, getattr(model, "base_model", None)):
        try: m.gradient_checkpointing_disable()
        except Exception: pass
    base = model.base_model.model if isinstance(model, PeftModel) else model; E = base.get_input_embeddings()
    enc = [encode(rows[i], False, nwords(C, i) if C else 0) for i in range(n)]
    order = sorted(range(n), key=lambda i: -len(enc[i][0])); out_rows = [None] * n; t = time.time()
    def gen(ix):   # -> [(raw line, stop reason)] for the rows ix, greedy
        soft = side(C, ix) if C else None
        ids, att, e = embeds(E, [enc[i][0] for i in ix], [enc[i][1] for i in ix], soft, True)
        g = model.generate(inputs_embeds=e, attention_mask=att, max_new_tokens=a.max_new, pad_token_id=PAD, eos_token_id=[END, tok.eos_token_id], do_sample=False)
        CTX.clear(); res = []
        for seq in g.tolist():
            stop = "STOP" if END in seq or tok.eos_token_id in seq else "LENGTH"
            if END in seq: seq = seq[:seq.index(END)]
            s = tok.decode(seq, skip_special_tokens=True).strip(); res.append((s.split("\n")[0].strip() if s else "", stop))
        return res
    with torch.no_grad():
        for k in range(0, n, a.ebs):
            ix = order[k:k + a.ebs]
            for i, (s, stop) in zip(ix, gen(ix)):
                r = rows[i]; out_rows[i] = {"id": r["id"], "glottocode": r["glottocode"], "part": r.get("part") or r.get("pg_part"), "gold": clean(r.get("glosses")), "raw": s, "pred": deinterleave(s), "stop": stop}
            log("pred", name, k + len(ix), "/", n, round(time.time() - t), "s")
    with open(out + ".tmp", "w", encoding="utf-8") as f:
        for o in out_rows: f.write(json.dumps(o, ensure_ascii=False) + "\n")
    os.rename(out + ".tmp", out); log("PRED", name, n, round(time.time() - t), "s", "hit_max", sum(o["stop"] == "LENGTH" for o in out_rows))
if a.eval and not os.path.exists(f"{a.out}/pred_eval.jsonl"): predict(a.eval, "eval", f"{a.out}/pred_eval.jsonl")
if a.test and not os.path.exists(f"{a.out}/pred_test.jsonl"): predict(a.test, "test", f"{a.out}/pred_test.jsonl")   # inference only
log("DONE"); open(f"{a.out}/DONE", "w").write("ok")
