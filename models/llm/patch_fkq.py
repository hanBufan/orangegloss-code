"""Patch a copy of models/fusion/fk_qwen.py for GPUs without bf16 (the LLM glosser was trained this way on a V100 32GB).
- FKQ_DTYPE: base-model dtype (float16 on V100).
- FKQ_LSCALE: static loss scale for fp16; grads of LoRA params are unscaled before clipping; a step with non-finite grads is skipped
  and the scale halved.
- FKQ_STOP_SEC: after this many seconds of training, save a resumable checkpoint and exit with code 3 (the chain re-runs the same
  command later, which resumes). Useful when the GPU is shared or jobs have a time limit.
Usage: cp models/fusion/fk_qwen.py models/fusion/fk_qwen_fp16.py && python models/llm/patch_fkq.py models/fusion/fk_qwen_fp16.py"""
import sys, re
p = sys.argv[1]; s = open(p).read()
def rep(old, new):
    global s
    assert s.count(old) == 1, old; s = s.replace(old, new)
if "FKQ_DTYPE" not in s:
    rep("dtype=torch.bfloat16, device_map", 'dtype=getattr(torch, os.environ.get("FKQ_DTYPE", "bfloat16")), device_map')
rep("(loss / a.bs).backward()", "(loss * LS[0] / a.bs).backward()")
rep("    model.train(); t0 = time.time();",
    "    LS = [float(os.environ.get('FKQ_LSCALE', '1'))]; STOP = float(os.environ.get('FKQ_STOP_SEC', '0'))\n    model.train(); t0 = time.time();")
rep("        gn = float(torch.nn.utils.clip_grad_norm_(lp, float(\"inf\"))); ",
    "        if LS[0] != 1.0:\n"
    "            for p_ in lp:\n"
    "                if p_.grad is not None: p_.grad.div_(LS[0])\n"
    "        gn = float(torch.nn.utils.clip_grad_norm_(lp, float(\"inf\")))\n"
    "        if not math.isfinite(gn):\n"
    "            opt.zero_grad(set_to_none=True); LS[0] = max(1.0, LS[0] / 2); log('SKIP nonfinite step', s + 1, 'lscale ->', LS[0]); continue\n"
    "        ")
rep("        if s + 1 == total // 2:",
    "        if STOP and time.time() - t0 > STOP and s + 1 < total:\n"
    "            save_ck(s + 1); log('CHUNK_STOP at step', s + 1); sys.exit(3)\n"
    "        if s + 1 == total // 2:")
open(p, "w").write(s); print("patched", p)
