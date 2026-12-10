"""Prompts of the LLM glosser and the fusion glosser: retrieved examples + segmentation hint + the pg_prompt task text."""
import os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from prompt_format import pg_prompt, deinterleave, clean, load  # noqa: E402,F401

def shots_prefix(r):
    """Retrieved examples (the row's 'shots' field) as a prompt prefix; empty when the row has none."""
    if not r.get("shots"): return ""
    t = lambda x: clean(x) if x and clean(x) != "Unknown" else "None"
    ex = "\n\n".join(f"Text: {clean(s['transcription'])}\nTranslation: {t(s.get('translation'))}\nOutput: {clean(s['output'])}" for s in r["shots"])
    return f"Similar glossed examples in {r['language']}:\n\n{ex}\n\n"

def with_seg(r, prompt):
    """Insert the morpheme-segmentation hint after the text line; no-op without one."""
    if not r.get("seg_hint"): return prompt
    lex = f"\nKnown glosses from training data: {clean(r['lex_hint'])}" if r.get("lex_hint") else ""  # optional field, not used in the final models
    return prompt.replace("\nTranslation in ", f"\nMorpheme segmentation: {clean(r['seg_hint'])}{lex}\nTranslation in ", 1)

def example(r):
    """(prompt, completion) for one train row: interleaved target when present, else plain glosses."""
    a = (r["transcription"], r["language"], r.get("translation"), r.get("metalanguage"))
    if r.get("target"): return shots_prefix(r) + with_seg(r, pg_prompt(*a, True)), clean(r["target"])
    return shots_prefix(r) + with_seg(r, pg_prompt(*a, False)), clean(r["glosses"])

def eval_prompt(r):  # always ask for the interleaved form; deinterleave() is a no-op on plain glosses
    return shots_prefix(r) + with_seg(r, pg_prompt(r["transcription"], r["language"], r.get("translation"), r.get("metalanguage"), True))
