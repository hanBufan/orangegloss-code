"""Fetch more FineWeb2 sah_Cyrl documents (ODC-By 1.0) for the Sakha selection, through the public HF
datasets-server rows API (no token, generic client name). Each call returns 100 documents; blocks are spread
over the train split so that the documents come from many sites. Existing rows_<offset>.json files are kept.
No model call. Output: data/external/fineweb2_sakha/rows_<offset>.json (untrusted data; read with python -I).

Run: python silver/sakha_fetch_fineweb.py [N_BLOCKS]
"""
import os
import json, sys, time, urllib.request
from pathlib import Path

OUT = Path(os.environ.get("GLOSS_WORK", ".")).resolve() / "data" / "external" / "fineweb2_sakha"
URL = ("https://datasets-server.huggingface.co/rows?dataset=HuggingFaceFW%2Ffineweb-2&config=sah_Cyrl"
       "&split=train&offset={}&length=100")
TOTAL = 72847
n = int(sys.argv[1]) if len(sys.argv) > 1 else 40
step = TOTAL // (n + 1)
got = 0
for k in range(1, n + 1):
    off = k * step // 100 * 100 + 300          # +300: never one of the first run's round offsets
    p = OUT / f"rows_{off}.json"
    if p.exists():
        continue
    for attempt in range(5):
        try:
            req = urllib.request.Request(URL.format(off), headers={"User-Agent": "python-urllib"})
            data = urllib.request.urlopen(req, timeout=120).read()
            d = json.loads(data)
            assert len(d["rows"]) > 0
            p.write_bytes(data)
            got += 1
            print(off, len(d["rows"]), len(data), flush=True)
            break
        except Exception as e:
            print(off, "retry", attempt, type(e).__name__, str(e)[:120], flush=True)
            time.sleep(15 * (attempt + 1))
    time.sleep(2)
print("blocks fetched:", got, flush=True)
