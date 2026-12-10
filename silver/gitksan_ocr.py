"""OCR the scanned Gitksan textbooks page by page (pdftoppm 250 dpi + tesseract psm 4). Resumable. Output external/gitksan/ocr/<book>/<page>.txt"""
import subprocess, sys, tempfile, os
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
X = (Path(os.environ.get("GLOSS_WORK", ".")).resolve() / "data") / "external/gitksan"
BOOKS = ["gitksan_language_b2", "gitksan_language_b3", "gitksan_language_b4", "gitxsanimx_language_b1", "gitxsanimx_language_b2",
         "gitxsanimx_teacher", "learning_gitksan_western_dialect_book_1__1_"] + [f"gitxsanimx_for_kids_b{i}" for i in (1, 2, 3, 5, 6, 7)]
env = {**os.environ, "OMP_THREAD_LIMIT": "1"}
def one(job):
    b, p = job; out = X / "ocr" / b / f"{p:03d}.txt"
    if out.exists(): return
    with tempfile.TemporaryDirectory() as t:
        subprocess.run(["pdftoppm", "-r", "250", "-gray", "-f", str(p), "-l", str(p), "-png", str(X / "simalgyax" / f"{b}.pdf"), t + "/p"], capture_output=True)
        im = list(Path(t).glob("*.png"))
        if not im: return
        r = subprocess.run(["tesseract", str(im[0]), "-", "--psm", "4"], capture_output=True, text=True, env=env, timeout=240)
    out.parent.mkdir(parents=True, exist_ok=True); out.write_text(r.stdout)
def safe(j):
    try: one(j)
    except Exception as e: print("FAIL", j, e, flush=True)
jobs = []
for b in BOOKS:
    i = subprocess.run(["pdfinfo", str(X / "simalgyax" / f"{b}.pdf")], capture_output=True, text=True).stdout
    n = [int(l.split()[1]) for l in i.splitlines() if l.startswith("Pages")]
    jobs += [(b, p) for p in range(1, (n[0] if n else 0) + 1)]
print(len(jobs), flush=True)
with ThreadPoolExecutor(2) as ex: list(ex.map(safe, jobs))
print("done")
