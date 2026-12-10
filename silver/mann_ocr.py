"""OCR of the Kurdish texts in Oskar Mann, "Die Mundart der Mukri-Kurden", Teil I (1906), with Claude via `claude -p`.

One call per book page. The page comes from the archive.org JP2 scan (8-bit grey, about 1520 x 2500 px; it keeps the
accents and i-dots that the bitonal PDF layer loses). `mann_render.py` (run with -I) crops the printed area and cuts
it into a top and a bottom half that overlap by about three lines, each enlarged 1.6 times (about 2030 px wide; at
1560 px the model lost many circumflexes under the stress accent, pilot run). The two PNGs
go to the model as base64 image blocks on stdin (`--input-format stream-json`), so the model needs no tools and
answers in one turn with a line-by-line diplomatic transcription.

Usage:
  python silver/mann_ocr.py --pages 103-404 --workers 3 --max-5h 0.80 --max-week 0.90 --wait-reset
  python silver/mann_ocr.py --pages 104,108 --out <pilot.jsonl> --bands 3 --max-edge 2500 --max-scale 2
Output: data/unlabelled/mann_1906_ocr.jsonl (append-only; reruns skip finished pages; a failed call writes nothing)

`--pages` are PDF page numbers (= JP2 file index + 1). The Kurdish texts in Latin transcription are PDF pages
103-404 (book pages 1-302, book page = PDF page - 102; checked by eye: PDF 102 is the "TEXTE" half
title, PDF 405 onwards is the Persian-script part, which is paged from the back of the book). The German
translation is not in this volume (preface: it is "Teil 2", printed separately).
The scan is an untrusted download: it is only opened by mann_render.py under `python -I`.
"""
import os
import argparse, base64, json, re, subprocess, sys, tempfile, threading, time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from usage_probe import Guard  # noqa: E402
LIMIT_RE = re.compile(r"(usage|rate|session|weekly|5-hour|five-hour)[ _-]?limit|limit (reached|exceeded)|hit your limit|out of extra usage", re.I)

ROOT = Path(os.environ.get("GLOSS_WORK", ".")).resolve()
SCAN = ROOT / "data" / "external" / "mann_1906"
PDF = SCAN / "bub_gb_9tFjAAAAMAAJ.pdf"
RENDER = Path(__file__).resolve().parent / "mann_render.py"
OUT = ROOT / "data" / "unlabelled" / "mann_1906_ocr.jsonl"
MODEL = "claude-opus-5-5"
GUARD = Guard()
PROMPT_VERSION = "v2"   # v1 (rows without this field): no word lists for ä́ / ấ; nearly every stressed a came out as ấ
OFFSET = 102           # book page = PDF page - OFFSET

SYSTEM = """You are a careful palaeographic transcriber. You make a diplomatic (letter-for-letter) transcription of one
printed page from Oskar Mann, "Die Mundart der Mukri-Kurden" (Berlin 1906): Mukri Kurdish texts in Mann's phonetic
Latin transcription, set in roman type with many diacritics. Headings are in German. You do not translate, explain,
normalise, modernise or correct anything, and you never guess.

How to read the page
You are given the page as images: normally two, the top half and the bottom half of the printed area, enlarged.
They overlap by about three printed lines; each printed line must appear exactly once in your answer. Read every
letter and every diacritic from the images. You have no tools; answer directly.

Mann's alphabet (from his own key, pp. XXXVI-XLII), and the Unicode character to write for each sign
- Long vowels carry a circumflex: â ê î ô û, and ü̂ (u with both diaeresis and circumflex).
- Short vowels: a, ä, a̤ (a with two small dots BELOW it: write a followed by U+0324), e, i, o, u, ü.
- Stress is an acute accent, on short or long vowels. On a short vowel write á é í ó ú, ä́ (ä + U+0301), á̤.
  On a long vowel the acute sits on top of or beside the circumflex: write the circumflex letter followed by the
  combining acute U+0301 (ấ ế î́ ố û́). The difference between a bare acute (short, stressed), a bare circumflex
  (long) and circumflex plus acute (long, stressed) matters more than anything else on the page: look at each
  accented vowel separately. A dotless-looking i with a mark above it is í or î or î́, never plain i.
  Three marks over a stressed a must be told apart. This is the hardest thing on the page, so look at every one:
    ä́   short and stressed: the two dots and the acute are fused into ONE ROUNDISH BLOB sitting close on the
        letter, about as wide as it is high, like a small ring or filled triangle (in this scan it resembles å).
    ấ   long and stressed: ONE SLENDER slanted stroke, clearly taller than it is wide, slightly heavier at its
        lower end (the circumflex is only a small hook on it).
    á   bare acute, short: a thin hairline. Uncommon; it stands mostly in á͜u and next to kh, gh, q, ḥ, ʿ.
  Both ä́ and ấ are very frequent: on an ordinary page a third to a half of the stressed a's are ä́. If your
  transcription of a page has hardly any ä́, you have misread the blobs as strokes: look again.
  The vocabulary is a check on your reading. Very frequent words with the SHORT vowel: här, käs, sär, bär, där,
  däst, shär, shäw, ägär, mägär, lägäł, dägäł, kärd, the negations nä- and mä- (nä́hât, mä́kä), the endings
  -ä́m, -ä́t, -ä́n of verbs (däkä́m, dädä́m) and -ä́kä, -ä́kân of nouns. Very frequent words with the LONG vowel:
  khấn, shấh, hất, dấ, nấ, mấł, cấw, cấk, sấł, kấr, nấw, the plural -ấn, the participle ending -ấwa.
  Where the print is clear it decides, not this list.
  The same holds for é / ế and ó / ố (the slender stroke is the long vowel); bare é occurs mainly in the verbal
  prefix bé-. A final î keeps its circumflex under the accent (kutî́, not kutí) and a dotted i with a circumflex
  stays î (hîc, zîn).
- A small tie (curved line) BELOW two vowels marks a diphthong: write U+035C between the two letters (a͜u, ä͜i, ä͜î).
- Tiny raised vowels printed above the line: write ᵃ ᵉ ⁱ ᵒ ᵘ.
- Consonants: b p t j c ḥ (h with dot below) kh d r z zh s sh gh f q k g l m n w h y; ł (l with a stroke or wave
  through its stem) and ñ (n with a tilde).
- ʿ (U+02BF) for the spiritus asper, printed like a raised opening single quote or reversed comma: ʿabbâs, qalʿä.
  ʾ (U+02BE) for the spiritus lenis, printed like an apostrophe.
- Punctuation as printed: . , ; : ? ! — and the German quotation marks „ and “ (write „ for the low opening mark
  and “ for the high closing mark). Hyphens inside words and at line ends are kept exactly as printed.
- Upper and lower case as printed (the Kurdish text is almost entirely lower case).

Output format: plain text, nothing before <page ...> and nothing after </page>
<page n="PRINTED PAGE NUMBER, or none">
... blocks in reading order ...
</page>

Blocks
<h>...</h>            one heading line (section title such as "B. Epische Gesänge.", a Roman numeral such as "II.",
                      a piece title such as "Dimdim."). One <h> per printed heading line.
<prose> ... </prose>  running prose: justified lines that fill the measure.
<verse> ... </verse>  verse: lines that each start a new verse at the left margin, with over-long verses continued
                      on indented lines.
<fn> ... </fn>        footnotes at the foot of the page (smaller type, below the main text, usually with a raised
                      number or asterisk). Keep them out of the main text. Leave the footnote mark in the main text
                      where it is printed, written as a raised digit (¹ ² ³) or *.
Do not output the running page number line (e.g. "— 13 —"), the signature line at the foot of a sheet (e.g.
"Mann, pers.-kurd. Samml. IV. 3. 1." with a sheet number), or the "Digitized by Google" stamp.

Inside <prose>, <verse> and <fn>
- One output line per printed line, in the same order, with the printed line breaks. Never join, split or reflow
  lines. A word hyphenated at the end of a line stays hyphenated there.
- If the printed line starts with a clear indent (first line of a prose paragraph, continuation line of a long
  verse), begin the output line with the sign ¶ and a space.
- The small numbers in the outer margin (5, 10, 15, ...) are Mann's line counter. When a line has one, put it at the
  very end of that output line in braces, e.g. {15}. A margin number that stands beside a heading goes inside the
  <h> element the same way. Verse or paragraph numbers printed as part of the text stay where they are printed.
- Anything you cannot read with confidence: do not guess. Write [?] in place of a single unreadable letter or
  diacritic-bearing vowel, and [...] in place of an unreadable word or longer stretch. A letter that is legible but
  whose diacritic is not: write the bare letter followed by [?].
- Text in Arabic script inside the page: write [arab].
- If the page is blank or has no Kurdish text, output <page n="..."></page> with only the headings, if any.
"""

PAGE_RE = re.compile(r"<page\b[^>]*>.*</page>", re.S)


def render(pdf_page, img_dir, bands, max_edge, max_scale):
    """Cut the page images with mann_render.py if they are missing; returns the list of PNG paths."""
    stem = img_dir / f"p{pdf_page:03d}_b{bands}_e{max_edge}"
    files = [Path(f"{stem}_{'abcdef'[i]}.png") for i in range(bands)]
    if not all(f.exists() for f in files):
        jp2 = SCAN / "jp2" / f"bub_gb_9tFjAAAAMAAJ_{pdf_page - 1:04d}.jp2"
        subprocess.run([sys.executable, "-I", str(RENDER), str(jp2), str(stem), "--bands", str(bands), "--max-edge",
                        str(max_edge), "--max-scale", str(max_scale)],
                       check=True, capture_output=True, cwd=str(img_dir))
    return files


def call(system_file, text, images, cwd):
    """One claude -p turn with the images inline. Returns (page block, result event, None) or (None, {error}, None)."""
    cmd = ["claude", "-p", "--model", MODEL, "--system-prompt-file", system_file, "--tools", "",
           "--strict-mcp-config", "--no-session-persistence", "--input-format", "stream-json",
           "--output-format", "stream-json", "--verbose"]
    content = [{"type": "image", "source": {"type": "base64", "media_type": "image/png",
                                            "data": base64.b64encode(f.read_bytes()).decode()}} for f in images]
    content.append({"type": "text", "text": text})
    stdin = json.dumps({"type": "user", "message": {"role": "user", "content": content}}) + "\n"
    err = ""
    for _ in range(2):
        try:
            r = subprocess.run(cmd, input=stdin, capture_output=True, text=True, timeout=1500, cwd=cwd)
            events = []
            for line in r.stdout.splitlines():
                try:
                    events.append(json.loads(line))
                except ValueError:
                    pass
            GUARD.update(events)
            res = [e for e in events if isinstance(e, dict) and e.get("type") == "result"]
            if not res:
                raise RuntimeError("no result event: " + (r.stdout[-200:] or r.stderr[-200:]))
            env = res[-1]
            if env.get("is_error"):
                raise RuntimeError(str(env.get("result"))[:300])
            m = PAGE_RE.search(env.get("result") or "")
            if not m:
                raise ValueError("no <page> block in answer: " + str(env.get("result"))[:200])
            return m.group(0), env, None
        except Exception as e:
            err = f"{type(e).__name__}: {e}"[:300]
            if LIMIT_RE.search(err):   # not "delimiter" (JSON errors)
                break
    return None, {"error": err}, None


def parse_pages(spec):
    out = []
    for part in spec.split(","):
        if "-" in part:
            a, b = part.split("-")
            out.extend(range(int(a), int(b) + 1))
        else:
            out.append(int(part))
    return out


def main():
    global MODEL
    ap = argparse.ArgumentParser()
    ap.add_argument("--pages", default="103-404", help="PDF pages, e.g. 103-404 or 104,115,150")
    ap.add_argument("--workers", type=int, default=3)
    ap.add_argument("--model", default=MODEL)
    ap.add_argument("--bands", type=int, default=2, help="number of overlapping horizontal bands the page is cut into")
    ap.add_argument("--max-edge", type=int, default=2400, help="longer edge of each band image, px")
    ap.add_argument("--max-scale", type=float, default=1.6, help="largest enlargement of the scan")
    ap.add_argument("--out", default=str(OUT))
    ap.add_argument("--img-dir", default=str(Path(tempfile.gettempdir()) / "mann_1906_png"))
    ap.add_argument("--max-5h", type=float, default=0.80, help="stop (or wait) at this share of the five-hour window")
    ap.add_argument("--max-week", type=float, default=0.90)
    ap.add_argument("--wait-reset", action="store_true", help="sleep until the five-hour window resets instead of stopping")
    a = ap.parse_args()
    MODEL = a.model
    a.workers = max(1, min(a.workers, 4))
    GUARD.max_5h, GUARD.max_week, GUARD.wait = a.max_5h, a.max_week, a.wait_reset
    GUARD.update_from_probe()
    print("usage at start:", GUARD.win, flush=True)

    img_dir = Path(a.img_dir)
    img_dir.mkdir(parents=True, exist_ok=True)
    sysf = img_dir / "system_prompt.txt"
    sysf.write_text(SYSTEM)
    out_f = Path(a.out)
    out_f.parent.mkdir(parents=True, exist_ok=True)
    done = {json.loads(l)["pdf_page"] for l in out_f.read_text().splitlines() if l.strip()} if out_f.exists() else set()
    todo = [p for p in parse_pages(a.pages) if p not in done]
    print(f"{len(done)} pages already done; OCR of {len(todo)} pages with {MODEL}, {a.bands} bands, max edge {a.max_edge}, "
          f"{a.workers} workers", flush=True)
    stop = threading.Event()   # set when the subscription limit is hit, so remaining calls are skipped

    def run(p):
        if stop.is_set() or not GUARD.check():
            return None
        images = render(p, img_dir, a.bands, a.max_edge, a.max_scale)
        what = (f"{len(images)} images, horizontal bands of the page from top to bottom (the first three or so "
                "lines of each band repeat the last lines of the band before it)" if len(images) > 1
                else "one image of the whole printed area")
        prompt = f"Transcribe this page. You have {what}. Answer with the <page> block only."
        t0 = time.time()
        text, env, n_read = call(str(sysf), prompt, images, str(img_dir))
        if text is None:   # failed call: record nothing, so a rerun retries the page
            if LIMIT_RE.search(env.get("error", "")):
                stop.set()
            print(f"page {p} failed:", env.get("error", ""), flush=True)
            return None
        u = env.get("usage") or {}
        return {"pdf_page": p, "book_page": p - OFFSET, "model": MODEL, "bands": a.bands, "max_edge": a.max_edge, "prompt": PROMPT_VERSION, "text": text,
                "cost": env.get("total_cost_usd") or 0, "num_turns": env.get("num_turns"),
                "input_tokens": u.get("input_tokens", 0), "output_tokens": u.get("output_tokens", 0),
                "cache_read": u.get("cache_read_input_tokens", 0),
                "cache_write": u.get("cache_creation_input_tokens", 0),
                "seconds": round(time.time() - t0, 1), "time": time.strftime("%Y-%m-%d %H:%M:%S"),
                "source": "archive.org bub_gb_9tFjAAAAMAAJ (JP2)"}

    n_ok = 0
    with ThreadPoolExecutor(a.workers) as ex, out_f.open("a") as f:
        for i, rec in enumerate(ex.map(run, todo), 1):
            if rec:
                f.write(json.dumps(rec, ensure_ascii=False) + "\n")
                f.flush()
                n_ok += 1
                h = GUARD.win.get("five_hour", {}).get("utilization")
                print(f"done {i}/{len(todo)} page {rec['pdf_page']} cost {rec['cost']:.3f} "
                      f"{rec['seconds']}s out {rec['output_tokens']} 5h {h}", flush=True)

    if stop.is_set():
        print("stopped early: usage limit reached; rerun later to continue")
    if GUARD.stop.is_set():
        print("stopped early by the usage guard:", GUARD.reason)
    recs = [json.loads(l) for l in out_f.read_text().splitlines() if l.strip()]
    print(f"wrote {n_ok} pages this run; file has {len(recs)} pages, cost {sum(r['cost'] for r in recs):.2f} USD; "
          f"usage now {GUARD.win}", flush=True)


if __name__ == "__main__":
    main()
