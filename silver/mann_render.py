"""Cut one scanned page of Mann (1906) into two overlapping half-page PNGs for OCR.

Run with -I (the JP2 is an untrusted download):
  python -I silver/mann_render.py <page.jp2> <out_stem> [--bands 2] [--max-edge 1560] [--max-scale 1.6]
Writes <out_stem>_a.png, <out_stem>_b.png (top and bottom half of the printed area, overlapping by about three
text lines), enlarged so that the longer edge is at most --max-edge pixels. Prints the crop boxes as JSON.

The archive.org JP2 files are 8-bit grey, about 1519 x 2500 px; they keep the accents that the bitonal PDF layer
loses. The printed area is found from the ink: rows and columns with dark pixels, ignoring the "Digitized by
Google" stamp at the foot of the page.
"""
import argparse, json, sys
import numpy as np
from PIL import Image

OVERLAP = 170      # px in the scan, a little over three text lines (line pitch about 50 px)
STAMP_Y = 2300     # rows below this hold only the Google stamp


def ink_box(im):
    """Bounding box of the printed area, margin line numbers included; isolated specks are ignored."""
    a = np.asarray(im) < 110
    h, w = a.shape
    a = a.copy()
    a[:60], a[min(h, STAMP_Y):] = False, False
    a[:, :12], a[:, w - 12:] = False, False
    rows = np.flatnonzero(a.sum(axis=1) >= 6)
    if rows.size == 0:
        return 0, 0, w, h
    top, bottom = max(0, rows[0] - 25), min(h, rows[-1] + 25)
    # a column counts when it has ink in at least 4 rows; a run of such columns must be 6 px wide to count
    cols = a[top:bottom].sum(axis=0) >= 4
    xs = [x for x in range(w - 6) if cols[x:x + 6].all()]
    left, right = (max(0, xs[0] - 25), min(w, xs[-1] + 31)) if xs else (0, w)
    return int(left), int(top), int(right), int(bottom)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("jp2")
    ap.add_argument("out_stem")
    ap.add_argument("--bands", type=int, default=2)
    ap.add_argument("--max-edge", type=int, default=1560)
    ap.add_argument("--max-scale", type=float, default=1.6)
    a = ap.parse_args()
    im = Image.open(a.jp2).convert("L")
    left, top, right, bottom = ink_box(im)
    height = bottom - top
    step = (height - OVERLAP) / a.bands
    boxes = []
    for i in range(a.bands):
        y0 = int(top + i * step)
        y1 = int(min(bottom, y0 + step + OVERLAP))
        crop = im.crop((left, y0, right, y1))
        scale = min(a.max_scale, a.max_edge / max(crop.size))
        if abs(scale - 1) > 0.02:
            crop = crop.resize((round(crop.width * scale), round(crop.height * scale)), Image.LANCZOS)
        name = f"{a.out_stem}_{'abcdef'[i]}.png"
        crop.save(name, optimize=True)
        boxes.append({"file": name, "box": [left, y0, right, y1], "size": crop.size})
    json.dump(boxes, sys.stdout)


if __name__ == "__main__":
    main()
