"""Run Tesseract on every text field of every document and score it.

    python -m ocr.run_ocr --source scan  [--limit N] [--types alb_id ...] [--out outputs/ocr_fields_scan.csv]
    python -m ocr.run_ocr --source photo
    python -m ocr.run_ocr --source template     # sanity check only (clean upper bound of the pipeline)

One row per (document, field). Fixed settings, identical for every source:
grayscale input, no thresholding, --psm 7 (single text line), the crop padding
and constant border set in ocr/rectify.py, language chosen per document type (LANG).
Rotated-text fields, single-character fields and the optional upscaling are
decided from the template box geometry only (see plan()).

Each field box is first moved to where its text sits on the rectified image
(ocr/align.py; switch off with OCR_ALIGN=0). The shift, correlation peak and
status of every field are written next to its score.
"""
import argparse
import csv
import os
import time
from multiprocessing import Pool
from pathlib import Path

os.environ.setdefault("OMP_THREAD_LIMIT", "1")  # one thread per worker; parallelism is across documents

import cv2  # noqa: E402
import pytesseract  # noqa: E402

from ocr.align import aligned_fields  # noqa: E402
from ocr.common import (  # noqa: E402
    DOC_TYPES, LANG, REPO_ROOT, TESSDATA_DIR, char_accuracy, normalize_text,
)
from ocr.rectify import crop_field, rectify  # noqa: E402

os.environ["TESSDATA_PREFIX"] = str(TESSDATA_DIR)

# Per-field decisions come from the template box GEOMETRY only (never from the
# ground-truth text or the image content), so they are identical for scans and
# photos. Thresholds and directions were calibrated on clean templates only.
ROTATE = {"cw": cv2.ROTATE_90_CLOCKWISE, "ccw": cv2.ROTATE_90_COUNTERCLOCKWISE}
ROTATED_ASPECT = 0.3   # w/h below this: text is rotated by 90 degrees
SINGLE_CHAR_ASPECT = 1.2  # w/h below this (and not rotated): single character -> --psm 10
# Direction that makes each rotated field upright (calibrated on templates).
ROT_DIR = {("rus_internalpassport", "number"): "ccw", ("est_id", "number3"): "cw", ("fin_id", "birth_date_22"): "ccw"}
MIN_H = int(os.environ.get("OCR_MIN_H", "0"))  # upscale crops so text height >= MIN_H px (0 = off)

FIELDS = ["doc_id", "source", "code", "field", "truth", "pred", "char_acc", "lang", "dx", "dy", "align_peak", "align_status"]


def plan(code, name, box):
    """(rotation or None, psm, scale) for one field, from its template box."""
    x, y, w, h = box
    aspect = w / h
    rot = ROTATE[ROT_DIR.get((code, name), "ccw")] if aspect < ROTATED_ASPECT else None
    psm = 10 if (rot is None and aspect < SINGLE_CHAR_ASPECT) else 7
    text_h = w if rot is not None else h
    scale = max(1.0, MIN_H / text_h) if MIN_H else 1.0
    return rot, psm, scale


def ocr_document(job):
    source, code, filename = job
    stem = Path(filename).stem
    doc_id = f"{code}_{stem}"
    rect = rectify(source, code, filename)
    rows = []
    for f in aligned_fields(source, code, filename, rect=rect):
        name, truth = f.name, f.truth
        rot, psm, scale = plan(code, name, f.template_box)  # decisions use the template geometry only
        crop = crop_field(rect, f.box)
        if rot is not None:
            crop = cv2.rotate(crop, rot)
        if scale > 1.0:
            crop = cv2.resize(crop, None, fx=scale, fy=scale, interpolation=cv2.INTER_CUBIC)
        pred = normalize_text(pytesseract.image_to_string(crop, lang=LANG[code], config=f"--psm {psm}"))
        rows.append([doc_id, source, code, name, truth, pred, round(char_accuracy(pred, truth), 4), LANG[code],
                     f.dx, f.dy, round(f.peak, 4), f.status])
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--source", required=True, choices=["template", "scan", "photo"])
    ap.add_argument("--types", nargs="*", default=DOC_TYPES)
    ap.add_argument("--limit", type=int, default=100, help="documents per type (default: all 100)")
    ap.add_argument("--first", type=int, default=0, help="start at this document index")
    ap.add_argument("--every", type=int, default=1, help="use every Nth document index (quick checks across all conditions)")
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--out", default=None)
    args = ap.parse_args()

    out = Path(args.out or REPO_ROOT / "outputs" / f"ocr_fields_{args.source}.csv")
    out.parent.mkdir(parents=True, exist_ok=True)
    jobs = [(args.source, c, f"{i:02d}.jpg") for c in args.types
            for i in range(args.first, args.first + args.limit) if i % args.every == 0]
    print(f"{args.source}: {len(jobs)} documents, {args.workers} workers, min-height={MIN_H or 'off'}")

    t0, n_fields = time.time(), 0
    with open(out, "w", newline="", encoding="utf-8") as f, Pool(args.workers) as pool:
        w = csv.writer(f)
        w.writerow(FIELDS)
        for k, rows in enumerate(pool.imap(ocr_document, jobs, chunksize=4), 1):
            w.writerows(rows)
            n_fields += len(rows)
            if k % 100 == 0:
                print(f"  {k}/{len(jobs)} docs, {n_fields} fields, {time.time() - t0:.0f}s", flush=True)
    print(f"Wrote {n_fields} field rows to {out} in {time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
