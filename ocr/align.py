"""Per-field box alignment on a rectified scan or photo.

Rectifying from the four document corners puts the card in the template frame,
but a bent or tilted card is not a flat plane, so the text can sit a few pixels
(sometimes more than a text height) away from the template's field box. Cropping
the template box then reads the wrong spot. This module moves each box to where
its text actually is before it is cropped.

How (one rule, identical for scans and photos):

  1. Template matching. The template's own pixels around a field box are searched
     for in a window around the same place on the rectified image
     (normalised cross-correlation, window radius SEARCH x min(box w, h)).
     The best peak gives the shift (dx, dy) of that field.
  2. Reliability. A shift is trusted when the peak is >= PEAK_MIN and it agrees,
     within a tolerance, with the median shift of the K nearest other trusted
     fields. Disagreement is what happens when the match locks onto a
     neighbouring text line.
  3. Borrowing. A field that is not trusted (glare, strong blur, no texture in
     its box) takes the distance-weighted average shift of its K nearest trusted
     fields, or no shift if there are none.

What this uses and what it does not: the template image is used to find where a
box belongs. It is never read as text and Tesseract never sees it; only the
photo's pixels are OCR'd, and the same procedure is applied to the clean scan,
so the scan-to-photo drop still measures only what the capture did. It does
need the template, so it is a measuring-instrument fix, not a deployable
reading pipeline. The shift, peak and status of every field are saved with the
OCR results.
"""
import os
from dataclasses import dataclass

import cv2
import numpy as np

from ocr.common import get_text_fields
from ocr.rectify import rectify

ENABLED = os.environ.get("OCR_ALIGN", "1") != "0"
SEARCH = float(os.environ.get("OCR_ALIGN_SEARCH", "1.5"))   # search radius, in box heights (min(w, h))
PEAK_MIN = float(os.environ.get("OCR_ALIGN_PEAK", "0.5"))   # lowest correlation peak that is trusted
TOL = float(os.environ.get("OCR_ALIGN_TOL", "1.0"))         # allowed disagreement with neighbours, in box heights
TOL_MIN_PX = 6                                              # ... but never tighter than this
K = 4                                                       # neighbours used to check and to borrow


@dataclass
class Field:
    name: str
    truth: str
    box: tuple          # aligned (x, y, w, h) in the template frame
    template_box: tuple
    dx: int
    dy: int
    peak: float
    status: str         # matched | borrowed | none | template


def _match(tpl, img, box):
    """(dx, dy, peak) of the best match of the template content around `box` inside `img`."""
    x, y, w, h = box
    s = max(8, min(w, h))
    p, S = s // 2, int(SEARCH * s)
    M = p + S + 5
    t = cv2.copyMakeBorder(tpl, M, M, M, M, cv2.BORDER_REPLICATE)
    ref = t[y + M - p:y + M + h + p, x + M - p:x + M + w + p]
    if ref.std() < 1.0:                      # flat box: nothing to lock onto
        return 0, 0, 0.0
    g = cv2.copyMakeBorder(img, M, M, M, M, cv2.BORDER_REPLICATE)
    win = g[y + M - p - S:y + M + h + p + S, x + M - p - S:x + M + w + p + S]
    res = cv2.matchTemplate(win, ref, cv2.TM_CCOEFF_NORMED)
    _, peak, _, loc = cv2.minMaxLoc(res)
    if not np.isfinite(peak):
        return 0, 0, 0.0
    return loc[0] - S, loc[1] - S, float(peak)


def solve_shifts(boxes, raw, peak_min=PEAK_MIN, tol=TOL, k=K):
    """Turn raw per-field matches into final shifts.

    boxes: list of (x, y, w, h); raw: list of (dx, dy, peak).
    Returns (shifts (n, 2) int array, status list).
    """
    n = len(boxes)
    centre = np.array([[x + w / 2, y + h / 2] for x, y, w, h in boxes], float)
    size = np.array([max(8, min(w, h)) for _, _, w, h in boxes], float)
    d = np.array([[r[0], r[1]] for r in raw], float)
    trusted = np.array([r[2] >= peak_min for r in raw])

    def nearest(i, pool):
        others = [j for j in np.flatnonzero(pool) if j != i]
        others.sort(key=lambda j: np.hypot(*(centre[j] - centre[i])))
        return others[:k]

    base = trusted.copy()
    if base.sum() >= 3:
        for i in np.flatnonzero(base):
            near = nearest(i, base)
            med = np.median(d[near], axis=0)
            if np.abs(d[i] - med).max() > max(tol * size[i], TOL_MIN_PX):
                trusted[i] = False

    out = np.zeros((n, 2))
    status = []
    for i in range(n):
        if trusted[i]:
            out[i] = d[i]
            status.append("matched")
            continue
        near = nearest(i, trusted)
        if near:
            wgt = np.array([1 / (np.hypot(*(centre[j] - centre[i])) + 1.0) for j in near])
            out[i] = (d[near] * wgt[:, None]).sum(axis=0) / wgt.sum()
            status.append("borrowed")
        else:
            status.append("none")
    return np.rint(out).astype(int), status


def aligned_fields(source: str, code: str, filename: str, rect=None, template=None) -> list:
    """Text fields of one document with aligned boxes. `rect` is the rectified image of `source`."""
    fields = get_text_fields(code, filename)
    if source == "template" or not ENABLED:
        return [Field(n, t, b, b, 0, 0, 1.0 if source == "template" else float("nan"),
                      "template" if source == "template" else "off") for n, b, t in fields]
    if rect is None:
        rect = rectify(source, code, filename)
    if template is None:
        template = rectify("template", code, filename)
    boxes = [b for _, b, _ in fields]
    raw = [_match(template, rect, b) for b in boxes]
    shifts, status = solve_shifts(boxes, raw)
    out = []
    for (n, b, t), (dx, dy), r, st in zip(fields, shifts, raw, status):
        x, y, w, h = b
        out.append(Field(n, t, (x + int(dx), y + int(dy), w, h), b, int(dx), int(dy), r[2], st))
    return out
