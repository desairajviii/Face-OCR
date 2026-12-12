"""Synthetic check of ocr/align.py: known smooth bending + degradations, no outcome data involved.

    PYTHONPATH=. python -m ocr.align_benchmark --amps 12 20 --docs 3

This is how the alignment tolerance and peak threshold were chosen (see README.md).
Needs the template images. "no align" and "aligned" are the share of fields whose
box is within 0.25 box heights of the true position without and with alignment.
"""
import argparse

import cv2
import numpy as np

import ocr.align as A
from ocr.common import DOC_TYPES, get_text_fields
from ocr.rectify import rectify

SCENARIOS = {
    "clean": dict(blur=0, contrast=1.0, noise=0, glare=False),
    "blur2": dict(blur=2.0, contrast=1.0, noise=0, glare=False),
    "blur4": dict(blur=4.0, contrast=1.0, noise=0, glare=False),
    "lowcontrast": dict(blur=1.0, contrast=0.3, noise=6, glare=False),
    "dark+noise": dict(blur=1.5, contrast=0.5, noise=12, glare=False),
    "glare": dict(blur=1.0, contrast=1.0, noise=0, glare=True),
}


def smooth_field(h, w, amp, rng):
    """Low-frequency random displacement (pixels) as an (h, w) array."""
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    f = np.zeros((h, w), np.float32)
    for _ in range(3):
        fx, fy = rng.uniform(0.3, 1.5) / w, rng.uniform(0.3, 1.5) / h
        f += rng.uniform(-1, 1) * np.sin(2 * np.pi * (fx * xx + fy * yy) + rng.uniform(0, 6.28))
    return amp * f / 1.7


def make(tpl, rng, amp, cfg):
    h, w = tpl.shape
    u, v = smooth_field(h, w, amp, rng), smooth_field(h, w, amp, rng)
    xx, yy = np.meshgrid(np.arange(w, dtype=np.float32), np.arange(h, dtype=np.float32))
    img = cv2.remap(tpl, xx + u, yy + v, cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE).astype(np.float32)
    if cfg["blur"]:
        img = cv2.GaussianBlur(img, (0, 0), cfg["blur"])
    img = 128 + (img - 128) * cfg["contrast"] + rng.normal(0, cfg["noise"], img.shape) if cfg["noise"] else 128 + (img - 128) * cfg["contrast"]
    if cfg["glare"]:
        cx, cy, r = rng.uniform(0.2, 0.8) * w, rng.uniform(0.2, 0.8) * h, rng.uniform(0.15, 0.3) * w
        g = np.exp(-(((xx - cx) ** 2 + (yy - cy) ** 2) / (2 * (r / 2) ** 2)))
        img = img + 255 * g
    return np.clip(img, 0, 255).astype(np.uint8), u, v


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--peak", type=float, default=A.PEAK_MIN)
    ap.add_argument("--tol", type=float, default=A.TOL)
    ap.add_argument("--k", type=int, default=A.K)
    ap.add_argument("--amps", type=float, nargs="*", default=[3, 6, 12])
    ap.add_argument("--docs", type=int, default=4)
    args = ap.parse_args()
    rng = np.random.default_rng(1)
    print(f"peak>={args.peak} tol={args.tol} k={args.k}; error = max(|dx|,|dy|) off the true shift, as a share of box height\n")
    print(f"{'scenario':12s} {'bend px':>7s} | {'no align':>9s} {'aligned':>8s} | {'err<=0.25':>9s} {'err<=0.5':>8s}  {'matched%':>8s}")
    for scen, cfg in SCENARIOS.items():
        for amp in args.amps:
            base_err, new_err, stat = [], [], []
            for code in DOC_TYPES:
                for n in range(args.docs):
                    fn = f"{n * 7:02d}.jpg"
                    tpl = rectify("template", code, fn)
                    img, u, v = make(tpl, rng, amp, cfg)
                    fields = get_text_fields(code, fn)
                    boxes = [b for _, b, _ in fields]
                    raw = [A._match(tpl, img, b) for b in boxes]
                    sh, st = A.solve_shifts(boxes, raw, args.peak, args.tol, args.k)
                    for (x, y, w, h), (dx, dy), s in zip(boxes, sh, st):
                        cx, cy = int(x + w / 2), int(y + h / 2)
                        cx, cy = min(max(cx, 0), tpl.shape[1] - 1), min(max(cy, 0), tpl.shape[0] - 1)
                        # content at template point q appears at q - displacement, so the true shift is -(u, v)
                        tx, ty = -u[cy, cx], -v[cy, cx]
                        size = max(8, min(w, h))
                        base_err.append(max(abs(tx), abs(ty)) / size)
                        new_err.append(max(abs(dx - tx), abs(dy - ty)) / size)
                        stat.append(s == "matched")
            b, a = np.array(base_err), np.array(new_err)
            print(f"{scen:12s} {amp:7.0f} | {np.mean(b <= 0.25):9.2f} {np.mean(a <= 0.25):8.2f} | {np.mean(a <= 0.25):9.2f} {np.mean(a <= 0.5):8.2f}  {100 * np.mean(stat):7.0f}%")


if __name__ == "__main__":
    main()
