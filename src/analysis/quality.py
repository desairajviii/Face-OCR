"""Measure image damage on the face region and on every text field of each photo.

    python -m src.analysis.quality [--workers 8]

Each photo and the clean scan of the same document are rectified onto the
template frame. Text fields are measured inside each image's own aligned box
(ocr/align.py, the same boxes the OCR reads); the face is measured inside each
image's own annotated face box carried into the template frame. Every measure is
"photo relative to its own scan", which removes differences that come from the
card's design (white background, amount of text).

  glare     share of pixels >= GLARE_LEVEL, minus the same share on the scan
  bright    mean grey level, photo minus scan
  contrast  log ratio (photo / scan) of the grey-level standard deviation
  sharp     log ratio (photo / scan) of the variance of the Laplacian

Writes outputs/quality_fields.csv (one row per text field, same order as the OCR
field files) and results/analysis/quality_photo.csv (one row per photo).
"""
import argparse
from multiprocessing import Pool

import cv2
import numpy as np
import pandas as pd

from ocr.align import aligned_fields
from ocr.common import DOC_TYPES, REPO_ROOT, get_quad, load_annotations
from ocr.rectify import homography, rectify
from src.analysis.outcomes import OUT_DIR

GLARE_LEVEL = 235  # chosen from pixel distributions only, see README.md
MEASURES = ["glare", "bright", "contrast", "sharp"]


def own_face_box(source, code, filename):
    """The face box annotated on a scan or photo, carried into the template frame as (x, y, w, h)."""
    for r in load_annotations(source, code)[filename]["regions"]:
        if r["region_attributes"].get("field_name") == "face":
            sh = r["shape_attributes"]
            x, y, w, h = sh["x"], sh["y"], sh["width"], sh["height"]
            pts = np.array([[[x, y], [x + w, y], [x + w, y + h], [x, y + h]]], np.float32)
            q = cv2.perspectiveTransform(pts, homography(source, code, filename))[0]
            x0, y0 = np.floor(q.min(axis=0)).astype(int)
            x1, y1 = np.ceil(q.max(axis=0)).astype(int)
            return int(x0), int(y0), int(x1 - x0), int(y1 - y0)
    raise KeyError(f"no face box in {source} {code}/{filename}")


def region_stats(img, box):
    x, y, w, h = box
    g = img[max(0, y):y + h, max(0, x):x + w]
    assert g.size, f"empty region {box}"
    return (g >= GLARE_LEVEL).mean(), g.mean(), g.std(), cv2.Laplacian(g, cv2.CV_64F).var()


def damage(photo, scan, photo_box, scan_box=None):
    p, s = region_stats(photo, photo_box), region_stats(scan, scan_box or photo_box)
    return {"glare": p[0] - s[0], "bright": p[1] - s[1],
            "contrast": np.log((p[2] + 1) / (s[2] + 1)), "sharp": np.log((p[3] + 1) / (s[3] + 1))}


def geometry(code, filename):
    """Card size in the photo (pixels) and tilt (largest corner angle deviation from 90 degrees)."""
    q = get_quad("photo", code, filename).astype(float)
    area = 0.5 * abs(np.dot(q[:, 0], np.roll(q[:, 1], -1)) - np.dot(q[:, 1], np.roll(q[:, 0], -1)))
    angles = []
    for i in range(4):
        a, b = q[i - 1] - q[i], q[(i + 1) % 4] - q[i]
        cos = np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b))
        angles.append(np.degrees(np.arccos(np.clip(cos, -1, 1))))
    return {"card_px": float(np.sqrt(area)), "tilt": float(max(abs(a - 90) for a in angles))}


def measure_document(job):
    code, number = job
    filename, doc_id = f"{number:02d}.jpg", f"{code}_{number:02d}"
    cv2.setNumThreads(1)
    photo, scan = rectify("photo", code, filename), rectify("scan", code, filename)
    fields = []
    for fp, fs in zip(aligned_fields("photo", code, filename, rect=photo), aligned_fields("scan", code, filename, rect=scan)):
        assert fp.name == fs.name and fp.template_box == fs.template_box
        fields.append({"doc_id": doc_id, "field": fp.name, **damage(photo, scan, fp.box, fs.box)})
    row = {"doc_id": doc_id}
    face = damage(photo, scan, own_face_box("photo", code, filename), own_face_box("scan", code, filename))
    row.update({f"face_{k}": v for k, v in face.items()})
    row.update({f"text_{k}": float(np.mean([f[k] for f in fields])) for k in MEASURES})
    row.update(geometry(code, filename))
    return row, fields


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=8)
    args = ap.parse_args()
    jobs = [(code, n) for code in DOC_TYPES for n in range(100)]
    with Pool(args.workers) as pool:
        results = pool.map(measure_document, jobs, chunksize=4)
    photos = pd.DataFrame([r for r, _ in results]).sort_values("doc_id")
    fields = pd.DataFrame([f for _, fs in results for f in fs])
    assert len(photos) == 1000 and photos.notna().all().all() and fields.notna().all().all()
    (REPO_ROOT / "outputs").mkdir(exist_ok=True)
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    fields.to_csv(REPO_ROOT / "outputs" / "quality_fields.csv", index=False)
    photos.round(5).to_csv(OUT_DIR / "quality_photo.csv", index=False)
    print(f"{len(photos)} photos, {len(fields)} text fields measured")


if __name__ == "__main__":
    main()
