"""Measure image damage on the face region and on every text field of each photo.

    python -m src.analysis.quality [--workers 8]

Each photo and the clean scan of the same document are rectified onto the
template frame, so the template's face box and field boxes point at the same
content in both. Every measure is "photo relative to its own scan", which removes
differences that come from the card's design (white background, amount of text).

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

from ocr.common import DOC_TYPES, REPO_ROOT, get_quad, get_text_fields, load_annotations
from ocr.rectify import rectify
from src.analysis.outcomes import OUT_DIR

GLARE_LEVEL = 235  # chosen from pixel distributions only, see NOTES.md
MEASURES = ["glare", "bright", "contrast", "sharp"]


def template_face_box(code, filename):
    for r in load_annotations("template", code)[filename]["regions"]:
        if r["region_attributes"].get("field_name") == "face":
            s = r["shape_attributes"]
            return s["x"], s["y"], s["width"], s["height"]
    raise KeyError(f"no face box in template {code}/{filename}")


def region_stats(img, box):
    x, y, w, h = box
    g = img[max(0, y):y + h, max(0, x):x + w]
    assert g.size, f"empty region {box}"
    return (g >= GLARE_LEVEL).mean(), g.mean(), g.std(), cv2.Laplacian(g, cv2.CV_64F).var()


def damage(photo, scan, box):
    p, s = region_stats(photo, box), region_stats(scan, box)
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
    for name, box, _ in get_text_fields(code, filename):
        fields.append({"doc_id": doc_id, "field": name, **damage(photo, scan, box)})
    row = {"doc_id": doc_id}
    row.update({f"face_{k}": v for k, v in damage(photo, scan, template_face_box(code, filename)).items()})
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
