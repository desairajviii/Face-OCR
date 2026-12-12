"""Shared constants and helpers for the OCR branch (Naman).

Everything that depends on the dataset layout lives here so rectify.py and
run_ocr.py stay small. Layout (verified against the real files, see README.md):

    <DATA_ROOT>/{templates,scan_upright,photo}/images/<CODE>/NN.jpg
    <DATA_ROOT>/{templates,scan_upright,photo}/annotations/<CODE>.json   (VIA format)

templates: one rect per text field with a ground-truth `value` (canonical frame).
scan_upright / photo: only a `face` rect and a 4-point `doc_quad` polygon.
"""
import json
import os
from functools import lru_cache
from pathlib import Path

import numpy as np
from PIL import Image, ImageOps

REPO_ROOT = Path(__file__).resolve().parent.parent
DATA_ROOT = Path(os.environ.get("DATA_ROOT", REPO_ROOT / "data" / "raw"))
TESSDATA_DIR = Path(os.environ.get("TESSDATA_PREFIX", REPO_ROOT / "data" / "tessdata"))

DOC_TYPES = [
    "alb_id", "aze_passport", "esp_id", "est_id", "fin_id",
    "grc_passport", "lva_passport", "rus_internalpassport",
    "srb_passport", "svk_id",
]

# Tesseract language(s) per document type. Chosen from the script analysis of the
# ground-truth values (Cyrillic only in rus_internalpassport, Greek+Latin in
# grc_passport, Latin with national diacritics elsewhere). The same setting is
# used for scans and photos so the comparison stays fair.
LANG = {
    "alb_id": "sqi",
    "aze_passport": "aze+eng",
    "esp_id": "spa",
    "est_id": "est",
    "fin_id": "fin",
    "grc_passport": "ell+eng",
    "lva_passport": "lav",
    "rus_internalpassport": "rus",
    "srb_passport": "srp_latn",
    "svk_id": "slk",
}

# Regions that are not text fields.
NON_TEXT_FIELDS = {"face", "photo", "signature", "doc_quad"}

SOURCE_DIR = {"template": "templates", "scan": "scan_upright", "photo": "photo"}


@lru_cache(maxsize=None)
def load_annotations(source: str, code: str) -> dict:
    """Return {filename: entry} for one document type (parsed once per process)."""
    path = DATA_ROOT / SOURCE_DIR[source] / "annotations" / f"{code}.json"
    with open(path, encoding="utf-8") as f:
        data = json.load(f)
    return {e["filename"]: e for e in data["_via_img_metadata"].values()}


def image_path(source: str, code: str, filename: str) -> Path:
    return DATA_ROOT / SOURCE_DIR[source] / "images" / code / filename


def load_image_gray(path: Path) -> np.ndarray:
    """Load as an 8-bit grayscale array, applying the EXIF orientation.

    The photo annotations are expressed in the EXIF-rotated frame (500 of the
    1000 photos carry orientation=6), so the rotation must be applied before any
    annotation coordinate is used.
    """
    img = ImageOps.exif_transpose(Image.open(path)).convert("L")
    return np.asarray(img)


def get_quad(source: str, code: str, filename: str) -> np.ndarray:
    """doc_quad as a float32 (4, 2) array in annotation order (TL, TR, BR, BL)."""
    entry = load_annotations(source, code)[filename]
    for r in entry["regions"]:
        if r["region_attributes"].get("field_name") == "doc_quad":
            s = r["shape_attributes"]
            return np.array(list(zip(s["all_points_x"], s["all_points_y"])), dtype=np.float32)
    raise KeyError(f"no doc_quad for {source}/{code}/{filename}")


def get_text_fields(code: str, filename: str):
    """Text fields of a template: list of (field_name, (x, y, w, h), ground_truth).

    Fields with an empty value, and non-text regions, are skipped. Duplicate
    field names inside one document are kept (each region is scored on its own).
    """
    entry = load_annotations("template", code)[filename]
    fields = []
    for r in entry["regions"]:
        ra = r["region_attributes"]
        name = ra.get("field_name")
        value = normalize_text(ra.get("value", ""))
        s = r["shape_attributes"]
        if name in NON_TEXT_FIELDS or not value or s.get("name") != "rect":
            continue
        fields.append((name, (s["x"], s["y"], s["width"], s["height"]), value))
    return fields


def normalize_text(s: str) -> str:
    """Collapse whitespace. Case and diacritics are kept (exact-character scoring)."""
    return " ".join(str(s).split())


def edit_distance(a: str, b: str) -> int:
    """Levenshtein distance (insert/delete/substitute, unit cost)."""
    if a == b:
        return 0
    if not a:
        return len(b)
    if not b:
        return len(a)
    prev = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        cur = [i]
        for j, cb in enumerate(b, 1):
            cur.append(min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (ca != cb)))
        prev = cur
    return prev[-1]


def char_accuracy(pred: str, truth: str) -> float:
    """1 - edit_distance / len(truth), clipped to [0, 1]. `truth` must be non-empty."""
    return max(0.0, min(1.0, 1.0 - edit_distance(pred, truth) / len(truth)))
