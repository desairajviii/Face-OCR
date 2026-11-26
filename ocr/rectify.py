"""Rectification and field cropping.

A scan or photo is warped onto the canonical template frame with a perspective
transform computed from its `doc_quad`; the template's own field boxes can then
be used directly as crop windows.
"""
import cv2
import numpy as np

from ocr.common import get_quad, image_path, load_image_gray, get_text_fields
from PIL import Image

import os

# Calibrated on clean templates only (first 5 documents per type; grid pad in {0,3,6} x border in {10,20,30}).
CROP_BORDER = int(os.environ.get("OCR_BORDER", "20"))  # constant-colour border around every crop
CROP_PAD = int(os.environ.get("OCR_PAD", "3"))  # real-image context added around the annotated box


def template_size(code: str, filename: str):
    """(width, height) of the template image = the canonical frame."""
    with Image.open(image_path("template", code, filename)) as im:
        return im.size


def rectify(source: str, code: str, filename: str, out_size=None) -> np.ndarray:
    """Return the grayscale document warped to the template frame.

    source: 'template' (returned as is), 'scan' or 'photo'.
    """
    gray = load_image_gray(image_path(source, code, filename))
    if source == "template":
        return gray
    w, h = out_size or template_size(code, filename)
    dst = np.array([[0, 0], [w - 1, 0], [w - 1, h - 1], [0, h - 1]], dtype=np.float32)
    src = get_quad(source, code, filename)
    M = cv2.getPerspectiveTransform(src, dst)
    return cv2.warpPerspective(gray, M, (w, h), flags=cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE)


def crop_field(rectified: np.ndarray, box) -> np.ndarray:
    """Crop one field box (template frame) and surround it with a constant border.

    CROP_PAD px of real image context are included around the annotated box, then
    CROP_BORDER px of a constant colour (the crop's median grey level, i.e. the
    background) are added so glyphs that touch the box edge are not clipped.
    Replicated borders were rejected: they smear edge glyphs into streaks.
    """
    x, y, w, h = box
    H, W = rectified.shape[:2]
    x0, y0 = max(0, x - CROP_PAD), max(0, y - CROP_PAD)
    x1, y1 = min(W, x + w + CROP_PAD), min(H, y + h + CROP_PAD)
    crop = rectified[y0:y1, x0:x1]
    bg = int(np.median(crop))
    return cv2.copyMakeBorder(crop, CROP_BORDER, CROP_BORDER, CROP_BORDER, CROP_BORDER, cv2.BORDER_CONSTANT, value=bg)


def rectify_and_crop(source: str, code: str, filename: str):
    """Yield (field_name, ground_truth, crop) for every text field of one document."""
    fields = get_text_fields(code, filename)
    rect = rectify(source, code, filename)
    return [(name, truth, crop_field(rect, box)) for name, box, truth in fields]
