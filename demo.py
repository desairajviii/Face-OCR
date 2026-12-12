"""Demo: run both pipelines on a few phone photos of ID documents.

For each photo it prints
  - face retrieval: the nearest of the 1,000 template faces (top-1 hit or miss),
  - text-field OCR: what Tesseract reads in each field vs. the ground truth,
and saves a picture with the face box and every field box (green = read
correctly, red = misread) to outputs/demo/.

Usage (from the repo root, inside the virtualenv):
    python demo.py                      # the three bundled demo photos
    python demo.py --data data/raw srb_passport_05 alb_id_42   # any photo, with the full dataset

Nothing is trained; the face model downloads its pretrained VGGFace2 weights
on first use, and the needed Tesseract language models are downloaded too.
"""
import argparse
import os
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parent
DEMO_DOCS = ["aze_passport_69", "srb_passport_69", "aze_passport_87"]

ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
ap.add_argument("docs", nargs="*", default=DEMO_DOCS, help="document ids such as aze_passport_69")
ap.add_argument("--data", default=str(REPO / "demo" / "data"),
                help="dataset root with templates/ and photo/ (default: the bundled demo data)")
args = ap.parse_args()
os.environ["DATA_ROOT"] = str(Path(args.data).resolve())  # must be set before the pipeline modules load

import cv2  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import torch  # noqa: E402
from PIL import Image, ImageOps  # noqa: E402

from ocr.common import LANG, image_path, load_annotations  # noqa: E402
from ocr.get_tessdata import ensure  # noqa: E402
from ocr.rectify import homography, template_size  # noqa: E402
from ocr.run_ocr import ocr_document  # noqa: E402
from src.analysis.conditions import get_condition  # noqa: E402
from src.face.retrieve import embed_face_from_box, load_face_box  # noqa: E402

OUT = REPO / "outputs" / "demo"
GOOD = 0.8  # a field counts as read correctly at >= 80% character accuracy (display only)


def face_retrieval(code, fn, gallery_ids, gallery):
    ann = Path(os.environ["DATA_ROOT"]) / "photo" / "annotations" / f"{code}.json"
    box = load_face_box(str(ann), fn)
    q = embed_face_from_box(str(image_path("photo", code, fn)), box)
    sims = torch.nn.functional.cosine_similarity(q.unsqueeze(0), gallery).numpy()
    order = np.argsort(-sims)
    return gallery_ids[order[0]], float(sims[order[0]]), order, sims


def picture(code, fn, rows, doc_id):
    img = np.array(ImageOps.exif_transpose(Image.open(image_path("photo", code, fn))).convert("RGB"))
    w, h = template_size(code, fn)
    rect = cv2.warpPerspective(img, homography("photo", code, fn, (w, h)), (w, h), flags=cv2.INTER_AREA)
    lw = max(3, w // 300)
    for r in rows:
        x, y, bw, bh = r["box"]
        cv2.rectangle(rect, (x, y), (x + bw, y + bh), (30, 160, 60) if r["acc"] >= GOOD else (210, 40, 40), lw)
    entry = load_annotations("photo", code)[fn]
    face = next(g["shape_attributes"] for g in entry["regions"] if g["region_attributes"].get("field_name") == "face")
    pts = np.array([[face["x"], face["y"]], [face["x"] + face["width"], face["y"]],
                    [face["x"] + face["width"], face["y"] + face["height"]], [face["x"], face["y"] + face["height"]]],
                   dtype=np.float32)
    fx = cv2.perspectiveTransform(pts[None], homography("photo", code, fn, (w, h)))[0].astype(int)
    cv2.polylines(rect, [fx], True, (31, 95, 168), 2 * lw)
    OUT.mkdir(parents=True, exist_ok=True)
    path = OUT / f"{doc_id}.jpg"
    Image.fromarray(rect).save(path, quality=90)
    return path


def main():
    g = np.load(REPO / "demo" / "gallery_vggface2.npz")
    gallery_ids, gallery = g["ids"], torch.from_numpy(g["emb"])
    ensure(sorted({lang for d in args.docs for lang in LANG[d.rsplit("_", 1)[0]].split("+")}))
    recorded_face = pd.read_csv(REPO / "results" / "face_results.csv").set_index("doc_id")
    recorded_ocr = pd.read_csv(REPO / "results" / "ocr_results.csv").set_index("doc_id")

    for doc_id in args.docs:
        code, num = doc_id.rsplit("_", 1)
        fn = f"{num}.jpg"
        print(f"\n=== {doc_id}  (capture condition: {get_condition(int(num))}) ===")

        best, sim, order, sims = face_retrieval(code, fn, gallery_ids, gallery)
        rank = int(np.flatnonzero(gallery_ids[order] == doc_id)[0]) + 1
        verdict = "HIT" if best == doc_id else "MISS"
        print(f"Face retrieval: {verdict}. Nearest template {best} (cosine {sim:.3f}); "
              f"own template ranked {rank} of {len(gallery_ids)} (cosine {sims[gallery_ids == doc_id][0]:.3f})")

        fields = ocr_document(("photo", code, fn))
        from ocr.align import aligned_fields  # boxes for the picture, same alignment as the OCR run
        from ocr.rectify import rectify
        boxes = [f.box for f in aligned_fields("photo", code, fn, rect=rectify("photo", code, fn))]
        rows = [{"field": r[3], "truth": r[4], "pred": r[5], "acc": r[6], "box": b} for r, b in zip(fields, boxes)]
        acc = float(np.mean([r["acc"] for r in rows]))
        print(f"OCR: {len(rows)} fields, mean character accuracy {acc:.3f}")
        for r in rows:
            mark = "ok " if r["acc"] >= GOOD else "BAD"
            print(f"  {mark} {r['field'][:22]:22s} truth: {r['truth'][:34]:34s} read: {r['pred'][:34]}")

        if doc_id in recorded_ocr.index:
            rec = recorded_ocr.loc[doc_id]
            print(f"Recorded run: photo OCR {rec.ocr_char_acc:.3f}, clean scan {rec.ocr_clean_acc:.3f}, "
                  f"drop {rec.ocr_drop:+.3f}; face {'HIT' if recorded_face.loc[doc_id].face_top1_hit else 'MISS'}")
        print("Picture:", picture(code, fn, rows, doc_id).relative_to(REPO))


if __name__ == "__main__":
    sys.exit(main())
