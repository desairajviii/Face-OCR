"""Rebuild the demo bundle from a full MIDV-2020 copy (not needed to run the demo).

Copies three phone photos, their templates and the matching annotation entries
into demo/data/ (same layout as the dataset), and stores the face embedding of
all 1,000 templates in demo/gallery_vggface2.npz so the demo can retrieve
against the full gallery without the dataset.

Run from the repo root:  python -m demo.make_bundle
"""
import json
import shutil

import numpy as np

from ocr.common import DATA_ROOT, REPO_ROOT, SOURCE_DIR

DEMO = REPO_ROOT / "demo"
DOCS = ["aze_passport_69", "srb_passport_69", "aze_passport_87"]


def copy_docs():
    for source in ("photo", "template"):
        sub = SOURCE_DIR[source]
        wanted = {}
        for doc in DOCS:
            code, num = doc.rsplit("_", 1)
            wanted.setdefault(code, []).append(f"{num}.jpg")
        for code, files in wanted.items():
            dst = DEMO / "data" / sub / "images" / code
            dst.mkdir(parents=True, exist_ok=True)
            for fn in files:
                shutil.copy2(DATA_ROOT / sub / "images" / code / fn, dst / fn)
            with open(DATA_ROOT / sub / "annotations" / f"{code}.json", encoding="utf-8") as f:
                meta = json.load(f)["_via_img_metadata"]
            keep = {k: v for k, v in meta.items() if v["filename"] in files}
            out = DEMO / "data" / sub / "annotations" / f"{code}.json"
            out.parent.mkdir(parents=True, exist_ok=True)
            with open(out, "w", encoding="utf-8") as f:
                json.dump({"_via_img_metadata": keep}, f, ensure_ascii=False, indent=1)


def gallery():
    from src.face.retrieve import build_gallery  # the face pipeline's own gallery code
    g = build_gallery(str(DATA_ROOT / "templates"))
    ids = sorted(g)
    emb = np.stack([g[i].numpy() for i in ids]).astype(np.float32)
    np.savez_compressed(DEMO / "gallery_vggface2.npz", ids=np.array(ids), emb=emb)
    print(f"gallery: {emb.shape[0]} templates x {emb.shape[1]} dims")


if __name__ == "__main__":
    copy_docs()
    gallery()
    print("demo bundle written to", DEMO)
