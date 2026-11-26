"""Aggregate per-field OCR rows into one row per photo.

    python -m ocr.build_results [--fields-dir outputs] [--out results/ocr_results.csv]

Reads outputs/ocr_fields_scan.csv and outputs/ocr_fields_photo.csv and writes
doc_id, condition, n_fields, ocr_char_acc, ocr_clean_acc, ocr_drop

  ocr_char_acc  mean over a photo's text fields of the per-field character accuracy
  ocr_clean_acc same, for the clean scan of the same document (upper bound)
  ocr_drop      ocr_clean_acc - ocr_char_acc

doc_id is '<doctype>_<NN>' (e.g. 'alb_id_00'), the same key as results/face_results.csv.
The condition comes from the photo index (src.analysis.conditions).
"""
import argparse
from pathlib import Path

import pandas as pd

from ocr.common import REPO_ROOT
from src.analysis.conditions import get_condition


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--fields-dir", default=str(REPO_ROOT / "outputs"))
    ap.add_argument("--out", default=str(REPO_ROOT / "results" / "ocr_results.csv"))
    args = ap.parse_args()
    d = Path(args.fields_dir)

    def per_doc(source):
        f = pd.read_csv(d / f"ocr_fields_{source}.csv", keep_default_na=False)
        g = f.groupby("doc_id").agg(n_fields=("char_acc", "size"), acc=("char_acc", "mean"))
        return g

    photo, scan = per_doc("photo"), per_doc("scan")
    df = photo.join(scan.rename(columns={"n_fields": "n_fields_scan", "acc": "ocr_clean_acc"}), how="left")
    df = df.rename(columns={"acc": "ocr_char_acc"})
    assert (df.n_fields == df.n_fields_scan).all(), "scan/photo field counts differ"
    df["ocr_drop"] = df.ocr_clean_acc - df.ocr_char_acc
    df["condition"] = [get_condition(int(i.rsplit("_", 1)[1])) for i in df.index]
    df = df.reset_index()[["doc_id", "condition", "n_fields", "ocr_char_acc", "ocr_clean_acc", "ocr_drop"]]
    df = df.sort_values("doc_id").round(4)
    assert len(df) == 1000 and df.notna().all().all(), "missing rows or values"
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(args.out, index=False)
    print(f"Wrote {len(df)} rows to {args.out}")
    print(df.groupby("condition")[["ocr_clean_acc", "ocr_char_acc", "ocr_drop"]].mean().round(3).to_string())


if __name__ == "__main__":
    main()
