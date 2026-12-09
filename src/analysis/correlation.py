import pandas as pd
import numpy as np
from scipy import stats

def load_merged_results(face_csv: str, ocr_csv: str) -> pd.DataFrame:
    """Merge face and OCR results on doc_id + condition."""
    face_df = pd.read_csv(face_csv)
    ocr_df = pd.read_csv(ocr_csv)

    merged = pd.merge(face_df, ocr_df, on=["doc_id", "condition"], how="inner")

    expected_rows = max(len(face_df), len(ocr_df))
    if len(merged) != expected_rows:
        print(f"WARNING: merged has {len(merged)} rows, expected {expected_rows} "
              f"(face={len(face_df)}, ocr={len(ocr_df)}) — some doc_ids didn't match!")

    return merged


def compute_correlation(merged: pd.DataFrame):
    """
    Point-biserial correlation between face failure (binary) and OCR drop (continuous),
    pooled and per-condition, with bootstrap 95% confidence intervals.
    """
    merged = merged.copy()
    merged["face_fail"] = 1 - merged["face_top1_hit"]  # 1 = face retrieval failed

    def point_biserial_with_ci(binary_col, continuous_col, n_boot=2000, seed=42):
        rng = np.random.default_rng(seed)
        r, p = stats.pointbiserialr(binary_col, continuous_col)

        boot_rs = []
        n = len(binary_col)
        idx = np.arange(n)
        for _ in range(n_boot):
            sample_idx = rng.choice(idx, size=n, replace=True)
            if len(set(binary_col.iloc[sample_idx])) < 2:
                continue  # skip degenerate resamples (all same class)
            r_boot, _ = stats.pointbiserialr(
                binary_col.iloc[sample_idx], continuous_col.iloc[sample_idx]
            )
            boot_rs.append(r_boot)

        ci_low, ci_high = np.percentile(boot_rs, [2.5, 97.5])
        return r, p, ci_low, ci_high

    print("=== Pooled correlation (all conditions) ===")
    r, p, lo, hi = point_biserial_with_ci(merged["face_fail"], merged["ocr_drop"])
    print(f"r={r:.3f}, p={p:.4f}, 95% CI=({lo:.3f}, {hi:.3f}), n={len(merged)}")
    print()

    print("=== Per-condition correlation ===")
    for condition, group in merged.groupby("condition"):
        r, p, lo, hi = point_biserial_with_ci(group["face_fail"], group["ocr_drop"])
        print(f"{condition:20s} r={r:.3f}, p={p:.4f}, 95% CI=({lo:.3f}, {hi:.3f}), n={len(group)}")


def compute_2x2_table(merged: pd.DataFrame, ocr_fail_threshold: float = 0.2):
    """
    2x2 outcome table (both fail / only face / only OCR / neither), per condition.
    ocr_fail_threshold: OCR counts as a failure when ocr_drop (clean-scan accuracy
    minus photo accuracy) exceeds this threshold, i.e. the photo made things worse
    by more than this amount relative to its own clean scan.
    """
    merged = merged.copy()
    merged["face_fail"] = merged["face_top1_hit"] == 0
    merged["ocr_fail"] = merged["ocr_drop"] > ocr_fail_threshold

    print(f"=== 2x2 outcome table (OCR fail threshold: ocr_drop > {ocr_fail_threshold}) ===")
    for condition, group in merged.groupby("condition"):
        both_fail = ((group["face_fail"]) & (group["ocr_fail"])).sum()
        only_face = ((group["face_fail"]) & (~group["ocr_fail"])).sum()
        only_ocr = ((~group["face_fail"]) & (group["ocr_fail"])).sum()
        neither = ((~group["face_fail"]) & (~group["ocr_fail"])).sum()
        print(f"{condition:20s} both_fail={both_fail:3d}  only_face={only_face:3d}  "
              f"only_ocr={only_ocr:3d}  neither={neither:3d}")


if __name__ == "__main__":
    merged = load_merged_results("results/face_results.csv", "results/ocr_results.csv")
    merged.to_csv("results/merged_results.csv", index=False)
    print(f"Merged {len(merged)} rows -> results/merged_results.csv\n")

    compute_correlation(merged)
    print()
    compute_2x2_table(merged)