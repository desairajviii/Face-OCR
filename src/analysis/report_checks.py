"""Extra numbers quoted in the report that the other analysis scripts do not write.

    python -m src.analysis.report_checks

Reads the committed results (face, clean-scan face, OCR, photo quality) and writes
results/analysis/report_checks.csv:
  - face top-1 accuracy on the clean scans, per condition (Table 1);
  - photo face failures that also fail on the clean scan (overall, outside glare);
  - a threshold-free check: drop in face similarity vs OCR drop, for documents
    whose face is retrieved on both scan and photo;
  - whether tilt explains the face loss under projective distortion;
  - within low light, how strongly face-region and text-region damage go together.
"""
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

from src.analysis.bootstrap import bootstrap_r
from src.analysis.outcomes import OUT_DIR, RESULTS, SEED, load_merged


def main():
    df = load_merged()
    clean = pd.read_csv(RESULTS / "face_results_clean.csv")[["doc_id", "face_top1_hit", "face_similarity"]]
    df = df.merge(clean.rename(columns={"face_top1_hit": "scan_hit", "face_similarity": "scan_sim"}),
                  on="doc_id", validate="one_to_one")
    rows = []

    def add(check, scope, value, n, low=np.nan, high=np.nan):
        rows.append({"check": check, "scope": scope, "value": round(float(value), 4), "ci_low": round(float(low), 4),
                     "ci_high": round(float(high), 4), "n": int(n)})

    for cond, s in df.groupby("condition"):
        add("face accuracy on clean scan", cond, s.scan_hit.mean(), len(s))
    add("face accuracy on clean scan", "all", df.scan_hit.mean(), len(df))

    fails = df[df.face_fail == 1]
    outside = fails[fails.condition != "highlight"]
    add("photo face failures also missed on clean scan", "all", (fails.scan_hit == 0).sum(), len(fails))
    add("photo face failures also missed on clean scan", "outside highlight", (outside.scan_hit == 0).sum(), len(outside))

    both_hit = df[(df.face_top1_hit == 1) & (df.scan_hit == 1)].copy()
    both_hit["sim_drop"] = both_hit.scan_sim - both_hit.face_similarity
    r = bootstrap_r(both_hit.sim_drop.values, both_hit.ocr_drop.values, both_hit.condition.values,
                    np.random.default_rng(SEED))
    add("r(face similarity drop, OCR drop)", "within condition", *r[:1], len(both_hit), *r[1:])
    for cond in ("low_light", "highlight", "projective_dist"):
        s = both_hit[both_hit.condition == cond]
        r = bootstrap_r(s.sim_drop.values, s.ocr_drop.values, s.condition.values, np.random.default_rng(SEED))
        add("r(face similarity drop, OCR drop)", cond, r[0], len(s), r[1], r[2])

    q = pd.read_csv(OUT_DIR / "quality_photo.csv").merge(df[["doc_id", "condition", "face_fail"]], on="doc_id")
    proj = q[q.condition == "projective_dist"]
    add("AUC of tilt for face failure", "projective_dist", roc_auc_score(proj.face_fail, proj.tilt), len(proj))
    steep = proj.tilt > 20
    add("face accuracy, tilt > 20 degrees", "projective_dist", 1 - proj[steep].face_fail.mean(), steep.sum())
    add("face accuracy, tilt <= 20 degrees", "projective_dist", 1 - proj[~steep].face_fail.mean(), (~steep).sum())

    low = q[q.condition == "low_light"]
    for m in ("glare", "bright", "contrast", "sharp"):
        add(f"r(face_{m}, text_{m})", "low_light", low[f"face_{m}"].corr(low[f"text_{m}"]), len(low))

    out = pd.DataFrame(rows)
    out.to_csv(OUT_DIR / "report_checks.csv", index=False)
    pd.set_option("display.width", 200)
    print(out.to_string(index=False))


if __name__ == "__main__":
    main()
