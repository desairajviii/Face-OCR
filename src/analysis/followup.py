"""Follow-up checks added after the field-alignment fix (labelled exploratory in NOTES.md).

    python -m src.analysis.followup

Run after ocr.run_ocr (scan and photo), ocr.build_results and src.analysis.quality:
it reads the per-field files in outputs/ (not committed).

A. Does the picture depend on the alignment step? Recompute each photo's OCR drop
   from the fields whose box was matched directly (not borrowed from neighbours),
   scan and photo scored on the same fields, and repeat the within-condition test.
B. Low light is the one condition where both tasks fail together more often than
   chance. Does the loss of contrast explain it? Compare the two failures inside
   groups of photos with similar contrast loss, and inside document types.
"""
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

from ocr.common import REPO_ROOT
from src.analysis.bootstrap import bootstrap_r
from src.analysis.outcomes import OCR_FAILURE, OUT_DIR, PRIMARY, SEED, load_merged, stratified_permutation
from src.analysis.region_damage import load

N_BOOT_AUC = 5000


def matched_only_drop():
    out = REPO_ROOT / "outputs"
    scan = pd.read_csv(out / "ocr_fields_scan.csv", keep_default_na=False)
    photo = pd.read_csv(out / "ocr_fields_photo.csv", keep_default_na=False)
    key = ["doc_id", "field"]
    for f in (scan, photo):
        f["k"] = f.groupby(key).cumcount()
    m = photo.merge(scan[key + ["k", "char_acc"]], on=key + ["k"], suffixes=("", "_scan"), validate="one_to_one")
    assert len(m) == len(photo)
    share = m.groupby("doc_id").align_status.apply(lambda s: (s == "matched").mean()).rename("share_matched")
    m = m[m.align_status == "matched"]
    g = m.groupby("doc_id").agg(scan_matched=("char_acc_scan", "mean"), photo_matched=("char_acc", "mean"))
    g["drop_matched"] = g.scan_matched - g.photo_matched
    return g.join(share, how="outer")


def alignment_sensitivity(df):
    g = matched_only_drop()
    d = df.merge(g, left_on="doc_id", right_index=True, how="left")
    rows = []
    for label, sub, col in (("all fields (as used)", d, "ocr_drop"), ("matched fields only", d.dropna(subset=["drop_matched"]), "drop_matched")):
        face = sub.face_fail.values.astype(bool)
        ocr = OCR_FAILURE[PRIMARY](sub.assign(ocr_drop=sub[col])).values  # primary rule, on this version's drop
        obs, exp, p = stratified_permutation(face, ocr, sub.condition.values, np.random.default_rng(SEED))
        r, lo, hi = bootstrap_r(face.astype(float), sub[col].values, sub.condition.values, np.random.default_rng(SEED))
        rows.append({"version": label, "photos": len(sub), "ocr_failures": int(ocr.sum()), "both_within_condition": obs,
                     "expected": round(exp, 2), "permutation_p": round(p, 4), "r_within_condition": round(r, 4),
                     "ci_low": round(lo, 4), "ci_high": round(hi, 4)})
    share = g.share_matched
    print(f"Photos with every field matched: {(share == 1).mean():.1%}; "
          f"average share of a photo's fields that matched: {share.mean():.1%}")
    return pd.DataFrame(rows)


def low_light(df):
    ll = df[df.condition == "low_light"].reset_index(drop=True)
    ll["ocr_fail"] = OCR_FAILURE[PRIMARY](ll).astype(int)
    face, ocr = ll.face_fail.values.astype(bool), ll.ocr_fail.values.astype(bool)
    rng = np.random.default_rng(SEED)
    rows = []
    for m in ("face_bright", "face_contrast", "face_sharp", "face_glare", "text_bright", "text_contrast", "text_sharp", "card_px", "tilt"):
        aucs = []
        for _ in range(N_BOOT_AUC):
            i = rng.integers(0, len(ll), len(ll))
            aucs.append((roc_auc_score(ll.face_fail.values[i], ll[m].values[i]) if ll.face_fail.values[i].std() else np.nan,
                         roc_auc_score(ll.ocr_fail.values[i], ll[m].values[i]) if ll.ocr_fail.values[i].std() else np.nan))
        lo, hi = np.nanpercentile(np.array(aucs), [2.5, 97.5], axis=0)
        rows.append({"measure": m, "auc_face_failure": roc_auc_score(ll.face_fail, ll[m]), "face_low": lo[0], "face_high": hi[0],
                     "auc_ocr_failure": roc_auc_score(ll.ocr_fail, ll[m]), "ocr_low": lo[1], "ocr_high": hi[1]})
    auc = pd.DataFrame(rows)
    score = (ll.face_contrast + ll.text_contrast) / 2
    tests = []

    def add(label, strata):
        obs, exp, p = stratified_permutation(face, ocr, np.asarray(strata).astype(str), np.random.default_rng(SEED))
        tests.append({"compared within": label, "both_observed": obs, "both_expected": round(exp, 2), "permutation_p": round(p, 4)})

    add("nothing (all low-light photos)", np.zeros(len(ll)))
    for k in (2, 3, 4):
        add(f"{k} contrast-loss groups", pd.qcut(score, k, labels=False))
    add("document type", ll.doc_type)
    add("3 contrast-loss groups and document type", pd.qcut(score, 3, labels=False).astype(str) + "|" + ll.doc_type)
    return auc, pd.DataFrame(tests)


def main():
    pd.set_option("display.width", 200)
    sens = alignment_sensitivity(load_merged())
    sens.to_csv(OUT_DIR / "followup_alignment_sensitivity.csv", index=False)
    print("A. Does the result depend on borrowed boxes? (primary failure = drop>0.20)\n", sens.to_string(index=False))
    auc, tests = low_light(load())
    auc.round(4).to_csv(OUT_DIR / "followup_low_light_auc.csv", index=False)
    tests.to_csv(OUT_DIR / "followup_low_light_contrast.csv", index=False)
    print("\nB. Low light only, AUC (0.5 = no information)\n", auc.round(3).to_string(index=False))
    print("\n   Both-fail count vs chance, compared within groups\n", tests.to_string(index=False))


if __name__ == "__main__":
    main()
