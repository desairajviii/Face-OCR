"""Merge the face and OCR results and build the 2x2 outcome tables.

    python -m src.analysis.outcomes

Face failure is `face_top1_hit == 0`. OCR failure has one primary definition and
several alternatives that are reported next to it as a sensitivity check.

For every definition and condition: counts of both / only face / only OCR /
neither, the "both" count expected if the two failures were unrelated, a Fisher
exact test (Holm-adjusted over the 8 conditions), and a stratified permutation
test that asks the same question for all conditions at once without mixing
easy and hard conditions.
"""
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import fisher_exact

REPO_ROOT = Path(__file__).resolve().parents[2]
RESULTS = REPO_ROOT / "results"
OUT_DIR = RESULTS / "analysis"

SEED = 5330
N_PERM = 20000
SPARSE_EXPECTED = 5  # below this expected "both" count a table cannot show much either way

PRIMARY = "drop>0.20"
OCR_FAILURE = {
    "drop>0.20": lambda d: d.ocr_drop > 0.20,
    "drop>0.10": lambda d: d.ocr_drop > 0.10,
    "drop>0.30": lambda d: d.ocr_drop > 0.30,
    "acc<0.50": lambda d: d.ocr_char_acc < 0.50,
    "acc<0.60": lambda d: d.ocr_char_acc < 0.60,
    "acc<0.70": lambda d: d.ocr_char_acc < 0.70,
}


def load_merged() -> pd.DataFrame:
    """One row per photo with both tasks' results; fails loudly if the files disagree."""
    face = pd.read_csv(RESULTS / "face_results.csv")
    ocr = pd.read_csv(RESULTS / "ocr_results.csv")
    df = face.merge(ocr, on="doc_id", suffixes=("", "_ocr"), validate="one_to_one")
    assert len(df) == len(face) == len(ocr) == 1000, "face and OCR files do not cover the same photos"
    assert (df.condition == df.condition_ocr).all(), "condition labels differ between the two files"
    df = df.drop(columns="condition_ocr")
    df["face_fail"] = (df.face_top1_hit == 0).astype(int)
    df["doc_type"] = df.doc_id.str.rsplit("_", n=1).str[0]
    assert df[["face_fail", "ocr_drop", "ocr_char_acc"]].notna().all().all()
    return df


def holm(p):
    """Holm step-down adjustment of a list of p-values."""
    p = np.asarray(p, float)
    order = np.argsort(p)
    adj = np.maximum.accumulate((len(p) - np.arange(len(p))) * p[order])
    out = np.empty_like(p)
    out[order] = np.minimum(adj, 1.0)
    return out


def table_row(face, ocr):
    both = int((face & ocr).sum())
    only_face = int((face & ~ocr).sum())
    only_ocr = int((~face & ocr).sum())
    neither = int((~face & ~ocr).sum())
    n = both + only_face + only_ocr + neither
    odds, p = fisher_exact([[both, only_face], [only_ocr, neither]])
    return {
        "n": n, "both": both, "only_face": only_face, "only_ocr": only_ocr, "neither": neither,
        "expected_both": round((both + only_face) * (both + only_ocr) / n, 2),
        "ocr_fail_rate_if_face_fails": round(both / (both + only_face), 3) if both + only_face else np.nan,
        "ocr_fail_rate_if_face_ok": round(only_ocr / (only_ocr + neither), 3) if only_ocr + neither else np.nan,
        "odds_ratio": round(float(odds), 3), "fisher_p": float(p),
    }


def stratified_permutation(face, ocr, strata, rng, n_perm=N_PERM):
    """Observed vs expected 'both' summed over strata; OCR labels shuffled inside each stratum."""
    groups = [np.flatnonzero(strata == s) for s in np.unique(strata)]
    observed = int((face & ocr).sum())
    expected = sum(face[g].sum() * ocr[g].sum() / len(g) for g in groups)
    sims = np.zeros(n_perm)
    for g in groups:
        f, o = face[g], ocr[g]
        shuffled = rng.permuted(np.tile(o, (n_perm, 1)), axis=1)
        sims += shuffled[:, f].sum(axis=1)
    extreme = np.sum(np.abs(sims - expected) >= abs(observed - expected) - 1e-9)
    return observed, float(expected), float((extreme + 1) / (n_perm + 1))


def main():
    df = load_merged()
    face = df.face_fail.values.astype(bool)
    rng = np.random.default_rng(SEED)
    rows, strat = [], []
    for name, rule in OCR_FAILURE.items():
        ocr = rule(df).values
        block = []
        for cond in sorted(df.condition.unique()):
            m = (df.condition == cond).values
            block.append({"definition": name, "condition": cond, **table_row(face[m], ocr[m])})
        for row, p_adj in zip(block, holm([r["fisher_p"] for r in block])):
            row["fisher_p_holm"] = float(p_adj)
            row["sparse"] = row["expected_both"] < SPARSE_EXPECTED
        rows += block
        rows.append({"definition": name, "condition": "ALL (pooled)", **table_row(face, ocr)})
        for label, keys in (("within condition", df.condition), ("within condition and doc type", df.condition + "|" + df.doc_type)):
            obs, exp, p = stratified_permutation(face, ocr, keys.values.astype(str), rng)
            strat.append({"definition": name, "stratified_by": label, "both_observed": obs,
                          "both_expected": round(exp, 2), "permutation_p": p})
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    tables, strat = pd.DataFrame(rows), pd.DataFrame(strat)
    tables.round(4).to_csv(OUT_DIR / "outcomes_by_condition.csv", index=False)
    strat.round(4).to_csv(OUT_DIR / "outcomes_stratified.csv", index=False)
    pd.set_option("display.width", 200)
    print(f"Primary definition: OCR failure = {PRIMARY}\n")
    cols = ["condition", "n", "both", "only_face", "only_ocr", "neither", "expected_both", "fisher_p", "fisher_p_holm", "sparse"]
    print(tables[tables.definition == PRIMARY][cols].round(3).to_string(index=False))
    print("\nAll definitions, pooled vs stratified")
    pooled = tables[tables.condition == "ALL (pooled)"][["definition", "both", "expected_both", "fisher_p"]]
    print(pooled.round(4).to_string(index=False))
    print()
    print(strat.round(4).to_string(index=False))


if __name__ == "__main__":
    main()
