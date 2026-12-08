"""Point-biserial correlation between face failure and OCR damage, with bootstrap CIs.

    python -m src.analysis.bootstrap

Photos are resampled with replacement (10,000 resamples, fixed seed), percentile
95% intervals. "within ..." estimates remove each stratum's mean from both
variables and resample inside each stratum, so they measure whether the *same
photos* fail, not whether hard conditions are hard for both tasks.

Per-condition intervals rest on few face failures. When no photo fails both tasks
the interval can exclude zero without being meaningful; read it together with
the expected counts in outcomes_by_condition.csv.
"""
import numpy as np
import pandas as pd
from scipy.stats import pointbiserialr

from src.analysis.outcomes import OUT_DIR, SEED, load_merged

N_BOOT = 10000
MEASURES = {
    "ocr_drop": lambda d: d.ocr_drop,
    "ocr_error (1 - photo accuracy)": lambda d: 1 - d.ocr_char_acc,
}


def bootstrap_r(x, y, strata, rng, n_boot=N_BOOT):
    """Correlation after removing stratum means, resampling within strata.

    With a single stratum this is the ordinary Pearson (point-biserial) r.
    Returns (estimate, low, high).
    """
    groups = [np.flatnonzero(strata == s) for s in np.unique(strata)]
    sxy, sxx, syy = np.zeros(n_boot + 1), np.zeros(n_boot + 1), np.zeros(n_boot + 1)
    for g in groups:
        idx = np.vstack([g, g[rng.integers(0, len(g), (n_boot, len(g)))]])  # row 0 = the real sample
        a, b = x[idx], y[idx]
        a = a - a.mean(axis=1, keepdims=True)
        b = b - b.mean(axis=1, keepdims=True)
        sxy += (a * b).sum(axis=1)
        sxx += (a * a).sum(axis=1)
        syy += (b * b).sum(axis=1)
    with np.errstate(invalid="ignore", divide="ignore"):
        r = sxy / np.sqrt(sxx * syy)
    low, high = np.nanpercentile(r[1:], [2.5, 97.5])
    return float(r[0]), float(low), float(high)


def main():
    df = load_merged()
    rng = np.random.default_rng(SEED)
    one = np.zeros(len(df), int)
    rows = []
    for measure, get in MEASURES.items():
        x, y = df.face_fail.values.astype(float), get(df).values.astype(float)

        def add(scope, mask, strata):
            est, low, high = bootstrap_r(x[mask], y[mask], np.asarray(strata)[mask], rng)
            rows.append({"ocr_measure": measure, "scope": scope, "n": int(mask.sum()),
                         "face_failures": int(x[mask].sum()), "r": est, "ci_low": low, "ci_high": high})

        everything = np.ones(len(df), bool)
        add("pooled", everything, one)
        add("pooled without highlight (exploratory)", (df.condition != "highlight").values, one)
        add("within condition", everything, df.condition.values)
        add("within condition and doc type", everything, (df.condition + "|" + df.doc_type).values)
        for cond in sorted(df.condition.unique()):
            add(cond, (df.condition == cond).values, one)
        check = pointbiserialr(x, y)[0]
        assert abs(check - [r for r in rows if r["ocr_measure"] == measure][0]["r"]) < 1e-9, "disagrees with scipy"

    out = pd.DataFrame(rows).round(4)
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    out.to_csv(OUT_DIR / "correlation_ci.csv", index=False)
    print(f"{N_BOOT} resamples, seed {SEED}\n")
    print(out.to_string(index=False))


if __name__ == "__main__":
    main()
