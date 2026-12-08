"""Does the place where damage falls explain which task fails?

    python -m src.analysis.quality          # first, once
    python -m src.analysis.region_damage

Test 3 also reads outputs/ocr_fields_scan.csv and outputs/ocr_fields_photo.csv
(not committed), so ocr.run_ocr has to have been run for both sources.

The three tests were written down in NOTES.md before any damage measure was
compared with a failure:

  1. Within a condition, do face-region and text-region damage go together?
  2. Do face-region measures predict face failure better than text-region ones,
     and the reverse for OCR? (cross-validated logistic regression, AUC)
  3. Within one photo, do the more damaged text fields lose more accuracy?

Added after the plan and labelled as such: each measure on its own, and test 3
with each field type's average also removed. Bootstrap intervals resample photos
and keep the fitted models fixed.
"""
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from ocr.common import REPO_ROOT
from src.analysis.bootstrap import bootstrap_r
from src.analysis.outcomes import OCR_FAILURE, OUT_DIR, PRIMARY, SEED, load_merged
from src.analysis.quality import MEASURES

N_BOOT = 2000
N_REPEATS = 10  # repeated 5-fold cross-validation, predictions averaged
FACE = [f"face_{m}" for m in MEASURES]
TEXT = [f"text_{m}" for m in MEASURES]
GEOM = ["card_px", "tilt"]
MODELS = {
    "condition only": [],
    "+ face region": FACE,
    "+ text region": TEXT,
    "+ both regions": FACE + TEXT,
    "+ geometry": GEOM,
    "+ both regions + geometry": FACE + TEXT + GEOM,
}
COMPARISONS = [("+ face region", "condition only"), ("+ text region", "condition only"),
               ("+ face region", "+ text region"), ("+ both regions", "condition only"),
               ("+ geometry", "condition only"), ("+ both regions + geometry", "condition only")]


def load():
    df = load_merged()
    q = pd.read_csv(OUT_DIR / "quality_photo.csv")
    df = df.merge(q, on="doc_id", validate="one_to_one")
    assert len(df) == 1000
    return df


def fold_predictions(X, y):
    """Held-out predictions kept per fold: a list of (test indices, predicted failure probability).

    Predictions from different folds come from different models and are never
    ranked against each other. Mixing them biases AUC downwards (a model that
    only knows the condition scored 0.19 instead of 0.5 inside conditions).
    """
    blocks = []
    for rep in range(N_REPEATS):
        cv = StratifiedKFold(5, shuffle=True, random_state=SEED + rep)
        for train, test in cv.split(X, y):
            model = make_pipeline(StandardScaler(), LogisticRegression(C=1.0, max_iter=5000))
            model.fit(X[train], y[train])
            blocks.append((test, model.predict_proba(X[test])[:, 1]))
    return blocks


def pair_auc(y, blocks, weights, groups=None):
    """AUC over (failed, ok) pairs that share a fold (and a group, if given).

    `weights` is (n_samples, n_photos): how often each photo appears in each bootstrap sample.
    """
    won = total = 0
    for test, p in blocks:
        for g in (np.unique(groups[test]) if groups is not None else [None]):
            keep = np.ones(len(test), bool) if g is None else groups[test] == g
            idx, q = test[keep], p[keep]
            pos, neg = y[idx] == 1, y[idx] == 0
            if not pos.any() or not neg.any():
                continue
            diff = q[pos][:, None] - q[neg][None, :]
            score = (diff > 1e-12) + 0.5 * (np.abs(diff) <= 1e-12)
            wp, wn = weights[:, idx[pos]], weights[:, idx[neg]]
            won = won + ((wp @ score) * wn).sum(axis=1)
            total = total + wp.sum(axis=1) * wn.sum(axis=1)
    return won / total


def co_location(df, rng):
    """Test 1."""
    rows = []
    for m in MEASURES:
        x, y = df[f"face_{m}"].values, df[f"text_{m}"].values
        for scope, strata in (("pooled", np.zeros(len(df))), ("within condition", df.condition.values)):
            r, low, high = bootstrap_r(x, y, strata, rng)
            rows.append({"measure": m, "scope": scope, "r_face_vs_text": r, "ci_low": low, "ci_high": high})
    return pd.DataFrame(rows)


def outcome_labels(df):
    return {"face failure": df.face_fail.values, f"OCR failure ({PRIMARY})": OCR_FAILURE[PRIMARY](df).astype(int).values,
            "OCR failure (acc<0.60)": OCR_FAILURE["acc<0.60"](df).astype(int).values}


def photo_weights(n, rng):
    """Row 0 is the real sample, the rest are bootstrap resamples of photos."""
    return np.vstack([np.ones(n)] + [np.bincount(rng.integers(0, n, n), minlength=n) for _ in range(N_BOOT)])


def prediction(df, rng):
    """Test 2. `auc` ranks all photos; `within_auc` only ranks photos from the same condition."""
    dummies = pd.get_dummies(df.condition).values.astype(float)
    conditions = df.condition.values
    weights = photo_weights(len(df), rng)
    scores, diffs = [], []
    for name, y in outcome_labels(df).items():
        sampled = {}
        for m, cols in MODELS.items():
            blocks = fold_predictions(np.hstack([dummies, df[cols].values]) if cols else dummies, y)
            sampled[m] = np.column_stack([pair_auc(y, blocks, weights), pair_auc(y, blocks, weights, conditions)])
            low, high = np.percentile(sampled[m][1:], [2.5, 97.5], axis=0)
            scores.append({"outcome": name, "model": m, "failures": int(y.sum()),
                           "auc": sampled[m][0, 0], "auc_low": low[0], "auc_high": high[0],
                           "within_auc": sampled[m][0, 1], "within_low": low[1], "within_high": high[1]})
        assert np.allclose(sampled["condition only"][:, 1], 0.5), "condition-only model must be chance inside conditions"
        for a, b in COMPARISONS:
            d = sampled[a] - sampled[b]
            low, high = np.percentile(d[1:], [2.5, 97.5], axis=0)
            diffs.append({"outcome": name, "comparison": f"[{a}] minus [{b}]",
                          "auc_diff": d[0, 0], "low": low[0], "high": high[0],
                          "within_auc_diff": d[0, 1], "within_low": low[1], "within_high": high[1]})
    return pd.DataFrame(scores), pd.DataFrame(diffs)


def single_measures(df, rng):
    """Exploratory, no model fitting: how well does each measure alone rank failed photos above others?

    0.5 = no information, above 0.5 = more of the measure goes with failure, below 0.5 = less of it.
    """
    weights = photo_weights(len(df), rng)
    conditions = df.condition.values
    scopes = {"all, within condition": np.arange(len(df)), "highlight only": np.flatnonzero(conditions == "highlight"),
              "all but highlight, within condition": np.flatnonzero(conditions != "highlight")}
    rows, gaps = [], []
    for name, y in outcome_labels(df).items():
        for scope, idx in scopes.items():
            sampled = {}
            for col in FACE + TEXT + GEOM:
                a = sampled[col] = pair_auc(y, [(idx, df[col].values[idx])], weights, conditions)
                low, high = np.nanpercentile(a[1:], [2.5, 97.5])
                rows.append({"outcome": name, "scope": scope, "measure": col, "auc": a[0], "ci_low": low, "ci_high": high})
            for m in MEASURES:
                # Same photos, same resamples: is the face-region measure more or less informative than the text one?
                d = np.abs(sampled[f"face_{m}"] - 0.5) - np.abs(sampled[f"text_{m}"] - 0.5)
                low, high = np.nanpercentile(d[1:], [2.5, 97.5])
                gaps.append({"outcome": name, "scope": scope, "measure": m, "face_auc": sampled[f"face_{m}"][0],
                             "text_auc": sampled[f"text_{m}"][0], "strength_gap_face_minus_text": d[0], "ci_low": low, "ci_high": high})
    return pd.DataFrame(rows), pd.DataFrame(gaps)


def within_photo_fields(rng):
    """Test 3: both sides have the photo's mean removed, so only differences between fields of one photo count."""
    out = REPO_ROOT / "outputs"
    q = pd.read_csv(out / "quality_fields.csv")
    scan = pd.read_csv(out / "ocr_fields_scan.csv", keep_default_na=False)
    photo = pd.read_csv(out / "ocr_fields_photo.csv", keep_default_na=False)
    key = ["doc_id", "field"]
    for f in (q, scan, photo):
        f["k"] = f.groupby(key).cumcount()  # some documents repeat a field name
    m = (q.merge(photo[key + ["k", "char_acc"]], on=key + ["k"], validate="one_to_one")
          .merge(scan[key + ["k", "char_acc"]], on=key + ["k"], validate="one_to_one", suffixes=("", "_scan")))
    assert len(m) == len(q) == len(photo)
    m["drop"] = m.char_acc_scan - m.char_acc
    cond = load_merged().set_index("doc_id").condition
    m["condition"] = m.doc_id.map(cond)
    rows = []
    for scope, part in [("all conditions", m)] + [(c, m[m.condition == c]) for c in sorted(m.condition.unique())]:
        codes = pd.factorize(part.doc_id)[0]
        n_docs = codes.max() + 1
        weights = np.vstack([np.ones(n_docs)] + [np.bincount(rng.integers(0, n_docs, n_docs), minlength=n_docs)
                                                for _ in range(N_BOOT)])
        for measure in MEASURES:
            a = (part[measure] - part.groupby("doc_id")[measure].transform("mean")).values
            b = (part["drop"] - part.groupby("doc_id")["drop"].transform("mean")).values
            sums = [np.bincount(codes, weights=v, minlength=n_docs) for v in (a * b, a * a, b * b)]
            sxy, sxx, syy = (weights @ s for s in sums)  # resample whole photos
            with np.errstate(invalid="ignore", divide="ignore"):
                r = sxy / np.sqrt(sxx * syy)
            low, high = np.nanpercentile(r[1:], [2.5, 97.5])
            rows.append({"scope": scope, "measure": measure, "fields": len(part), "photos": int(n_docs),
                         "r_with_field_drop": r[0], "ci_low": low, "ci_high": high})
    # Sensitivity (added after the plan): some field types always lose more, so remove their average too.
    field_type = pd.factorize(m.doc_id.str.rsplit("_", n=1).str[0] + "|" + m.field + "|" + m.k.astype(str))[0]
    codes = pd.factorize(m.doc_id)[0]
    n_docs = codes.max() + 1
    weights = photo_weights(n_docs, rng)

    def two_way(v):
        v = pd.Series(np.asarray(v, float))
        for _ in range(30):
            v = v - v.groupby(codes).transform("mean")
            v = v - v.groupby(field_type).transform("mean")
        return v.values

    b = two_way(m["drop"])
    for measure in MEASURES:
        a = two_way(m[measure])
        sums = [np.bincount(codes, weights=v, minlength=n_docs) for v in (a * b, a * a, b * b)]
        sxy, sxx, syy = (weights @ s for s in sums)
        r = sxy / np.sqrt(sxx * syy)
        low, high = np.nanpercentile(r[1:], [2.5, 97.5])
        rows.append({"scope": "all conditions, field type also removed", "measure": measure, "fields": len(m),
                     "photos": int(n_docs), "r_with_field_drop": r[0], "ci_low": low, "ci_high": high})
    glare = pd.cut(m.glare, [-np.inf, 0.01, 0.05, 0.20, 0.50, np.inf],
                   labels=["<=1%", "1-5%", "5-20%", "20-50%", ">50%"])
    bins = m.groupby(glare, observed=False).agg(fields=("drop", "size"), mean_drop=("drop", "mean"),
                                                 mean_photo_acc=("char_acc", "mean"), mean_scan_acc=("char_acc_scan", "mean"))
    return pd.DataFrame(rows), bins.reset_index().rename(columns={"glare": "extra_glare_pixels"})


def main():
    df = load()
    rng = np.random.default_rng(SEED)
    pd.set_option("display.width", 220)

    means = df.groupby("condition")[FACE + TEXT + GEOM].mean()
    means.round(4).to_csv(OUT_DIR / "region_by_condition.csv")
    print("Mean damage per condition (sanity check)\n", means[["face_glare", "text_glare", "face_sharp", "text_sharp", "card_px", "tilt"]].round(3).to_string())

    t1 = co_location(df, rng)
    t1.round(4).to_csv(OUT_DIR / "region_colocation.csv", index=False)
    print("\nTest 1: face-region vs text-region damage\n", t1.round(3).to_string(index=False))

    scores, diffs = prediction(df, rng)
    scores.round(4).to_csv(OUT_DIR / "region_auc.csv", index=False)
    diffs.round(4).to_csv(OUT_DIR / "region_auc_differences.csv", index=False)
    print("\nTest 2: AUC (0.5 = guessing)\n", scores.round(3).to_string(index=False))
    print("\n", diffs.round(3).to_string(index=False))

    single, gaps = single_measures(df, rng)
    single.round(4).to_csv(OUT_DIR / "region_single_measures.csv", index=False)
    gaps.round(4).to_csv(OUT_DIR / "region_single_measure_gaps.csv", index=False)
    print("\nExploratory: each measure on its own (within condition)\n", single.round(3).to_string(index=False))
    print("\nExploratory: face-region vs text-region strength (distance from 0.5)\n", gaps.round(3).to_string(index=False))

    fields, bins = within_photo_fields(rng)
    fields.round(4).to_csv(OUT_DIR / "region_fields.csv", index=False)
    bins.round(4).to_csv(OUT_DIR / "region_field_glare_bins.csv", index=False)
    print("\nTest 3: within-photo field damage vs field accuracy drop\n", fields.round(3).to_string(index=False))
    print("\nField accuracy by extra glare on the field\n", bins.round(3).to_string(index=False))


if __name__ == "__main__":
    main()
