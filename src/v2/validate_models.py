"""Phase 3 only. Audit a trusted, pinned v1 artefact and compare fresh fits.

From the project root run python -B src/v2/validate_models.py --check
or pass --output-dir with a new directory to create independent CSVs.
No call to v1 training, notebook execution or model persistence.
"""
import argparse
from hashlib import sha256
from io import BytesIO
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyRegressor
from sklearn.ensemble import GradientBoostingRegressor, RandomForestRegressor
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LinearRegression
from sklearn.metrics import r2_score
from sklearn.model_selection import KFold, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder

ROOT = Path(__file__).resolve().parents[2]
REPORT = ROOT / "reports/machine_learning_validation"
DATA_HASH = "0b684f9f627695c9bb3b5ce8d649df666794e0c8665d541bbee116b2d6d868de"
MODEL_HASH = "09a624f66bd97f6ab253e622f66709513e30768f9ab558fa9ff30d625f171992"
FEATURES = ["age", "sex", "bmi", "children", "smoker", "region"]
CATEGORIES = ["sex", "smoker", "region"]
NUMBERS = ["age", "bmi", "children"]
MODELS = ("dummy_mean", "linear", "random_forest", "gradient_boosting")
SEED = 42
REPEATS = 20
BOOTSTRAPS = 5000


def inputs():
    data = (ROOT / "data/v1/processed/insurance_clean.csv").read_bytes()
    binary = (ROOT / "models/v1/insurance_model.joblib").read_bytes()
    if sha256(data.replace(b"\r\n", b"\n")).hexdigest() != DATA_HASH:
        raise ValueError("Unexpected v1 data or row order. Check the source snapshot.")
    if sha256(binary).hexdigest() != MODEL_HASH:
        raise ValueError("Unknown joblib file. Refusing to load it.")
    frame = pd.read_csv(BytesIO(data))
    if frame.shape != (1337, 10) or frame.isna().any().any() or frame.duplicated().any():
        raise ValueError("Unexpected v1 schema, missing data or duplicate rows.")
    # Only deserialise the known project artefact, never an arbitrary input file.
    original = joblib.load(BytesIO(binary))
    if list(original.feature_names_in_) != FEATURES or len(original[-1].estimators_) != 400:
        raise ValueError("Unexpected saved pipeline.")
    return frame, original


def build(name):
    estimators = {
        "dummy_mean": DummyRegressor(strategy="mean"),
        "linear": LinearRegression(),
        "random_forest": RandomForestRegressor(n_estimators=400, random_state=SEED, n_jobs=1),
        "gradient_boosting": GradientBoostingRegressor(
            n_estimators=100, learning_rate=0.1, max_depth=3,
            loss="squared_error", random_state=SEED
        ),
    }
    # Reference coding avoids redundant columns with the linear intercept.
    encoder = OneHotEncoder(handle_unknown="ignore", drop="first" if name == "linear" else None)
    transform = ColumnTransformer([("cat", encoder, CATEGORIES), ("num", "passthrough", NUMBERS)])
    return Pipeline([("preprocess", transform), ("model", estimators[name])])


def metrics(actual, predicted):
    actual, predicted = np.asarray(actual, float), np.asarray(predicted, float)
    if actual.ndim != 1 or actual.shape != predicted.shape or not actual.size:
        raise ValueError("Expected matching, nonempty prediction vectors.")
    error = actual - predicted
    if not np.isfinite(error).all():
        raise ValueError("Non-finite error.")
    absolute = np.abs(error)
    squares = error ** 2
    top = int(np.ceil(len(error) * 0.01))
    return dict(
        n=len(error), r2=r2_score(actual, predicted) if np.ptp(actual) else np.nan,
        mae_usd=absolute.mean(), rmse_usd=np.sqrt(squares.mean()),
        mean_actual_usd=actual.mean(), mean_residual_usd=error.mean(),
        median_residual_usd=np.median(error), residual_skew=pd.Series(error).skew(),
        median_abs_usd=np.median(absolute), p90_abs_usd=np.quantile(absolute, 0.90),
        p95_abs_usd=np.quantile(absolute, 0.95), max_abs_usd=absolute.max(),
        abs_over_10000=int((absolute > 10000).sum()),
        negative_predictions=int((predicted < 0).sum()),
        top_1pct_sse_share=np.sort(squares)[-top:].sum()/squares.sum() if squares.sum() else 0.0,
    )


def strata(frame):
    # For reporting only. Preserve v1 data and use its documented BMI cut points.
    return pd.DataFrame({
        "smoker": frame.smoker,
        "age_years": pd.cut(frame.age, [17, 25, 35, 45, 55, 65],
                            labels=["18-25", "26-35", "36-45", "46-55", "56-65"]),
        "bmi": pd.cut(frame.bmi, [0, 18.5, 25, 30, np.inf], right=False,
                      labels=["underweight", "normal", "overweight", "obese"]),
    }, index=frame.index)


def group_metrics(name, sample, frame, predictions):
    groups = strata(frame)
    if groups.isna().any().any():
        raise ValueError("A row has no reporting group.")
    for field in groups:
        for level, positions in groups.groupby(field, observed=True).indices.items():
            yield dict(model=name, sample=sample, grouping=field, level=level,
                       small_group=len(positions) < 30,
                       **metrics(frame.charges.iloc[positions], predictions[positions]))


def overlap(x, train, test):
    keys = pd.MultiIndex.from_frame(x)
    return keys[test].isin(keys[train])


def cross_validate(name, x, y, cohort, scheme, shuffle):
    """Fit a separate encoder and estimator per fold. Return predictions in cohort order."""
    splitter = KFold(n_splits=5, shuffle=shuffle, random_state=SEED if shuffle else None)
    predictions = np.full(len(cohort), np.nan)
    seen = np.zeros(len(cohort), dtype=int)
    records = []
    for fold, (a, b) in enumerate(splitter.split(cohort), 1):
        train, test = cohort[a], cohort[b]
        model = build(name).fit(x.iloc[train], y[train])
        predictions[b] = model.predict(x.iloc[test])
        seen[b] += 1
        records.append(dict(model=name, scheme=scheme, fold=fold, train_n=len(a),
                            shared_profiles=int(overlap(x, train, test).sum()),
                            **metrics(y[test], predictions[b])))
    if not (seen == 1).all():
        raise ValueError("Every observation must be evaluated once per scheme.")
    return records, predictions


def paired_gain(actual, predictions, reference):
    """Positive gain means lower MAE than reference. Resample the same rows for both."""
    difference = np.abs(actual - reference) - np.abs(actual - predictions)
    rng = np.random.default_rng(SEED)
    gains = rng.choice(difference, size=(BOOTSTRAPS, len(actual))).mean(axis=1)
    return difference.mean(), *np.quantile(gains, [0.025, 0.975])


def importance(name, pipe, x, y):
    # Shuffle original columns before encoding to keep each category block coherent.
    result = permutation_importance(pipe, x, y, scoring="neg_mean_absolute_error",
                                    n_repeats=REPEATS, random_state=SEED, n_jobs=1)
    for i, feature in enumerate(FEATURES):
        yield dict(model=name, sample="holdout", n=len(x), feature=feature,
                   repeats=REPEATS, mean_mae_increase_usd=result.importances_mean[i],
                   sd_mae_increase_usd=result.importances_std[i])


def bmi_profile(pipe, x):
    """Average model output at fixed BMI within each observed smoking stratum."""
    for group, rows in x.groupby("smoker"):
        grid = [25, 29, 30, 31, 35]
        if min(grid) < rows.bmi.min() or max(grid) > rows.bmi.max():
            raise ValueError("BMI grid extends beyond a subgroup's observed range.")
        values = [pipe.predict(rows.assign(bmi=b)).mean() for b in grid]
        print("BMI profile", group, len(rows), dict(zip(grid, np.round(values, 2))))

def compare():
    frame, saved = inputs()
    x, y = frame[FEATURES], frame.charges.to_numpy()
    all_rows = np.arange(len(frame))
    train, test = train_test_split(all_rows, test_size=0.2, random_state=SEED)
    xt, xv = x.iloc[train], x.iloc[test]
    shared = overlap(x, train, test)
    cap = np.quantile(y[train], 0.99)
    print("Holdout shared profiles:", shared.sum(), "Training charge p99:", cap)
    historical = saved.predict(xv)
    summary = [dict(model="saved_v1", sample="holdout", **metrics(y[test], historical))]
    groups, folds, rankings = [], [], []
    predicted = {}
    for name in MODELS:
        print("Evaluating", name, flush=True)
        fitted = build(name).fit(xt, y[train])
        predicted[name] = fitted.predict(xv)
        if name == "random_forest":
            np.testing.assert_allclose(predicted[name], historical, rtol=0, atol=1e-7)
            np.testing.assert_array_equal(fitted[0].get_feature_names_out(),
                                          saved[0].get_feature_names_out())
            print("Max absolute saved vs refit difference:", np.abs(historical-predicted[name]).max())
        row = dict(model=name, sample="holdout", **metrics(y[test], predicted[name]))
        summary.append(row)
        clean = metrics(y[test][~shared], predicted[name][~shared])
        row.update(unmatched_n=clean["n"], unmatched_mae_usd=clean["mae_usd"],
                   unmatched_r2=clean["r2"], unmatched_rmse_usd=clean["rmse_usd"])
        # Diagnostic only. Never cap the evaluation outcomes or change the main model.
        capped = build(name).fit(xt, np.minimum(y[train], cap))
        stress = metrics(y[test], capped.predict(xv))
        row.update(train_cap_usd=cap, train_capped_n=int((y[train] > cap).sum()),
                   capped_fit_mae_usd=stress["mae_usd"], capped_fit_rmse_usd=stress["rmse_usd"])
        groups.extend(group_metrics(name, "holdout", frame.iloc[test], predicted[name]))
        for scheme, cohort, shuffle in (("v1_full", all_rows, False),
                                         ("training_only", train, True)):
            records, oof = cross_validate(name, x, y, cohort, scheme, shuffle)
            folds.extend(records)
            pooled = dict(model=name, sample=scheme + "_oof", **metrics(y[cohort], oof))
            for field in ("r2", "mae_usd", "rmse_usd"):
                values = [r[field] for r in records]
                pooled["fold_mean_" + field] = np.mean(values)
                pooled["fold_sd_" + field] = np.std(values)
            summary.append(pooled)
            if scheme == "v1_full":
                groups.extend(group_metrics(name, "v1_full_oof", frame, oof))
        if name in ("random_forest", "gradient_boosting"):
            rankings.extend(importance(name, fitted, xv, y[test]))
            print(name)
            bmi_profile(fitted, xv)
    for row in summary:
        if row["sample"] == "holdout" and row["model"] in predicted:
            for reference in ("dummy_mean", "linear", "random_forest"):
                gain, low, high = paired_gain(y[test], predicted[row["model"]], predicted[reference])
                row.update({f"mae_gain_vs_{reference}_usd": gain,
                            f"gain_low_vs_{reference}_usd": low, f"gain_high_vs_{reference}_usd": high})
    return {"model_comparison.csv": pd.DataFrame(summary),
            "cross_validation_results.csv": pd.DataFrame(folds),
            "subgroup_performance.csv": pd.DataFrame(groups),
            "feature_importance.csv": pd.DataFrame(rankings)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    action = parser.add_mutually_exclusive_group(required=True)
    action.add_argument("--output-dir", type=Path, help="New or empty destination for four CSVs")
    action.add_argument("--check", action="store_true", help="Compare to Phase 3 reports without writing")
    args = parser.parse_args()
    if args.output_dir and args.output_dir.exists() and any(args.output_dir.iterdir()):
        parser.error("Choose a new or empty directory to protect existing results.")
    tables = compare()
    for filename, table in tables.items():
        if args.check:
            expected = pd.read_csv(REPORT / filename)
            pd.testing.assert_frame_equal(table, expected, check_dtype=False, check_exact=False,
                                          rtol=1e-8, atol=1e-8)
        else:
            args.output_dir.mkdir(parents=True, exist_ok=True)
            table.to_csv(args.output_dir / filename, mode="x", index=False,
                         float_format="%.15g", lineterminator="\n")
        print(filename, len(table), "verified" if args.check else "written")


if __name__ == "__main__":
    main()
