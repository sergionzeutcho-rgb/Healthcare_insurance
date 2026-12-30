"""Dashboard inputs and calculations. No Streamlit state or file writes."""
from hashlib import sha256
from io import BytesIO

import joblib
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

from src.v2 import etl
from src.v2.validate_models import FEATURES, MODEL_HASH, ROOT

MODEL = ROOT / "models/v1/insurance_model.joblib"
STATS = ROOT / "reports/statistical_validation/statistical_test_results.csv"
ML = ROOT / "reports/machine_learning_validation"
NAMES = {"dummy_mean": "Training mean", "linear": "Linear regression",
         "random_forest": "Random Forest", "gradient_boosting": "Gradient Boosting"}
SMOKING = {"no": "Non-smokers", "yes": "Smokers"}


def load_cohort():
    text, evidence = etl.prepare(etl.RAW)
    if evidence != etl.EVIDENCE.read_text(encoding="utf-8"):
        raise ValueError("ETL evidence mismatch")
    return etl.read_output(text)


def trusted_model():
    binary = MODEL.read_bytes()
    if sha256(binary).hexdigest() != MODEL_HASH:
        raise ValueError("Unexpected model fingerprint")
    return joblib.load(BytesIO(binary))


def select(frame, ages, bmis, sex="All", smoker="All", region="All", children="All"):
    valid = frame.age.between(*ages) & frame.bmi.between(*bmis)
    for field, value in dict(sex=sex, smoker=smoker, region=region, children=children).items():
        if value != "All":
            valid &= frame[field].eq(value)
    return frame.loc[valid]


def summary(frame):
    if frame.empty:
        return {"Records": "0"}
    return {"Records": f"{len(frame):,}", "Mean charge": f"${frame.charges.mean():,.0f}",
            "Median charge": f"${frame.charges.median():,.0f}",
            "Mean age": f"{frame.age.mean():.1f} yrs", "Mean BMI (kg/m²)": f"{frame.bmi.mean():.1f}",
            "Smokers": f"{frame.smoker.eq('yes').mean():.1%}"}


def export(frame):
    return etl.as_csv(frame).encode("utf-8")


def grouped(frame, field):
    return frame.groupby(field, observed=True).charges.agg(["size", "mean", "median"])


def holdout(frame, model, reference):
    _, test = train_test_split(frame, test_size=0.2, random_state=42)
    actual = test.charges.to_numpy()
    predicted = model.predict(test[FEATURES])
    errors = actual - predicted
    metrics = [1 - errors.dot(errors) / np.sum((actual - actual.mean()) ** 2),
               np.abs(errors).mean(), np.sqrt(np.mean(errors ** 2)), np.abs(errors).max()]
    expected = [reference.r2, reference.mae_usd, reference.rmse_usd, reference.max_abs_usd]
    if len(test) != reference.n or not np.allclose(metrics, expected, atol=1e-7, rtol=0):
        raise ValueError("Saved holdout results differ from the loaded model")
    return pd.DataFrame(dict(actual=actual, predicted=predicted, residual=errors))


def predictions(model, profile):
    other = dict(profile, smoker="no" if profile["smoker"] == "yes" else "yes")
    estimates = model.predict(pd.DataFrame([profile, other], columns=FEATURES))
    if not np.isfinite(estimates).all():
        raise ValueError("Invalid prediction")
    return estimates
