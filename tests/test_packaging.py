import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import pytest

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from telco_churn.models.inference import ChurnPredictor, InputValidationError  # noqa: E402
from telco_churn.models.packaging import DEFAULT_MODELS_DIR, DEFAULT_PACKAGE_DIR  # noqa: E402


def _sample_record() -> dict:
    return {
        "gender": "Female",
        "SeniorCitizen": 0,
        "Partner": "Yes",
        "Dependents": "No",
        "tenure": 12,
        "PhoneService": "Yes",
        "MultipleLines": "No",
        "InternetService": "DSL",
        "OnlineSecurity": "Yes",
        "OnlineBackup": "No",
        "DeviceProtection": "No",
        "TechSupport": "Yes",
        "StreamingTV": "No",
        "StreamingMovies": "No",
        "Contract": "One year",
        "PaperlessBilling": "No",
        "PaymentMethod": "Mailed check",
        "MonthlyCharges": 55.0,
        "TotalCharges": 660.0,
    }


@pytest.mark.requires_local_artifacts
def test_package_loads_and_matches_phase7_artifacts() -> None:
    """Verify packaged pipeline loads with SHA-256 check and matches optimized artifacts."""
    predictor = ChurnPredictor.from_package(DEFAULT_PACKAGE_DIR)
    rec = _sample_record()
    pkg_res = predictor.predict_one(rec)

    raw_model = joblib.load(DEFAULT_MODELS_DIR / "optimized_logistic_regression.joblib")
    raw_prep = joblib.load(DEFAULT_MODELS_DIR / "optimized_preprocessor.joblib")
    direct_prob = float(raw_model.predict_proba(raw_prep.transform(pd.DataFrame([rec])))[0, 1])

    assert abs(pkg_res["churn_probability"] - direct_prob) < 1e-5
    assert pkg_res["decision_threshold"] == 0.30
    assert pkg_res["prediction"] in {0, 1}
    assert pkg_res["prediction_label"] in {"Churn", "No Churn"}


def test_batch_and_column_order_independence() -> None:
    """Verify batch inference and reordered columns produce identical results."""
    predictor = ChurnPredictor.from_package(DEFAULT_PACKAGE_DIR)
    rec = _sample_record()
    reversed_rec = {k: rec[k] for k in reversed(list(rec.keys()))}
    res = predictor.predict([rec, reversed_rec])
    assert len(res) == 2
    assert np.isclose(res[0]["churn_probability"], res[1]["churn_probability"])


def test_input_validation_errors() -> None:
    """Verify missing columns, extra columns, invalid categories, and empty input fail."""
    predictor = ChurnPredictor.from_package(DEFAULT_PACKAGE_DIR)
    rec = _sample_record()

    with pytest.raises(InputValidationError, match="empty"):
        predictor.predict([])

    missing = dict(rec)
    del missing["Contract"]
    with pytest.raises(InputValidationError, match="Missing required columns"):
        predictor.predict_one(missing)

    extra = dict(rec)
    extra["unknown_col"] = 123
    with pytest.raises(InputValidationError, match="Unexpected extra columns"):
        predictor.predict_one(extra)

    bad_cat = dict(rec)
    bad_cat["Contract"] = "Five year"
    with pytest.raises(InputValidationError, match="invalid values"):
        predictor.predict_one(bad_cat)

    bad_num = dict(rec)
    bad_num["MonthlyCharges"] = "not_a_number"
    with pytest.raises(InputValidationError, match="non-numeric"):
        predictor.predict_one(bad_num)


def test_missing_values_handled_by_imputer() -> None:
    """Verify valid missing values (None) are handled by the fitted imputer."""
    predictor = ChurnPredictor.from_package(DEFAULT_PACKAGE_DIR)
    rec = _sample_record()
    rec["TotalCharges"] = None
    rec["Contract"] = None
    res = predictor.predict_one(rec)
    assert 0.0 <= res["churn_probability"] <= 1.0


def test_non_finite_numeric_rejected_and_explain_one_consistent() -> None:
    """Verify inf/nan numbers fail validation and explain_one matches predict_one."""
    predictor = ChurnPredictor.from_package(DEFAULT_PACKAGE_DIR)
    rec = _sample_record()

    bad_inf = dict(rec, MonthlyCharges=float("inf"))
    with pytest.raises(InputValidationError, match="non-finite"):
        predictor.predict_one(bad_inf)

    bad_neg_inf = dict(rec, TotalCharges=float("-inf"))
    with pytest.raises(InputValidationError, match="non-finite"):
        predictor.predict_one(bad_neg_inf)

    pred = predictor.predict_one(rec)
    explained = predictor.explain_one(rec, top_k=3)
    assert explained["prediction"] == pred["prediction"]
    assert explained["churn_probability"] == pred["churn_probability"]
    assert len(explained["top_positive_contributors"]) <= 3
    assert len(explained["top_negative_contributors"]) <= 3
