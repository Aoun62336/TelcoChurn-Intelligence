import json
import sys
from pathlib import Path

import joblib
import numpy as np
import pytest

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from telco_churn.evaluation.explainability import (  # noqa: E402
    explain_individual_prediction,
    extract_global_feature_importance,
)

MODELS_DIR = PROJECT_ROOT / "models"


pytestmark = pytest.mark.requires_local_artifacts


def test_global_feature_importance_alignment() -> None:
    """Verify coefficient and feature-name alignment, direction, and odds ratios."""
    model = joblib.load(MODELS_DIR / "optimized_logistic_regression.joblib")
    prep = joblib.load(MODELS_DIR / "optimized_preprocessor.joblib")
    df = extract_global_feature_importance(model, prep)
    assert len(df) == 46
    assert (df["odds_ratio"] > 0).all()
    assert np.isfinite(df["odds_ratio"]).all()
    assert df["rank"].iloc[0] == 1


def test_individual_prediction_reconciliation_and_unknowns() -> None:
    """Verify logit reconciliation and safe handling of unknown/missing values."""
    model = joblib.load(MODELS_DIR / "optimized_logistic_regression.joblib")
    prep = joblib.load(MODELS_DIR / "optimized_preprocessor.joblib")
    thresh = float(
        json.loads((MODELS_DIR / "optimized_threshold_config.json").read_text("utf-8"))[
            "new_threshold"
        ]
    )

    sample = {
        "gender": "Female",
        "SeniorCitizen": 0,
        "Partner": "Yes",
        "Dependents": "No",
        "tenure": 0,
        "PhoneService": "Yes",
        "MultipleLines": "No",
        "InternetService": "Fiber optic",
        "OnlineSecurity": "No",
        "OnlineBackup": "No",
        "DeviceProtection": "No",
        "TechSupport": "No",
        "StreamingTV": "Yes",
        "StreamingMovies": "Yes",
        "Contract": "Three year",  # unseen category
        "PaperlessBilling": "Yes",
        "PaymentMethod": "Electronic check",
        "MonthlyCharges": 85.0,
        "TotalCharges": " ",  # blank with tenure == 0
    }
    res = explain_individual_prediction(sample, model, prep, threshold=thresh)
    assert 0.0 <= res["predicted_probability"] <= 1.0
    assert res["predicted_class"] in {0, 1}
    assert res["reconciliation_diff"] < 1e-6
