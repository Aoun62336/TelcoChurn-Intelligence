"""Package the Phase 7 optimized model and run illustrative inference checks."""

import json
import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from telco_churn.models.inference import ChurnPredictor  # noqa: E402
from telco_churn.models.packaging import (  # noqa: E402
    DEFAULT_MODELS_DIR,
    DEFAULT_PACKAGE_DIR,
    package_optimized_model,
)


def main() -> int:
    """Package optimized model, verify against direct inference, and run examples."""
    pkg_dir = package_optimized_model()
    predictor = ChurnPredictor.from_package(pkg_dir)

    # Illustrative examples (not real customers)
    likely_churn_customer = {
        "gender": "Female",
        "SeniorCitizen": 1,
        "Partner": "No",
        "Dependents": "No",
        "tenure": 2,
        "PhoneService": "Yes",
        "MultipleLines": "No",
        "InternetService": "Fiber optic",
        "OnlineSecurity": "No",
        "OnlineBackup": "No",
        "DeviceProtection": "No",
        "TechSupport": "No",
        "StreamingTV": "Yes",
        "StreamingMovies": "Yes",
        "Contract": "Month-to-month",
        "PaperlessBilling": "Yes",
        "PaymentMethod": "Electronic check",
        "MonthlyCharges": 89.5,
        "TotalCharges": 179.0,
    }
    unlikely_churn_customer = {
        "gender": "Male",
        "SeniorCitizen": 0,
        "Partner": "Yes",
        "Dependents": "Yes",
        "tenure": 60,
        "PhoneService": "Yes",
        "MultipleLines": "Yes",
        "InternetService": "DSL",
        "OnlineSecurity": "Yes",
        "OnlineBackup": "Yes",
        "DeviceProtection": "Yes",
        "TechSupport": "Yes",
        "StreamingTV": "No",
        "StreamingMovies": "No",
        "Contract": "Two year",
        "PaperlessBilling": "No",
        "PaymentMethod": "Bank transfer (automatic)",
        "MonthlyCharges": 65.0,
        "TotalCharges": 3900.0,
    }

    single_pred = predictor.predict_one(likely_churn_customer)
    batch_preds = predictor.predict([likely_churn_customer, unlikely_churn_customer])

    # Verify exact match with direct Phase 7 artifacts
    raw_model = joblib.load(DEFAULT_MODELS_DIR / "optimized_logistic_regression.joblib")
    raw_prep = joblib.load(DEFAULT_MODELS_DIR / "optimized_preprocessor.joblib")
    df_batch = pd.DataFrame([likely_churn_customer, unlikely_churn_customer])
    direct_probs = raw_model.predict_proba(raw_prep.transform(df_batch))[:, 1]
    pkg_probs = np.array([r["churn_probability"] for r in batch_preds])
    max_diff = float(np.max(np.abs(direct_probs - pkg_probs)))

    print("=== Phase 9 Model Packaging & Inference Complete ===")
    print(f"Package dir        : {DEFAULT_PACKAGE_DIR}")
    print(f"Model & version    : {predictor.model_name} v{predictor.model_version}")
    print(f"Decision threshold : {predictor.threshold}")
    print(f"Single prediction  : {json.dumps(single_pred)}")
    print(f"Batch predictions  : {json.dumps(batch_preds)}")
    print(f"Max prob diff vs P7: {max_diff:.2e}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
