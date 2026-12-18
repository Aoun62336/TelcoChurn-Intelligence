"""Data preprocessing pipeline for TelcoChurn Intelligence."""

import json
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

IDENTIFIER_COL = "customerID"
TARGET_COL = "Churn"
TARGET_MAPPING = {"No": 0, "Yes": 1}

NUMERICAL_FEATURES = ["tenure", "MonthlyCharges", "TotalCharges"]
CATEGORICAL_FEATURES = [
    "gender",
    "SeniorCitizen",
    "Partner",
    "Dependents",
    "PhoneService",
    "MultipleLines",
    "InternetService",
    "OnlineSecurity",
    "OnlineBackup",
    "DeviceProtection",
    "TechSupport",
    "StreamingTV",
    "StreamingMovies",
    "Contract",
    "PaperlessBilling",
    "PaymentMethod",
]
EXPECTED_RAW_COLUMNS = [
    IDENTIFIER_COL,
    *CATEGORICAL_FEATURES[:4],
    "tenure",
    *CATEGORICAL_FEATURES[4:],
    *NUMERICAL_FEATURES[1:],
    TARGET_COL,
]

INPUT_SCHEMA: dict[str, dict[str, Any]] = {
    "gender": {"type": "categorical", "allowed": ["Female", "Male"]},
    "SeniorCitizen": {"type": "categorical", "allowed": [0, 1]},
    "Partner": {"type": "categorical", "allowed": ["No", "Yes"]},
    "Dependents": {"type": "categorical", "allowed": ["No", "Yes"]},
    "tenure": {"type": "numeric", "min": 0},
    "PhoneService": {"type": "categorical", "allowed": ["No", "Yes"]},
    "MultipleLines": {"type": "categorical", "allowed": ["No", "No phone service", "Yes"]},
    "InternetService": {"type": "categorical", "allowed": ["DSL", "Fiber optic", "No"]},
    "OnlineSecurity": {"type": "categorical", "allowed": ["No", "No internet service", "Yes"]},
    "OnlineBackup": {"type": "categorical", "allowed": ["No", "No internet service", "Yes"]},
    "DeviceProtection": {"type": "categorical", "allowed": ["No", "No internet service", "Yes"]},
    "TechSupport": {"type": "categorical", "allowed": ["No", "No internet service", "Yes"]},
    "StreamingTV": {"type": "categorical", "allowed": ["No", "No internet service", "Yes"]},
    "StreamingMovies": {"type": "categorical", "allowed": ["No", "No internet service", "Yes"]},
    "Contract": {"type": "categorical", "allowed": ["Month-to-month", "One year", "Two year"]},
    "PaperlessBilling": {"type": "categorical", "allowed": ["No", "Yes"]},
    "PaymentMethod": {
        "type": "categorical",
        "allowed": [
            "Bank transfer (automatic)",
            "Credit card (automatic)",
            "Electronic check",
            "Mailed check",
        ],
    },
    "MonthlyCharges": {"type": "numeric", "min": 0.0},
    "TotalCharges": {"type": "numeric", "min": 0.0},
}


def apply_zero_tenure_total_charges_rule(df: pd.DataFrame) -> tuple[pd.DataFrame, int, int]:
    """Coerce TotalCharges to numeric and set missing TotalCharges to 0.0 when tenure == 0."""
    out = df.copy()
    out["TotalCharges"] = pd.to_numeric(out["TotalCharges"], errors="coerce")
    tc_missing_mask = out["TotalCharges"].isna()
    tc_missing_count = int(tc_missing_mask.sum())
    if "tenure" in out.columns:
        zero_tenure_missing_mask = tc_missing_mask & (out["tenure"] == 0)
        tc_missing_tenure_zero = int(zero_tenure_missing_mask.sum())
        out.loc[zero_tenure_missing_mask, "TotalCharges"] = 0.0
    else:
        tc_missing_tenure_zero = 0
    return out, tc_missing_count, tc_missing_tenure_zero


def load_and_clean_raw(dataset_path: Path) -> tuple[pd.DataFrame, pd.Series, dict[str, Any]]:
    """Load raw CSV without modifying it, separate target, and coerce TotalCharges."""
    if not dataset_path.exists():
        raise FileNotFoundError(f"Dataset not found at {dataset_path}")

    df = pd.read_csv(dataset_path).copy()

    expected = {IDENTIFIER_COL, TARGET_COL, *NUMERICAL_FEATURES, *CATEGORICAL_FEATURES}
    missing_cols = sorted(expected - set(df.columns))
    if missing_cols:
        raise ValueError(f"Missing expected columns: {missing_cols}")

    if df[TARGET_COL].isna().any():
        raise ValueError("Target column 'Churn' contains missing values.")
    invalid_targets = set(df[TARGET_COL].unique()) - set(TARGET_MAPPING)
    if invalid_targets:
        raise ValueError(f"Invalid target values in 'Churn': {sorted(invalid_targets)}")

    y = df[TARGET_COL].map(TARGET_MAPPING).astype(int)
    X = df.drop(columns=[IDENTIFIER_COL, TARGET_COL]).copy()
    X, tc_missing_count, tc_missing_tenure_zero = apply_zero_tenure_total_charges_rule(X)

    diagnostics = {
        "raw_rows": int(df.shape[0]),
        "raw_columns": int(df.shape[1]),
        "total_charges_missing_count": tc_missing_count,
        "total_charges_missing_with_tenure_zero": tc_missing_tenure_zero,
        "total_charges_remaining_na_for_imputer": int(X["TotalCharges"].isna().sum()),
    }
    return X, y, diagnostics


def build_preprocessor() -> ColumnTransformer:
    """Build Scikit-learn ColumnTransformer for numerical and categorical features."""
    numerical_pipeline = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
        ]
    )
    categorical_pipeline = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("encoder", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
        ]
    )
    return ColumnTransformer(
        transformers=[
            ("num", numerical_pipeline, NUMERICAL_FEATURES),
            ("cat", categorical_pipeline, CATEGORICAL_FEATURES),
        ],
        remainder="drop",
    )


def save_preprocessing_artifacts(
    output_dir: Path,
    X_train_processed: np.ndarray,
    X_test_processed: np.ndarray,
    y_train: pd.Series,
    y_test: pd.Series,
    preprocessor: ColumnTransformer,
    metadata: dict[str, Any],
) -> None:
    """Persist processed arrays, labels, fitted preprocessor, and metadata."""
    output_dir.mkdir(parents=True, exist_ok=True)
    joblib.dump(X_train_processed, output_dir / "X_train.joblib")
    joblib.dump(X_test_processed, output_dir / "X_test.joblib")
    joblib.dump(y_train.to_numpy(), output_dir / "y_train.joblib")
    joblib.dump(y_test.to_numpy(), output_dir / "y_test.joblib")
    joblib.dump(preprocessor, output_dir / "preprocessor.joblib")

    feature_names = preprocessor.get_feature_names_out().tolist()
    full_metadata = {
        **metadata,
        "feature_count": len(feature_names),
        "feature_names": feature_names,
    }
    (output_dir / "preprocessing_metadata.json").write_text(
        json.dumps(full_metadata, indent=2),
        encoding="utf-8",
    )
