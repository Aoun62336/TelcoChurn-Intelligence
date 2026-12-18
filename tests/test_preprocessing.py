import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from telco_churn.data.preprocessing import (  # noqa: E402
    CATEGORICAL_FEATURES,
    IDENTIFIER_COL,
    NUMERICAL_FEATURES,
    TARGET_COL,
    build_preprocessor,
    load_and_clean_raw,
)
from telco_churn.data.splitting import stratified_split  # noqa: E402

RAW_PATH = PROJECT_ROOT / "data" / "raw" / "WA_Fn-UseC_-Telco-Customer-Churn.csv"


def _make_synthetic_df() -> pd.DataFrame:
    """Create a small synthetic DataFrame matching the Telco schema for unit tests."""
    rows = []
    for i in range(20):
        rows.append(
            {
                "customerID": f"CUST-{i:04d}",
                "gender": "Female" if i % 2 == 0 else "Male",
                "SeniorCitizen": i % 2,
                "Partner": "Yes" if i % 3 == 0 else "No",
                "Dependents": "No",
                "tenure": 0 if i == 0 else i * 3,
                "PhoneService": "Yes",
                "MultipleLines": "No",
                "InternetService": "DSL" if i % 2 == 0 else "Fiber optic",
                "OnlineSecurity": "No",
                "OnlineBackup": "Yes",
                "DeviceProtection": "No",
                "TechSupport": "No",
                "StreamingTV": "No",
                "StreamingMovies": "No",
                "Contract": "Month-to-month" if i % 2 == 0 else "Two year",
                "PaperlessBilling": "Yes",
                "PaymentMethod": "Electronic check",
                "MonthlyCharges": 50.0 + i,
                "TotalCharges": " " if i == 0 else str((50.0 + i) * max(i * 3, 1)),
                "Churn": "Yes" if i < 6 else "No",
            }
        )
    return pd.DataFrame(rows)


@pytest.mark.requires_local_artifacts
def test_load_and_clean_raw_real_dataset() -> None:
    """Verify raw dataset loading, TotalCharges zero-tenure rule, and identifier exclusion."""
    X, y, diagnostics = load_and_clean_raw(RAW_PATH)
    assert diagnostics["raw_rows"] == 7043
    assert diagnostics["raw_columns"] == 21
    assert diagnostics["total_charges_missing_count"] == 11
    assert diagnostics["total_charges_missing_with_tenure_zero"] == 11
    assert diagnostics["total_charges_remaining_na_for_imputer"] == 0
    assert (X.loc[X["tenure"] == 0, "TotalCharges"] == 0.0).all()
    assert IDENTIFIER_COL not in X.columns
    assert TARGET_COL not in X.columns
    assert set(y.unique()) == {0, 1}


def test_non_zero_tenure_missing_total_charges_uses_train_imputer() -> None:
    """Verify missing TotalCharges with tenure > 0 is imputed by train-fitted imputer, not 0."""
    df = _make_synthetic_df()
    # Set a non-zero tenure row's TotalCharges to blank
    df.loc[5, "tenure"] = 15
    df.loc[5, "TotalCharges"] = " "
    y = df[TARGET_COL].map({"No": 0, "Yes": 1})
    X = df.drop(columns=[IDENTIFIER_COL, TARGET_COL])
    X["TotalCharges"] = pd.to_numeric(X["TotalCharges"], errors="coerce")
    zero_mask = X["TotalCharges"].isna() & (X["tenure"] == 0)
    X.loc[zero_mask, "TotalCharges"] = 0.0

    # Row 0 (tenure == 0) becomes 0.0; Row 5 (tenure == 15) stays NaN for imputer
    assert X.loc[0, "TotalCharges"] == 0.0
    assert pd.isna(X.loc[5, "TotalCharges"])

    X_train, X_test, _, _ = stratified_split(X, y, test_size=0.2, random_state=42)
    preprocessor = build_preprocessor()
    X_train_t = preprocessor.fit_transform(X_train)
    X_test_t = preprocessor.transform(X_test)
    assert not np.isnan(X_train_t).any()
    assert not np.isnan(X_test_t).any()


def test_stratified_split_reproducible_and_isolated() -> None:
    """Verify stratified split is reproducible and has zero row overlap."""
    df = _make_synthetic_df()
    y = df[TARGET_COL].map({"No": 0, "Yes": 1})
    X = df.drop(columns=[IDENTIFIER_COL, TARGET_COL])

    X_tr1, X_te1, y_tr1, y_te1 = stratified_split(X, y, test_size=0.2, random_state=42)
    X_tr2, X_te2, y_tr2, y_te2 = stratified_split(X, y, test_size=0.2, random_state=42)

    assert X_tr1.index.equals(X_tr2.index)
    assert X_te1.index.equals(X_te2.index)
    assert len(set(X_tr1.index).intersection(set(X_te1.index))) == 0
    assert abs(y_tr1.mean() - y_te1.mean()) < 0.1


def test_preprocessor_fit_on_train_and_unseen_categories() -> None:
    """Verify preprocessor fits on train only and safely ignores unseen categories."""
    df = _make_synthetic_df()
    y = df[TARGET_COL].map({"No": 0, "Yes": 1})
    X = df.drop(columns=[IDENTIFIER_COL, TARGET_COL])
    X["TotalCharges"] = pd.to_numeric(X["TotalCharges"], errors="coerce")

    X_train, X_test, _, _ = stratified_split(X, y, test_size=0.2, random_state=42)
    preprocessor = build_preprocessor()
    X_train_t = preprocessor.fit_transform(X_train)

    # Inject an unseen category in test data
    X_test_unseen = X_test.copy()
    X_test_unseen.iloc[0, X_test_unseen.columns.get_loc("Contract")] = "Three year"
    X_test_t = preprocessor.transform(X_test_unseen)

    assert X_train_t.shape[1] == X_test_t.shape[1]
    assert not np.isnan(X_train_t).any()
    assert not np.isnan(X_test_t).any()
    assert len(NUMERICAL_FEATURES) == 3
    assert len(CATEGORICAL_FEATURES) == 16
