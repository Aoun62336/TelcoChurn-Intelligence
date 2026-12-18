"""Run the reproducible Phase 4 data preprocessing pipeline."""

import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from telco_churn.data.preprocessing import (  # noqa: E402
    build_preprocessor,
    load_and_clean_raw,
    save_preprocessing_artifacts,
)
from telco_churn.data.splitting import (  # noqa: E402
    DEFAULT_RANDOM_STATE,
    DEFAULT_TEST_SIZE,
    stratified_split,
)

DEFAULT_RAW_PATH = PROJECT_ROOT / "data" / "raw" / "WA_Fn-UseC_-Telco-Customer-Churn.csv"
DEFAULT_PROCESSED_DIR = PROJECT_ROOT / "data" / "processed"


def main() -> int:
    """Execute data loading, stratified splitting, and preprocessing."""
    X, y, diagnostics = load_and_clean_raw(DEFAULT_RAW_PATH)
    X_train, X_test, y_train, y_test = stratified_split(
        X, y, test_size=DEFAULT_TEST_SIZE, random_state=DEFAULT_RANDOM_STATE
    )

    # Verify zero index overlap between train and test
    overlap = set(X_train.index).intersection(set(X_test.index))
    if overlap:
        raise RuntimeError(f"Train/test index overlap detected: {len(overlap)} rows")

    preprocessor = build_preprocessor()
    X_train_processed = preprocessor.fit_transform(X_train)
    X_test_processed = preprocessor.transform(X_test)

    metadata = {
        **diagnostics,
        "random_state": DEFAULT_RANDOM_STATE,
        "test_size": DEFAULT_TEST_SIZE,
        "train_rows": int(X_train.shape[0]),
        "test_rows": int(X_test.shape[0]),
        "train_churn_rate": round(float(y_train.mean()), 4),
        "test_churn_rate": round(float(y_test.mean()), 4),
    }
    save_preprocessing_artifacts(
        output_dir=DEFAULT_PROCESSED_DIR,
        X_train_processed=X_train_processed,
        X_test_processed=X_test_processed,
        y_train=y_train,
        y_test=y_test,
        preprocessor=preprocessor,
        metadata=metadata,
    )

    print("=== Phase 4 Preprocessing Complete ===")
    print(f"Raw shape          : {diagnostics['raw_rows']} x {diagnostics['raw_columns']}")
    print(
        f"TotalCharges blanks: {diagnostics['total_charges_missing_count']} "
        f"(tenure == 0: {diagnostics['total_charges_missing_with_tenure_zero']})"
    )
    print(f"Train shape        : {X_train_processed.shape} (churn={metadata['train_churn_rate']})")
    print(f"Test shape         : {X_test_processed.shape} (churn={metadata['test_churn_rate']})")
    print(f"Artifacts saved to : {DEFAULT_PROCESSED_DIR}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
