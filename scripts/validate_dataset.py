"""Validate the raw Telco Customer Churn dataset."""

import sys
from dataclasses import dataclass
from pathlib import Path

import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from telco_churn.data.preprocessing import (  # noqa: E402
    EXPECTED_RAW_COLUMNS,
    TARGET_MAPPING,
)

DEFAULT_DATASET_PATH = PROJECT_ROOT / "data" / "raw" / "WA_Fn-UseC_-Telco-Customer-Churn.csv"
EXPECTED_COLUMNS = EXPECTED_RAW_COLUMNS
VALID_TARGET_VALUES = set(TARGET_MAPPING)


@dataclass
class ValidationResult:
    """Result of dataset validation checks."""

    passed: bool
    errors: list[str]
    warnings: list[str]
    row_count: int = 0
    column_count: int = 0


def validate_dataset(dataset_path: Path = DEFAULT_DATASET_PATH) -> ValidationResult:
    """Run critical validation checks on the raw CSV without modifying it."""
    errors: list[str] = []
    warnings: list[str] = []

    if not dataset_path.exists():
        return ValidationResult(
            passed=False,
            errors=[f"Dataset file not found: {dataset_path}"],
            warnings=warnings,
        )

    if dataset_path.stat().st_size == 0:
        return ValidationResult(
            passed=False,
            errors=[f"Dataset file is empty: {dataset_path}"],
            warnings=warnings,
        )

    df = pd.read_csv(dataset_path)
    row_count, column_count = df.shape

    if row_count == 0:
        errors.append("Dataset contains 0 rows.")

    missing_cols = [c for c in EXPECTED_COLUMNS if c not in df.columns]
    if missing_cols:
        errors.append(f"Missing expected columns: {missing_cols}")

    if "Churn" not in df.columns:
        errors.append("Target column 'Churn' is missing.")
    else:
        observed_targets = set(df["Churn"].dropna().unique().tolist())
        invalid_targets = observed_targets - VALID_TARGET_VALUES
        if invalid_targets:
            errors.append(f"Invalid target values in 'Churn': {sorted(invalid_targets)}")
        if df["Churn"].isna().any():
            errors.append("Target column 'Churn' contains missing values.")

    if "customerID" in df.columns and df["customerID"].duplicated().any():
        dup_ids = int(df["customerID"].duplicated().sum())
        errors.append(f"Found {dup_ids} duplicate customerID values.")

    if df.duplicated().any():
        warnings.append(f"Found {int(df.duplicated().sum())} exact duplicate rows.")

    if "TotalCharges" in df.columns:
        blank_tc = int((df["TotalCharges"].astype(str).str.strip() == "").sum())
        if blank_tc > 0:
            warnings.append(
                f"Column 'TotalCharges' contains {blank_tc} blank/whitespace string(s) "
                "and is stored as string/object."
            )

    return ValidationResult(
        passed=len(errors) == 0,
        errors=errors,
        warnings=warnings,
        row_count=row_count,
        column_count=column_count,
    )


def main() -> int:
    """CLI entry point for dataset validation."""
    result = validate_dataset()
    print(f"Dataset shape: {result.row_count:,} rows x {result.column_count} columns")

    for warning in result.warnings:
        print(f"WARNING: {warning}")

    if not result.passed:
        for error in result.errors:
            print(f"ERROR: {error}", file=sys.stderr)
        print("VALIDATION FAILED.")
        return 1

    print("VALIDATION PASSED.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
