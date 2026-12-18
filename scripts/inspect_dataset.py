"""Inspect the raw Telco Customer Churn dataset without modifying it."""

import sys
from pathlib import Path

import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_DATASET_PATH = PROJECT_ROOT / "data" / "raw" / "WA_Fn-UseC_-Telco-Customer-Churn.csv"


def inspect_dataset(dataset_path: Path = DEFAULT_DATASET_PATH) -> None:
    """Print a comprehensive summary of the raw dataset."""
    if not dataset_path.exists():
        print(f"ERROR: Dataset not found at {dataset_path}", file=sys.stderr)
        sys.exit(1)

    file_size = dataset_path.stat().st_size
    df = pd.read_csv(dataset_path)

    print("=== Telco Customer Churn Dataset Inspection ===")
    print(f"File path : {dataset_path}")
    print(f"File size : {file_size:,} bytes ({file_size / 1024:.2f} KB)")
    print(f"Shape     : {df.shape[0]:,} rows x {df.shape[1]} columns\n")

    print("--- Columns & Data Types ---")
    for col in df.columns:
        null_count = int(df[col].isna().sum())
        print(f"  {col:<20} dtype={str(df[col].dtype):<10} nulls={null_count}")

    print(f"\nDuplicate rows: {int(df.duplicated().sum())}")
    if "customerID" in df.columns:
        print(f"Unique customerIDs: {df['customerID'].nunique():,}")

    if "TotalCharges" in df.columns:
        blank_tc = int((df["TotalCharges"].astype(str).str.strip() == "").sum())
        numeric_tc = pd.to_numeric(df["TotalCharges"], errors="coerce")
        non_numeric_tc = int(numeric_tc.isna().sum())
        print(f"\nTotalCharges blank strings: {blank_tc}")
        print(f"TotalCharges non-numeric after coercion: {non_numeric_tc}")

    print("\n--- Numeric Column Ranges ---")
    for col in df.select_dtypes(include=["number"]).columns:
        print(f"  {col:<18} min={df[col].min()}  max={df[col].max()}  mean={df[col].mean():.2f}")

    print("\n--- Categorical Unique Values ---")
    for col in df.select_dtypes(include=["object", "string"]).columns:
        if col in {"customerID", "TotalCharges"}:
            continue
        uniques = sorted(df[col].dropna().unique().tolist())
        print(f"  {col:<20} ({len(uniques)}): {uniques}")

    if "Churn" in df.columns:
        print("\n--- Target Distribution (Churn) ---")
        counts = df["Churn"].value_counts()
        pcts = df["Churn"].value_counts(normalize=True) * 100
        for label in counts.index:
            print(f"  {label:<5}: {counts[label]:,} ({pcts[label]:.2f}%)")


if __name__ == "__main__":
    inspect_dataset()
