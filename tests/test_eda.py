import sys
from pathlib import Path

import pytest

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT / "scripts"))

from run_eda import (  # noqa: E402
    DEFAULT_DATASET_PATH,
    compute_categorical_churn_rates,
    compute_numerical_summary,
    compute_target_distribution,
    generate_eda_charts,
    load_eda_data,
)

pytestmark = pytest.mark.requires_local_artifacts


def test_load_eda_data_handles_total_charges() -> None:
    """Verify TotalCharges blank strings become 11 NaNs in-memory."""
    df, tc_missing = load_eda_data(DEFAULT_DATASET_PATH)
    assert df.shape == (7043, 21)
    assert tc_missing == 11


def test_target_distribution() -> None:
    """Verify Churn counts and percentages."""
    df, _ = load_eda_data(DEFAULT_DATASET_PATH)
    dist = compute_target_distribution(df)
    assert dist.loc["No", "count"] == 5174
    assert dist.loc["Yes", "count"] == 1869


def test_numerical_summary() -> None:
    """Verify numerical summary includes expected columns and missing count."""
    df, _ = load_eda_data(DEFAULT_DATASET_PATH)
    summary = compute_numerical_summary(df)
    assert list(summary.index) == ["tenure", "MonthlyCharges", "TotalCharges"]
    assert summary.loc["TotalCharges", "missing"] == 11


def test_categorical_churn_rates() -> None:
    """Verify categorical churn-rate calculation sums to total rows."""
    df, _ = load_eda_data(DEFAULT_DATASET_PATH)
    contract_rates = compute_categorical_churn_rates(df, "Contract")
    assert contract_rates["total"].sum() == 7043
    assert contract_rates["churn_count"].sum() == 1869


def test_generate_eda_charts(tmp_path: Path) -> None:
    """Verify all 8 EDA charts are generated as non-empty PNGs."""
    df, _ = load_eda_data(DEFAULT_DATASET_PATH)
    charts = generate_eda_charts(df, figures_dir=tmp_path)
    assert len(charts) == 8
    for chart in charts:
        assert chart.exists()
        assert chart.stat().st_size > 0
