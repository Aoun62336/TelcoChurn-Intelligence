import sys
from pathlib import Path

import pytest

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT / "scripts"))

from validate_dataset import DEFAULT_DATASET_PATH, validate_dataset  # noqa: E402


@pytest.mark.requires_local_artifacts
def test_raw_dataset_validation_passes() -> None:
    """Verify the raw Telco Customer Churn dataset passes critical validation."""
    result = validate_dataset(DEFAULT_DATASET_PATH)
    assert result.passed is True
    assert result.errors == []
    assert result.row_count == 7043
    assert result.column_count == 21


def test_missing_dataset_fails_validation(tmp_path: Path) -> None:
    """Verify validation fails when the dataset file does not exist."""
    missing_file = tmp_path / "missing.csv"
    result = validate_dataset(missing_file)
    assert result.passed is False
    assert len(result.errors) == 1
