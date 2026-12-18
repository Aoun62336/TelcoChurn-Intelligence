import json
import sys
from pathlib import Path

import joblib
import numpy as np
import pytest

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from telco_churn.evaluation.analysis import extract_feature_coefficients  # noqa: E402
from telco_churn.evaluation.metrics import compute_detailed_metrics  # noqa: E402

MODELS_DIR = PROJECT_ROOT / "models"


def test_compute_detailed_metrics_values() -> None:
    """Verify detailed metric calculations including specificity, balanced accuracy, and MCC."""
    y_true = np.array([0, 0, 1, 1])
    y_prob = np.array([0.1, 0.7, 0.4, 0.9])
    m = compute_detailed_metrics(y_true, y_prob, threshold=0.50)
    assert m["tp"] == 1
    assert m["tn"] == 1
    assert m["fp"] == 1
    assert m["fn"] == 1
    assert m["specificity"] == 0.5
    assert m["balanced_accuracy"] == 0.5
    assert m["mcc"] == 0.0


@pytest.mark.requires_local_artifacts
def test_saved_model_and_preprocessor_alignment() -> None:
    """Verify saved model and preprocessor load and align feature names with coefficients."""
    model = joblib.load(MODELS_DIR / "logistic_regression_model.joblib")
    preprocessor = joblib.load(MODELS_DIR / "preprocessor.joblib")
    coef_df = extract_feature_coefficients(model, preprocessor)
    assert len(coef_df) == 46
    assert list(coef_df.columns) == ["feature", "coefficient", "abs_coefficient", "odds_ratio"]


def test_phase6_evaluation_summary_exists() -> None:
    """Verify Phase 6 and packaged v1.0.0 evaluation summaries exist and are valid."""
    summary_path = PROJECT_ROOT / "reports" / "phase6_evaluation_summary.json"
    assert summary_path.exists()
    data = json.loads(summary_path.read_text("utf-8"))
    assert data["selected_threshold"] == 0.6
    assert 0.0 <= data["metrics_at_selected_threshold"]["roc_auc"] <= 1.0

    v1_summary_path = PROJECT_ROOT / "reports" / "v1_0_0_test_evaluation_summary.json"
    assert v1_summary_path.exists()
    v1_data = json.loads(v1_summary_path.read_text("utf-8"))
    assert v1_data["model_version"] == "1.0.0"
    assert v1_data["selected_threshold"] == 0.3
    assert v1_data["test_rows"] == 1409
    assert 0.0 <= v1_data["metrics_at_selected_threshold"]["roc_auc"] <= 1.0
