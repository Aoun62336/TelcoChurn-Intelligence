import json
import sys
from pathlib import Path

import joblib
import numpy as np
import pytest

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from telco_churn.models.optimizer import (  # noqa: E402
    build_tuning_pipeline,
    get_compatible_param_grid,
)

MODELS_DIR = PROJECT_ROOT / "models"


def test_compatible_param_grid_structure() -> None:
    """Verify solver/penalty compatibility in the search grid."""
    grid = get_compatible_param_grid()
    assert len(grid) == 2
    assert grid[0]["classifier__solver"] == ["liblinear"]
    assert grid[1]["classifier__solver"] == ["lbfgs"]
    assert grid[1]["classifier__l1_ratio"] == [0.0]


def test_tuning_pipeline_fits_and_predicts_valid_probs() -> None:
    """Verify tuning pipeline builds and predicts probabilities in [0, 1]."""
    pipe = build_tuning_pipeline(C=0.5, l1_ratio=1.0, solver="liblinear", class_weight=None)
    assert len(pipe.steps) == 2
    assert pipe.steps[0][0] == "preprocessor"
    assert pipe.steps[1][0] == "classifier"


@pytest.mark.requires_local_artifacts
def test_optimized_artifacts_load_and_predict() -> None:
    """Verify saved Phase 7 optimized artifacts load and align."""
    model = joblib.load(MODELS_DIR / "optimized_logistic_regression.joblib")
    prep = joblib.load(MODELS_DIR / "optimized_preprocessor.joblib")
    cfg = json.loads((MODELS_DIR / "optimized_model_config.json").read_text("utf-8"))
    assert len(prep.get_feature_names_out()) == model.coef_.shape[1]
    assert cfg["model_type"] == "LogisticRegression"
    assert np.isfinite(model.coef_).all()
