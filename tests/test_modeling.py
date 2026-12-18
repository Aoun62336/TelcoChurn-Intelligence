import sys
from pathlib import Path

import joblib
import numpy as np
import pytest

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from telco_churn.data.preprocessing import build_preprocessor, load_and_clean_raw  # noqa: E402
from telco_churn.data.splitting import stratified_split  # noqa: E402
from telco_churn.evaluation.metrics import compute_classification_metrics  # noqa: E402
from telco_churn.evaluation.thresholding import select_optimal_threshold  # noqa: E402
from telco_churn.models.trainer import (  # noqa: E402
    get_leakage_free_oof_probabilities,
    train_logistic_regression,
)


def _make_synthetic_arrays(seed: int = 42) -> tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    X = rng.normal(size=(60, 5))
    y = (X[:, 0] + 0.5 * X[:, 1] > 0).astype(int)
    return X, y


def test_train_and_predict_outputs() -> None:
    """Verify Logistic Regression training, binary labels, and probability range."""
    X, y = _make_synthetic_arrays()
    model = train_logistic_regression(X, y, random_state=42)
    probs = model.predict_proba(X)[:, 1]
    preds = model.predict(X)

    assert probs.shape == (60,)
    assert np.all((probs >= 0.0) & (probs <= 1.0))
    assert set(np.unique(preds)).issubset({0, 1})


def test_reproducibility() -> None:
    """Verify identical predictions for identical random_state."""
    X, y = _make_synthetic_arrays()
    m1 = train_logistic_regression(X, y, random_state=42)
    m2 = train_logistic_regression(X, y, random_state=42)
    assert np.allclose(m1.predict_proba(X), m2.predict_proba(X))


def test_metrics_and_threshold_selection() -> None:
    """Verify metric calculation and threshold selection."""
    y_true = np.array([0, 0, 1, 1, 0, 1])
    y_prob = np.array([0.1, 0.3, 0.4, 0.8, 0.2, 0.9])
    best_t, df = select_optimal_threshold(y_true, y_prob, thresholds=[0.35, 0.50, 0.75])
    assert best_t in {0.35, 0.50, 0.75}
    assert len(df) == 3

    metrics = compute_classification_metrics(y_true, y_prob, threshold=best_t)
    assert 0.0 <= metrics["roc_auc"] <= 1.0
    assert 0.0 <= metrics["pr_auc"] <= 1.0
    assert sum(metrics["confusion_matrix"].values()) == 6


def test_model_artifact_roundtrip(tmp_path: Path) -> None:
    """Verify saving and loading the trained model with Joblib."""
    X, y = _make_synthetic_arrays()
    model = train_logistic_regression(X, y, random_state=42)
    path = tmp_path / "model.joblib"
    joblib.dump(model, path)
    loaded = joblib.load(path)
    assert np.allclose(model.predict_proba(X), loaded.predict_proba(X))


@pytest.mark.requires_local_artifacts
def test_leakage_free_oof_probabilities_on_raw_train() -> None:
    """Verify each fold fits its own preprocessor and produces valid OOF probabilities."""
    raw_path = PROJECT_ROOT / "data" / "raw" / "WA_Fn-UseC_-Telco-Customer-Churn.csv"
    X_raw, y_raw, _ = load_and_clean_raw(raw_path)
    X_train_raw, _, y_train, _ = stratified_split(X_raw, y_raw, test_size=0.2, random_state=42)

    oof_probs = get_leakage_free_oof_probabilities(
        X_train_raw,
        y_train,
        preprocessor_factory=build_preprocessor,
        class_weight="balanced",
        n_splits=5,
        random_state=42,
    )
    assert oof_probs.shape == (len(X_train_raw),)
    assert np.all((oof_probs >= 0.0) & (oof_probs <= 1.0))
