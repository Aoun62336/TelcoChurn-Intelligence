"""Logistic Regression training and cross-validation utilities."""

import json
from collections.abc import Callable
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold, cross_val_predict
from sklearn.pipeline import Pipeline

DEFAULT_RANDOM_STATE = 42
DEFAULT_MAX_ITER = 1000


def load_processed_data(
    processed_dir: Path,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, dict[str, Any]]:
    """Load Phase 4 preprocessed arrays and metadata."""
    X_train = joblib.load(processed_dir / "X_train.joblib")
    X_test = joblib.load(processed_dir / "X_test.joblib")
    y_train = joblib.load(processed_dir / "y_train.joblib")
    y_test = joblib.load(processed_dir / "y_test.joblib")
    metadata = json.loads((processed_dir / "preprocessing_metadata.json").read_text("utf-8"))
    return X_train, X_test, y_train, y_test, metadata


def train_logistic_regression(
    X_train: np.ndarray,
    y_train: np.ndarray,
    class_weight: str | None = None,
    C: float = 1.0,
    max_iter: int = DEFAULT_MAX_ITER,
    random_state: int = DEFAULT_RANDOM_STATE,
) -> LogisticRegression:
    """Fit a reproducible Logistic Regression classifier."""
    model = LogisticRegression(
        C=C,
        class_weight=class_weight,
        solver="lbfgs",
        max_iter=max_iter,
        random_state=random_state,
    )
    model.fit(X_train, y_train)
    return model


def get_leakage_free_oof_probabilities(
    X_train_raw: pd.DataFrame,
    y_train: np.ndarray | pd.Series,
    preprocessor_factory: Callable[[], Any],
    class_weight: str | None = None,
    C: float = 1.0,
    n_splits: int = 5,
    random_state: int = DEFAULT_RANDOM_STATE,
) -> np.ndarray:
    """Compute leakage-free OOF probabilities by fitting preprocessor inside each CV fold."""
    cv = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=random_state)
    pipe = Pipeline(
        steps=[
            ("preprocessor", preprocessor_factory()),
            (
                "classifier",
                LogisticRegression(
                    C=C,
                    class_weight=class_weight,
                    solver="lbfgs",
                    max_iter=DEFAULT_MAX_ITER,
                    random_state=random_state,
                ),
            ),
        ]
    )
    oof_probs = cross_val_predict(pipe, X_train_raw, y_train, cv=cv, method="predict_proba")
    return oof_probs[:, 1]
