"""Leakage-free hyperparameter optimization for Logistic Regression."""

from typing import Any

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GridSearchCV, StratifiedKFold
from sklearn.pipeline import Pipeline

from telco_churn.data.preprocessing import build_preprocessor

C_VALUES = [0.001, 0.01, 0.1, 0.5, 1.0, 2.0, 5.0, 10.0, 20.0]
CLASS_WEIGHTS: list[str | None] = [None, "balanced"]


def get_compatible_param_grid() -> list[dict[str, Any]]:
    """Return solver- and regularization-compatible hyperparameter grid."""
    return [
        {
            "classifier__solver": ["liblinear"],
            "classifier__l1_ratio": [0.0, 1.0],
            "classifier__C": C_VALUES,
            "classifier__class_weight": CLASS_WEIGHTS,
        },
        {
            "classifier__solver": ["lbfgs"],
            "classifier__l1_ratio": [0.0],
            "classifier__C": C_VALUES,
            "classifier__class_weight": CLASS_WEIGHTS,
        },
    ]


def build_tuning_pipeline(
    C: float = 1.0,
    l1_ratio: float = 0.0,
    solver: str = "lbfgs",
    class_weight: str | None = "balanced",
    max_iter: int = 1000,
    random_state: int = 42,
) -> Pipeline:
    """Build a complete preprocessing + Logistic Regression pipeline."""
    return Pipeline(
        steps=[
            ("preprocessor", build_preprocessor()),
            (
                "classifier",
                LogisticRegression(
                    C=C,
                    l1_ratio=l1_ratio,
                    solver=solver,
                    class_weight=class_weight,
                    max_iter=max_iter,
                    random_state=random_state,
                ),
            ),
        ]
    )


def run_hyperparameter_search(
    X_train_raw: pd.DataFrame,
    y_train: np.ndarray | pd.Series,
    n_splits: int = 5,
    random_state: int = 42,
) -> tuple[GridSearchCV, pd.DataFrame]:
    """Run leakage-free StratifiedKFold GridSearchCV on raw training data."""
    cv = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=random_state)
    pipe = build_tuning_pipeline(random_state=random_state)
    scoring = {
        "roc_auc": "roc_auc",
        "pr_auc": "average_precision",
        "f1": "f1",
        "precision": "precision",
        "recall": "recall",
    }
    search = GridSearchCV(
        estimator=pipe,
        param_grid=get_compatible_param_grid(),
        scoring=scoring,
        refit="pr_auc",
        cv=cv,
        n_jobs=-1,
        return_train_score=False,
    )
    search.fit(X_train_raw, y_train)

    results_df = pd.DataFrame(search.cv_results_)
    results_df = results_df.sort_values("mean_test_pr_auc", ascending=False).reset_index(drop=True)
    return search, results_df
