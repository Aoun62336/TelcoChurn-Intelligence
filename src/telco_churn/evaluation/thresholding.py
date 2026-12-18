"""Decision threshold evaluation and selection utilities."""

import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score

DEFAULT_THRESHOLDS = [round(t, 2) for t in np.arange(0.20, 0.81, 0.05)]


def evaluate_thresholds(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    thresholds: list[float] | None = None,
) -> pd.DataFrame:
    """Evaluate precision, recall, F1, and accuracy across candidate thresholds."""
    if thresholds is None:
        thresholds = DEFAULT_THRESHOLDS

    rows = []
    for t in thresholds:
        y_pred = (y_prob >= t).astype(int)
        rows.append(
            {
                "threshold": float(round(t, 4)),
                "precision": float(round(precision_score(y_true, y_pred, zero_division=0), 4)),
                "recall": float(round(recall_score(y_true, y_pred, zero_division=0), 4)),
                "f1_score": float(round(f1_score(y_true, y_pred, zero_division=0), 4)),
                "accuracy": float(round(accuracy_score(y_true, y_pred), 4)),
            }
        )
    return pd.DataFrame(rows)


def select_optimal_threshold(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    thresholds: list[float] | None = None,
) -> tuple[float, pd.DataFrame]:
    """Select the threshold that maximizes F1-score on validation predictions."""
    df = evaluate_thresholds(y_true, y_prob, thresholds=thresholds)
    best_idx = int(df["f1_score"].idxmax())
    best_threshold = float(df.loc[best_idx, "threshold"])
    return best_threshold, df
