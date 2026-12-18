"""Reproducible stratified train/test splitting for TelcoChurn Intelligence."""

import pandas as pd
from sklearn.model_selection import train_test_split

DEFAULT_RANDOM_STATE = 42
DEFAULT_TEST_SIZE = 0.2


def stratified_split(
    X: pd.DataFrame,
    y: pd.Series,
    test_size: float = DEFAULT_TEST_SIZE,
    random_state: int = DEFAULT_RANDOM_STATE,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.Series, pd.Series]:
    """Perform a reproducible stratified train/test split."""
    return train_test_split(
        X,
        y,
        test_size=test_size,
        random_state=random_state,
        stratify=y,
    )
