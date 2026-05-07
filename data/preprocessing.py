from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

from src.data.dataset import Schema


def split_dataframe(
    df: pd.DataFrame,
    val_fraction: float = 0.15,
    test_fraction: float = 0.15,
    seed: int = 42,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Split df into train / val / test with no overlap.

    Args:
        df: Full dataset.
        val_fraction: Fraction of total data held out for validation.
        test_fraction: Fraction of total data held out for test.
        seed: Random seed for reproducibility.

    Returns:
        (train_df, val_df, test_df)
    """
    n = len(df)
    test_size = int(n * test_fraction)
    val_size = int(n * val_fraction)

    train_val, test_df = train_test_split(df, test_size=test_size, random_state=seed)
    train_df, val_df = train_test_split(train_val, test_size=val_size, random_state=seed)

    return train_df.reset_index(drop=True), val_df.reset_index(drop=True), test_df.reset_index(drop=True)


def rank_transform(
    train_df: pd.DataFrame,
    schema: Schema,
    other_dfs: list[pd.DataFrame] | None = None,
) -> tuple[pd.DataFrame, ...]:
    """Rank-transform numerical columns using ranks fit on train_df.

    Ranks are normalised to [0, 1] by dividing by (n_train - 1) so values
    are comparable across splits. Non-numerical columns are left unchanged.
    Test/val values are clipped to [0, 1] (handles out-of-range values).

    Args:
        train_df: Training split — rank statistics are derived from this.
        schema: Dataset schema.
        other_dfs: Additional splits (val, test) to transform with train ranks.

    Returns:
        Tuple of (train_transformed, *other_transformed) DataFrames.
    """
    num_cols = schema.numerical_cols
    n_train = len(train_df)

    # Compute fractional rank on training data (average method for ties).
    train_out = train_df.copy()
    train_out[num_cols] = train_df[num_cols].rank(method="average") / n_train

    results: list[pd.DataFrame] = [train_out]

    if other_dfs:
        # For val/test: map each value to its fractional rank in the training distribution.
        # Use searchsorted on sorted train values for efficiency.
        sorted_train: dict[str, np.ndarray] = {
            col: np.sort(train_df[col].values) for col in num_cols
        }
        for df in other_dfs:
            out = df.copy()
            for col in num_cols:
                positions = np.searchsorted(sorted_train[col], df[col].values)
                out[col] = np.clip(positions / n_train, 0.0, 1.0)
            results.append(out)

    return tuple(results)


def standardize_target(
    train_df: pd.DataFrame,
    schema: Schema,
    other_dfs: list[pd.DataFrame] | None = None,
) -> tuple[tuple[pd.DataFrame, ...], float, float]:
    """Standardize the target column using train mean and std.

    Args:
        train_df: Training split.
        schema: Dataset schema.
        other_dfs: Additional splits to transform.

    Returns:
        (tuple of transformed DataFrames, train_mean, train_std)
    """
    col = schema.target_col
    mean = float(train_df[col].mean())
    std = float(train_df[col].std())

    def _transform(df: pd.DataFrame) -> pd.DataFrame:
        out = df.copy()
        out[col] = (df[col] - mean) / std
        return out

    dfs = tuple(_transform(d) for d in [train_df] + (other_dfs or []))
    return dfs, mean, std