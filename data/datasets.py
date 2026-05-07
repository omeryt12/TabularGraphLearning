from dataclasses import dataclass
from typing import Literal

import numpy as np
import pandas as pd
from sklearn.datasets import fetch_california_housing
from sklearn.datasets import fetch_openml


FeatureType = Literal["numerical", "categorical", "target"]


@dataclass
class Schema:
    """Describes column roles and types in a table."""
    feature_names: list[str]          # all non-target columns, in order
    feature_types: dict[str, FeatureType]  # col -> type for every column incl. target
    target_col: str

    @property
    def numerical_cols(self) -> list[str]:
        return [c for c in self.feature_names if self.feature_types[c] == "numerical"]

    @property
    def categorical_cols(self) -> list[str]:
        return [c for c in self.feature_names if self.feature_types[c] == "categorical"]

    @property
    def non_target_cols(self) -> list[str]:
        return self.feature_names  # feature_names already excludes target
    

def load_mushroom() -> tuple[pd.DataFrame, Schema]:
    """Load the UCI Mushroom dataset.

    ~8124 rows, 22 categorical features, binary target (edible 'e' vs poisonous 'p').
    All features are categorical; no missing values after the standard preprocessing
    (the original 'stalk-root' column has '?' values that we treat as a category).

    Returns
    -------
    df : pd.DataFrame
        Full table with feature columns and the target column.
    schema : Schema
        Schema describing column roles and types.
    """
    bunch = fetch_openml(name="mushroom", version=1, as_frame=True, parser="auto")
    df: pd.DataFrame = bunch.frame.copy()

    target_col = "class"
    assert target_col in df.columns, f"expected target column {target_col!r} in dataframe"

    # Cast everything to string-categorical to be explicit and avoid dtype surprises.
    # '?' values in stalk-root become a regular category, which is the conventional
    # treatment for this dataset.
    for col in df.columns:
        df[col] = df[col].astype("string").fillna("?").astype("category")

    feature_names = [c for c in df.columns if c != target_col]
    feature_types: dict[str, FeatureType] = {c: "categorical" for c in feature_names}
    feature_types[target_col] = "target"

    schema = Schema(
        feature_names=feature_names,
        feature_types=feature_types,
        target_col=target_col,
    )
    return df, schema

