import numpy as np
import pandas as pd
import torch
from torch_geometric.data import HeteroData
from collections import defaultdict
from src.config import GraphConfig
from src.data.datasets import Schema

def categorial_edges(
    values: np.ndarray,
    k: int,
    rng: np.random.Generator
) -> tuple[np.ndarray, np.ndarray]:
    """Build kNN edges for one categorical feature column.

    Args:
        values: 1-D array of (rank-transformed) feature values, shape (n,).
        k: Number of nearest neighbours per row.
        rng: Numpy random generator for reproducible sampling.

    Returns:
        (src, dst) arrays of shape (E,) each.
    """
    n = len(values)
    value_to_rows: dict = defaultdict(list)
    for i, v in enumerate(values):
        value_to_rows[v].append(i)
    
    src_list, dst_list = [], []
    for i, v in enumerate(values):
        pool = value_to_rows[v]
        candidates = [j for j in pool if j != i]
        if not candidates:
            continue
        chosen = rng.choice(
            candidates,
            size=min(k, len(candidates)),
            replace=False,
        )
        src_list.append(np.full(len(chosen), i))
        dst_list.append(chosen)
    
    if not src_list:
        return np.array([], dtype=np.int64), np.array([], dtype=np.int64)
    
    src = np.concatenate(src_list)
    dst = np.concatenate(dst_list)

    edges = np.unique(np.stack([src, dst], axis=1), axis=0)
    return edges[:, 0], edges[:, 1]

def numerical_edges(
    values: np.ndarray,
    k: int
) -> tuple[np.ndarray, np.ndarray]:
    """Build kNN edges for one numerical feature column.

    Args:
        values: 1-D array of (rank-transformed) feature values, shape (n,).
        k: Number of nearest neighbours per row.

    Returns:
        (src, dst) arrays of shape (E,) each.
    """
    
    n = len(values)
    k = min(k, n - 1)

    order = np.argsort(values)
    sorted_vals = values[order]

    src_list, dst_list = [], []
    for idx in range(n):
        pos = np.searchsorted(sorted_vals, values[idx])
        lo = max(0, pos - k)
        hi = min(n, pos + k + 1)
        candidates = order[lo:hi]
        dists = np.abs(values[candidates] - values[idx])
        candidates = candidates[candidates != idx] 
        nn_idx = np.argsort(dists)[:k]
        neighbours = candidates[nn_idx]
        src_list.append(np.full(len(neighbours), idx))
        dst_list.append(neighbours)
    
    src = np.concatenate(src_list)
    dst = np.concatenate(dst_list)

    edges = np.unique(np.stack([src, dst], axis=1), axis=0)
    return edges[:, 0], edges[:, 1]


def build_tabular_graph(
    df: pd.DataFrame,
    schema: Schema,
    cfg: GraphConfig,
    seed: int = 42,
) -> HeteroData:

    """Build tabular graph from a DataFrame.

    Args:
        df: DataFrame with rank-transformed numerical columns and standardised
            target. Categorical columns should be their raw category values.
        schema: Column schema.
        cfg: Graph construction hyperparameters.
        seed: RNG seed for categorical neighbour sampling.

    Returns:
        PyG HeteroData with node type "row" and one edge type per feature.
        Each edge_index has shape (2, E_f).
    """

    n = len(df)
    rng = np.random.default_rng(seed)
    data = HeteroData()
    data["row"].num_nodes = n

    for col in schema.non_target_cols:
        ftype = schema.feature_types[col]
        if ftype == "numerical":
            src, dst = numerical_edges(
                values=df[col].values.astype(np.float32),
                k=cfg.k_num,
            )
        elif ftype == "categorical":
            src, dst = categorial_edges(
                values=df[col].values,
                k=cfg.k_cat,
                rng=rng,
            )
        else:
            continue

        edge_index = torch.tensor(np.stack([src, dst], axis=0), dtype=torch.long)
        data[("row", col, "row")].edge_index = edge_index

    target_col = schema.target_col
    src, dst = categorial_edges(
        values=df[target_col].values,
        k=cfg.k_cat,
        rng=rng,
    )
    data[("row", target_col, "row")].edge_index = torch.tensor(
        np.stack([src, dst], axis=0), dtype=torch.long
    )

    return data

    


