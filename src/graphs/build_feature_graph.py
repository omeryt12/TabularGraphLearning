from collections import defaultdict

import numpy as np
import torch
from torch_geometric.data import HeteroData

from src.config import GraphConfig
from src.data.datasets import Schema

CO_OCCURENCE_TYPES = ("hh", "ht", "th", "tt")


def co_occurrence_counts(
    tab_graph: HeteroData,
    features: list[str],
) -> dict[tuple[str, str, str], np.ndarray]:
    """Compute co-occurrence count matrices for all (f, f') pairs.

    Returns a dict mapping edge-type-name -> (n_features, n_features) count matrix.
    Matrix[i, j] = count for the (features[i], features[j]) pair.
    """
    n_feat = len(features)
    feat_idx = {f: i for i, f in enumerate(features)}

    # For each feature, collect sets of (head_rows, tail_rows).
    heads: dict[str, set] = {}
    tails: dict[str, set] = {}
    for feat in features:
        et = ("row", feat, "row")
        if et not in tab_graph.edge_types:
            heads[feat] = set()
            tails[feat] = set()
            continue
        ei = tab_graph[et].edge_index  # (2, E)
        heads[feat] = set(ei[0].tolist())
        tails[feat] = set(ei[1].tolist())
    
    counts = {t: np.zeros((n_feat, n_feat), dtype=np.int64) for t in CO_OCCURENCE_TYPES}
    for i, fi in enumerate(features):
        for j, fj in enumerate(features):
            if i == j:
                continue
            counts["hh"][i, j] = len(heads[fi] & heads[fj])
            counts["ht"][i, j] = len(heads[fi] & tails[fj])
            counts["th"][i, j] = len(tails[fi] & heads[fj])
            counts["tt"][i, j] = len(tails[fi] & tails[fj])

    return counts

def build_feature_graph(
    tab_graph: HeteroData,
    schema: Schema,
    cfg: GraphConfig,
) -> HeteroData:
    """Build the meta-graph over feature nodes from the primary graph.

        Args:
            primary: Primary row-row graph (output of build_primary_graph).
            schema: Dataset schema.
            cfg: Graph construction hyperparameters.

        Returns:
            PyG HeteroData with node type "feature" and typed edge types.
            data["feature"].num_nodes == len(schema.non_target_cols) + 1 (target included).
            data["feature"].name maps integer indices back to column names.
    """
    features = schema.non_target_cols + [schema.target_col]
    n_feat = len(features)
    feat_idx = {f: i for i, f in enumerate(features)}

    data = HeteroData()
    data["feature"].num_nodes = n_feat
    data["feature"].names = features  # list[str], index -> column name

    counts = co_occurrence_counts(tab_graph, features)
    src_list = []
    dst_list = []
    weight_list = []

    for i, f_i in enumerate(features):
        for j, f_j in enumerate(features):
            if i == j:
                continue  # no self-loops in the meta-graph (NBFNet handles self-conditioning via init)
            c = float(counts[i, j])
            if c <= 0:
                continue
            src_list.append(i)
            dst_list.append(j)
            weight_list.append(c)

    if src_list:
        edge_index = torch.tensor([src_list, dst_list], dtype=torch.long)
        edge_weight = torch.tensor(weight_list, dtype=torch.float)
    else:
        # Edge case: no co-occurrences at all (degenerate table). Emit empty edges
        # so downstream code doesn't have to special-case missing edge_index.
        edge_index = torch.empty((2, 0), dtype=torch.long)
        edge_weight = torch.empty((0,), dtype=torch.float)

    data["feature", "co_occurs", "feature"].edge_index = edge_index
    data["feature", "co_occurs", "feature"].edge_weight = edge_weight

    return data




  



