"""Utilities for the small WANDS whole-catalog retrieval sanity check.

The experiment deliberately remains separate from the fixed-candidate headline
benchmark.  Labels are used only for fold-wise parameter selection, query
stratification, calibration sampling, and post-retrieval analysis; they never
enter a full-catalog retrieval score.
"""

from __future__ import annotations

import hashlib
import math
from typing import Iterable, Mapping, Sequence

import numpy as np
import pandas as pd
from scipy import sparse

from embedding_ft.wands_benchmark_utils import clean_text, ndcg_at_k
from embedding_ft.wands_heterogeneous_ablation import (
    classify_feature_key,
    feature_value_is_usable,
    parse_feature_pairs,
)


WANDS_TO_SANITY_GRADE = {
    "Exact": "Good",
    "Partial": "More-or-less",
    "Irrelevant": "Bad",
}
SANITY_GRADE_TO_GAIN = {"Good": 2, "More-or-less": 1, "Bad": 0}


def minmax_vector(values: np.ndarray) -> np.ndarray:
    """Min-max normalize one score vector, returning zeros if it is constant."""

    values = np.asarray(values, dtype=np.float32)
    if values.ndim != 1:
        raise ValueError("minmax_vector expects a one-dimensional array")
    if values.size == 0:
        raise ValueError("minmax_vector expects at least one score")
    if not np.isfinite(values).all():
        raise ValueError("scores must be finite")
    low = float(values.min())
    high = float(values.max())
    if high <= low:
        return np.zeros_like(values, dtype=np.float32)
    return ((values - low) / (high - low)).astype(np.float32)


def minmax_rows(values: np.ndarray) -> np.ndarray:
    """Row-wise min-max normalization for query-by-product score matrices."""

    values = np.asarray(values, dtype=np.float32)
    if values.ndim != 2 or not np.isfinite(values).all():
        raise ValueError("values must be a finite two-dimensional matrix")
    low = values.min(axis=1, keepdims=True)
    high = values.max(axis=1, keepdims=True)
    scale = high - low
    output = np.zeros_like(values, dtype=np.float32)
    np.divide(values - low, scale, out=output, where=scale > 0)
    return output


def deterministic_topk(
    scores: np.ndarray,
    product_ids: Sequence[str],
    k: int,
) -> np.ndarray:
    """Return score-descending indices with product ID as a stable tie-break."""

    scores = np.asarray(scores)
    product_ids = np.asarray(product_ids, dtype=str)
    if scores.ndim != 1 or len(scores) != len(product_ids):
        raise ValueError("scores and product_ids must be aligned vectors")
    if k <= 0:
        raise ValueError("k must be positive")
    return np.lexsort((product_ids, -scores))[: min(k, len(scores))]


def heterogeneous_one_hop_signal(
    attribute_matrix: sparse.csr_matrix,
    seed_indices: Sequence[int],
) -> np.ndarray:
    """Compute X X^T z using the same unscaled seed sum as notebook 05."""

    matrix = attribute_matrix.tocsr().astype(np.float32)
    seeds = np.asarray(seed_indices, dtype=np.int64)
    if seeds.ndim != 1 or len(seeds) == 0:
        raise ValueError("at least one seed is required")
    if seeds.min() < 0 or seeds.max() >= matrix.shape[0]:
        raise IndexError("seed index is outside the product matrix")
    attribute_signal = np.asarray(matrix[seeds].sum(axis=0)).ravel()
    return np.asarray(matrix @ attribute_signal).ravel().astype(np.float32)


def batch_heterogeneous_one_hop_signals(
    attribute_matrix: sparse.csr_matrix,
    seed_indices: np.ndarray,
) -> np.ndarray:
    """Compute one-hop signals for a query batch without query-by-query loops.

    ``seed_indices`` is a two-dimensional query-by-seed array.  Each seed has
    unit mass, matching :func:`heterogeneous_one_hop_signal` and notebook 05.
    The returned dense matrix is query-by-product and is intended for the small
    validation/query batches in this sanity check, not for all query-product
    Cartesian pairs.
    """

    matrix = attribute_matrix.tocsr().astype(np.float32)
    seeds = np.asarray(seed_indices, dtype=np.int64)
    if seeds.ndim != 2 or seeds.shape[0] == 0 or seeds.shape[1] == 0:
        raise ValueError("seed_indices must be a non-empty two-dimensional array")
    if seeds.min() < 0 or seeds.max() >= matrix.shape[0]:
        raise IndexError("seed index is outside the product matrix")
    rows = np.repeat(np.arange(seeds.shape[0], dtype=np.int32), seeds.shape[1])
    selector = sparse.csr_matrix(
        (
            np.ones(seeds.size, dtype=np.float32),
            (rows, seeds.reshape(-1)),
        ),
        shape=(seeds.shape[0], matrix.shape[0]),
        dtype=np.float32,
    )
    attribute_signals = selector @ matrix
    return (attribute_signals @ matrix.T).toarray().astype(np.float32)


def mean_query_ndcg20(
    pairs: pd.DataFrame,
    scores: np.ndarray,
    query_ids: Iterable[str],
) -> float:
    """Mean graded nDCG@20 for the requested queries, excluding zero-IDCG rows."""

    scores = np.asarray(scores, dtype=np.float32)
    if len(scores) != len(pairs):
        raise ValueError("scores must align to pairs")
    wanted = set(map(str, query_ids))
    values: list[float] = []
    gains = {"Exact": 2.0, "Partial": 1.0, "Irrelevant": 0.0}
    for query_id, group in pairs.groupby("query_id", sort=False):
        if str(query_id) not in wanted:
            continue
        positions = group.index.to_numpy()
        value = ndcg_at_k(
            group["label"].map(gains).to_numpy(dtype=np.float32),
            scores[positions],
            group["product_id"].astype(str).to_numpy(),
            20,
        )
        if math.isfinite(value):
            values.append(float(value))
    return float(np.mean(values)) if values else math.nan


def semantic_type_detail_mask(query_types: pd.DataFrame) -> pd.Series:
    """Identify the existing manually reviewed type-plus-detail annotation."""

    required = {"query_type", "reason"}
    if not required.issubset(query_types.columns):
        raise ValueError(f"query type table is missing {sorted(required)}")
    return query_types["query_type"].eq("detailed") & query_types[
        "reason"
    ].str.contains("together with", case=False, na=False)


def _seeded_order_key(seed: int, query_id: str) -> str:
    return hashlib.sha256(f"{seed}\0{query_id}".encode("utf-8")).hexdigest()


def select_balanced_queries(
    candidates: pd.DataFrame,
    *,
    per_group: int = 20,
    seed: int = 42,
    folds: Sequence[int] = (0, 1, 2, 3, 4),
) -> pd.DataFrame:
    """Select equal win/non-win, fold-balanced type-plus-detail queries.

    The caller supplies a semantic ``type_detail_preferred`` flag that is
    independent of method performance.  Within each stratum and fold, selection
    follows a seeded hash order rather than effect magnitude.
    """

    required = {
        "query_id",
        "fold_id",
        "performance_group",
        "type_detail_preferred",
    }
    if not required.issubset(candidates.columns):
        raise ValueError(f"candidates are missing {sorted(required)}")
    groups = ("graph_win", "graph_no_win")
    if per_group % len(folds):
        raise ValueError("per_group must be divisible by the number of folds")
    per_fold = per_group // len(folds)
    selected: list[pd.DataFrame] = []
    for group_name in groups:
        for fold in folds:
            subset = candidates[
                candidates["performance_group"].eq(group_name)
                & candidates["fold_id"].eq(fold)
                & candidates["type_detail_preferred"].astype(bool)
            ].copy()
            if len(subset) < per_fold:
                raise ValueError(
                    f"Not enough preferred queries for {group_name}/fold={fold}: "
                    f"need {per_fold}, found {len(subset)}"
                )
            subset["selection_order_key"] = subset["query_id"].astype(str).map(
                lambda value: _seeded_order_key(seed, value)
            )
            selected.append(
                subset.sort_values(
                    ["selection_order_key", "query_id"], kind="stable"
                ).head(per_fold)
            )
    output = pd.concat(selected, ignore_index=True)
    if output["query_id"].astype(str).duplicated().any():
        raise RuntimeError("query selection contains duplicates")
    if output.groupby("performance_group").size().to_dict() != {
        "graph_no_win": per_group,
        "graph_win": per_group,
    }:
        raise RuntimeError("query-group balance failed")
    return output.sort_values(
        ["performance_group", "fold_id", "selection_order_key"], kind="stable"
    ).reset_index(drop=True)


def summarize_semantic_features(raw: object, max_features: int = 6) -> str:
    """Return a small, query-independent display of cleaned semantic features."""

    if max_features <= 0:
        raise ValueError("max_features must be positive")
    priority_fragments = (
        "producttype",
        "type",
        "color",
        "material",
        "size",
        "style",
        "shape",
        "capacity",
        "finish",
        "pattern",
        "construction",
        "features",
    )
    pairs: list[tuple[int, str, str]] = []
    seen: set[tuple[str, str]] = set()
    for key, value in parse_feature_pairs(raw):
        item = (key, value)
        if item in seen:
            continue
        seen.add(item)
        if classify_feature_key(key) != "semantic" or not feature_value_is_usable(value):
            continue
        priority = len(priority_fragments)
        for index, fragment in enumerate(priority_fragments):
            if fragment in key:
                priority = index
                break
        pairs.append((priority, key, value))
    pairs.sort(key=lambda item: (item[0], item[1], item[2]))
    return "; ".join(f"{key}={value}" for _, key, value in pairs[:max_features])


def build_top20_pool(
    selected_queries: pd.DataFrame,
    products: pd.DataFrame,
    labels: pd.DataFrame,
    hybrid_rows: pd.DataFrame,
    graph_rows: pd.DataFrame,
) -> pd.DataFrame:
    """Create a deduplicated audit pool from the two complete top-20 lists."""

    key = ["query_id", "product_id"]
    for name, frame in (("hybrid", hybrid_rows), ("graph", graph_rows)):
        if frame.duplicated(key).any():
            raise ValueError(f"{name} top-20 contains duplicate pairs")
        if not frame.groupby("query_id").size().eq(20).all():
            raise ValueError(f"{name} must contain exactly 20 rows per query")

    hybrid = hybrid_rows[key + ["rank", "score"]].rename(
        columns={"rank": "hybrid_rank", "score": "hybrid_score"}
    )
    graph = graph_rows[key + ["rank", "score", "is_one_hop_neighbor"]].rename(
        columns={
            "rank": "graph_rank",
            "score": "graph_score",
            "is_one_hop_neighbor": "graph_is_one_hop_neighbor",
        }
    )
    pool = hybrid.merge(graph, on=key, how="outer", validate="one_to_one")
    pool["in_hybrid_top20"] = pool["hybrid_rank"].notna()
    pool["in_graph_top20"] = pool["graph_rank"].notna()
    pool["retrieval_membership"] = np.select(
        [
            pool["in_hybrid_top20"] & pool["in_graph_top20"],
            pool["in_graph_top20"],
        ],
        ["shared", "graph_only"],
        default="hybrid_only",
    )
    query_columns = [
        "query_id",
        "query",
        "query_class",
        "fold_id",
        "performance_group",
        "labelled_graph_ndcg@20",
        "labelled_hybrid_ndcg@20",
        "labelled_delta_graph_minus_hybrid",
    ]
    pool = pool.merge(
        selected_queries[query_columns],
        on="query_id",
        how="left",
        validate="many_to_one",
    ).merge(
        products[
            [
                "product_id",
                "product_name",
                "product_class",
                "product_features",
                "product_description",
            ]
        ],
        on="product_id",
        how="left",
        validate="many_to_one",
    )
    label_columns = ["query_id", "product_id", "label", "label_conflict"]
    pool = pool.merge(
        labels[label_columns], on=key, how="left", validate="one_to_one"
    )
    pool = pool.rename(
        columns={
            "product_name": "product_title",
            "label": "existing_wands_label",
        }
    )
    pool["existing_label_status"] = np.where(
        pool["existing_wands_label"].notna(), "labelled", "unlabelled"
    )
    pool["key_features"] = pool["product_features"].map(
        summarize_semantic_features
    )
    pool["short_description"] = pool["product_description"].map(
        lambda value: clean_text(value, max_chars=500)
    )
    pool = pool.sort_values(
        ["query_id", "retrieval_membership", "product_id"], kind="stable"
    ).reset_index(drop=True)
    pool["judgment_id"] = [f"WFC-{index:04d}" for index in range(1, len(pool) + 1)]
    return pool


def sample_calibration_pairs(
    labels_with_metadata: pd.DataFrame,
    *,
    total: int = 100,
    seed: int = 42,
) -> pd.DataFrame:
    """Draw a near-balanced WANDS-label calibration sample deterministically."""

    if total < 3:
        raise ValueError("calibration sample must contain all three WANDS labels")
    labels_order = ("Exact", "Partial", "Irrelevant")
    base, remainder = divmod(total, len(labels_order))
    quotas = {
        label: base + (1 if index < remainder else 0)
        for index, label in enumerate(labels_order)
    }
    rows: list[pd.DataFrame] = []
    for label in labels_order:
        subset = labels_with_metadata[labels_with_metadata["label"].eq(label)].copy()
        if len(subset) < quotas[label]:
            raise ValueError(f"not enough {label} calibration pairs")
        subset["_order"] = (
            subset["query_id"].astype(str)
            + "\0"
            + subset["product_id"].astype(str)
        ).map(lambda value: _seeded_order_key(seed, value))
        rows.append(subset.sort_values(["_order"], kind="stable").head(quotas[label]))
    output = pd.concat(rows, ignore_index=True).drop(columns="_order")
    output["calibration_grade"] = output["label"].map(WANDS_TO_SANITY_GRADE)
    return output


def validate_blind_view(frame: pd.DataFrame) -> None:
    """Fail if a judging view exposes retrieval or hidden-label information."""

    forbidden_fragments = (
        "method",
        "rank",
        "score",
        "hybrid",
        "graph",
        "existing",
        "wands_label",
        "calibration",
        "membership",
        "source_label",
    )
    offenders = [
        column
        for column in frame.columns
        if any(fragment in column.casefold() for fragment in forbidden_fragments)
    ]
    if offenders:
        raise ValueError(f"blind view leaks hidden information: {offenders}")


def grade_distribution(frame: pd.DataFrame, column: str) -> dict[str, int]:
    """Return all three grade counts in stable rubric order."""

    counts = frame[column].value_counts().to_dict()
    return {
        grade: int(counts.get(grade, 0))
        for grade in ("Good", "More-or-less", "Bad")
    }
