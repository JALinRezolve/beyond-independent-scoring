"""Degree-preserving attribute corruption for the WANDS graph benchmark."""

from __future__ import annotations

from collections.abc import Iterable, Sequence
from dataclasses import asdict, dataclass

import numpy as np
import pandas as pd
from scipy import sparse


@dataclass(frozen=True)
class CorruptionReport:
    """Audit record for one corrupted binary incidence matrix."""

    requested_rate: float
    realized_edge_change_rate: float
    edges: int
    unchanged_edges: int
    changed_edges: int
    selected_rows: int
    eligible_blocks: int
    skipped_small_blocks: int
    row_degrees_preserved: bool
    column_degrees_preserved: bool
    binary_incidence_preserved: bool

    def to_dict(self) -> dict[str, int | float | bool]:
        return asdict(self)


def feature_relation_key(name: str) -> str:
    """Return the feature-key relation represented by an attribute-node name."""

    if not name.startswith("feature::"):
        raise ValueError(f"Not a semantic feature node: {name}")
    body = name.removeprefix("feature::")
    return body.split("=", 1)[0]


def coarse_category_labels(category_hierarchy: Iterable[object]) -> np.ndarray:
    """Extract the first WANDS category-hierarchy component for stratification."""

    labels: list[str] = []
    for value in category_hierarchy:
        text = "" if pd.isna(value) else str(value).strip()
        labels.append(text.split("/", 1)[0].strip().casefold() or "__missing__")
    return np.asarray(labels, dtype=object)


def split_class_and_feature_columns(
    matrix: sparse.spmatrix,
    names: Sequence[str],
) -> tuple[sparse.csr_matrix, np.ndarray, sparse.csr_matrix, np.ndarray]:
    """Split an A6 matrix into product-class and semantic-feature blocks."""

    names_array = np.asarray(names, dtype=object)
    if matrix.shape[1] != len(names_array):
        raise ValueError("Attribute names must align one-to-one with matrix columns")
    class_mask = np.fromiter(
        (str(name).startswith("class::") for name in names_array),
        dtype=bool,
        count=len(names_array),
    )
    feature_mask = np.fromiter(
        (str(name).startswith("feature::") for name in names_array),
        dtype=bool,
        count=len(names_array),
    )
    if np.any(~(class_mask | feature_mask)):
        unexpected = names_array[~(class_mask | feature_mask)][:5].tolist()
        raise ValueError(f"Unexpected A6 attribute-node types: {unexpected}")
    return (
        matrix[:, class_mask].tocsr().astype(np.float32),
        names_array[class_mask],
        matrix[:, feature_mask].tocsr().astype(np.float32),
        names_array[feature_mask],
    )


def combine_attribute_blocks(
    class_matrix: sparse.spmatrix,
    feature_matrix: sparse.spmatrix,
) -> sparse.csr_matrix:
    """Reassemble the class and semantic-feature blocks in A6 column order."""

    if class_matrix.shape[0] != feature_matrix.shape[0]:
        raise ValueError("Class and feature blocks must have the same product rows")
    return sparse.hstack(
        [class_matrix, feature_matrix],
        format="csr",
        dtype=np.float32,
    )


def incidence_change_report(
    original: sparse.spmatrix,
    corrupted: sparse.spmatrix,
    requested_rate: float,
    selected_rows: int = 0,
    eligible_blocks: int = 0,
    skipped_small_blocks: int = 0,
) -> CorruptionReport:
    """Compare two binary incidence matrices and audit degree invariants."""

    left = original.tocsr().astype(np.float32)
    right = corrupted.tocsr().astype(np.float32)
    if left.shape != right.shape:
        raise ValueError("Incidence matrices must have identical shapes")
    row_preserved = np.array_equal(np.diff(left.indptr), np.diff(right.indptr))
    column_preserved = np.array_equal(
        np.asarray(left.sum(axis=0)).ravel(),
        np.asarray(right.sum(axis=0)).ravel(),
    )
    binary_preserved = bool(
        right.nnz == left.nnz
        and (right.nnz == 0 or np.allclose(right.data, 1.0))
    )
    unchanged = int(left.multiply(right).nnz)
    changed = int(left.nnz - unchanged)
    return CorruptionReport(
        requested_rate=float(requested_rate),
        realized_edge_change_rate=float(changed / left.nnz) if left.nnz else 0.0,
        edges=int(left.nnz),
        unchanged_edges=unchanged,
        changed_edges=changed,
        selected_rows=int(selected_rows),
        eligible_blocks=int(eligible_blocks),
        skipped_small_blocks=int(skipped_small_blocks),
        row_degrees_preserved=row_preserved,
        column_degrees_preserved=column_preserved,
        binary_incidence_preserved=binary_preserved,
    )


def _selected_count(size: int, rate: float) -> int:
    if size < 2 or rate <= 0:
        return 0
    if rate >= 1:
        return size
    selected = int(round(rate * size))
    if selected == 1:
        selected = 2 if rate * size >= 1 else 0
    return min(selected, size)


def corrupt_incidence_by_row_permutation(
    matrix: sparse.spmatrix,
    relation_keys: Sequence[object],
    corruption_rate: float,
    seed: int,
    row_strata: Sequence[object] | None = None,
) -> tuple[sparse.csr_matrix, CorruptionReport]:
    """Corrupt product-attribute alignment while preserving both-side degrees.

    Attribute rows are permuted only inside blocks with the same relation key,
    row degree, and optional row stratum. Moving complete within-relation row
    neighborhoods preserves every product's degree for that relation and every
    attribute node's global frequency exactly.
    """

    if not 0 <= corruption_rate <= 1:
        raise ValueError("corruption_rate must lie in [0, 1]")
    original = matrix.tocsr().astype(np.float32)
    original.sum_duplicates()
    original.eliminate_zeros()
    if original.nnz and not np.allclose(original.data, 1.0):
        raise ValueError("Corruption expects a binary count-incidence matrix")
    keys = np.asarray(relation_keys, dtype=object)
    if len(keys) != original.shape[1]:
        raise ValueError("relation_keys must align with matrix columns")
    strata = (
        np.full(original.shape[0], "__all__", dtype=object)
        if row_strata is None
        else np.asarray(row_strata, dtype=object)
    )
    if len(strata) != original.shape[0]:
        raise ValueError("row_strata must align with matrix rows")

    if corruption_rate == 0 or original.nnz == 0:
        return original.copy(), CorruptionReport(
            requested_rate=float(corruption_rate),
            realized_edge_change_rate=0.0,
            edges=int(original.nnz),
            unchanged_edges=int(original.nnz),
            changed_edges=0,
            selected_rows=0,
            eligible_blocks=0,
            skipped_small_blocks=0,
            row_degrees_preserved=True,
            column_degrees_preserved=True,
            binary_incidence_preserved=True,
        )

    coo = original.tocoo(copy=True)
    old_rows = coo.row.astype(np.int64, copy=False)
    columns = coo.col.astype(np.int64, copy=False)
    new_rows = old_rows.copy()
    _, key_codes = np.unique(keys.astype(str), return_inverse=True)
    edge_key_codes = key_codes[columns]
    edge_order = np.argsort(edge_key_codes, kind="stable")
    sorted_codes = edge_key_codes[edge_order]
    starts = np.r_[0, np.flatnonzero(np.diff(sorted_codes)) + 1]
    stops = np.r_[starts[1:], len(edge_order)]
    rng = np.random.default_rng(seed)
    row_map = np.arange(original.shape[0], dtype=np.int64)
    selected_rows_total = 0
    eligible_blocks = 0
    skipped_small_blocks = 0

    for start, stop in zip(starts, stops):
        positions = edge_order[start:stop]
        group_rows = old_rows[positions]
        unique_rows, row_counts = np.unique(group_rows, return_counts=True)
        block_members: dict[tuple[str, int], list[int]] = {}
        for row, degree in zip(unique_rows, row_counts):
            block_members.setdefault((str(strata[row]), int(degree)), []).append(int(row))

        mapped_sources: list[np.ndarray] = []
        for members_list in block_members.values():
            members = np.asarray(members_list, dtype=np.int64)
            count = _selected_count(len(members), corruption_rate)
            if len(members) < 2:
                skipped_small_blocks += 1
                continue
            eligible_blocks += 1
            if count < 2:
                continue
            selected = rng.choice(members, size=count, replace=False)
            rng.shuffle(selected)
            shift = int(rng.integers(1, count))
            targets = np.roll(selected, shift)
            row_map[selected] = targets
            mapped_sources.append(selected)
            selected_rows_total += count

        new_rows[positions] = row_map[group_rows]
        for selected in mapped_sources:
            row_map[selected] = selected

    corrupted = sparse.coo_matrix(
        (np.ones_like(coo.data, dtype=np.float32), (new_rows, columns)),
        shape=original.shape,
        dtype=np.float32,
    ).tocsr()
    corrupted.sum_duplicates()
    corrupted.eliminate_zeros()
    base_report = incidence_change_report(original, corrupted, corruption_rate)
    row_preserved = base_report.row_degrees_preserved
    column_preserved = base_report.column_degrees_preserved
    binary_preserved = base_report.binary_incidence_preserved
    if not (row_preserved and column_preserved and binary_preserved):
        raise RuntimeError("Degree-preserving corruption invariant failed")
    report = CorruptionReport(
        requested_rate=float(corruption_rate),
        realized_edge_change_rate=base_report.realized_edge_change_rate,
        edges=int(original.nnz),
        unchanged_edges=base_report.unchanged_edges,
        changed_edges=base_report.changed_edges,
        selected_rows=selected_rows_total,
        eligible_blocks=eligible_blocks,
        skipped_small_blocks=skipped_small_blocks,
        row_degrees_preserved=row_preserved,
        column_degrees_preserved=column_preserved,
        binary_incidence_preserved=binary_preserved,
    )
    return corrupted, report


def candidate_one_hop_signals(
    pairs: pd.DataFrame,
    baseline_scores: np.ndarray,
    attribute_matrix: sparse.spmatrix,
    product_index: dict[str, int],
    seed_counts: Iterable[int],
) -> dict[tuple[int, int], np.ndarray]:
    """Compute exact one-hop signals without scoring unused catalogue rows."""

    matrix = attribute_matrix.tocsr().astype(np.float32)
    baseline_scores = np.asarray(baseline_scores)
    outputs = {
        (int(seed_count), 1): np.zeros(len(pairs), dtype=np.float32)
        for seed_count in seed_counts
    }
    for _, group in pairs.groupby("query_id", sort=False):
        positions = group.index.to_numpy()
        candidates = np.asarray(
            [product_index[str(pid)] for pid in group["product_id"]],
            dtype=np.int32,
        )
        order = np.lexsort(
            (
                group["product_id"].astype(str).to_numpy(),
                -baseline_scores[positions],
            )
        )
        candidate_matrix = matrix[candidates]
        for seed_count in outputs:
            count = seed_count[0]
            seeds = candidates[order[: min(count, len(order))]]
            attribute_signal = np.asarray(matrix[seeds].sum(axis=0)).ravel()
            outputs[seed_count][positions] = np.asarray(
                candidate_matrix @ attribute_signal
            ).ravel()
    return outputs


def class_only_seed_signals(
    pairs: pd.DataFrame,
    baseline_scores: np.ndarray,
    class_matrix: sparse.spmatrix,
    product_index: dict[str, int],
    seed_counts: Iterable[int],
    hop_depths: Iterable[int] = (1, 2),
    hop_decay: float = 0.5,
) -> dict[tuple[int, int], np.ndarray]:
    """Compute exact one-/two-hop signals for a one-class-edge product graph."""

    matrix = class_matrix.tocsr().astype(np.float32)
    row_degree = np.diff(matrix.indptr)
    if row_degree.max(initial=0) > 1:
        raise ValueError("class_only_seed_signals requires at most one edge per product")
    if matrix.nnz and not np.allclose(matrix.data, 1.0):
        raise ValueError("Class-only weighted rows must have unit nonzero weights")
    row_class = np.full(matrix.shape[0], -1, dtype=np.int32)
    nonzero_rows = np.flatnonzero(row_degree)
    row_class[nonzero_rows] = matrix.indices[matrix.indptr[nonzero_rows]]
    class_degree = np.asarray(matrix.sum(axis=0)).ravel().astype(np.float32)
    seed_counts = tuple(int(value) for value in seed_counts)
    hop_depths = tuple(int(value) for value in hop_depths)
    outputs = {
        (seed_count, hop_depth): np.zeros(len(pairs), dtype=np.float32)
        for seed_count in seed_counts
        for hop_depth in hop_depths
    }
    baseline_scores = np.asarray(baseline_scores)
    for _, group in pairs.groupby("query_id", sort=False):
        positions = group.index.to_numpy()
        candidates = np.asarray(
            [product_index[str(pid)] for pid in group["product_id"]],
            dtype=np.int32,
        )
        candidate_classes = row_class[candidates]
        order = np.lexsort(
            (
                group["product_id"].astype(str).to_numpy(),
                -baseline_scores[positions],
            )
        )
        for seed_count in seed_counts:
            seeds = candidates[order[: min(seed_count, len(order))]]
            valid_seed_classes = row_class[seeds]
            valid_seed_classes = valid_seed_classes[valid_seed_classes >= 0]
            activations = np.bincount(
                valid_seed_classes,
                minlength=matrix.shape[1],
            ).astype(np.float32)
            valid = candidate_classes >= 0
            one_hop = np.zeros(len(candidates), dtype=np.float32)
            one_hop[valid] = activations[candidate_classes[valid]]
            if (seed_count, 1) in outputs:
                outputs[(seed_count, 1)][positions] = one_hop
            if (seed_count, 2) in outputs:
                two_hop = np.zeros(len(candidates), dtype=np.float32)
                two_hop[valid] = (
                    activations[candidate_classes[valid]]
                    * class_degree[candidate_classes[valid]]
                )
                outputs[(seed_count, 2)][positions] = (
                    one_hop + hop_decay * two_hop
                )
    return outputs
