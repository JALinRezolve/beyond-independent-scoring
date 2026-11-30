import numpy as np
import pandas as pd
from scipy import sparse

from embedding_ft.wands_attribute_corruption import (
    candidate_one_hop_signals,
    class_only_seed_signals,
    corrupt_incidence_by_row_permutation,
)
from embedding_ft.wands_benchmark_utils import heterogeneous_seed_signals


def test_corruption_preserves_both_degree_sequences_and_relation_degrees():
    matrix = sparse.csr_matrix(
        np.asarray(
            [
                [1, 0, 1, 0],
                [0, 1, 0, 1],
                [1, 0, 0, 1],
                [0, 1, 1, 0],
            ],
            dtype=np.float32,
        )
    )
    keys = ["class", "class", "color", "color"]
    corrupted, report = corrupt_incidence_by_row_permutation(
        matrix,
        keys,
        corruption_rate=1.0,
        seed=42,
    )
    assert report.row_degrees_preserved
    assert report.column_degrees_preserved
    assert report.binary_incidence_preserved
    assert report.realized_edge_change_rate > 0
    np.testing.assert_array_equal(
        np.asarray(matrix[:, :2].sum(axis=1)),
        np.asarray(corrupted[:, :2].sum(axis=1)),
    )
    np.testing.assert_array_equal(
        np.asarray(matrix[:, 2:].sum(axis=1)),
        np.asarray(corrupted[:, 2:].sum(axis=1)),
    )


def test_zero_corruption_is_exact_identity():
    matrix = sparse.eye(5, dtype=np.float32, format="csr")
    corrupted, report = corrupt_incidence_by_row_permutation(
        matrix,
        ["class"] * 5,
        corruption_rate=0,
        seed=9,
    )
    assert (matrix != corrupted).nnz == 0
    assert report.realized_edge_change_rate == 0


def test_stratified_class_corruption_never_crosses_strata():
    matrix = sparse.eye(6, dtype=np.float32, format="csr")
    strata = np.asarray(["a", "a", "a", "b", "b", "b"])
    corrupted, _ = corrupt_incidence_by_row_permutation(
        matrix,
        ["class"] * 6,
        corruption_rate=1,
        seed=7,
        row_strata=strata,
    )
    rows, columns = corrupted.nonzero()
    assert all(strata[row] == strata[column] for row, column in zip(rows, columns))


def _toy_pairs():
    return pd.DataFrame(
        {
            "query_id": ["q1", "q1", "q1", "q2", "q2"],
            "product_id": ["p0", "p1", "p2", "p1", "p3"],
        }
    )


def test_optimized_one_hop_matches_reference_implementation():
    pairs = _toy_pairs()
    scores = np.asarray([0.9, 0.5, 0.2, 0.8, 0.1], dtype=np.float32)
    matrix = sparse.csr_matrix(
        np.asarray(
            [
                [1, 0, 1],
                [1, 1, 0],
                [0, 1, 1],
                [0, 0, 1],
            ],
            dtype=np.float32,
        )
    )
    index = {f"p{i}": i for i in range(4)}
    expected = heterogeneous_seed_signals(
        pairs,
        scores,
        matrix,
        index,
        seed_counts=(1, 2),
        hop_depths=(1,),
    )
    actual = candidate_one_hop_signals(
        pairs,
        scores,
        matrix,
        index,
        seed_counts=(1, 2),
    )
    for key in expected:
        np.testing.assert_allclose(actual[key], expected[key])


def test_class_only_closed_form_matches_reference_for_two_hops():
    pairs = _toy_pairs()
    scores = np.asarray([0.9, 0.5, 0.2, 0.8, 0.1], dtype=np.float32)
    matrix = sparse.csr_matrix(
        np.asarray(
            [
                [1, 0],
                [1, 0],
                [0, 1],
                [0, 1],
            ],
            dtype=np.float32,
        )
    )
    index = {f"p{i}": i for i in range(4)}
    expected = heterogeneous_seed_signals(
        pairs,
        scores,
        matrix,
        index,
        seed_counts=(1, 2),
        hop_depths=(1, 2),
        hop_decay=0.5,
    )
    actual = class_only_seed_signals(
        pairs,
        scores,
        matrix,
        index,
        seed_counts=(1, 2),
        hop_depths=(1, 2),
        hop_decay=0.5,
    )
    for key in expected:
        np.testing.assert_allclose(actual[key], expected[key])
