import numpy as np
import pandas as pd
from scipy import sparse

from embedding_ft.wands_full_catalog_sanity import (
    batch_heterogeneous_one_hop_signals,
    build_top20_pool,
    deterministic_topk,
    heterogeneous_one_hop_signal,
    minmax_rows,
    minmax_vector,
    sample_calibration_pairs,
    select_balanced_queries,
    summarize_semantic_features,
    validate_blind_view,
)


def test_minmax_helpers_and_deterministic_topk() -> None:
    assert np.allclose(minmax_vector(np.asarray([2, 4, 6])), [0, 0.5, 1])
    assert np.allclose(minmax_vector(np.asarray([3, 3])), [0, 0])
    rows = minmax_rows(np.asarray([[2, 4, 6], [3, 3, 3]], dtype=np.float32))
    assert np.allclose(rows[0], [0, 0.5, 1])
    assert np.allclose(rows[1], [0, 0, 0])
    order = deterministic_topk(
        np.asarray([0.5, 0.5, 0.4]), np.asarray(["b", "a", "c"]), 2
    )
    assert order.tolist() == [1, 0]


def test_one_hop_signal_matches_xxt_seed_sum() -> None:
    matrix = sparse.csr_matrix(
        np.asarray([[1, 0], [1, 1], [0, 1]], dtype=np.float32)
    )
    signal = heterogeneous_one_hop_signal(matrix, [0, 2])
    assert np.allclose(signal, [1, 2, 1])
    batched = batch_heterogeneous_one_hop_signals(matrix, np.asarray([[0, 2], [1, 1]]))
    assert np.allclose(batched[0], signal)
    assert np.allclose(batched[1], [2, 4, 2])


def test_balanced_query_selection_is_fold_balanced_and_deterministic() -> None:
    rows = []
    for group in ("graph_win", "graph_no_win"):
        for fold in range(5):
            for index in range(6):
                rows.append(
                    {
                        "query_id": f"{group}-{fold}-{index}",
                        "fold_id": fold,
                        "performance_group": group,
                        "type_detail_preferred": index < 5,
                    }
                )
    candidates = pd.DataFrame(rows)
    first = select_balanced_queries(candidates, per_group=20, seed=42)
    second = select_balanced_queries(candidates, per_group=20, seed=42)
    assert first["query_id"].tolist() == second["query_id"].tolist()
    assert first.groupby(["performance_group", "fold_id"]).size().eq(4).all()
    assert first["type_detail_preferred"].all()


def test_feature_summary_is_filtered_and_small() -> None:
    raw = (
        "color:blue|material:wood|style:modern|overallwidth-sidetoside:12|"
        "commercialwarranty:no|shape:round|finish:matte|pattern:striped"
    )
    summary = summarize_semantic_features(raw, max_features=4)
    assert "color=blue" in summary
    assert "material=wood" in summary
    assert "overallwidth" not in summary
    assert "warranty" not in summary
    assert len(summary.split("; ")) == 4


def test_calibration_is_near_balanced() -> None:
    frame = pd.DataFrame(
        [
            {"query_id": str(i), "product_id": str(i), "label": label}
            for label in ("Exact", "Partial", "Irrelevant")
            for i in range(50)
        ]
    )
    sample = sample_calibration_pairs(frame, total=100, seed=42)
    assert sample["label"].value_counts().to_dict() == {
        "Exact": 34,
        "Partial": 33,
        "Irrelevant": 33,
    }
    assert sample["calibration_grade"].notna().all()


def test_blind_view_rejects_method_leakage() -> None:
    validate_blind_view(pd.DataFrame(columns=["judgment_id", "query", "title"]))
    try:
        validate_blind_view(pd.DataFrame(columns=["judgment_id", "graph_rank"]))
    except ValueError as error:
        assert "graph_rank" in str(error)
    else:
        raise AssertionError("method leakage was not rejected")


def test_pool_deduplicates_and_preserves_existing_labels() -> None:
    selected = pd.DataFrame(
        {
            "query_id": ["q"],
            "query": ["blue chair"],
            "query_class": ["Chairs"],
            "fold_id": [0],
            "performance_group": ["graph_win"],
            "labelled_graph_ndcg@20": [0.9],
            "labelled_hybrid_ndcg@20": [0.8],
            "labelled_delta_graph_minus_hybrid": [0.1],
        }
    )
    products = pd.DataFrame(
        {
            "product_id": [str(i) for i in range(30)],
            "product_name": [f"chair {i}" for i in range(30)],
            "product_class": ["Chairs"] * 30,
            "product_features": ["color:blue"] * 30,
            "product_description": ["A chair"] * 30,
        }
    )
    hybrid = pd.DataFrame(
        {
            "query_id": ["q"] * 20,
            "product_id": [str(i) for i in range(20)],
            "rank": range(1, 21),
            "score": np.linspace(1, 0, 20),
        }
    )
    graph = pd.DataFrame(
        {
            "query_id": ["q"] * 20,
            "product_id": [str(i) for i in range(10, 30)],
            "rank": range(1, 21),
            "score": np.linspace(1, 0, 20),
            "is_one_hop_neighbor": [True] * 20,
        }
    )
    labels = pd.DataFrame(
        {
            "query_id": ["q"],
            "product_id": ["0"],
            "label": ["Exact"],
            "label_conflict": [False],
        }
    )
    pool = build_top20_pool(selected, products, labels, hybrid, graph)
    assert len(pool) == 30
    assert pool["retrieval_membership"].value_counts().to_dict() == {
        "shared": 10,
        "hybrid_only": 10,
        "graph_only": 10,
    }
    assert pool.loc[pool["product_id"].eq("0"), "existing_wands_label"].item() == "Exact"

