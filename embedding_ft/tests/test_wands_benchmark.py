from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import sparse

from embedding_ft.data_prep.wands_data_prep import resolve_duplicate_annotations
from embedding_ft.wands_benchmark_utils import (
    graph_seed_signals,
    local_diffusion_scores,
    ndcg_at_k,
)


def test_ndcg_uses_linear_gains_and_deterministic_order() -> None:
    labels = np.array([2.0, 1.0, 0.0])
    product_ids = np.array(["a", "b", "c"])
    assert ndcg_at_k(labels, np.array([3.0, 2.0, 1.0]), product_ids, 20) == 1.0
    assert 0.0 < ndcg_at_k(
        labels, np.array([1.0, 2.0, 3.0]), product_ids, 20
    ) < 1.0
    assert np.isnan(
        ndcg_at_k(np.zeros(3), np.ones(3), product_ids, 20)
    )


def test_duplicate_resolution_keeps_last_and_retains_provenance() -> None:
    raw = pd.DataFrame(
        {
            "annotation_id": [1, 2, 3],
            "query_id": ["q", "q", "q2"],
            "product_id": ["p", "p", "p2"],
            "label": ["Exact", "Partial", "Irrelevant"],
        }
    )
    selected, conflicts = resolve_duplicate_annotations(raw)
    row = selected[selected["query_id"].eq("q")].iloc[0]
    assert row["label"] == "Partial"
    assert row["annotation_count"] == 2
    assert row["raw_labels"] == "Exact|Partial"
    assert len(conflicts) == 1


def test_corrected_ppr_and_legacy_diffusion_are_distinct() -> None:
    pairs = pd.DataFrame(
        {
            "query_id": ["q", "q", "q"],
            "product_id": ["a", "b", "c"],
        }
    )
    transition = sparse.csr_matrix(
        np.array(
            [
                [0.0, 1.0, 0.0],
                [0.5, 0.0, 0.5],
                [0.0, 1.0, 0.0],
            ],
            dtype=np.float32,
        )
    )
    seed = np.array([1.0, 0.0, 0.0], dtype=np.float32)
    legacy = local_diffusion_scores(
        pairs, seed, {"q": transition}, restart=0.2, steps=1, corrected_ppr=False
    )
    corrected = local_diffusion_scores(
        pairs, seed, {"q": transition}, restart=0.2, steps=1, corrected_ppr=True
    )
    assert np.allclose(legacy, [0.8, 0.1, 0.0])
    assert np.allclose(corrected, [0.2, 0.8, 0.0])


def test_graph_seed_signals_only_write_query_candidates() -> None:
    pairs = pd.DataFrame(
        {
            "query_id": ["q", "q"],
            "product_id": ["0", "2"],
        }
    )
    transition = sparse.csr_matrix(
        np.array(
            [
                [0.0, 1.0, 0.0],
                [0.0, 0.0, 1.0],
                [0.0, 0.0, 0.0],
            ],
            dtype=np.float32,
        )
    )
    signals = graph_seed_signals(
        pairs,
        np.array([2.0, 1.0], dtype=np.float32),
        transition,
        {"0": 0, "1": 1, "2": 2},
        seed_counts=(1,),
        hop_depths=(1, 2),
        hop_decay=0.5,
    )
    # Node 1 is a valid intermediate full-catalog product but is not output.
    assert signals[(1, 1)].shape == (2,)
    assert np.allclose(signals[(1, 1)], [0.0, 0.0])
    assert np.allclose(signals[(1, 2)], [0.0, 0.5])

