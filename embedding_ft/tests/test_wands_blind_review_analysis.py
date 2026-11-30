import numpy as np
import pandas as pd

from embedding_ft.analysis.analyze_wands_blind_review import (
    cluster_bootstrap_difference,
    fleiss_kappa,
    validate_prediction_frame,
    wilson_interval,
)


def test_prediction_validation_normalizes_only_provenance() -> None:
    blind = pd.DataFrame({"judgment_id": ["j1", "j2"]})
    predictions = pd.DataFrame(
        {
            "judgment_id": ["j1", "j2"],
            "predicted_grade": ["Good", "Bad"],
            "numeric_gain": [2, 0],
            "confidence": [0.9, 0.8],
            "reason": ["match", "wrong type"],
            "matched_requirements": ["type", "none"],
            "missing_or_violated_requirements": ["none", "type"],
            "annotation_source": ["gpt-4", "gpt-4"],
            "prompt_version": ["v1", "v1"],
            "batch_id": ["b1", "b1"],
        }
    )
    normalized, report = validate_prediction_frame(
        blind,
        predictions,
        canonical_source="deepseek_v4_flash_deep_thinking",
    )
    assert normalized["predicted_grade"].tolist() == ["Good", "Bad"]
    assert normalized["annotation_source_reported"].eq("gpt-4").all()
    assert normalized["annotation_source"].eq(
        "deepseek_v4_flash_deep_thinking"
    ).all()
    assert report["provenance_normalized"] is True


def test_fleiss_kappa_is_one_for_identical_raters() -> None:
    labels = pd.DataFrame(
        {
            "a": ["Good", "Bad", "More-or-less"],
            "b": ["Good", "Bad", "More-or-less"],
            "c": ["Good", "Bad", "More-or-less"],
        }
    )
    assert fleiss_kappa(labels, binary=False) == 1.0
    assert fleiss_kappa(labels, binary=True) == 1.0


def test_cluster_bootstrap_preserves_query_clusters() -> None:
    frame = pd.DataFrame(
        {
            "query_id": ["q1", "q1", "q2", "q2"],
            "method": ["graph_only", "hybrid_only"] * 2,
            "value": [1.0, 0.0, 1.0, 0.0],
        }
    )
    result = cluster_bootstrap_difference(
        frame, value_column="value", replicates=1_000, seed=42
    )
    assert result["query_clusters"] == 2
    assert result["graph_minus_hybrid"] == 1.0
    assert result["ci95_low"] == 1.0
    assert result["ci95_high"] == 1.0


def test_wilson_interval_contains_observed_proportion() -> None:
    low, high = wilson_interval(9, 10)
    assert 0.0 <= low < 0.9 < high <= 1.0
    assert np.isfinite([low, high]).all()
