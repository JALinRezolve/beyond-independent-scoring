import math

from embedding_ft.wands_query_level_analysis import (
    classify_gain,
    effective_size,
    match_constraints,
    normalized_margin,
)


def test_gain_threshold_is_inclusive_for_neutral():
    assert classify_gain(0.01001) == "graph_helps"
    assert classify_gain(0.01) == "neutral"
    assert classify_gain(-0.01) == "neutral"
    assert classify_gain(-0.01001) == "graph_hurts"
    assert classify_gain(math.nan) == "undefined"


def test_normalized_margin_is_query_scale_invariant():
    assert normalized_margin([10, 8, 0], 2) == normalized_margin([110, 108, 100], 2)
    assert normalized_margin([1, 1, 1], 2) == 0.0


def test_effective_size():
    assert effective_size([]) == 0.0
    assert abs(effective_size([1, 1, 1, 1]) - 4.0) < 1e-10


def test_constraint_matching_prefers_longest_nonoverlapping_phrase():
    lexicon = {
        "royal blue": {"keys": {"color"}, "in_reference_graph": True},
        "blue": {"keys": {"color"}, "in_reference_graph": True},
        "wood": {"keys": {"material"}, "in_reference_graph": False},
    }
    result = match_constraints("royal blue wood table 22 x 36 inches", lexicon)
    assert result["matched_semantic_constraint_count"] == 2
    assert result["matched_dimension_constraint_count"] == 1
    assert result["matched_constraint_count"] == 3
    assert result["matched_graph_constraint_count"] == 1
