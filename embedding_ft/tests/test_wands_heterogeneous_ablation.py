from pathlib import Path

import numpy as np
import pandas as pd
from scipy import sparse

from embedding_ft.wands_heterogeneous_ablation import (
    apply_edge_weighting,
    build_dimension_bins,
    build_variant_count_matrix,
    classify_feature_key,
    dimension_bin_token,
    holm_adjust,
    paired_bootstrap_difference,
    parse_feature_pairs_original,
    per_query_ndcg_multi,
    taxonomy_tokens,
)


def _products() -> pd.DataFrame:
    return pd.DataFrame(
        [
            {
                "product_id": str(index),
                "product_class": "Chairs" if index < 10 else "Tables",
                "category_hierarchy": (
                    "Furniture / Chairs" if index < 10 else "Furniture / Tables"
                ),
                "product_features": (
                    f"color:blue|material:wood|overallwidth-sidetoside:{10 + index}"
                    "|commercialwarranty:no|countryoforigin:usa"
                ),
            }
            for index in range(20)
        ]
    )


def test_feature_key_classification() -> None:
    assert classify_feature_key("color") == "semantic"
    assert classify_feature_key("overallwidthsidetoside") == "dimension"
    assert classify_feature_key("commercialwarranty") == "excluded"
    # Exclusion rules take precedence over broad semantic fragments.
    assert classify_feature_key("warrantytype") == "excluded"


def test_original_parser_preserves_keys_and_192_feature_cap() -> None:
    raw = "|".join(f"Key {index}:Value {index}" for index in range(200))
    parsed = parse_feature_pairs_original(raw)
    assert len(parsed) == 192
    assert parsed[0] == ("key 0", "value 0")
    assert parsed[-1] == ("key 191", "value 191")


def test_a3_excludes_dimensions_and_a4_bins_them(tmp_path: Path) -> None:
    products = _products()
    boundaries, report = build_dimension_bins(
        products,
        n_bins=4,
        minimum_observations=4,
        minimum_unique_values=4,
    )
    assert "overallwidthsidetoside" in boundaries
    assert len(report) >= 4
    token = dimension_bin_token(
        "overallwidthsidetoside",
        "12",
        boundaries,
    )
    assert token is not None and token.startswith("dimension_bin::")

    a3, a3_names, _ = build_variant_count_matrix(
        products,
        "A3_structured_semantic",
        tmp_path / "a3",
        boundaries,
        cache_version="test",
    )
    a4, a4_names, _ = build_variant_count_matrix(
        products,
        "A4_structured_semantic_dimension_bins",
        tmp_path / "a4",
        boundaries,
        cache_version="test",
    )
    assert a3.shape[0] == a4.shape[0] == len(products)
    assert not any(str(name).startswith("dimension_bin::") for name in a3_names)
    assert any(str(name).startswith("dimension_bin::") for name in a4_names)
    assert not any("commercialwarranty" in str(name) for name in a4_names)
    assert not any("countryoforigin" in str(name) for name in a4_names)


def test_category_hierarchy_ablation_variants(tmp_path: Path) -> None:
    products = _products()
    first = next(products.itertuples(index=False))
    with_hierarchy = taxonomy_tokens(first)
    class_only = taxonomy_tokens(first, include_category_hierarchy=False)
    assert any(token.startswith("class::") for token in with_hierarchy)
    assert any(token.startswith("category_") for token in with_hierarchy)
    assert class_only == ["class::chairs"]

    ablation_products = products.copy()
    ablation_products["product_class"] = [
        f"Class {index // 2}" for index in range(len(ablation_products))
    ]
    ablation_products["category_hierarchy"] = [
        f"Furniture / Category {index // 2}"
        for index in range(len(ablation_products))
    ]
    ablation_products["product_features"] = [
        f"color:color{index % 10}|material:material{index % 5}"
        for index in range(len(ablation_products))
    ]

    a2, a2_names, _ = build_variant_count_matrix(
        ablation_products,
        "A2_taxonomy_only",
        tmp_path / "a2",
        cache_version="test",
    )
    a5, a5_names, _ = build_variant_count_matrix(
        ablation_products,
        "A5_product_class_only",
        tmp_path / "a5",
        cache_version="test",
    )
    a3, a3_names, _ = build_variant_count_matrix(
        ablation_products,
        "A3_structured_semantic",
        tmp_path / "a3_no_dimensions",
        cache_version="test",
    )
    a6, a6_names, _ = build_variant_count_matrix(
        ablation_products,
        "A6_structured_semantic_no_category_hierarchy",
        tmp_path / "a6",
        cache_version="test",
    )
    a7, a7_names, _ = build_variant_count_matrix(
        ablation_products,
        "A7_structured_semantic_features_only",
        tmp_path / "a7",
        cache_version="test",
    )

    assert (
        a2.shape[0]
        == a5.shape[0]
        == a3.shape[0]
        == a6.shape[0]
        == a7.shape[0]
        == len(products)
    )
    assert any(str(name).startswith("category_") for name in a2_names)
    assert not any(str(name).startswith("feature::") for name in a2_names)
    assert set(map(str, a5_names)) == {
        f"class::class {index}" for index in range(10)
    }
    assert not any(str(name).startswith("category_") for name in a5_names)
    assert any(str(name).startswith("category_") for name in a3_names)
    assert not any(str(name).startswith("category_") for name in a6_names)
    assert any(str(name).startswith("class::") for name in a6_names)
    assert any(str(name).startswith("feature::") for name in a6_names)
    assert len(a7_names) > 0
    assert all(str(name).startswith("feature::") for name in a7_names)
    assert not any(str(name).startswith("class::") for name in a7_names)
    assert not any(str(name).startswith("category_") for name in a7_names)
    assert not any(str(name).startswith("dimension_bin::") for name in a7_names)

    # A7 must be exactly the semantic-feature block of A6: the ablation removes
    # taxonomy rather than silently changing feature parsing or df filtering.
    a6_feature_columns = np.asarray(
        [str(name).startswith("feature::") for name in a6_names]
    )
    assert list(map(str, a6_names[a6_feature_columns])) == list(map(str, a7_names))
    assert (a6[:, a6_feature_columns] != a7).nnz == 0
    assert a5.nnz < a2.nnz
    assert a6.nnz < a3.nnz


def test_both_weightings_are_l2_normalized() -> None:
    counts = sparse.csr_matrix(
        np.asarray(
            [
                [1, 1, 0],
                [1, 0, 1],
                [0, 0, 0],
            ],
            dtype=np.float32,
        )
    )
    for weighting in ("B1_idf_l2", "B2_binary_l2"):
        weighted = apply_edge_weighting(counts, weighting)
        norms = np.sqrt(np.asarray(weighted.multiply(weighted).sum(axis=1)).ravel())
        assert np.allclose(norms[:2], 1.0)
        assert norms[2] == 0.0


def test_multi_cutoff_ndcg_and_undefined_queries() -> None:
    pairs = pd.DataFrame(
        {
            "query_id": ["q1", "q1", "q1", "q2"],
            "query": ["chair"] * 3 + ["unknown"],
            "query_class": ["Chairs"] * 3 + ["Other"],
            "fold_id": [0, 0, 0, 1],
            "product_id": ["a", "b", "c", "d"],
            "label": ["Exact", "Partial", "Irrelevant", "Irrelevant"],
        }
    )
    scores = np.asarray([0.9, 0.8, 0.1, 0.5])
    result = per_query_ndcg_multi(
        pairs,
        scores,
        "config",
        {
            "graded": {"Exact": 2, "Partial": 1, "Irrelevant": 0},
            "exact": {"Exact": 1, "Partial": 0, "Irrelevant": 0},
        },
        (1, 3, 10),
    )
    q1 = result[result["query_id"].eq("q1")]
    assert np.allclose(q1["ndcg"], 1.0)
    assert result[result["query_id"].eq("q2")]["ndcg"].isna().all()


def test_paired_bootstrap_and_holm_are_deterministic() -> None:
    left = np.asarray([0.5, 0.7, 0.9])
    right = np.asarray([0.4, 0.7, 0.8])
    first = paired_bootstrap_difference(left, right, iterations=500, seed=42)
    second = paired_bootstrap_difference(left, right, iterations=500, seed=42)
    assert first == second
    assert first["wins"] == 2
    assert first["ties"] == 1
    adjusted = holm_adjust([0.01, 0.04, 0.03])
    assert np.all((adjusted >= 0) & (adjusted <= 1))
    assert adjusted[0] <= adjusted[1]
