from pathlib import Path

import numpy as np
import pandas as pd

from embedding_ft.esci_curated_type_graph import (
    AdaptiveTypeConfig,
    assign_type_proxies,
    build_curated_attribute_matrix,
    normalize_category_path,
    representation_documents,
)
from embedding_ft.enriched_esci_graph_utils import merge_enriched_products


def test_category_normalization_is_conservative() -> None:
    assert normalize_category_path('[" Electronics ", "Cases & Covers "]') == (
        "electronics",
        "cases & covers",
    )


def test_adaptive_proxy_falls_back_without_parent_only_nodes() -> None:
    paths = [
        ("electronics", "computers", "monitors"),
        ("electronics", "computers", "monitors"),
        ("warehouse", "computers", "monitors"),
        ("warehouse", "computers", "monitors"),
        ("office", "computers", "monitors"),
        ("fashion", "accessories", "cases"),
        ("electronics", "phones", "cases"),
    ]
    result = assign_type_proxies(
        paths,
        AdaptiveTypeConfig(
            min_product_df=3,
            max_product_df_fraction=1.0,
            leaf_parent_dominance=0.80,
        ),
    )
    assert result.loc[0, "adaptive_type_token"] == (
        "type_adaptive_parent_leaf::computers > monitors"
    )
    assert result.loc[5, "adaptive_type_token"] == ""
    assert result.loc[6, "adaptive_type_token"] == ""
    assert not result["adaptive_type_token"].str.contains("parent::", regex=False).any()


def _fixture_frames() -> tuple[pd.DataFrame, pd.DataFrame]:
    products = pd.DataFrame(
        {
            "vertical": ["electronics"] * 5,
            "product_id": [f"p{i}" for i in range(5)],
            "product_locale": ["us"] * 5,
            "product_brand": ["Acme", "Acme", "Beta", "Beta", "Gamma"],
            "product_color": ["Black", "Black", "Blue", "Blue", "Green"],
        }
    )
    enriched = pd.DataFrame(
        {
            "product_id": products["product_id"],
            "product_locale": products["product_locale"],
            "record_type": ["product"] * 5,
            "template": ["pc"] * 5,
            "category_json": [
                '["Electronics", "Computers", "Monitors"]',
                '["Warehouse", "Computers", "Monitors"]',
                '["Electronics", "Computers", "Keyboards"]',
                '["Warehouse", "Computers", "Keyboards"]',
                '["Electronics", "Phones", "Cases"]',
            ],
            "attrs_json": ["{}"] * 5,
            "info_json": ["{}"] * 5,
            "enriched_matched": [True] * 5,
            "enriched_usable_structured": [True] * 5,
        }
    )
    return products, enriched


def test_selected_type_documents_exclude_legacy_type_and_template() -> None:
    products, enriched = _fixture_frames()
    merged = merge_enriched_products(products, enriched)
    from embedding_ft.esci_curated_type_graph import build_type_manifest

    manifest = build_type_manifest(
        products,
        enriched,
        AdaptiveTypeConfig(min_product_df=2, max_product_df_fraction=1.0),
    )
    selected = representation_documents(merged, manifest, "N6_parent_leaf_type_brand_color")
    legacy = representation_documents(merged, manifest, "N8_legacy_taxonomy")
    assert any(token.startswith("type_parent_leaf::") for token in selected[0])
    assert not any(token.startswith("template::") or token == "type::product" for token in selected[0])
    assert "template::pc" in legacy[0]
    assert "type::product" in legacy[0]


def test_curated_matrix_preserves_row_order_and_unit_norm(tmp_path: Path) -> None:
    products, enriched = _fixture_frames()
    matrix, manifest, report = build_curated_attribute_matrix(
        "electronics",
        products,
        enriched,
        "N6_parent_leaf_type_brand_color",
        tmp_path,
        AdaptiveTypeConfig(min_product_df=2, max_product_df_fraction=1.0),
    )
    assert manifest["product_id"].tolist() == products["product_id"].tolist()
    assert matrix.shape[0] == len(products)
    row_nnz = np.diff(matrix.indptr)
    norms = np.sqrt(np.asarray(matrix.multiply(matrix).sum(axis=1)).ravel())
    assert np.allclose(norms[row_nnz > 0], 1.0)
    assert report["weighting"] == "smooth_idf_l2"
