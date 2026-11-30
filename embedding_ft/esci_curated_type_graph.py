"""Curated category-derived product-type nodes for ESCI-S graph reranking."""

from __future__ import annotations

import hashlib
import html
import json
import unicodedata
from collections import Counter, defaultdict
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Iterable, Sequence

import numpy as np
import pandas as pd
from scipy import sparse
from sklearn.feature_extraction.text import TfidfVectorizer

from embedding_ft.enriched_esci_graph_utils import (
    brand_color_tokens,
    merge_enriched_products,
    parse_json_list,
    taxonomy_tokens,
)


CURATED_REPRESENTATIONS = (
    "N1_brand_color",
    "N2_leaf_type",
    "N3_parent_leaf_type",
    "N4_adaptive_type",
    "N5_leaf_type_brand_color",
    "N6_parent_leaf_type_brand_color",
    "N7_adaptive_type_brand_color",
    "N8_legacy_taxonomy",
    "N9_existing_m1_correct",
)


@dataclass(frozen=True)
class AdaptiveTypeConfig:
    """Structural eligibility rules for the adaptive product-type proxy."""

    min_product_df: int = 5
    max_product_df_fraction: float = 0.20
    leaf_parent_dominance: float = 0.80


def normalize_category_level(value: object) -> str:
    """Conservatively normalize one ESCI-S category hierarchy level."""

    if value is None:
        return ""
    text = unicodedata.normalize("NFKC", html.unescape(str(value))).casefold()
    return " ".join(text.split()).strip(" >/")


def normalize_category_path(value: object) -> tuple[str, ...]:
    """Parse and normalize the ordered ESCI-S category hierarchy."""

    return tuple(
        level
        for raw in parse_json_list(value)
        if (level := normalize_category_level(raw))
    )


def _within_df(count: int, n_products: int, config: AdaptiveTypeConfig) -> bool:
    maximum = max(config.min_product_df, int(np.floor(n_products * config.max_product_df_fraction)))
    return config.min_product_df <= count <= maximum


def assign_type_proxies(
    paths: Sequence[tuple[str, ...]],
    config: AdaptiveTypeConfig = AdaptiveTypeConfig(),
) -> pd.DataFrame:
    """Assign leaf, parent-leaf, and conservative adaptive type nodes.

    The adaptive proxy uses the most specific eligible path. It never falls back
    to a parent-only node and leaves structurally ambiguous products disconnected.
    """

    n_products = len(paths)
    full_values = [" > ".join(path) if path else "" for path in paths]
    parent_leaf_values = [" > ".join(path[-2:]) if len(path) >= 2 else "" for path in paths]
    leaf_values = [path[-1] if path else "" for path in paths]
    parent_values = [path[-2] if len(path) >= 2 else "" for path in paths]

    full_counts = Counter(value for value in full_values if value)
    parent_leaf_counts = Counter(value for value in parent_leaf_values if value)
    leaf_counts = Counter(value for value in leaf_values if value)
    leaf_parent_counts: dict[str, Counter] = defaultdict(Counter)
    for leaf, parent in zip(leaf_values, parent_values):
        if leaf:
            leaf_parent_counts[leaf][parent] += 1

    adaptive_tokens: list[str] = []
    adaptive_levels: list[str] = []
    dominant_parent_shares: list[float] = []
    for full, parent_leaf, leaf in zip(full_values, parent_leaf_values, leaf_values):
        parent_distribution = leaf_parent_counts.get(leaf, Counter())
        dominance = (
            max(parent_distribution.values()) / leaf_counts[leaf]
            if leaf and leaf_counts[leaf]
            else 0.0
        )
        dominant_parent_shares.append(float(dominance))
        if full and _within_df(full_counts[full], n_products, config):
            adaptive_tokens.append(f"type_adaptive_full::{full}")
            adaptive_levels.append("full_path")
        elif parent_leaf and _within_df(parent_leaf_counts[parent_leaf], n_products, config):
            adaptive_tokens.append(f"type_adaptive_parent_leaf::{parent_leaf}")
            adaptive_levels.append("parent_leaf")
        elif (
            leaf
            and _within_df(leaf_counts[leaf], n_products, config)
            and dominance >= config.leaf_parent_dominance
        ):
            adaptive_tokens.append(f"type_adaptive_leaf::{leaf}")
            adaptive_levels.append("leaf")
        else:
            adaptive_tokens.append("")
            adaptive_levels.append("missing_or_ineligible")

    return pd.DataFrame(
        {
            "category_path": full_values,
            "category_leaf": leaf_values,
            "category_parent_leaf": parent_leaf_values,
            "leaf_type_token": [f"type_leaf::{value}" if value else "" for value in leaf_values],
            "parent_leaf_type_token": [
                f"type_parent_leaf::{value}" if value else "" for value in parent_leaf_values
            ],
            "adaptive_type_token": adaptive_tokens,
            "adaptive_level": adaptive_levels,
            "leaf_parent_dominance": dominant_parent_shares,
        }
    )


def build_type_manifest(
    products: pd.DataFrame,
    enriched: pd.DataFrame,
    config: AdaptiveTypeConfig = AdaptiveTypeConfig(),
) -> pd.DataFrame:
    """Return one row per product with all curated proxy assignments."""

    merged = merge_enriched_products(products, enriched)
    paths = [normalize_category_path(value) for value in merged["category_json"]]
    assigned = assign_type_proxies(paths, config)
    prefix = merged[["vertical", "product_id", "product_locale"]].reset_index(drop=True)
    return pd.concat([prefix, assigned.reset_index(drop=True)], axis=1)


def representation_documents(
    merged: pd.DataFrame,
    manifest: pd.DataFrame,
    representation: str,
) -> list[list[str]]:
    """Build deterministic attribute-token documents for one representation."""

    if representation not in CURATED_REPRESENTATIONS:
        raise ValueError(representation)
    documents: list[list[str]] = []
    for row, type_row in zip(
        merged.itertuples(index=False), manifest.itertuples(index=False)
    ):
        brand_color = brand_color_tokens(row)
        leaf = [type_row.leaf_type_token] if type_row.leaf_type_token else []
        parent_leaf = (
            [type_row.parent_leaf_type_token]
            if type_row.parent_leaf_type_token
            else []
        )
        adaptive = [type_row.adaptive_type_token] if type_row.adaptive_type_token else []
        legacy = taxonomy_tokens(row)
        if representation == "N1_brand_color":
            tokens = brand_color
        elif representation == "N2_leaf_type":
            tokens = leaf
        elif representation == "N3_parent_leaf_type":
            tokens = parent_leaf
        elif representation == "N4_adaptive_type":
            tokens = adaptive
        elif representation == "N5_leaf_type_brand_color":
            tokens = leaf + brand_color
        elif representation == "N6_parent_leaf_type_brand_color":
            tokens = parent_leaf + brand_color
        elif representation == "N7_adaptive_type_brand_color":
            tokens = adaptive + brand_color
        elif representation == "N8_legacy_taxonomy":
            tokens = legacy
        else:
            tokens = legacy + brand_color
        documents.append(sorted(set(tokens)))
    return documents


def _documents_fingerprint(
    vertical: str,
    representation: str,
    product_ids: Iterable[str],
    documents: Iterable[list[str]],
    config: AdaptiveTypeConfig,
) -> str:
    digest = hashlib.sha256()
    digest.update(
        (
            "esci-curated-type-v1|"
            + vertical
            + "|"
            + representation
            + "|"
            + json.dumps(asdict(config), sort_keys=True)
        ).encode()
    )
    for product_id, tokens in zip(product_ids, documents):
        digest.update(str(product_id).encode())
        digest.update(b"\x1f")
        digest.update("\x1e".join(tokens).encode())
        digest.update(b"\x1d")
    return digest.hexdigest()[:20]


def build_curated_attribute_matrix(
    vertical: str,
    products: pd.DataFrame,
    enriched: pd.DataFrame,
    representation: str,
    cache_root: Path,
    config: AdaptiveTypeConfig = AdaptiveTypeConfig(),
    *,
    merged: pd.DataFrame | None = None,
    manifest: pd.DataFrame | None = None,
) -> tuple[sparse.csr_matrix, pd.DataFrame, dict]:
    """Build a consistently filtered IDF-L2 product-attribute matrix."""

    merged = merge_enriched_products(products, enriched) if merged is None else merged
    manifest = (
        build_type_manifest(products, enriched, config)
        if manifest is None
        else manifest
    )
    if len(merged) != len(products) or len(manifest) != len(products):
        raise ValueError(f"Precomputed row mismatch for {vertical}/{representation}")
    if manifest["product_id"].astype(str).tolist() != products["product_id"].astype(str).tolist():
        raise ValueError(f"Precomputed product order mismatch for {vertical}/{representation}")
    documents = representation_documents(merged, manifest, representation)
    fingerprint = _documents_fingerprint(
        vertical, representation, products["product_id"], documents, config
    )
    cache_root.mkdir(parents=True, exist_ok=True)
    stem = cache_root / f"{vertical}_{representation}_{fingerprint}"
    matrix_path = stem.with_suffix(".npz")
    vocabulary_path = stem.with_suffix(".vocab.json")
    report_path = stem.with_suffix(".report.json")
    if matrix_path.exists() and vocabulary_path.exists() and report_path.exists():
        matrix = sparse.load_npz(matrix_path).tocsr().astype(np.float32)
        report = json.loads(report_path.read_text(encoding="utf-8"))
        if matrix.shape[0] != len(products):
            raise RuntimeError(f"Cached matrix row mismatch for {vertical}/{representation}")
        return matrix, manifest, report

    # Integer form preserves the 20% cap while keeping tiny smoke fixtures valid.
    max_document_frequency = max(2, int(np.floor(0.20 * len(documents))))
    vectorizer = TfidfVectorizer(
        analyzer=lambda values: values,
        lowercase=False,
        min_df=2,
        max_df=max_document_frequency,
        norm="l2",
        sublinear_tf=True,
        smooth_idf=True,
        dtype=np.float32,
    )
    matrix = vectorizer.fit_transform(documents).tocsr().astype(np.float32)
    vocabulary = vectorizer.vocabulary_
    row_nnz = np.diff(matrix.indptr)
    row_norms = np.sqrt(np.asarray(matrix.multiply(matrix).sum(axis=1)).ravel())
    nonzero = row_nnz > 0
    if nonzero.any() and not np.allclose(row_norms[nonzero], 1.0, atol=1e-5):
        raise RuntimeError(f"Non-unit IDF-L2 rows for {vertical}/{representation}")
    report = {
        "vertical": vertical,
        "representation": representation,
        "products": int(matrix.shape[0]),
        "attribute_nodes": int(matrix.shape[1]),
        "edges": int(matrix.nnz),
        "zero_degree_products": int((~nonzero).sum()),
        "product_coverage": float(nonzero.mean()),
        "mean_attributes_per_product": float(row_nnz.mean()),
        "median_attributes_per_product": float(np.median(row_nnz)),
        "max_attributes_per_product": int(row_nnz.max(initial=0)),
        "weighting": "smooth_idf_l2",
        "document_frequency_filtering": "min_df=2,max_df=0.20",
        "max_document_frequency": max_document_frequency,
        "adaptive_type_config": asdict(config),
        "fingerprint": fingerprint,
    }
    sparse.save_npz(matrix_path, matrix)
    vocabulary_path.write_text(
        json.dumps(vocabulary, ensure_ascii=False, sort_keys=True), encoding="utf-8"
    )
    report_path.write_text(json.dumps(report, indent=2, sort_keys=True), encoding="utf-8")
    return matrix, manifest, report
