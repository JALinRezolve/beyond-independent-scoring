"""Utilities for the ESCI-S structured-metadata graph reranking experiment."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Iterable, Mapping

import numpy as np
import pandas as pd
from scipy import sparse
from sklearn.decomposition import TruncatedSVD
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.preprocessing import normalize

from embedding_ft.wands_benchmark_utils import load_faiss
from embedding_ft.wands_heterogeneous_ablation import (
    classify_feature_key,
    feature_value_is_usable,
    normalize_feature_key,
    normalize_feature_value,
)


REPRESENTATIONS = (
    "M0_brand_color",
    "M1_taxonomy",
    "M1_correct",
    "M2_enriched_semantic",
)


def clean_attribute(value: object) -> str:
    if value is None or (not isinstance(value, (list, dict)) and pd.isna(value)):
        return ""
    return " ".join(str(value).casefold().split())


def parse_json_list(value: object) -> list:
    if isinstance(value, list):
        return value
    if value is None or pd.isna(value):
        return []
    parsed = json.loads(str(value))
    return parsed if isinstance(parsed, list) else []


def parse_json_dict(value: object) -> dict:
    if isinstance(value, dict):
        return value
    if value is None or pd.isna(value):
        return {}
    parsed = json.loads(str(value))
    return parsed if isinstance(parsed, dict) else {}


def brand_color_tokens(row: object) -> list[str]:
    result = []
    brand = clean_attribute(row.product_brand)
    color = clean_attribute(row.product_color)
    if brand:
        result.append(f"brand::{brand}")
    if color:
        result.append(f"color::{color}")
    return result


def taxonomy_tokens(row: object) -> list[str]:
    result = []
    record_type = clean_attribute(row.record_type)
    template = clean_attribute(row.template)
    if record_type and record_type != "error":
        result.append(f"type::{record_type}")
    if template:
        result.append(f"template::{template}")
    for level, value in enumerate(parse_json_list(row.category_json)):
        category = clean_attribute(value)
        if category:
            result.append(f"category_{level}::{category}")
    return result


def semantic_tokens(row: object) -> list[str]:
    result = []
    for source, raw_values in (
        ("attrs", row.attrs_json),
        ("info", row.info_json),
    ):
        for raw_key, raw_value in parse_json_dict(raw_values).items():
            key = normalize_feature_key(raw_key)
            value = normalize_feature_value(raw_value)
            if classify_feature_key(key) != "semantic":
                continue
            if not feature_value_is_usable(value):
                continue
            result.append(f"{source}::{key}={value}")
    return result


def representation_tokens(row: object, representation: str) -> list[str]:
    if representation == "M0_brand_color":
        tokens = brand_color_tokens(row)
    elif representation == "M1_taxonomy":
        tokens = taxonomy_tokens(row)
    elif representation == "M1_correct":
        tokens = brand_color_tokens(row) + taxonomy_tokens(row)
    elif representation == "M2_enriched_semantic":
        tokens = brand_color_tokens(row) + taxonomy_tokens(row) + semantic_tokens(row)
    else:
        raise ValueError(f"Unknown representation: {representation}")
    return sorted(set(tokens))


def merge_enriched_products(
    products: pd.DataFrame,
    enriched: pd.DataFrame,
) -> pd.DataFrame:
    required = {
        "product_id",
        "product_locale",
        "record_type",
        "template",
        "category_json",
        "attrs_json",
        "info_json",
        "enriched_matched",
        "enriched_usable_structured",
    }
    missing = required - set(enriched.columns)
    if missing:
        raise ValueError(f"Missing enriched columns: {sorted(missing)}")
    result = products.merge(
        enriched[list(required)],
        on=["product_id", "product_locale"],
        how="left",
        validate="many_to_one",
    )
    defaults = {
        "record_type": "",
        "template": "",
        "category_json": "[]",
        "attrs_json": "{}",
        "info_json": "{}",
        "enriched_matched": False,
        "enriched_usable_structured": False,
    }
    for column, default in defaults.items():
        result[column] = result[column].fillna(default)
    return result


def token_documents_fingerprint(
    vertical: str,
    representation: str,
    product_ids: Iterable[str],
    documents: Iterable[list[str]],
) -> str:
    digest = hashlib.sha256()
    digest.update(f"esci-s-graph-v1|{vertical}|{representation}".encode())
    for product_id, tokens in zip(product_ids, documents):
        digest.update(str(product_id).encode())
        digest.update(b"\x1f")
        digest.update("\x1e".join(tokens).encode())
        digest.update(b"\x1d")
    return digest.hexdigest()[:20]


def _legacy_brand_color_idf_l2(
    documents: list[list[str]],
) -> tuple[sparse.csr_matrix, dict[str, int]]:
    vocabulary: dict[str, int] = {}
    rows: list[int] = []
    columns: list[int] = []
    for row_index, tokens in enumerate(documents):
        for token in tokens:
            column = vocabulary.setdefault(token, len(vocabulary))
            rows.append(row_index)
            columns.append(column)
    binary = sparse.csr_matrix(
        (np.ones(len(rows), dtype=np.float32), (rows, columns)),
        shape=(len(documents), len(vocabulary)),
        dtype=np.float32,
    )
    if binary.shape[1] == 0:
        return binary, vocabulary
    document_frequency = np.diff(binary.tocsc().indptr).astype(np.float32)
    idf = (np.log((1.0 + len(documents)) / (1.0 + document_frequency)) + 1.0).astype(
        np.float32
    )
    weighted = (binary @ sparse.diags(idf, dtype=np.float32)).tocsr()
    return normalize(weighted, norm="l2").tocsr().astype(np.float32), vocabulary


def build_attribute_matrix(
    vertical: str,
    products: pd.DataFrame,
    enriched: pd.DataFrame,
    representation: str,
    cache_root: Path,
) -> tuple[sparse.csr_matrix, dict]:
    """Build or load a product-attribute matrix in exact product row order."""

    if representation not in REPRESENTATIONS:
        raise ValueError(representation)
    merged = merge_enriched_products(products, enriched)
    documents = [
        representation_tokens(row, representation)
        for row in merged.itertuples(index=False)
    ]
    fingerprint = token_documents_fingerprint(
        vertical, representation, merged["product_id"], documents
    )
    cache_root.mkdir(parents=True, exist_ok=True)
    matrix_path = cache_root / f"{vertical}_{representation}_{fingerprint}.npz"
    vocabulary_path = cache_root / f"{vertical}_{representation}_{fingerprint}.vocab.json"
    report_path = cache_root / f"{vertical}_{representation}_{fingerprint}.report.json"
    if matrix_path.exists() and vocabulary_path.exists() and report_path.exists():
        matrix = sparse.load_npz(matrix_path).tocsr().astype(np.float32)
        report = json.loads(report_path.read_text(encoding="utf-8"))
        if matrix.shape[0] != len(products):
            raise RuntimeError(f"Cached matrix row mismatch for {vertical}/{representation}")
        return matrix, report

    if representation == "M0_brand_color":
        matrix, vocabulary = _legacy_brand_color_idf_l2(documents)
        filtering = "none_legacy_exact"
    else:
        vectorizer = TfidfVectorizer(
            analyzer=lambda values: values,
            lowercase=False,
            min_df=2,
            max_df=0.20,
            norm="l2",
            sublinear_tf=True,
            smooth_idf=True,
            dtype=np.float32,
        )
        matrix = vectorizer.fit_transform(documents).tocsr().astype(np.float32)
        vocabulary = vectorizer.vocabulary_
        filtering = "min_df=2,max_df=0.20"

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
        "mean_attributes_per_product": float(row_nnz.mean()),
        "median_attributes_per_product": float(np.median(row_nnz)),
        "max_attributes_per_product": int(row_nnz.max(initial=0)),
        "enriched_matched_rate": float(merged["enriched_matched"].mean()),
        "enriched_usable_structured_rate": float(
            merged["enriched_usable_structured"].mean()
        ),
        "weighting": "smooth_idf_l2",
        "document_frequency_filtering": filtering,
        "fingerprint": fingerprint,
    }
    sparse.save_npz(matrix_path, matrix)
    vocabulary_path.write_text(
        json.dumps(vocabulary, ensure_ascii=False, sort_keys=True), encoding="utf-8"
    )
    report_path.write_text(json.dumps(report, indent=2, sort_keys=True), encoding="utf-8")
    return matrix, report


def build_attribute_cooccurrence(
    vertical: str,
    representation: str,
    matrix: sparse.csr_matrix,
    fingerprint: str,
    cache_root: Path,
) -> tuple[sparse.csr_matrix, dict]:
    path = cache_root / f"{vertical}_{representation}_{fingerprint}.cooccurrence.npz"
    report_path = cache_root / f"{vertical}_{representation}_{fingerprint}.cooccurrence.json"
    if path.exists() and report_path.exists():
        result = sparse.load_npz(path).tocsr().astype(np.float32)
        return result, json.loads(report_path.read_text(encoding="utf-8"))
    result = (matrix.T @ matrix).tocsr().astype(np.float32)
    result.eliminate_zeros()
    report = {
        "vertical": vertical,
        "representation": representation,
        "shape": list(result.shape),
        "nnz": int(result.nnz),
        "estimated_csr_bytes": int(
            result.data.nbytes + result.indices.nbytes + result.indptr.nbytes
        ),
    }
    sparse.save_npz(path, result)
    report_path.write_text(json.dumps(report, indent=2, sort_keys=True), encoding="utf-8")
    return result, report


def grouped_minmax(frame: pd.DataFrame, scores: np.ndarray) -> np.ndarray:
    result = np.zeros(len(frame), dtype=np.float32)
    values = np.asarray(scores, dtype=np.float32)
    for _, group in frame.groupby(["vertical", "query_id"], sort=False):
        positions = group.index.to_numpy(dtype=np.int64)
        local = values[positions]
        low, high = float(local.min()), float(local.max())
        if high > low:
            result[positions] = (local - low) / (high - low)
    return result


def heterogeneous_signals(
    frame: pd.DataFrame,
    seed_scores: np.ndarray,
    matrices: Mapping[str, sparse.csr_matrix],
    cooccurrences: Mapping[str, sparse.csr_matrix],
    product_indices: Mapping[str, Mapping[str, int]],
    seed_count: int,
    hop_decay: float = 0.5,
) -> dict[tuple[int, bool], np.ndarray]:
    outputs = {
        (1, True): np.zeros(len(frame), dtype=np.float32),
        (1, False): np.zeros(len(frame), dtype=np.float32),
        (2, True): np.zeros(len(frame), dtype=np.float32),
        (2, False): np.zeros(len(frame), dtype=np.float32),
    }
    seed_scores = np.asarray(seed_scores, dtype=np.float32)
    for (vertical, _), group in frame.groupby(["vertical", "query_id"], sort=False):
        positions = group.index.to_numpy(dtype=np.int64)
        candidates = np.asarray(
            [product_indices[vertical][str(pid)] for pid in group["product_id"]],
            dtype=np.int64,
        )
        product_ids = group["product_id"].astype(str).to_numpy()
        order = np.lexsort((product_ids, -seed_scores[positions]))
        local_seeds = order[: min(seed_count, len(order))]
        seed_products = candidates[local_seeds]
        matrix = matrices[vertical]
        attribute_signal = np.asarray(matrix[seed_products].sum(axis=0)).ravel()
        one_hop = np.asarray(matrix[candidates] @ attribute_signal).ravel().astype(
            np.float32
        )
        second_attributes = np.asarray(
            cooccurrences[vertical] @ attribute_signal
        ).ravel()
        two_hop_only = np.asarray(
            matrix[candidates] @ second_attributes
        ).ravel().astype(np.float32)
        two_hop = one_hop + hop_decay * two_hop_only
        outputs[(1, True)][positions] = one_hop
        outputs[(2, True)][positions] = two_hop
        one_excluded = one_hop.copy()
        two_excluded = two_hop.copy()
        one_excluded[local_seeds] = 0.0
        two_excluded[local_seeds] = 0.0
        outputs[(1, False)][positions] = one_excluded
        outputs[(2, False)][positions] = two_excluded
    return outputs


def local_attribute_ppr_scores(
    frame: pd.DataFrame,
    seed_scores: np.ndarray,
    matrices: Mapping[str, sparse.csr_matrix],
    product_indices: Mapping[str, Mapping[str, int]],
    restart: float,
    steps: int,
    top_k: int,
) -> np.ndarray:
    output = np.zeros(len(frame), dtype=np.float32)
    seed = grouped_minmax(frame, seed_scores)
    for (vertical, _), group in frame.groupby(["vertical", "query_id"], sort=False):
        positions = group.index.to_numpy(dtype=np.int64)
        candidates = np.asarray(
            [product_indices[vertical][str(pid)] for pid in group["product_id"]],
            dtype=np.int64,
        )
        local_matrix = matrices[vertical][candidates]
        similarity = (local_matrix @ local_matrix.T).toarray().astype(np.float32)
        np.fill_diagonal(similarity, 0.0)
        n = len(candidates)
        adjacency = np.zeros((n, n), dtype=np.float32)
        if n > 1:
            k = min(top_k, n - 1)
            for source in range(n):
                neighbors = np.argpartition(similarity[source], -k)[-k:]
                for target in neighbors:
                    value = float(similarity[source, target])
                    if value > 0:
                        adjacency[source, target] = max(adjacency[source, target], value)
                        adjacency[target, source] = max(adjacency[target, source], value)
        row_sum = adjacency.sum(axis=1, keepdims=True)
        transition = np.divide(
            adjacency,
            row_sum,
            out=np.eye(n, dtype=np.float32),
            where=row_sum > 0,
        )
        ranking = seed[positions].copy()
        for _ in range(steps):
            ranking = (1.0 - restart) * seed[positions] + restart * (transition @ ranking)
        output[positions] = ranking
    return output


def local_attribute_ppr_grid(
    frame: pd.DataFrame,
    seed_scores_by_source: Mapping[str, np.ndarray],
    matrices: Mapping[str, sparse.csr_matrix],
    product_indices: Mapping[str, Mapping[str, int]],
    restarts: tuple[float, ...] = (0.20, 0.35, 0.50),
    steps_values: tuple[int, ...] = (1, 2, 3),
    top_ks: tuple[int, ...] = (2, 4),
) -> dict[tuple[str, float, int, int], np.ndarray]:
    """Compute a PPR grid while reusing each query's attribute similarity."""

    outputs = {
        (source, restart, steps, top_k): np.zeros(len(frame), dtype=np.float32)
        for source in seed_scores_by_source
        for restart in restarts
        for steps in steps_values
        for top_k in top_ks
    }
    normalized_seeds = {
        source: grouped_minmax(frame, scores)
        for source, scores in seed_scores_by_source.items()
    }
    for (vertical, _), group in frame.groupby(["vertical", "query_id"], sort=False):
        positions = group.index.to_numpy(dtype=np.int64)
        candidates = np.asarray(
            [product_indices[vertical][str(pid)] for pid in group["product_id"]],
            dtype=np.int64,
        )
        local_matrix = matrices[vertical][candidates]
        similarity = (local_matrix @ local_matrix.T).toarray().astype(np.float32)
        np.fill_diagonal(similarity, 0.0)
        n = len(candidates)
        transitions = {}
        for top_k in top_ks:
            adjacency = np.zeros((n, n), dtype=np.float32)
            if n > 1:
                k = min(top_k, n - 1)
                for source_position in range(n):
                    neighbors = np.argpartition(similarity[source_position], -k)[-k:]
                    for target in neighbors:
                        value = float(similarity[source_position, target])
                        if value > 0:
                            adjacency[source_position, target] = max(
                                adjacency[source_position, target], value
                            )
                            adjacency[target, source_position] = max(
                                adjacency[target, source_position], value
                            )
            row_sum = adjacency.sum(axis=1, keepdims=True)
            transitions[top_k] = np.divide(
                adjacency,
                row_sum,
                out=np.eye(n, dtype=np.float32),
                where=row_sum > 0,
            )

        maximum_steps = max(steps_values)
        for source, normalized_seed in normalized_seeds.items():
            seed = normalized_seed[positions]
            for restart in restarts:
                for top_k, transition in transitions.items():
                    ranking = seed.copy()
                    for step in range(1, maximum_steps + 1):
                        ranking = (1.0 - restart) * seed + restart * (
                            transition @ ranking
                        )
                        if step in steps_values:
                            outputs[(source, restart, step, top_k)][positions] = ranking
    return outputs


def build_attribute_projection_neighbors(
    vertical: str,
    representation: str,
    matrix: sparse.csr_matrix,
    fingerprint: str,
    cache_root: Path,
    dimensions: int = 192,
    k: int = 32,
) -> tuple[np.ndarray, dict]:
    base = cache_root / f"{vertical}_{representation}_{fingerprint}_svd{dimensions}_knn{k}"
    neighbor_path = base.with_suffix(".neighbors.npy")
    report_path = base.with_suffix(".json")
    if neighbor_path.exists() and report_path.exists():
        return np.load(neighbor_path), json.loads(report_path.read_text(encoding="utf-8"))
    maximum_components = min(matrix.shape[0] - 1, matrix.shape[1] - 1)
    if maximum_components < 2:
        raise RuntimeError(f"Attribute matrix too small for projection: {matrix.shape}")
    components = min(dimensions, maximum_components)
    svd = TruncatedSVD(n_components=components, n_iter=7, random_state=42)
    embeddings = svd.fit_transform(matrix).astype(np.float32)
    embeddings = normalize(embeddings, norm="l2").astype(np.float32)
    embeddings = np.ascontiguousarray(embeddings)
    faiss = load_faiss()
    index = faiss.IndexHNSWFlat(components, 32, faiss.METRIC_INNER_PRODUCT)
    index.hnsw.efConstruction = 120
    index.hnsw.efSearch = 128
    index.add(embeddings)
    _, raw_neighbors = index.search(embeddings, min(k + 1, len(embeddings)))
    neighbors = np.empty((len(embeddings), k), dtype=np.int64)
    for source, values in enumerate(raw_neighbors):
        filtered = [int(value) for value in values if value >= 0 and value != source]
        if len(filtered) < k:
            filtered.extend([filtered[-1] if filtered else source] * (k - len(filtered)))
        neighbors[source] = filtered[:k]
    report = {
        "vertical": vertical,
        "representation": representation,
        "requested_dimensions": dimensions,
        "actual_dimensions": components,
        "knn_k": k,
        "explained_variance_ratio_sum": float(svd.explained_variance_ratio_.sum()),
    }
    np.save(neighbor_path, neighbors)
    report_path.write_text(json.dumps(report, indent=2, sort_keys=True), encoding="utf-8")
    return neighbors, report


def attribute_lexboost_components(
    frame: pd.DataFrame,
    bm25_indices: Mapping[str, object],
    neighbors: Mapping[str, np.ndarray],
    product_indices: Mapping[str, Mapping[str, int]],
    neighbor_counts: tuple[int, ...] = (2, 4, 8, 16),
    catalog_product_indices: Mapping[str, Mapping[str, int]] | None = None,
    graph_to_catalog_indices: Mapping[str, np.ndarray] | None = None,
) -> tuple[np.ndarray, dict[int, np.ndarray]]:
    """Return own-product and graph-neighbour BM25 components.

    ``product_indices`` indexes the graph rows.  By default those rows are also
    assumed to index the BM25 catalogue, preserving the legacy full-graph
    behavior.  Reduced graphs can supply an explicit catalogue index and a
    graph-row-to-catalogue-row mapping while retaining the unchanged full-catalogue
    BM25 scorer.
    """

    if (catalog_product_indices is None) != (graph_to_catalog_indices is None):
        raise ValueError(
            "catalog_product_indices and graph_to_catalog_indices must be provided together"
        )
    own = np.zeros(len(frame), dtype=np.float32)
    means = {count: np.zeros(len(frame), dtype=np.float32) for count in neighbor_counts}
    for (vertical, _), group in frame.groupby(["vertical", "query_id"], sort=False):
        positions = group.index.to_numpy(dtype=np.int64)
        full_scores = bm25_indices[vertical].score(group["query_text"].iloc[0])
        graph_candidates = np.asarray(
            [product_indices[vertical][str(pid)] for pid in group["product_id"]],
            dtype=np.int64,
        )
        if catalog_product_indices is None:
            catalog_candidates = graph_candidates
            graph_to_catalog = None
        else:
            catalog_candidates = np.asarray(
                [
                    catalog_product_indices[vertical][str(pid)]
                    for pid in group["product_id"]
                ],
                dtype=np.int64,
            )
            graph_to_catalog = np.asarray(
                graph_to_catalog_indices[vertical], dtype=np.int64
            )
            if len(graph_to_catalog) != len(product_indices[vertical]):
                raise ValueError(f"Graph/catalog mapping length mismatch for {vertical}")
        own[positions] = full_scores[catalog_candidates]
        for count in neighbor_counts:
            local_neighbors = neighbors[vertical][graph_candidates, :count]
            catalog_neighbors = (
                local_neighbors
                if graph_to_catalog is None
                else graph_to_catalog[local_neighbors]
            )
            means[count][positions] = full_scores[catalog_neighbors].mean(axis=1)
    return own, means


def candidate_attribute_diagnostics(
    frame: pd.DataFrame,
    matrices: Mapping[str, sparse.csr_matrix],
    product_indices: Mapping[str, Mapping[str, int]],
    representation: str,
) -> pd.DataFrame:
    rows = []
    for (vertical, query_id), group in frame.groupby(["vertical", "query_id"], sort=False):
        candidates = np.asarray(
            [product_indices[vertical][str(pid)] for pid in group["product_id"]],
            dtype=np.int64,
        )
        local = matrices[vertical][candidates]
        row_nnz = np.diff(local.indptr)
        similarity = (local @ local.T).toarray()
        n = len(candidates)
        upper = similarity[np.triu_indices(n, k=1)] if n > 1 else np.asarray([])
        rows.append(
            {
                "vertical": vertical,
                "query_id": str(query_id),
                "query_type": group["query_type"].iloc[0]
                if "query_type" in group.columns
                else "validation",
                "representation": representation,
                "candidate_count": n,
                "candidate_metadata_coverage": float((row_nnz > 0).mean()),
                "mean_attributes_per_candidate": float(row_nnz.mean()),
                "connected_candidate_pair_rate": float((upper > 0).mean())
                if len(upper)
                else 0.0,
                "mean_positive_pair_similarity": float(upper[upper > 0].mean())
                if (upper > 0).any()
                else 0.0,
            }
        )
    return pd.DataFrame(rows)


def score_activation_diagnostics(
    frame: pd.DataFrame,
    graph_scores: np.ndarray,
    baseline_scores: np.ndarray,
    representation: str,
    method: str,
) -> pd.DataFrame:
    rows = []
    graph_scores = np.asarray(graph_scores)
    baseline_scores = np.asarray(baseline_scores)
    for (vertical, query_id), group in frame.groupby(["vertical", "query_id"], sort=False):
        positions = group.index.to_numpy(dtype=np.int64)
        graph = graph_scores[positions]
        baseline = baseline_scores[positions]
        product_ids = group["product_id"].astype(str).to_numpy()
        graph_order = np.lexsort((product_ids, -graph))
        baseline_order = np.lexsort((product_ids, -baseline))
        rows.append(
            {
                "vertical": vertical,
                "query_id": str(query_id),
                "query_type": group["query_type"].iloc[0],
                "representation": representation,
                "method": method,
                "graph_score_nonconstant": bool(np.ptp(graph) > 1e-12),
                "ranking_changed_vs_baseline": bool(
                    not np.array_equal(graph_order, baseline_order)
                ),
                "graph_score_std": float(np.std(graph)),
            }
        )
    return pd.DataFrame(rows)
