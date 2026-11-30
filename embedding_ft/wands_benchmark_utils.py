"""Shared utilities for the WANDS fixed-candidate graph reranking benchmark."""

from __future__ import annotations

import hashlib
import json
import math
import re
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Callable, Iterable

import numpy as np
import pandas as pd
from rank_bm25 import BM25Okapi
from scipy import sparse
from sklearn.decomposition import TruncatedSVD
from sklearn.feature_extraction.text import CountVectorizer, TfidfVectorizer
from sklearn.preprocessing import normalize

from embedding_ft.model_versions import E5_MODEL_REVISION

if TYPE_CHECKING:
    from sentence_transformers import SentenceTransformer


def load_faiss():
    """Import FAISS lazily so artifact verification does not need torch or FAISS."""
    import torch  # noqa: F401  # Import before FAISS on macOS to avoid OpenMP runtime conflicts.
    import faiss

    return faiss


TOKEN_RE = re.compile(r"[a-z0-9]+")
SPACE_RE = re.compile(r"\s+")
LABEL_GAINS = {
    "ordinal_E2_P1_I0": {"Exact": 2.0, "Partial": 1.0, "Irrelevant": 0.0},
    "exact_only_E1_P0_I0": {"Exact": 1.0, "Partial": 0.0, "Irrelevant": 0.0},
}


def clean_text(value: object, max_chars: int | None = None) -> str:
    if value is None or pd.isna(value):
        return ""
    text = SPACE_RE.sub(" ", str(value)).strip()
    return text if max_chars is None else text[:max_chars].strip()


def tokenize(text: object) -> list[str]:
    return TOKEN_RE.findall(clean_text(text).casefold())


def minmax_by_query(pairs: pd.DataFrame, scores: np.ndarray) -> np.ndarray:
    result = np.zeros(len(pairs), dtype=np.float32)
    for _, group in pairs.groupby("query_id", sort=False):
        positions = group.index.to_numpy()
        local = np.asarray(scores[positions], dtype=np.float32)
        low, high = float(local.min()), float(local.max())
        if high > low:
            result[positions] = (local - low) / (high - low)
    return result


def ndcg_at_k(labels: np.ndarray, scores: np.ndarray, product_ids: np.ndarray, k: int) -> float:
    order = np.lexsort((product_ids.astype(str), -np.asarray(scores)))
    ranked = np.asarray(labels, dtype=np.float64)[order[:k]]
    ideal = np.sort(np.asarray(labels, dtype=np.float64))[::-1][:k]
    discounts = 1.0 / np.log2(np.arange(2, len(ranked) + 2))
    ideal_discounts = 1.0 / np.log2(np.arange(2, len(ideal) + 2))
    # Use explicit linear gain mappings, matching the ESCI benchmark notebook.
    dcg = float(np.sum(ranked * discounts))
    idcg = float(np.sum(ideal * ideal_discounts))
    return dcg / idcg if idcg > 0 else math.nan


def per_query_ndcg(
    pairs: pd.DataFrame,
    scores: np.ndarray,
    method: str,
    k: int = 20,
) -> pd.DataFrame:
    rows: list[dict] = []
    for query_id, group in pairs.groupby("query_id", sort=False):
        positions = group.index.to_numpy()
        for scheme, gains in LABEL_GAINS.items():
            labels = group["label"].map(gains).to_numpy(dtype=np.float32)
            rows.append(
                {
                    "method": method,
                    "gain_scheme": scheme,
                    "query_id": str(query_id),
                    "query": group["query"].iloc[0],
                    "query_class": group["query_class"].iloc[0],
                    "fold_id": int(group["fold_id"].iloc[0]),
                    "candidate_count": int(len(group)),
                    "ndcg@20": ndcg_at_k(
                        labels,
                        scores[positions],
                        group["product_id"].to_numpy(),
                        k,
                    ),
                }
            )
    return pd.DataFrame(rows)


def mean_validation_ndcg(
    pairs: pd.DataFrame,
    scores: np.ndarray,
    validation_fold: int,
) -> float:
    subset = pairs.loc[pairs["fold_id"].eq(validation_fold)].copy()
    positions = subset.index.to_numpy()
    subset = subset.reset_index(drop=True)
    values = per_query_ndcg(
        subset,
        np.asarray(scores)[positions],
        method="validation",
    )
    return float(
        values.loc[values["gain_scheme"].eq("ordinal_E2_P1_I0"), "ndcg@20"].mean()
    )


def choose_fold_parameters(
    method: str,
    pairs: pd.DataFrame,
    parameter_scores: list[tuple[dict, np.ndarray]],
    test_fold: int,
) -> tuple[dict, np.ndarray, list[dict]]:
    validation_fold = (test_fold + 1) % 5
    evaluated: list[tuple[float, str, dict, np.ndarray]] = []
    records: list[dict] = []
    for params, scores in parameter_scores:
        metric = mean_validation_ndcg(pairs, scores, validation_fold)
        key = json.dumps(params, sort_keys=True)
        evaluated.append((metric, key, params, scores))
        records.append(
            {
                "method": method,
                "test_fold": test_fold,
                "validation_fold": validation_fold,
                **params,
                "validation_ordinal_ndcg@20": metric,
            }
        )
    best = max(evaluated, key=lambda item: (item[0], item[1]))
    return best[2], best[3], records


def tune_oof_scores(
    method: str,
    pairs: pd.DataFrame,
    score_candidates: Callable[[int], list[tuple[dict, np.ndarray]]],
) -> tuple[np.ndarray, pd.DataFrame, dict[int, dict]]:
    output = np.empty(len(pairs), dtype=np.float32)
    tuning: list[dict] = []
    selected: dict[int, dict] = {}
    for test_fold in range(5):
        params, scores, records = choose_fold_parameters(
            method,
            pairs,
            score_candidates(test_fold),
            test_fold,
        )
        mask = pairs["fold_id"].eq(test_fold).to_numpy()
        output[mask] = scores[mask]
        tuning.extend(records)
        selected[test_fold] = params
    return output, pd.DataFrame(tuning), selected


class SparseBM25Index:
    def __init__(self, documents: list[str], k1: float = 1.2, b: float = 0.75):
        self.vectorizer = CountVectorizer(
            tokenizer=tokenize,
            token_pattern=None,
            lowercase=False,
            dtype=np.float32,
        )
        counts = self.vectorizer.fit_transform(documents).tocsr()
        lengths = np.asarray(counts.sum(axis=1)).ravel()
        average_length = max(float(lengths.mean()), 1e-12)
        document_frequency = np.asarray((counts > 0).sum(axis=0)).ravel()
        idf = np.log1p(
            (counts.shape[0] - document_frequency + 0.5)
            / (document_frequency + 0.5)
        ).astype(np.float32)
        coo = counts.tocoo()
        normalizer = k1 * (1.0 - b + b * lengths[coo.row] / average_length)
        weighted_data = (
            idf[coo.col] * coo.data * (k1 + 1.0) / (coo.data + normalizer)
        ).astype(np.float32)
        self.weighted = sparse.csr_matrix(
            (weighted_data, (coo.row, coo.col)), shape=counts.shape
        )

    def score(self, query: str) -> np.ndarray:
        query_vector = self.vectorizer.transform([query]).tocsr().astype(np.float32)
        query_vector.data[:] = 1.0
        return (self.weighted @ query_vector.T).toarray().ravel().astype(np.float32)


def cache_fingerprint(*parts: object) -> str:
    payload = "\x1f".join(map(str, parts))
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()[:16]


def encode_e5(
    products: pd.DataFrame,
    queries: pd.DataFrame,
    cache_root: Path,
    model_name: str,
    device: str,
    batch_size: int,
) -> tuple[np.ndarray, np.ndarray, SentenceTransformer | None]:
    product_path = cache_root / (
        f"e5_products_{cache_fingerprint(model_name, len(products), products.product_id.iloc[0], products.product_id.iloc[-1])}.npy"
    )
    query_path = cache_root / (
        f"e5_queries_{cache_fingerprint(model_name, len(queries), queries.query_id.iloc[0], queries.query_id.iloc[-1])}.npy"
    )
    model = None

    def load_model() -> SentenceTransformer:
        # Load the checkpoint only when an embedding cache is missing.
        from sentence_transformers import SentenceTransformer

        revision = E5_MODEL_REVISION if model_name == "intfloat/multilingual-e5-small" else None
        loaded = SentenceTransformer(model_name, device=device, revision=revision)
        loaded.max_seq_length = 128
        return loaded

    if product_path.exists():
        product_embeddings = np.load(product_path)
    else:
        model = model or load_model()
        product_embeddings = model.encode(
            [f"passage: {text}" for text in products["product_text"]],
            batch_size=batch_size,
            normalize_embeddings=True,
            show_progress_bar=True,
        ).astype(np.float32)
        np.save(product_path, product_embeddings)
    if query_path.exists():
        query_embeddings = np.load(query_path)
    else:
        model = model or load_model()
        query_embeddings = model.encode(
            [f"query: {text}" for text in queries["query"]],
            batch_size=batch_size,
            normalize_embeddings=True,
            show_progress_bar=True,
        ).astype(np.float32)
        np.save(query_path, query_embeddings)
    if len(product_embeddings) != len(products) or len(query_embeddings) != len(queries):
        raise RuntimeError("E5 embedding cache length mismatch")
    return product_embeddings, query_embeddings, model


def build_faiss_knn(
    embeddings: np.ndarray,
    cache_path: Path,
    k: int = 32,
    normalize_vectors: bool = False,
) -> tuple[np.ndarray, np.ndarray]:
    neighbor_path = cache_path.with_suffix(".neighbors.npy")
    score_path = cache_path.with_suffix(".scores.npy")
    if neighbor_path.exists() and score_path.exists():
        return np.load(neighbor_path), np.load(score_path)
    faiss = load_faiss()
    matrix = np.ascontiguousarray(embeddings.astype(np.float32))
    if normalize_vectors:
        faiss.normalize_L2(matrix)
    index = faiss.IndexHNSWFlat(matrix.shape[1], 32, faiss.METRIC_INNER_PRODUCT)
    index.hnsw.efConstruction = 120
    index.hnsw.efSearch = 128
    index.add(matrix)
    raw_scores, raw_neighbors = index.search(matrix, k + 1)
    neighbors = np.empty((len(matrix), k), dtype=np.int32)
    scores = np.empty((len(matrix), k), dtype=np.float32)
    for i, (row_neighbors, row_scores) in enumerate(zip(raw_neighbors, raw_scores)):
        selected = [
            (int(neighbor), float(score))
            for neighbor, score in zip(row_neighbors, row_scores)
            if neighbor >= 0 and neighbor != i
        ]
        if len(selected) < k:
            selected.extend(
                [selected[-1] if selected else (i, 0.0)] * (k - len(selected))
            )
        neighbors[i] = [neighbor for neighbor, _ in selected[:k]]
        scores[i] = [score for _, score in selected[:k]]
    np.save(neighbor_path, neighbors)
    np.save(score_path, scores)
    return neighbors, scores


def knn_to_transition(
    neighbors: np.ndarray,
    scores: np.ndarray,
    n_nodes: int,
    k: int,
    symmetrize: bool = True,
) -> sparse.csr_matrix:
    rows = np.repeat(np.arange(n_nodes, dtype=np.int32), k)
    cols = neighbors[:, :k].reshape(-1)
    values = np.maximum(scores[:, :k].reshape(-1), 0.0).astype(np.float32)
    matrix = sparse.csr_matrix((values, (rows, cols)), shape=(n_nodes, n_nodes))
    if symmetrize:
        matrix = matrix.maximum(matrix.T)
    matrix.setdiag(0.0)
    matrix.eliminate_zeros()
    row_sums = np.asarray(matrix.sum(axis=1)).ravel()
    inverse = np.divide(
        1.0,
        row_sums,
        out=np.zeros_like(row_sums, dtype=np.float32),
        where=row_sums > 0,
    )
    return sparse.diags(inverse) @ matrix


def parse_attribute_tokens(row: object, max_features: int = 192) -> list[str]:
    tokens: set[str] = set()
    product_class = clean_text(row.product_class).casefold()
    if product_class:
        tokens.add(f"class::{product_class}")
    hierarchy = [
        clean_text(part).casefold()
        for part in clean_text(row.category_hierarchy).split("/")
        if clean_text(part)
    ]
    for level, category in enumerate(hierarchy):
        tokens.add(f"category_{level}::{category}")
    feature_count = 0
    for raw in clean_text(row.product_features).split("|"):
        if ":" not in raw:
            continue
        key, value = raw.split(":", 1)
        key = clean_text(key).casefold()
        value = clean_text(value).casefold()
        if not key or not value:
            continue
        tokens.add(f"feature::{key}={value}")
        feature_count += 1
        if feature_count >= max_features:
            break
    return sorted(tokens)


def build_attribute_matrix(
    products: pd.DataFrame,
    cache_root: Path,
) -> tuple[sparse.csr_matrix, TfidfVectorizer]:
    matrix_path = cache_root / "attribute_tfidf_v1.npz"
    vectorizer_path = cache_root / "attribute_vocabulary_v1.json"
    documents = [parse_attribute_tokens(row) for row in products.itertuples(index=False)]
    if matrix_path.exists() and vectorizer_path.exists():
        vocabulary = json.loads(vectorizer_path.read_text(encoding="utf-8"))
        vectorizer = TfidfVectorizer(
            analyzer=lambda values: values,
            lowercase=False,
            vocabulary=vocabulary,
            norm="l2",
            sublinear_tf=True,
        )
        # Fit only establishes IDF; transform values are loaded from cache.
        vectorizer.fit(documents)
        matrix = sparse.load_npz(matrix_path).tocsr()
    else:
        vectorizer = TfidfVectorizer(
            analyzer=lambda values: values,
            lowercase=False,
            min_df=2,
            max_df=0.20,
            norm="l2",
            sublinear_tf=True,
            dtype=np.float32,
        )
        matrix = vectorizer.fit_transform(documents).tocsr().astype(np.float32)
        sparse.save_npz(matrix_path, matrix)
        vectorizer_path.write_text(
            json.dumps(vectorizer.vocabulary_, ensure_ascii=False),
            encoding="utf-8",
        )
    if matrix.shape[0] != len(products):
        raise RuntimeError("Attribute matrix cache length mismatch")
    return matrix, vectorizer


def build_attribute_projection(
    attribute_matrix: sparse.csr_matrix,
    cache_root: Path,
    dimensions: int = 192,
    k: int = 32,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    embedding_path = cache_root / f"attribute_svd_{dimensions}.npy"
    if embedding_path.exists():
        embeddings = np.load(embedding_path)
    else:
        svd = TruncatedSVD(
            n_components=dimensions,
            n_iter=7,
            random_state=42,
        )
        embeddings = svd.fit_transform(attribute_matrix).astype(np.float32)
        embeddings = normalize(embeddings, norm="l2").astype(np.float32)
        np.save(embedding_path, embeddings)
        (cache_root / f"attribute_svd_{dimensions}_report.json").write_text(
            json.dumps(
                {"explained_variance_ratio_sum": float(svd.explained_variance_ratio_.sum())},
                indent=2,
            ),
            encoding="utf-8",
        )
    neighbors, scores = build_faiss_knn(
        embeddings,
        cache_root / f"attribute_projection_knn{k}",
        k=k,
        normalize_vectors=True,
    )
    return embeddings, neighbors, scores


def graph_seed_signals(
    pairs: pd.DataFrame,
    baseline_scores: np.ndarray,
    transition: sparse.csr_matrix,
    product_index: dict[str, int],
    seed_counts: Iterable[int] = (1, 4, 8),
    hop_depths: Iterable[int] = (1, 2),
    hop_decay: float = 0.5,
) -> dict[tuple[int, int], np.ndarray]:
    outputs = {
        (seed_count, hop_depth): np.zeros(len(pairs), dtype=np.float32)
        for seed_count in seed_counts
        for hop_depth in hop_depths
    }
    n_nodes = transition.shape[0]
    for _, group in pairs.groupby("query_id", sort=False):
        positions = group.index.to_numpy()
        candidates = np.asarray(
            [product_index[str(pid)] for pid in group["product_id"]],
            dtype=np.int32,
        )
        order = np.lexsort(
            (
                group["product_id"].astype(str).to_numpy(),
                -np.asarray(baseline_scores)[positions],
            )
        )
        for seed_count in seed_counts:
            seeds = candidates[order[: min(seed_count, len(order))]]
            seed_vector = np.zeros(n_nodes, dtype=np.float32)
            seed_vector[seeds] = 1.0 / max(len(seeds), 1)
            one_hop = np.asarray(transition.T @ seed_vector).ravel().astype(np.float32)
            outputs[(seed_count, 1)][positions] = one_hop[candidates]
            if (seed_count, 2) in outputs:
                two_hop = np.asarray(transition.T @ one_hop).ravel().astype(np.float32)
                outputs[(seed_count, 2)][positions] = (
                    one_hop[candidates] + hop_decay * two_hop[candidates]
                )
    return outputs


def heterogeneous_seed_signals(
    pairs: pd.DataFrame,
    baseline_scores: np.ndarray,
    attribute_matrix: sparse.csr_matrix,
    product_index: dict[str, int],
    seed_counts: Iterable[int] = (1, 4, 8),
    hop_depths: Iterable[int] = (1, 2),
    hop_decay: float = 0.5,
) -> dict[tuple[int, int], np.ndarray]:
    outputs = {
        (seed_count, hop_depth): np.zeros(len(pairs), dtype=np.float32)
        for seed_count in seed_counts
        for hop_depth in hop_depths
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
                -np.asarray(baseline_scores)[positions],
            )
        )
        for seed_count in seed_counts:
            seeds = candidates[order[: min(seed_count, len(order))]]
            attribute_signal = np.asarray(attribute_matrix[seeds].sum(axis=0)).ravel()
            one_hop = np.asarray(attribute_matrix @ attribute_signal).ravel().astype(np.float32)
            outputs[(seed_count, 1)][positions] = one_hop[candidates]
            if (seed_count, 2) in outputs:
                second_attributes = np.asarray(attribute_matrix.T @ one_hop).ravel()
                two_hop = np.asarray(attribute_matrix @ second_attributes).ravel().astype(
                    np.float32
                )
                outputs[(seed_count, 2)][positions] = (
                    one_hop[candidates] + hop_decay * two_hop[candidates]
                )
    return outputs


def local_candidate_transitions(
    pairs: pd.DataFrame,
    product_embeddings: np.ndarray,
    product_index: dict[str, int],
    product_class: np.ndarray,
    category_leaf: np.ndarray,
    top_ks: Iterable[int] = (2, 4),
) -> dict[int, dict[str, sparse.csr_matrix]]:
    result = {k: {} for k in top_ks}
    maximum_k = max(top_ks)
    for query_id, group in pairs.groupby("query_id", sort=False):
        indices = np.asarray(
            [product_index[str(pid)] for pid in group["product_id"]],
            dtype=np.int32,
        )
        local = np.ascontiguousarray(product_embeddings[indices], dtype=np.float32)
        n = len(local)
        if n <= 1:
            for k in top_ks:
                result[k][str(query_id)] = sparse.eye(n, dtype=np.float32, format="csr")
            continue
        index = load_faiss().IndexFlatIP(local.shape[1])
        index.add(local)
        raw_scores, raw_neighbors = index.search(local, min(maximum_k + 1, n))
        classes = product_class[indices]
        leaves = category_leaf[indices]
        for k in top_ks:
            rows, cols, values = [], [], []
            for source in range(n):
                selected = [
                    (int(target), float(score))
                    for target, score in zip(raw_neighbors[source], raw_scores[source])
                    if target >= 0 and target != source
                ][: min(k, n - 1)]
                for target, score in selected:
                    if score < 0.20:
                        continue
                    weight = max(score, 0.0)
                    if classes[source] and classes[source] == classes[target]:
                        weight += 0.15
                    if leaves[source] and leaves[source] == leaves[target]:
                        weight += 0.10
                    rows.extend((source, target))
                    cols.extend((target, source))
                    values.extend((weight, weight))
            adjacency = sparse.csr_matrix(
                (np.asarray(values, dtype=np.float32), (rows, cols)),
                shape=(n, n),
            )
            adjacency.sum_duplicates()
            row_sums = np.asarray(adjacency.sum(axis=1)).ravel()
            inverse = np.divide(
                1.0,
                row_sums,
                out=np.zeros_like(row_sums, dtype=np.float32),
                where=row_sums > 0,
            )
            transition = sparse.diags(inverse) @ adjacency
            isolated = np.flatnonzero(row_sums == 0)
            if len(isolated):
                transition = transition.tolil()
                transition[isolated, isolated] = 1.0
                transition = transition.tocsr()
            result[k][str(query_id)] = transition
    return result


def local_diffusion_scores(
    pairs: pd.DataFrame,
    seed_scores: np.ndarray,
    transitions: dict[str, sparse.csr_matrix],
    restart: float,
    steps: int,
    corrected_ppr: bool,
) -> np.ndarray:
    seed_all = minmax_by_query(pairs, seed_scores)
    output = np.empty(len(pairs), dtype=np.float32)
    for query_id, group in pairs.groupby("query_id", sort=False):
        positions = group.index.to_numpy()
        seed = seed_all[positions]
        ranking = seed.copy()
        transition = transitions[str(query_id)]
        for _ in range(steps):
            if corrected_ppr:
                ranking = restart * seed + (1.0 - restart) * (transition.T @ ranking)
            else:
                ranking = (1.0 - restart) * seed + restart * (transition @ ranking)
        output[positions] = np.asarray(ranking).ravel()
    return output


def rg1_fold_scores(
    pairs: pd.DataFrame,
    products: pd.DataFrame,
    queries: pd.DataFrame,
    product_embeddings: np.ndarray,
    query_embeddings: np.ndarray,
    product_index: dict[str, int],
    query_index: dict[str, int],
    test_fold: int,
    blends: Iterable[float] = (0.0, 0.25, 0.5, 0.75, 1.0),
) -> list[tuple[dict, np.ndarray]]:
    validation_fold = (test_fold + 1) % 5
    train_folds = set(range(5)) - {test_fold, validation_fold}
    train = pairs[
        pairs["fold_id"].isin(train_folds) & ~pairs["label"].eq("Irrelevant")
    ]
    sums = np.zeros_like(product_embeddings, dtype=np.float32)
    weights = np.zeros(len(products), dtype=np.float32)
    label_weights = {"Exact": 1.0, "Partial": 0.5}
    for row in train.itertuples(index=False):
        p = product_index[str(row.product_id)]
        q = query_index[str(row.query_id)]
        weight = label_weights[row.label]
        sums[p] += weight * query_embeddings[q]
        weights[p] += weight
    seen = weights > 0
    means = np.zeros_like(product_embeddings, dtype=np.float32)
    means[seen] = sums[seen] / weights[seen, None]
    candidates = []
    pair_product_indices = pairs["product_id"].map(product_index).to_numpy(dtype=np.int32)
    pair_query_indices = pairs["query_id"].map(query_index).to_numpy(dtype=np.int32)
    for blend in blends:
        matrix = product_embeddings.copy()
        matrix[seen] = (1.0 - blend) * matrix[seen] + blend * means[seen]
        matrix = normalize(matrix, norm="l2").astype(np.float32)
        scores = np.einsum(
            "ij,ij->i",
            query_embeddings[pair_query_indices],
            matrix[pair_product_indices],
            optimize=True,
        ).astype(np.float32)
        candidates.append(({"blend": float(blend)}, scores))
    return candidates


def grit_fold_signal(
    pairs: pd.DataFrame,
    products: pd.DataFrame,
    product_index: dict[str, int],
    baseline_scores: np.ndarray,
    test_fold: int,
    seed_count: int,
) -> np.ndarray:
    validation_fold = (test_fold + 1) % 5
    train_folds = set(range(5)) - {test_fold, validation_fold}
    train = pairs[
        pairs["fold_id"].isin(train_folds) & ~pairs["label"].eq("Irrelevant")
    ]
    train_queries = sorted(train["query_id"].unique())
    train_query_index = {query_id: i for i, query_id in enumerate(train_queries)}
    exact = np.zeros((len(products), len(train_queries)), dtype=np.float32)
    partial = np.zeros_like(exact)
    for row in train.itertuples(index=False):
        p = product_index[str(row.product_id)]
        q = train_query_index[str(row.query_id)]
        if row.label == "Exact":
            exact[p, q] = 1.0
        elif row.label == "Partial":
            partial[p, q] = 1.0

    output = np.zeros(len(pairs), dtype=np.float32)
    target_folds = {validation_fold, test_fold}
    for _, group in pairs[pairs["fold_id"].isin(target_folds)].groupby(
        "query_id", sort=False
    ):
        positions = group.index.to_numpy()
        candidates = group["product_id"].map(product_index).to_numpy(dtype=np.int32)
        order = np.lexsort(
            (
                group["product_id"].astype(str).to_numpy(),
                -np.asarray(baseline_scores)[positions],
            )
        )
        seeds = candidates[order[: min(seed_count, len(order))]]
        e_seed = exact[seeds].sum(axis=0)
        p_seed = partial[seeds].sum(axis=0)
        local_scores = (
            3.0 * (exact[candidates] @ e_seed)
            + 2.0 * (exact[candidates] @ p_seed)
            + 2.0 * (partial[candidates] @ e_seed)
            + 1.0 * (partial[candidates] @ p_seed)
        )
        # GRIT creates edges only between distinct products. Remove the
        # candidate-to-itself co-occurrence contribution for seed products.
        seed_set = set(map(int, seeds))
        for local_index, candidate in enumerate(candidates):
            if int(candidate) in seed_set:
                local_scores[local_index] -= (
                    3.0 * float(exact[candidate].sum())
                    + float(partial[candidate].sum())
                )
        output[positions] = np.maximum(local_scores, 0.0)
    return output


def bootstrap_ci(values: np.ndarray, repetitions: int, seed: int) -> tuple[float, float]:
    values = np.asarray(values, dtype=np.float64)
    values = values[np.isfinite(values)]
    if len(values) <= 1 or repetitions <= 0:
        return (math.nan, math.nan)
    rng = np.random.default_rng(seed)
    means = np.empty(repetitions, dtype=np.float64)
    for i in range(repetitions):
        means[i] = rng.choice(values, size=len(values), replace=True).mean()
    return tuple(map(float, np.quantile(means, [0.025, 0.975])))
