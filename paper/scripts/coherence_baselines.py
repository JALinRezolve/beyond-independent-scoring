#!/usr/bin/env python3
"""Leakage-safe WANDS coherence baselines for the WSDM paper.

This script reads established benchmark artifacts and writes only inside the
paper repository.  It adds two diagnostics requested during narrative review:

1. a catalog-BM25 + E5 hybrid, tuned with the existing five-fold protocol;
2. a one-hop native-attribute graph whose seeds and fusion score both come
   from the validation-tuned candidate-BM25 + E5 hybrid.

The second diagnostic fixes the hybrid weight first on validation queries,
then tunes graph seed count and fusion weight on the same validation fold.
The selected parameters are applied only to the held-out test fold.  It uses
the same cached broad IDF-L2 product-attribute matrix as the reference run and
never changes established scripts, notebooks, caches, or raw outputs.
"""

from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import sparse


SEED = 42
GAIN_SCHEMES = {
    "graded_E2_P1_I0": {"Exact": 2.0, "Partial": 1.0, "Irrelevant": 0.0},
    "exact_only_E1_P0_I0": {"Exact": 1.0, "Partial": 0.0, "Irrelevant": 0.0},
}
METHODS = {
    "candidate_bm25": "BM25 candidate rerank",
    "catalog_bm25": "BM25 full catalog → judged candidates",
    "e5": "Dense bi-encoder (multilingual E5)",
    "published_hybrid": "Hybrid BM25 + E5",
    "reference_graph": "Heterogeneous attribute graph 1-hop",
}


def find_research_root() -> Path:
    for candidate in Path(__file__).resolve().parents:
        if (candidate / "outputs/wands/data/products.parquet").exists():
            return candidate
    raise RuntimeError("Could not locate brainpowa-research root")


def minmax_by_query(pairs: pd.DataFrame, scores: np.ndarray) -> np.ndarray:
    output = np.zeros(len(pairs), dtype=np.float32)
    for _, group in pairs.groupby("query_id", sort=False):
        positions = group.index.to_numpy()
        local = np.asarray(scores[positions], dtype=np.float32)
        low, high = float(local.min()), float(local.max())
        if high > low:
            output[positions] = (local - low) / (high - low)
    return output


def ndcg_at_k(
    gains: np.ndarray,
    scores: np.ndarray,
    product_ids: np.ndarray,
    cutoff: int = 20,
) -> float:
    order = np.lexsort((product_ids.astype(str), -np.asarray(scores)))
    ranked = np.asarray(gains, dtype=np.float64)[order[:cutoff]]
    ideal = np.sort(np.asarray(gains, dtype=np.float64))[::-1][:cutoff]
    discounts = 1.0 / np.log2(np.arange(2, len(ranked) + 2))
    ideal_discounts = 1.0 / np.log2(np.arange(2, len(ideal) + 2))
    dcg = float(np.sum(ranked * discounts))
    idcg = float(np.sum(ideal * ideal_discounts))
    return dcg / idcg if idcg > 0 else math.nan


def per_query_metrics(
    pairs: pd.DataFrame,
    scores: np.ndarray,
    method: str,
) -> pd.DataFrame:
    rows: list[dict] = []
    for query_id, group in pairs.groupby("query_id", sort=False):
        positions = group.index.to_numpy()
        for scheme, mapping in GAIN_SCHEMES.items():
            rows.append(
                {
                    "method": method,
                    "gain_scheme": scheme,
                    "query_id": str(query_id),
                    "fold_id": int(group["fold_id"].iloc[0]),
                    "ndcg@20": ndcg_at_k(
                        group["label"].map(mapping).to_numpy(dtype=np.float32),
                        np.asarray(scores)[positions],
                        group["product_id"].to_numpy(),
                    ),
                }
            )
    return pd.DataFrame(rows)


def mean_graded_on_fold(
    pairs: pd.DataFrame,
    scores: np.ndarray,
    fold_id: int,
) -> float:
    subset = pairs.loc[pairs["fold_id"].eq(fold_id)].copy()
    positions = subset.index.to_numpy()
    subset = subset.reset_index(drop=True)
    metrics = per_query_metrics(subset, np.asarray(scores)[positions], "validation")
    return float(
        metrics.loc[
            metrics["gain_scheme"].eq("graded_E2_P1_I0"), "ndcg@20"
        ].mean()
    )


def tune_hybrid_oof(
    pairs: pd.DataFrame,
    lexical: np.ndarray,
    dense: np.ndarray,
    label: str,
) -> tuple[np.ndarray, dict[int, dict], pd.DataFrame]:
    lexical_norm = minmax_by_query(pairs, lexical)
    dense_norm = minmax_by_query(pairs, dense)
    output = np.empty(len(pairs), dtype=np.float32)
    selected: dict[int, dict] = {}
    tuning_rows: list[dict] = []
    for test_fold in range(5):
        validation_fold = (test_fold + 1) % 5
        candidates: list[tuple[float, str, float, np.ndarray]] = []
        for dense_weight in np.arange(0.0, 1.0001, 0.1):
            scores = (
                (1.0 - dense_weight) * lexical_norm + dense_weight * dense_norm
            ).astype(np.float32)
            metric = mean_graded_on_fold(pairs, scores, validation_fold)
            params = {"dense_weight": float(dense_weight)}
            key = json.dumps(params, sort_keys=True)
            candidates.append((metric, key, float(dense_weight), scores))
            tuning_rows.append(
                {
                    "method": label,
                    "test_fold": test_fold,
                    "validation_fold": validation_fold,
                    "dense_weight": float(dense_weight),
                    "validation_graded_ndcg@20": metric,
                }
            )
        _, _, dense_weight, scores = max(candidates, key=lambda item: (item[0], item[1]))
        mask = pairs["fold_id"].eq(test_fold).to_numpy()
        output[mask] = scores[mask]
        selected[test_fold] = {"dense_weight": dense_weight}
    return output, selected, pd.DataFrame(tuning_rows)


def one_hop_local_signal(
    matrix: sparse.csr_matrix,
    candidate_positions: np.ndarray,
    seed_positions: np.ndarray,
) -> np.ndarray:
    # For one hop, evaluating X X^T z only at candidate rows is algebraically
    # identical to computing the full-catalog product vector and slicing it.
    seed_attributes = matrix[seed_positions].sum(axis=0)
    return np.asarray(matrix[candidate_positions] @ seed_attributes.T).ravel().astype(
        np.float32
    )


def hybrid_seeded_graph_oof(
    pairs: pd.DataFrame,
    candidate_bm25: np.ndarray,
    e5: np.ndarray,
    hybrid_parameters: dict[int, dict],
    attribute_matrix: sparse.csr_matrix,
    product_index: dict[str, int],
) -> tuple[np.ndarray, dict[int, dict], pd.DataFrame]:
    candidate_norm = minmax_by_query(pairs, candidate_bm25)
    e5_norm = minmax_by_query(pairs, e5)
    output = np.empty(len(pairs), dtype=np.float32)
    selected: dict[int, dict] = {}
    tuning_rows: list[dict] = []

    for test_fold in range(5):
        validation_fold = (test_fold + 1) % 5
        dense_weight = float(hybrid_parameters[test_fold]["dense_weight"])
        hybrid_scores = (
            (1.0 - dense_weight) * candidate_norm + dense_weight * e5_norm
        ).astype(np.float32)
        hybrid_norm = minmax_by_query(pairs, hybrid_scores)
        relevant_folds = {test_fold, validation_fold}
        graph_signals = {
            seed_count: np.zeros(len(pairs), dtype=np.float32)
            for seed_count in (1, 4, 8)
        }
        for _, group in pairs.groupby("query_id", sort=False):
            if int(group["fold_id"].iloc[0]) not in relevant_folds:
                continue
            positions = group.index.to_numpy()
            candidates = np.asarray(
                [product_index[str(pid)] for pid in group["product_id"]],
                dtype=np.int32,
            )
            order = np.lexsort(
                (
                    group["product_id"].astype(str).to_numpy(),
                    -hybrid_scores[positions],
                )
            )
            for seed_count in (1, 4, 8):
                seeds = candidates[order[: min(seed_count, len(order))]]
                graph_signals[seed_count][positions] = one_hop_local_signal(
                    attribute_matrix,
                    candidates,
                    seeds,
                )

        candidates: list[tuple[float, str, dict, np.ndarray]] = []
        for seed_count, raw_graph in graph_signals.items():
            graph_norm = minmax_by_query(pairs, raw_graph)
            for hybrid_weight in np.arange(0.0, 1.0001, 0.25):
                scores = (
                    hybrid_weight * hybrid_norm
                    + (1.0 - hybrid_weight) * graph_norm
                ).astype(np.float32)
                params = {
                    "dense_weight": dense_weight,
                    "seed_count": seed_count,
                    "hop_depth": 1,
                    "hybrid_weight": float(hybrid_weight),
                }
                metric = mean_graded_on_fold(pairs, scores, validation_fold)
                key = json.dumps(params, sort_keys=True)
                candidates.append((metric, key, params, scores))
                tuning_rows.append(
                    {
                        "method": "Hybrid-seeded/fused attribute graph",
                        "test_fold": test_fold,
                        "validation_fold": validation_fold,
                        **params,
                        "validation_graded_ndcg@20": metric,
                    }
                )
        _, _, params, scores = max(candidates, key=lambda item: (item[0], item[1]))
        mask = pairs["fold_id"].eq(test_fold).to_numpy()
        output[mask] = scores[mask]
        selected[test_fold] = params
    return output, selected, pd.DataFrame(tuning_rows)


def paired_bootstrap_ci(
    differences: np.ndarray,
    iterations: int,
    seed: int,
) -> tuple[float, float]:
    values = np.asarray(differences, dtype=np.float64)
    values = values[np.isfinite(values)]
    rng = np.random.default_rng(seed)
    means = np.empty(iterations, dtype=np.float64)
    for start in range(0, iterations, 1_000):
        width = min(1_000, iterations - start)
        indices = rng.integers(0, len(values), size=(width, len(values)))
        means[start : start + width] = values[indices].mean(axis=1)
    return tuple(np.quantile(means, [0.025, 0.975]).tolist())


def paired_sign_flip_p(
    differences: np.ndarray,
    iterations: int,
    seed: int,
) -> float:
    values = np.asarray(differences, dtype=np.float64)
    values = values[np.isfinite(values)]
    observed = abs(float(values.mean()))
    rng = np.random.default_rng(seed)
    extreme = 0
    completed = 0
    for start in range(0, iterations, 1_000):
        width = min(1_000, iterations - start)
        signs = rng.integers(0, 2, size=(width, len(values)), dtype=np.int8)
        signs = signs.astype(np.float64) * 2.0 - 1.0
        randomized = np.abs((signs * values).mean(axis=1))
        extreme += int(np.count_nonzero(randomized >= observed - 1e-15))
        completed += width
    return float((extreme + 1) / (completed + 1))


def paired_comparison(
    metrics: pd.DataFrame,
    left: str,
    right: str,
    scheme: str,
    seed: int,
) -> dict:
    subset = metrics.loc[metrics["gain_scheme"].eq(scheme)]
    wide = subset.pivot(index="query_id", columns="method", values="ndcg@20")
    aligned = wide[[left, right]].dropna()
    differences = aligned[left].to_numpy() - aligned[right].to_numpy()
    low, high = paired_bootstrap_ci(differences, 20_000, seed)
    return {
        "left": left,
        "right": right,
        "gain_scheme": scheme,
        "n_queries": int(len(differences)),
        "left_mean": float(aligned[left].mean()),
        "right_mean": float(aligned[right].mean()),
        "mean_difference": float(differences.mean()),
        "ci95_low": float(low),
        "ci95_high": float(high),
        "p_value_two_sided": paired_sign_flip_p(differences, 100_000, seed + 1),
        "wins": int(np.count_nonzero(differences > 1e-12)),
        "ties": int(np.count_nonzero(np.abs(differences) <= 1e-12)),
        "losses": int(np.count_nonzero(differences < -1e-12)),
    }


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def main() -> None:
    research_root = find_research_root()
    output_root = research_root / "outputs/paper/coherence_baselines"
    output_root.mkdir(parents=True, exist_ok=True)

    data_root = research_root / "outputs/wands/data"
    reranking_root = research_root / "outputs/wands/reranking"
    pair_score_path = reranking_root / "pair_scores.parquet"
    matrix_path = reranking_root / "cache/attribute_tfidf_v1.npz"

    products = pd.read_parquet(data_root / "products.parquet")
    queries = pd.read_parquet(data_root / "queries.parquet")
    labels = pd.read_parquet(data_root / "query_product_labels.parquet")
    for frame, column in ((products, "product_id"), (queries, "query_id")):
        frame[column] = frame[column].astype(str)
    labels["query_id"] = labels["query_id"].astype(str)
    labels["product_id"] = labels["product_id"].astype(str)
    products = products.sort_values("product_id", kind="stable").reset_index(drop=True)
    queries = queries.sort_values("query_id", kind="stable").reset_index(drop=True)
    pairs = (
        labels.merge(
            queries[["query_id", "query", "query_class", "fold_id"]],
            on=["query_id", "fold_id"],
            how="left",
            validate="many_to_one",
        )
        .sort_values(["query_id", "product_id"], kind="stable")
        .reset_index(drop=True)
    )
    product_index = {pid: i for i, pid in enumerate(products["product_id"])}

    requested_methods = list(METHODS.values())
    scores_long = pd.read_parquet(
        pair_score_path,
        columns=["query_id", "product_id", "label", "method", "score"],
        filters=[("method", "in", requested_methods)],
    )
    scores_long["query_id"] = scores_long["query_id"].astype(str)
    scores_long["product_id"] = scores_long["product_id"].astype(str)
    score_wide = scores_long.pivot(
        index=["query_id", "product_id", "label"],
        columns="method",
        values="score",
    ).reset_index()
    score_wide = pairs[["query_id", "product_id", "label"]].merge(
        score_wide,
        on=["query_id", "product_id", "label"],
        how="left",
        validate="one_to_one",
    )
    if score_wide[requested_methods].isna().any().any():
        raise RuntimeError("Established method scores do not align with WANDS pairs")

    candidate_bm25 = score_wide[METHODS["candidate_bm25"]].to_numpy(np.float32)
    catalog_bm25 = score_wide[METHODS["catalog_bm25"]].to_numpy(np.float32)
    e5 = score_wide[METHODS["e5"]].to_numpy(np.float32)
    published_hybrid = score_wide[METHODS["published_hybrid"]].to_numpy(np.float32)
    reference_graph = score_wide[METHODS["reference_graph"]].to_numpy(np.float32)

    reproduced_hybrid, hybrid_selected, hybrid_tuning = tune_hybrid_oof(
        pairs,
        candidate_bm25,
        e5,
        "Candidate-BM25 + E5 (reproduced)",
    )
    maximum_error = float(np.max(np.abs(reproduced_hybrid - published_hybrid)))
    if maximum_error > 1e-6:
        raise RuntimeError(f"Published hybrid reproduction failed: max error={maximum_error}")

    catalog_hybrid, catalog_selected, catalog_tuning = tune_hybrid_oof(
        pairs,
        catalog_bm25,
        e5,
        "Catalog-BM25 + E5",
    )
    attribute_matrix = sparse.load_npz(matrix_path).tocsr().astype(np.float32)
    if attribute_matrix.shape[0] != len(products):
        raise RuntimeError("Cached broad attribute matrix is not product-aligned")
    hybrid_graph, graph_selected, graph_tuning = hybrid_seeded_graph_oof(
        pairs,
        candidate_bm25,
        e5,
        hybrid_selected,
        attribute_matrix,
        product_index,
    )

    score_outputs = {
        "Candidate-BM25 + E5": reproduced_hybrid,
        "Catalog-BM25 + E5": catalog_hybrid,
        "Hybrid-seeded/fused attribute graph": hybrid_graph,
        "Reference catalog-BM25 graph": reference_graph,
    }
    metric_parts = [
        per_query_metrics(pairs, scores, method)
        for method, scores in score_outputs.items()
    ]
    metrics = pd.concat(metric_parts, ignore_index=True)
    summary = (
        metrics.groupby(["method", "gain_scheme"], sort=True)["ndcg@20"]
        .agg([("n_queries", "count"), ("mean_ndcg@20", "mean")])
        .reset_index()
    )
    comparisons = pd.DataFrame(
        [
            paired_comparison(
                metrics,
                "Hybrid-seeded/fused attribute graph",
                "Candidate-BM25 + E5",
                scheme,
                SEED + index * 101,
            )
            for index, scheme in enumerate(GAIN_SCHEMES)
        ]
        + [
            paired_comparison(
                metrics,
                "Catalog-BM25 + E5",
                "Candidate-BM25 + E5",
                scheme,
                SEED + 1_000 + index * 101,
            )
            for index, scheme in enumerate(GAIN_SCHEMES)
        ]
        + [
            paired_comparison(
                metrics,
                "Reference catalog-BM25 graph",
                "Catalog-BM25 + E5",
                scheme,
                SEED + 2_000 + index * 101,
            )
            for index, scheme in enumerate(GAIN_SCHEMES)
        ]
        + [
            paired_comparison(
                metrics,
                "Hybrid-seeded/fused attribute graph",
                "Catalog-BM25 + E5",
                scheme,
                SEED + 3_000 + index * 101,
            )
            for index, scheme in enumerate(GAIN_SCHEMES)
        ]
    )

    tuning = pd.concat([hybrid_tuning, catalog_tuning, graph_tuning], ignore_index=True)
    metrics.to_csv(output_root / "per_query_metrics.csv", index=False)
    summary.to_csv(output_root / "summary.csv", index=False)
    comparisons.to_csv(output_root / "paired_comparisons.csv", index=False)
    tuning.to_csv(output_root / "validation_tuning.csv", index=False)

    report = {
        "scope": "WANDS fixed judged-list reranking",
        "protocol": "test=f; validation=(f+1)%5",
        "candidate_count": int(len(pairs)),
        "query_count": int(pairs["query_id"].nunique()),
        "published_hybrid_reproduction_max_abs_error": maximum_error,
        "hybrid_parameters": hybrid_selected,
        "catalog_hybrid_parameters": catalog_selected,
        "hybrid_graph_parameters": graph_selected,
        "attribute_matrix": {
            "shape": list(attribute_matrix.shape),
            "nnz": int(attribute_matrix.nnz),
            "source": str(matrix_path.relative_to(research_root)),
        },
        "input_sha256": {
            "pair_scores": sha256_file(pair_score_path),
            "attribute_matrix": sha256_file(matrix_path),
        },
        "summary": summary.to_dict(orient="records"),
        "paired_comparisons": comparisons.to_dict(orient="records"),
        "interpretation_guardrail": (
            "This is a fixed-list diagnostic. It does not establish full-catalog recall."
        ),
    }
    (output_root / "report.json").write_text(
        json.dumps(report, indent=2) + "\n",
        encoding="utf-8",
    )
    print(summary.to_string(index=False))
    print("\nPaired comparisons")
    print(comparisons.to_string(index=False))
    print("\nSelected hybrid graph parameters", graph_selected)
    print("\nSaved", output_root)


if __name__ == "__main__":
    main()
