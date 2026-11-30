#!/usr/bin/env python3
"""Post-hoc analyses for the WSDM 2027 short-paper draft.

The script is intentionally read-only with respect to the established WANDS
benchmark artifacts. It adds three paper-facing checks:

1. paired query-level inference for the heterogeneous graph versus the tuned
   BM25+E5 hybrid;
2. evaluation-only candidate-coverage sensitivity using repeated uniform
   subsampling of each query's judged candidates; and
3. a compact summary of the existing attribute-set ablation.

Candidate subsampling does not rebuild or retune any ranker. It measures how
well the already-fixed rankings can be distinguished when fewer judgments are
visible, so it is a sensitivity analysis rather than a causal deployment test.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
from pathlib import Path
from typing import Iterable, Sequence

import numpy as np
import pandas as pd


GRAPH_METHOD = "Heterogeneous attribute graph 1-hop"
HYBRID_METHOD = "Hybrid BM25 + E5"
REFERENCE_CONFIG = "A1__B1__C1__D1"
NESTED_CONFIG = "NESTED_SELECTED"
GAIN_MAP = {"Exact": 2.0, "Partial": 1.0, "Irrelevant": 0.0}


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def ndcg_at_k(
    gains: np.ndarray,
    scores: np.ndarray,
    product_ids: np.ndarray,
    cutoff: int,
) -> float:
    """Linear-gain nDCG with deterministic product-id tie breaking."""

    order = np.lexsort((product_ids.astype(str), -np.asarray(scores)))
    effective = min(int(cutoff), len(order))
    ranked = np.asarray(gains, dtype=np.float64)[order[:effective]]
    ideal = np.sort(np.asarray(gains, dtype=np.float64))[::-1][:effective]
    discounts = 1.0 / np.log2(np.arange(2, effective + 2))
    dcg = float(np.sum(ranked * discounts))
    idcg = float(np.sum(ideal * discounts))
    return dcg / idcg if idcg > 0.0 else math.nan


def paired_bootstrap_ci(
    differences: np.ndarray,
    iterations: int,
    seed: int,
) -> tuple[float, float]:
    values = np.asarray(differences, dtype=np.float64)
    values = values[np.isfinite(values)]
    if len(values) == 0:
        raise ValueError("No finite paired differences")
    rng = np.random.default_rng(seed)
    bootstrap = np.empty(iterations, dtype=np.float64)
    for start in range(0, iterations, 1_000):
        width = min(1_000, iterations - start)
        indices = rng.integers(0, len(values), size=(width, len(values)))
        bootstrap[start : start + width] = values[indices].mean(axis=1)
    return tuple(np.quantile(bootstrap, [0.025, 0.975]).tolist())


def paired_sign_flip_p(
    differences: np.ndarray,
    iterations: int,
    seed: int,
) -> float:
    """Monte-Carlo two-sided paired randomization test for a zero mean."""

    values = np.asarray(differences, dtype=np.float64)
    values = values[np.isfinite(values)]
    if len(values) == 0:
        raise ValueError("No finite paired differences")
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


def holm_adjust(p_values: Sequence[float]) -> np.ndarray:
    values = np.asarray(p_values, dtype=np.float64)
    order = np.argsort(values)
    adjusted_sorted = np.maximum.accumulate(
        (len(values) - np.arange(len(values))) * values[order]
    )
    adjusted_sorted = np.minimum(adjusted_sorted, 1.0)
    adjusted = np.empty_like(adjusted_sorted)
    adjusted[order] = adjusted_sorted
    return adjusted


def finite_mean(values: Sequence[float]) -> tuple[float, int]:
    finite = np.asarray(values, dtype=np.float64)
    finite = finite[np.isfinite(finite)]
    return (float(finite.mean()), int(len(finite))) if len(finite) else (math.nan, 0)


def summarize_paired(
    left: pd.Series,
    right: pd.Series,
    bootstrap_iterations: int,
    randomization_iterations: int,
    seed: int,
) -> dict[str, float | int]:
    aligned = pd.concat([left.rename("left"), right.rename("right")], axis=1).dropna()
    differences = aligned["left"].to_numpy() - aligned["right"].to_numpy()
    low, high = paired_bootstrap_ci(differences, bootstrap_iterations, seed)
    p_value = paired_sign_flip_p(differences, randomization_iterations, seed + 1)
    return {
        "n_queries": int(len(differences)),
        "left_mean": float(aligned["left"].mean()),
        "right_mean": float(aligned["right"].mean()),
        "mean_difference": float(differences.mean()),
        "ci95_low": float(low),
        "ci95_high": float(high),
        "p_value_two_sided": p_value,
        "wins": int(np.count_nonzero(differences > 1e-12)),
        "ties": int(np.count_nonzero(np.abs(differences) <= 1e-12)),
        "losses": int(np.count_nonzero(differences < -1e-12)),
    }


def run_primary_comparisons(
    reranking_per_query: Path,
    ablation_per_query: Path,
    bootstrap_iterations: int,
    randomization_iterations: int,
    seed: int,
) -> pd.DataFrame:
    reranking = pd.read_csv(reranking_per_query, dtype={"query_id": str})
    ablation = pd.read_csv(ablation_per_query, dtype={"query_id": str})

    reranking = reranking.loc[
        reranking["method"].isin([GRAPH_METHOD, HYBRID_METHOD])
    ].copy()
    reranking["metric"] = reranking["gain_scheme"].map(
        {
            "ordinal_E2_P1_I0": "graded_ndcg@20",
            "exact_only_E1_P0_I0": "exact_only_ndcg@20",
        }
    )
    reranking = reranking.dropna(subset=["metric"])

    ablation = ablation.loc[
        ablation["config_id"].isin([REFERENCE_CONFIG, NESTED_CONFIG])
        & ablation["cutoff"].eq(20)
    ].copy()
    ablation["metric"] = ablation["gain_scheme"].map(
        {
            "graded_E2_P1_I0": "graded_ndcg@20",
            "exact_only_E1_P0_I0": "exact_only_ndcg@20",
        }
    )
    ablation = ablation.dropna(subset=["metric"])

    rows: list[dict] = []
    for metric in ["graded_ndcg@20", "exact_only_ndcg@20"]:
        hybrid = (
            reranking.loc[
                reranking["method"].eq(HYBRID_METHOD)
                & reranking["metric"].eq(metric),
                ["query_id", "ndcg@20"],
            ]
            .set_index("query_id")["ndcg@20"]
        )
        for config_id, label in [
            (REFERENCE_CONFIG, "reference_graph_vs_hybrid"),
            (NESTED_CONFIG, "nested_selected_vs_hybrid"),
        ]:
            graph = (
                ablation.loc[
                    ablation["config_id"].eq(config_id)
                    & ablation["metric"].eq(metric),
                    ["query_id", "ndcg"],
                ]
                .set_index("query_id")["ndcg"]
            )
            result = summarize_paired(
                graph,
                hybrid,
                bootstrap_iterations=bootstrap_iterations,
                randomization_iterations=randomization_iterations,
                seed=seed + len(rows) * 17,
            )
            rows.append(
                {
                    "comparison": label,
                    "metric": metric,
                    "left": config_id,
                    "right": HYBRID_METHOD,
                    **result,
                }
            )

    output = pd.DataFrame(rows)
    output["holm_adjusted_p"] = holm_adjust(output["p_value_two_sided"])
    return output


def load_pair_scores(pair_scores_path: Path) -> pd.DataFrame:
    columns = ["query_id", "product_id", "label", "method", "score"]
    selected = [GRAPH_METHOD, HYBRID_METHOD]
    try:
        pairs = pd.read_parquet(
            pair_scores_path,
            columns=columns,
            filters=[("method", "in", selected)],
        )
    except (TypeError, ValueError, OSError):
        pairs = pd.read_parquet(pair_scores_path, columns=columns)
        pairs = pairs.loc[pairs["method"].isin(selected)].copy()

    pairs["query_id"] = pairs["query_id"].astype(str)
    pairs["product_id"] = pairs["product_id"].astype(str)
    score_wide = pairs.pivot(
        index=["query_id", "product_id", "label"],
        columns="method",
        values="score",
    ).reset_index()
    missing = [method for method in selected if method not in score_wide.columns]
    if missing:
        raise ValueError(f"Missing methods in pair scores: {missing}")
    if score_wide[selected].isna().any().any():
        raise ValueError("Pair-score methods do not align one-to-one")
    return score_wide


def candidate_coverage_sensitivity(
    score_wide: pd.DataFrame,
    candidate_sizes: Iterable[int],
    repetitions: int,
    bootstrap_iterations: int,
    randomization_iterations: int,
    seed: int,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    query_groups = {
        query_id: group.reset_index(drop=True)
        for query_id, group in score_wide.groupby("query_id", sort=True)
    }
    detail_rows: list[dict] = []

    for size_index, requested_size in enumerate(candidate_sizes):
        rng = np.random.default_rng(seed + size_index * 10_003)
        for query_id, group in query_groups.items():
            labels = group["label"].map(GAIN_MAP).to_numpy(dtype=np.float64)
            product_ids = group["product_id"].to_numpy()
            graph_scores = group[GRAPH_METHOD].to_numpy(dtype=np.float64)
            hybrid_scores = group[HYBRID_METHOD].to_numpy(dtype=np.float64)
            available = len(group)
            sample_size = min(int(requested_size), available)
            local_repetitions = repetitions if available > sample_size else 1
            graph_values: list[float] = []
            hybrid_values: list[float] = []
            for _ in range(local_repetitions):
                indices = (
                    rng.choice(available, size=sample_size, replace=False)
                    if available > sample_size
                    else np.arange(available)
                )
                graph_values.append(
                    ndcg_at_k(
                        labels[indices],
                        graph_scores[indices],
                        product_ids[indices],
                        cutoff=20,
                    )
                )
                hybrid_values.append(
                    ndcg_at_k(
                        labels[indices],
                        hybrid_scores[indices],
                        product_ids[indices],
                        cutoff=20,
                    )
                )
            graph_mean, graph_defined = finite_mean(graph_values)
            hybrid_mean, hybrid_defined = finite_mean(hybrid_values)
            if graph_defined != hybrid_defined:
                raise ValueError("Methods disagree on whether sampled nDCG is defined")
            detail_rows.append(
                {
                    "requested_candidate_size": int(requested_size),
                    "query_id": query_id,
                    "original_candidate_count": available,
                    "evaluated_candidate_count": sample_size,
                    "sampling_repetitions": local_repetitions,
                    "defined_repetitions": graph_defined,
                    "graph_expected_ndcg@20": graph_mean,
                    "hybrid_expected_ndcg@20": hybrid_mean,
                }
            )

    detail = pd.DataFrame(detail_rows)
    detail["expected_difference"] = (
        detail["graph_expected_ndcg@20"] - detail["hybrid_expected_ndcg@20"]
    )

    summary_rows: list[dict] = []
    for size_index, (requested_size, group) in enumerate(
        detail.groupby("requested_candidate_size", sort=True)
    ):
        indexed = group.set_index("query_id")
        result = summarize_paired(
            indexed["graph_expected_ndcg@20"],
            indexed["hybrid_expected_ndcg@20"],
            bootstrap_iterations=bootstrap_iterations,
            randomization_iterations=randomization_iterations,
            seed=seed + 50_000 + size_index * 31,
        )
        summary_rows.append(
            {
                "requested_candidate_size": int(requested_size),
                "queries_truncated": int(
                    np.count_nonzero(
                        group["original_candidate_count"]
                        > group["evaluated_candidate_count"]
                    )
                ),
                "mean_evaluated_candidate_count": float(
                    group["evaluated_candidate_count"].mean()
                ),
                "sampling_repetitions": repetitions,
                **result,
            }
        )
    summary = pd.DataFrame(summary_rows)
    summary["holm_adjusted_p"] = holm_adjust(summary["p_value_two_sided"])
    return detail, summary


def topk_label_composition(score_wide: pd.DataFrame, cutoff: int = 20) -> pd.DataFrame:
    rows: list[dict] = []
    for method in [GRAPH_METHOD, HYBRID_METHOD]:
        counts = {label: 0 for label in GAIN_MAP}
        for _, group in score_wide.groupby("query_id", sort=False):
            order = np.lexsort(
                (
                    group["product_id"].astype(str).to_numpy(),
                    -group[method].to_numpy(dtype=np.float64),
                )
            )
            selected = group["label"].to_numpy()[order[:cutoff]]
            values, frequencies = np.unique(selected, return_counts=True)
            for label, frequency in zip(values, frequencies, strict=True):
                counts[str(label)] += int(frequency)
        total = sum(counts.values())
        for label in ["Exact", "Partial", "Irrelevant"]:
            rows.append(
                {
                    "method": method,
                    "cutoff": cutoff,
                    "label": label,
                    "count": counts[label],
                    "share": counts[label] / total,
                    "total_ranked_pairs": total,
                }
            )
    return pd.DataFrame(rows)


def summarize_metadata_ablation(
    ndcg_summary_path: Path,
    matrix_summary_path: Path,
    paired_comparisons_path: Path,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    configs = {
        "A1": "A1__B1__C1__D1",
        "A2": "A2__B1__C1__D1",
        "A3": "A3__B1__C1__D1",
        "A4": "A4__B1__C1__D1",
    }
    ndcg = pd.read_csv(ndcg_summary_path)
    ndcg = ndcg.loc[
        ndcg["config_id"].isin(configs.values())
        & ndcg["gain_scheme"].eq("graded_E2_P1_I0")
        & ndcg["cutoff"].eq(20)
        & ndcg["aggregation"].eq("overall")
    ].copy()
    ndcg["factor_a"] = ndcg["config_id"].str.split("__").str[0]
    ndcg = ndcg[
        ["factor_a", "config_id", "attribute_variant", "mean_ndcg", "ci95_low", "ci95_high"]
    ]

    matrix = pd.read_csv(matrix_summary_path)
    matrix = matrix.loc[matrix["factor_b"].eq("B1")].drop_duplicates("factor_a")
    matrix = matrix[
        ["factor_a", "nodes", "edges", "zero_degree_products", "mean_attributes_per_product"]
    ]
    summary = ndcg.merge(matrix, on="factor_a", how="left").sort_values("factor_a")

    paired = pd.read_csv(paired_comparisons_path)
    paired = paired.loc[
        paired["comparison"].str.startswith(("A2 ", "A3 ", "A4 "))
    ].copy()
    return summary, paired


def parse_args() -> argparse.Namespace:
    paper_root = Path(__file__).resolve().parents[1]
    outputs_root = paper_root.parent / "outputs"
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--wands-root",
        type=Path,
        default=outputs_root / "wands",
        help="Path containing WANDS reranking and heterogeneous_ablation outputs.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=outputs_root / "paper" / "followup",
    )
    parser.add_argument("--seed", type=int, default=20270817)
    parser.add_argument("--bootstrap-iterations", type=int, default=20_000)
    parser.add_argument("--randomization-iterations", type=int, default=100_000)
    parser.add_argument("--subsampling-repetitions", type=int, default=200)
    parser.add_argument(
        "--candidate-sizes",
        type=int,
        nargs="+",
        default=[20, 50, 100, 200],
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    reranking_root = args.wands_root / "reranking"
    ablation_root = args.wands_root / "heterogeneous_ablation"
    args.output_dir.mkdir(parents=True, exist_ok=True)

    inputs = {
        "reranking_per_query": reranking_root / "per_query_ndcg.csv",
        "pair_scores": reranking_root / "pair_scores.parquet",
        "ablation_per_query": ablation_root / "per_query_ndcg.csv",
        "ablation_summary": ablation_root / "ndcg_summary.csv",
        "attribute_matrix_summary": ablation_root / "attribute_matrix_summary.csv",
        "paired_comparisons": ablation_root / "paired_comparisons.csv",
    }
    missing = [str(path) for path in inputs.values() if not path.exists()]
    if missing:
        raise FileNotFoundError(f"Missing required inputs: {missing}")

    primary = run_primary_comparisons(
        inputs["reranking_per_query"],
        inputs["ablation_per_query"],
        bootstrap_iterations=args.bootstrap_iterations,
        randomization_iterations=args.randomization_iterations,
        seed=args.seed,
    )
    primary.to_csv(args.output_dir / "paired_graph_vs_hybrid.csv", index=False)

    score_wide = load_pair_scores(inputs["pair_scores"])
    composition = topk_label_composition(score_wide, cutoff=20)
    composition.to_csv(args.output_dir / "top20_label_composition.csv", index=False)
    coverage_detail, coverage_summary = candidate_coverage_sensitivity(
        score_wide,
        candidate_sizes=args.candidate_sizes,
        repetitions=args.subsampling_repetitions,
        bootstrap_iterations=args.bootstrap_iterations,
        randomization_iterations=args.randomization_iterations,
        seed=args.seed,
    )
    coverage_detail.to_csv(
        args.output_dir / "candidate_coverage_per_query.csv", index=False
    )
    coverage_summary.to_csv(
        args.output_dir / "candidate_coverage_summary.csv", index=False
    )

    metadata_summary, metadata_paired = summarize_metadata_ablation(
        inputs["ablation_summary"],
        inputs["attribute_matrix_summary"],
        inputs["paired_comparisons"],
    )
    metadata_summary.to_csv(
        args.output_dir / "metadata_restriction_summary.csv", index=False
    )
    metadata_paired.to_csv(
        args.output_dir / "metadata_restriction_paired.csv", index=False
    )

    report = {
        "analysis": "WSDM 2027 short-paper follow-up",
        "seed": args.seed,
        "settings": {
            "bootstrap_iterations": args.bootstrap_iterations,
            "randomization_iterations": args.randomization_iterations,
            "subsampling_repetitions": args.subsampling_repetitions,
            "candidate_sizes": args.candidate_sizes,
            "candidate_cutoff": 20,
            "candidate_sampling": "uniform without replacement within each query",
        },
        "input_sha256": {
            name: sha256_file(path) for name, path in inputs.items()
        },
        "primary_comparisons": primary.to_dict(orient="records"),
        "top20_label_composition": composition.to_dict(orient="records"),
        "candidate_coverage_summary": coverage_summary.to_dict(orient="records"),
        "metadata_restriction_summary": metadata_summary.to_dict(orient="records"),
        "limitations": [
            "All analyses are post hoc and use fixed rankings produced by the established benchmark.",
            "Candidate subsampling changes visible judgment coverage only; it does not rebuild or retune a ranker.",
            "Sampled nDCG values with zero ideal gain are undefined and excluded, matching the main WANDS protocol.",
            "Candidate subsampling does not reproduce ESCI's label distribution or metadata schema.",
            "Metadata variants come from the pre-existing 64-configuration WANDS ablation.",
        ],
    }
    with (args.output_dir / "report.json").open("w", encoding="utf-8") as handle:
        json.dump(report, handle, indent=2, ensure_ascii=False)

    print(primary.to_string(index=False))
    print("\nCandidate-coverage sensitivity")
    print(coverage_summary.to_string(index=False))
    print("\nMetadata restriction summary")
    print(metadata_summary.to_string(index=False))


if __name__ == "__main__":
    main()
