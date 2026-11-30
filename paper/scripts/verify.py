"""Recompute paper statistics and figures using only checked-in experiment artifacts."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from embedding_ft.wands_query_level_analysis import (
    classify_gain,
    nonlinear_contrasts,
    plot_neighbour_purity,
    summarize_bins,
)
from paper.scripts import coherence_baselines as coherence
from paper.scripts import followup_analysis as followup
from paper.scripts import redraw_attribute_shuffles_vertical as shuffles
from paper.scripts import redraw_metadata_fields as fields
from paper.scripts.prepare_wands_examples import select_examples
from paper.scripts.whole_catalog import recompute

ROOT = Path(__file__).resolve().parents[2]
GRADED = "graded_E2_P1_I0"
EXACT = "exact_only_E1_P0_I0"
TASK1 = "task1_E1_S0.1_C0.01_I0"
HYBRID = "Hybrid BM25 + E5 (w=0.8)"


def check(label: str, observed, expected, *, atol=1e-8) -> None:
    np.testing.assert_allclose(observed, expected, atol=atol, rtol=0, err_msg=label)
    print(f"Verified {label}", flush=True)


def wands_tables(wands: Path, output: Path):
    with (wands / "data/data_report.json").open() as handle:
        report = json.load(handle)
    counts = report["counts"]
    check("Table 1 WANDS scope", [counts[k] for k in ("products", "queries", "unique_query_product_pairs")],
          [42994, 480, 231873])
    labels = report["label_counts"]
    check("Section 4.1 WANDS label shares (%)",
          [100 * labels[k] / counts["unique_query_product_pairs"] for k in ("Exact", "Partial", "Irrelevant")],
          [11.0, 62.8, 26.2], atol=.05)
    folds = pd.read_csv(wands / "data/fold_summary.csv")
    check("Section 4.3 WANDS fold sizes", folds.sort_values("fold_id").queries, [96] * 5)
    check("Table 1 WANDS list depth (mean, median)",
          [report["candidate_count"]["mean"], report["candidate_count"]["50%"]], [483.1, 215], atol=.05)
    reranking = pd.read_csv(wands / "reranking/per_query_ndcg.csv")
    means = reranking.groupby(["method", "gain_scheme"])["ndcg@20"].mean().unstack()
    methods = [
        "BM25 candidate rerank", "BM25 full catalog → judged candidates",
        "Dense bi-encoder (multilingual E5)", followup.HYBRID_METHOD,
        "GRIT-WANDS fused", "LexBoost TCT-HNP", followup.GRAPH_METHOD,
    ]
    table3 = means.loc[methods, ["ordinal_E2_P1_I0", EXACT]].copy()
    table3.columns = [GRADED, EXACT]
    metrics = pd.read_csv(wands / "coherence/per_query_metrics.csv", dtype={"query_id": str})
    table3.loc["Coherence graph (post hoc)"] = (
        metrics.loc[metrics.method.eq("Hybrid-seeded/fused attribute graph")]
        .groupby("gain_scheme")["ndcg@20"].mean()
    )
    check("Table 3 WANDS nDCG", table3.to_numpy(), [
        [.8172, .6277], [.8378, .6549], [.8386, .6397], [.8444, .6691],
        [.8409, .6395], [.8520, .6479], [.8601, .6520], [.8634, .6740],
    ], atol=.00005)
    table3.to_csv(output / "table3_wands.csv")

    primary = followup.run_primary_comparisons(
        wands / "reranking/per_query_ndcg.csv",
        wands / "heterogeneous_ablation/per_query_ndcg.csv",
        bootstrap_iterations=20_000, randomization_iterations=100_000, seed=20270817,
    )
    primary.to_csv(output / "table3_reference_comparisons.csv", index=False)
    check("Table 3 reference inference",
          primary.iloc[0][["mean_difference", "ci95_low", "ci95_high", "holm_adjusted_p"]].to_numpy(float),
          [.0156, .0033, .0276, .0358], atol=.00005)
    pair = coherence.paired_comparison(
        metrics, "Hybrid-seeded/fused attribute graph", "Candidate-BM25 + E5", GRADED, coherence.SEED,
    )
    check("Table 3 coherence inference", [pair[k] for k in ("mean_difference", "ci95_low", "ci95_high")],
          [.0189, .0129, .0254], atol=.00005)
    if pair["p_value_two_sided"] >= .001:
        raise ValueError("Coherence randomization p-value differs from Table 3")
    pd.DataFrame([pair]).to_csv(output / "table3_coherence_comparison.csv", index=False)

    scores = followup.load_pair_scores(wands / "reranking/pair_scores.parquet")
    composition = followup.topk_label_composition(scores, cutoff=20)
    composition.to_csv(output / "table4_label_composition.csv", index=False)
    check("Table 4 rank exposure", composition.pivot(index="label", columns="method", values="count")
          .loc[["Exact", "Partial", "Irrelevant"], [followup.HYBRID_METHOD, followup.GRAPH_METHOD]].to_numpy(),
          [[3555, 3610], [5173, 5340], [723, 501]])
    expected = pd.read_csv(wands / "table5_examples.csv", dtype={"query_id": str, "product_id": str})
    examples = select_examples(scores, expected[["product_id", "product_name"]].drop_duplicates())
    check("Table 5 highlighted ranks", examples.loc[examples.highlight, "rank"], [72, 4, 214, 2, 28, 1])
    pd.testing.assert_frame_equal(examples.reset_index(drop=True), expected)
    examples.to_csv(output / "table5_examples.csv", index=False)
    return scores


def boundary_table(archive: Path, scores: pd.DataFrame, output: Path) -> None:
    def esci_scores(folder, method_pair, gain, expected_n):
        frame = pd.read_parquet(archive / folder / "per_query_ndcg.parquet")
        wide = frame.loc[frame.gain_scheme.eq(gain) & frame.method.isin(method_pair)].pivot(
            index=["vertical", "query_id"], columns="method", values="ndcg@20",
        )
        check(f"Table 6 {folder} case count", wide.dropna().shape[0], expected_n)
        return wide[list(method_pair)].mean().tolist()

    audit = pd.read_csv(archive / "data_prep/esci_reduced_hard_subset_audit.csv")
    counts = audit.loc[audit.vertical.eq("overall")].iloc[0]
    vertical = pd.read_csv(archive / "data_prep/esci_vertical_reproduction.csv")
    check("Table 1 ESCI scope", [vertical.products.sum(), counts.original_queries, counts.original_judgment_rows,
          counts.hard_queries_retained, counts.hard_judgment_rows_retained], [222630, 1502, 28670, 415, 8313])
    joined = pd.read_parquet(archive / "data_prep/enriched_esci/products_enriched.parquet",
                             columns=["product_id", "product_locale", "enriched_matched"])
    check("ESCI-S unique ASIN/locale coverage", joined.enriched_matched.mean(), .925, atol=.0005)

    rows = [
        esci_scores("reranking_graph_benchmark",
                    (HYBRID, "Heterogeneous brand+color IDF-L2 1-hop (self excluded)"), TASK1, 1502),
        esci_scores("reranking_graph_benchmark_enriched",
                    (HYBRID, "Heterogeneous M2_enriched_semantic validation-selected"), TASK1, 1502),
        esci_scores("reranking_graph_curated_type_nodes",
                    ("B2 Hybrid selected_for_task1 (w=1.0)",
                     "Heterogeneous N6_parent_leaf_type_brand_color selected_for_task1"), "task1", 415),
    ]
    _, coverage = followup.candidate_coverage_sensitivity(
        scores, [20, 50, 100, 200], repetitions=200, bootstrap_iterations=20_000,
        randomization_iterations=100_000, seed=20270817,
    )
    coverage.to_csv(output / "wands_candidate_coverage.csv", index=False)
    rows.append(coverage.iloc[0][["right_mean", "left_mean"]].to_list())
    check("Table 6 boundary nDCG", rows, [
        [.9417, .9417], [.9417, .9417], [.8223, .8235], [.9338, .9499],
    ], atol=.00005)
    check("Section 5.3 hard-subset and 20-item gains",
          [rows[2][1] - rows[2][0], rows[3][1] - rows[3][0]], [.0011, .0160], atol=.00005)
    pd.DataFrame(rows, columns=["hybrid_ndcg20", "graph_ndcg20"],
                 index=["ESCI", "ESCI-S", "ESCI-S hard", "WANDS 20-item lists"]).to_csv(output / "table6_boundary.csv")


def figures(wands: Path, output: Path) -> None:
    fig_dir = output / "figures"
    fig_dir.mkdir(parents=True, exist_ok=True)
    ablation = fields.load_rows(wands / "heterogeneous_ablation/ndcg_summary.csv")
    registry = pd.read_csv(wands / "heterogeneous_ablation/ablation_config_registry.csv")
    check("Table 2 factorial size", len(registry), 112)
    check("Figure 2 gains over hybrid", ablation["gain"], [.0137, .0209, .0206, .0215], atol=.00005)
    fields.configure_style()
    fields.draw(ablation, fig_dir / "metadata_fields_v2")
    corruption_root = wands / "attribute_corruption"
    shuffle = shuffles.load_data(corruption_root / "corruption_curve_summary.csv")
    raw = pd.read_parquet(corruption_root / "per_query_ndcg20.parquet")
    invariants = ["row_degrees_preserved", "column_degrees_preserved", "binary_incidence_preserved"]
    if not raw[invariants].all().all():
        raise ValueError("A shuffle changed a degree or edge-incidence invariant")
    per_seed = (
        raw.loc[raw.selection_mode.eq("headline_fixed") & raw.gain_scheme.eq(GRADED)]
        .groupby(["family_id", "requested_rate", "corruption_seed"]).ndcg.mean()
    )
    means = per_seed.groupby(level=["family_id", "requested_rate"]).mean()
    endpoints = pd.read_csv(corruption_root / "primary_full_corruption_results.csv")
    expected = endpoints.loc[endpoints.selection_mode.eq("headline_fixed")].set_index("family_id")
    check("Figure 3 complete-shuffle mean nDCG",
          means.xs(1.0, level="requested_rate").reindex(expected.index),
          expected["full_corruption_mean_ndcg@20"])
    endpoint = expected["full_corruption_mean_ndcg@20"]
    check("Section 5.2 shuffle endpoints", [
        expected.loc["a5_class_global", "clean_mean_ndcg@20"], endpoint["a5_class_global"],
        endpoint["a5_class_within_category"], expected.loc["a6_class_global", "clean_mean_ndcg@20"],
        endpoint["a6_class_global"], endpoint["a6_feature_key_preserving"], endpoint["a6_joint_global"],
    ], [.8582, .8316, .8371, .8650, .8655, .8603, .8586], atol=.00005)
    shuffles.draw(shuffle, fig_dir / "attribute_shuffles_vertical_v2")

    features = pd.read_csv(wands / "query_level_graph_gain/per_query_features.csv")
    features["gain_group"] = features.graded_delta.map(classify_gain)
    bins = ["<0.80", "0.80–0.89", "0.90–0.99", "1.00"]
    purity = summarize_bins(features, "neighbor_purity_bin", bins)
    check("Figure 4 purity bin counts", purity.n_queries, [39, 19, 33, 383])
    contrast = nonlinear_contrasts(features).iloc[0]
    check("Figure 4 purity contrast",
          contrast[["right_minus_left", "ci95_low", "ci95_high"]].to_numpy(float),
          [.1230, .0476, .2049], atol=.00005)
    check("Section 5.3 purity groups (queries, mean differences, folds)",
          [contrast.left_n + contrast.right_n, contrast.left_n, contrast.right_n,
           contrast.left_mean_delta, contrast.right_mean_delta, contrast.folds_same_direction],
          [474, 39, 435, -.0979, .0251, 5], atol=.00005)
    purity.to_csv(output / "figure4_purity_bins.csv", index=False)
    plot_neighbour_purity(purity, fig_dir / "neighbour_quality_vs_graph_gain")


def table7(wands: Path, output: Path) -> None:
    result = output / "table7"
    recompute(wands / "full_catalog_sanity", result)
    check("Table 7 pool counts", pd.read_csv(result / "pool_counts.csv").iloc[0], [40, 1069, 860, 209])
    calib = pd.read_csv(result / "calibration.csv")
    check("Table 7 calibration", calib[["calibration_pairs", "three_class_accuracy", "binary_useful_accuracy"]], [
        [100, .74, .90], [100, .75, .88], [20, .60, .90], [19, 11/19, 16/19],
    ])
    rates = pd.read_csv(result / "useful_rates.csv")
    check("Table 7 method-unique useful counts",
          rates[["graph_only_n", "hybrid_only_n", "graph_only_useful", "hybrid_only_useful"]],
          [[204, 212, 195, 201], [40, 40, 32, 34], [40, 40, 27, 25], [65, 57, 52, 28], [65, 57, 46, 23]])
    ci = pd.read_csv(result / "cluster_intervals.csv")
    check("Table 7 cluster intervals", ci[["ci95_low", "ci95_high"]],
          [[-.238, .203], [-.018, .610], [-.013, .604]], atol=.0005)
    check("Section 5.4 query clusters", ci.query_clusters, [22, 22, 22])


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=ROOT / "outputs/paper/verification")
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    archive = ROOT / "artifacts"
    wands = archive / "wands"
    scores = wands_tables(wands, args.output)
    boundary_table(archive, scores, args.output)
    table7(wands, args.output)
    figures(wands, args.output)


if __name__ == "__main__":
    main()
