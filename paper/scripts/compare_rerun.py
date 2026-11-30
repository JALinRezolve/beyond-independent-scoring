"""Compare a fresh rerun under ``outputs/`` with the archived results in ``artifacts/``.

Run this after any part of the rerun pipeline in the README. Each check takes
the rows behind one paper item, joins the archived and regenerated values on
their identifiers, and reports

* how many rows differ by more than ``--tolerance``;
* the largest difference in a reported mean (for per-query results) or in a
  single row (for tables that are already summaries or rankings).

Status ``identical`` means no row differs. ``same to 4 d.p.`` means some rows
differ but every compared mean or summary value agrees to four decimals, the
precision used in the paper. ``close`` means the largest difference in a
compared mean is below 5e-4. Checks whose outputs have not been regenerated
are reported as ``not rerun``. Only ``DIFFERS`` and missing rows make the
script exit with an error.
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]

WANDS_TABLE3 = (
    "BM25 candidate rerank",
    "BM25 full catalog → judged candidates",
    "Dense bi-encoder (multilingual E5)",
    "Hybrid BM25 + E5",
    "GRIT-WANDS fused",
    "LexBoost TCT-HNP",
    "Heterogeneous attribute graph 1-hop",
)
PAPER_CONFIGS = (
    "A1__B1__C1__D1",  # Reference graph
    "A5__B1__C2__D2",  # Class only graph
    "A7__B2__C2__D1",  # Feature only graph
    "A6__B2__C2__D1",  # Class+feature graph
    "A3__B2__C2__D1",  # Class+feature+hierarchy graph
)
ESCI_TABLE6 = (
    "Hybrid BM25 + E5 (w=0.8)",
    "Heterogeneous brand+color IDF-L2 1-hop (self excluded)",
    "Heterogeneous M2_enriched_semantic validation-selected",
    "B2 Hybrid selected_for_task1 (w=1.0)",
    "Heterogeneous N6_parent_leaf_type_brand_color selected_for_task1",
)


@dataclass(frozen=True)
class Check:
    name: str
    archived: str
    regenerated: str
    keys: tuple[str, ...]
    value: str
    # Rows to keep, as {column: allowed values}. Empty means all archived rows.
    keep: dict[str, tuple] = field(default_factory=dict)
    # Columns that define one reported mean. Empty means compare single rows.
    mean_over: tuple[str, ...] = ()


CHECKS = (
    Check(
        "Table 3: WANDS baselines and Reference graph",
        "artifacts/wands/reranking/per_query_ndcg.csv",
        "outputs/wands/reranking/per_query_ndcg.csv",
        ("method", "gain_scheme", "query_id"), "ndcg@20",
        keep={"method": WANDS_TABLE3}, mean_over=("method", "gain_scheme"),
    ),
    Check(
        "Table 3: coherence graph",
        "artifacts/wands/coherence/per_query_metrics.csv",
        "outputs/paper/coherence_baselines/per_query_metrics.csv",
        ("method", "gain_scheme", "query_id"), "ndcg@20",
        mean_over=("method", "gain_scheme"),
    ),
    Check(
        "Table 5: qualitative examples",
        "artifacts/wands/table5_examples.csv",
        "outputs/paper/table5_examples.csv",
        ("query_id", "method", "rank"), "product_id",
    ),
    Check(
        "Table 2 / Figure 2: factorial configurations",
        "artifacts/wands/heterogeneous_ablation/ndcg_summary.csv",
        "outputs/wands/heterogeneous_ablation/ndcg_summary.csv",
        ("config_id", "gain_scheme", "cutoff", "aggregation", "fold_id"), "mean_ndcg",
        keep={"config_id": PAPER_CONFIGS, "aggregation": ("overall",)},
    ),
    Check(
        "Figure 3: attribute shuffles",
        "artifacts/wands/attribute_corruption/corruption_curve_summary.csv",
        "outputs/wands/attribute_corruption/corruption_curve_summary.csv",
        ("family_id", "selection_mode", "requested_rate", "query_scope", "gain_scheme", "cutoff"),
        "mean_ndcg",
        keep={"selection_mode": ("headline_fixed",), "query_scope": ("overall",)},
    ),
    Check(
        "Figure 4: neighbourhood purity",
        "artifacts/wands/query_level_graph_gain/per_query_features.csv",
        "outputs/wands/query_level_graph_gain/per_query_features.csv",
        ("query_id",), "neighbor_useful_purity",
    ),
    Check(
        "Table 7: whole-catalog graph top-20",
        "artifacts/wands/full_catalog_sanity/retrieval/graph_top20.csv",
        "outputs/wands/full_catalog_sanity/retrieval/graph_top20.csv",
        ("query_id", "rank"), "product_id",
    ),
    Check(
        "Table 7: whole-catalog hybrid top-20",
        "artifacts/wands/full_catalog_sanity/retrieval/hybrid_top20.csv",
        "outputs/wands/full_catalog_sanity/retrieval/hybrid_top20.csv",
        ("query_id", "rank"), "product_id",
    ),
    Check(
        "Table 6: ESCI brand+colour graph",
        "artifacts/reranking_graph_benchmark/per_query_ndcg.parquet",
        "outputs/reranking_graph_benchmark/per_query_ndcg.parquet",
        ("method", "gain_scheme", "vertical", "query_id"), "ndcg@20",
        keep={"method": ESCI_TABLE6}, mean_over=("method", "gain_scheme"),
    ),
    Check(
        "Table 6: ESCI-S enriched graph",
        "artifacts/reranking_graph_benchmark_enriched/per_query_ndcg.parquet",
        "outputs/reranking_graph_benchmark_enriched/per_query_ndcg.parquet",
        ("method", "gain_scheme", "vertical", "query_id"), "ndcg@20",
        keep={"method": ESCI_TABLE6}, mean_over=("method", "gain_scheme"),
    ),
    Check(
        "Table 6: ESCI-S hard type+brand/colour graph",
        "artifacts/reranking_graph_curated_type_nodes/per_query_ndcg.parquet",
        "outputs/reranking_graph_curated_type_nodes/per_query_ndcg.parquet",
        ("method", "gain_scheme", "vertical", "query_id"), "ndcg@20",
        keep={"method": ESCI_TABLE6}, mean_over=("method", "gain_scheme"),
    ),
)


def read_table(path: Path, columns: list[str]) -> pd.DataFrame:
    if path.suffix == ".parquet":
        frame = pd.read_parquet(path, columns=columns)
    else:
        frame = pd.read_csv(path, usecols=columns, dtype=str)
    return frame.astype(str)


def numeric(values: pd.Series) -> pd.Series:
    return pd.to_numeric(values.replace({"nan": np.nan, "None": np.nan}), errors="coerce")


def compare(check: Check, root: Path, tolerance: float) -> dict:
    result = {"check": check.name, "rows": 0, "rows_differing": 0, "max_diff": np.nan}
    regenerated_path = root / check.regenerated
    if not regenerated_path.exists():
        return {**result, "status": "not rerun"}
    columns = list(dict.fromkeys([*check.keys, *check.mean_over, *check.keep, check.value]))
    archived = read_table(root / check.archived, columns)
    regenerated = read_table(regenerated_path, columns)
    for column, allowed in check.keep.items():
        archived = archived.loc[archived[column].isin(allowed)]
    merged = archived.merge(
        regenerated.drop(columns=[c for c in columns if c not in check.keys and c != check.value]),
        on=list(check.keys), how="left", suffixes=("_archived", "_rerun"), validate="one_to_one",
        indicator=True,
    )
    left = merged[f"{check.value}_archived"]
    right = merged[f"{check.value}_rerun"]
    missing = int(merged["_merge"].eq("left_only").sum())
    if numeric(left).notna().any() and check.value != "product_id":
        a, b = numeric(left), numeric(right)
        same = (a - b).abs().le(tolerance) | (a.isna() & b.isna())
        if check.mean_over:
            groups = merged[list(check.mean_over)]
            means = pd.DataFrame({"a": a, "b": b}).groupby([groups[c] for c in check.mean_over]).mean()
            max_diff = float((means.a - means.b).abs().max())
        else:
            max_diff = float((a - b).abs().max())
    else:
        same = left.eq(right).fillna(False) | (left.isna() & right.isna())
        max_diff = float((~same).sum())
    differing = int((~same).sum())
    if missing:
        status = f"MISSING {missing} ROWS"
    elif differing == 0:
        status = "identical"
    elif check.value != "product_id" and max_diff < 5e-5:
        status = "same to 4 d.p."
    elif check.value != "product_id" and max_diff < 5e-4:
        status = "close"
    else:
        status = "DIFFERS"
    return {**result, "rows": len(merged), "rows_differing": differing, "max_diff": max_diff,
            "status": status}


def table4(root: Path) -> dict:
    """Top-20 label counts from archived versus regenerated pair scores."""

    from paper.scripts.followup_analysis import load_pair_scores, topk_label_composition

    result = {"check": "Table 4: top-20 label composition", "rows": 0, "rows_differing": 0,
              "max_diff": np.nan}
    regenerated_path = root / "outputs/wands/reranking/pair_scores.parquet"
    if not regenerated_path.exists():
        return {**result, "status": "not rerun"}
    counts = [
        topk_label_composition(load_pair_scores(path), cutoff=20).set_index(["method", "label"])["count"]
        for path in (root / "artifacts/wands/reranking/pair_scores.parquet", regenerated_path)
    ]
    difference = (counts[0] - counts[1].reindex(counts[0].index)).abs()
    differing = int(difference.ne(0).sum())
    return {**result, "rows": len(difference), "rows_differing": differing,
            "max_diff": float(difference.max()), "status": "identical" if differing == 0 else "DIFFERS"}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=ROOT)
    parser.add_argument("--tolerance", type=float, default=1e-6)
    args = parser.parse_args()
    rows = [compare(check, args.root, args.tolerance) for check in CHECKS]
    rows.insert(2, table4(args.root))
    results = pd.DataFrame(rows)
    with pd.option_context("display.max_colwidth", 60, "display.width", 160,
                           "display.float_format", "{:.2g}".format):
        print(results.to_string(index=False))
    print("\nmax_diff: largest difference in a reported mean or summary value; for Tables 4, 5 "
          "and the top-20 lists, the number of counts or rank positions that differ.")
    output = args.root / "outputs/paper/rerun_comparison.csv"
    output.parent.mkdir(parents=True, exist_ok=True)
    results.to_csv(output, index=False)
    print(f"Wrote {output.relative_to(args.root)}")
    if results["status"].str.startswith(("DIFFERS", "MISSING")).any():
        raise SystemExit(1)


if __name__ == "__main__":
    main()
