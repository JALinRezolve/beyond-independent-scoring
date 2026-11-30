"""Prepare a reproducible, leakage-safe WANDS reranking data layer.

The official files are preserved under ``datasets/WANDS``.  This module writes
normalized Parquet/CSV artifacts under ``outputs/wands/data`` and assigns each
query to one of five deterministic, approximately balanced folds.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import subprocess
from pathlib import Path

import numpy as np
import pandas as pd


EXPECTED_PRODUCTS = 42_994
EXPECTED_QUERIES = 480
EXPECTED_ANNOTATIONS = 233_448
LABEL_ORDER = {"Irrelevant": 0, "Partial": 1, "Exact": 2}
SEED = 42
N_FOLDS = 5
SPACE_RE = re.compile(r"\s+")


def clean_text(value: object, max_chars: int | None = None) -> str:
    if value is None or pd.isna(value):
        return ""
    text = SPACE_RE.sub(" ", str(value)).strip()
    if max_chars is not None:
        text = text[:max_chars].strip()
    return text


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def repository_revision(source_root: Path) -> str:
    try:
        return subprocess.check_output(
            ["git", "-C", str(source_root), "rev-parse", "HEAD"],
            text=True,
        ).strip()
    except (OSError, subprocess.CalledProcessError):
        return "unknown"


def make_product_text(row: object) -> str:
    fields = (
        ("Title", row.product_name, 300),
        ("Class", row.product_class, 160),
        ("Category", row.category_hierarchy, 400),
        ("Features", row.product_features, 1_000),
        ("Description", row.product_description, 1_000),
    )
    return " | ".join(
        f"{name}: {text}"
        for name, value, limit in fields
        if (text := clean_text(value, limit))
    )


def resolve_duplicate_annotations(
    annotations: pd.DataFrame,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Resolve duplicate qrels by keeping the annotation with maximum raw id.

    The full provenance is retained on every selected row. Conflicting groups
    are also exported separately for inspection.
    """

    annotations = annotations.sort_values("annotation_id", kind="stable").copy()
    grouped = annotations.groupby(["query_id", "product_id"], sort=False)
    provenance = grouped.agg(
        annotation_count=("label", "size"),
        distinct_label_count=("label", "nunique"),
        raw_labels=("label", lambda values: "|".join(sorted(set(values)))),
        raw_annotation_ids=(
            "annotation_id",
            lambda values: "|".join(map(str, sorted(values))),
        ),
    ).reset_index()
    selected = annotations.drop_duplicates(
        ["query_id", "product_id"], keep="last"
    ).merge(
        provenance,
        on=["query_id", "product_id"],
        how="left",
        validate="one_to_one",
    )
    selected["label_conflict"] = selected["distinct_label_count"].gt(1)
    conflicts = selected.loc[selected["label_conflict"]].copy()
    return selected, conflicts


def balanced_query_folds(query_stats: pd.DataFrame, n_folds: int, seed: int) -> pd.Series:
    """Greedily balance query count, pair count, labels, and common classes."""

    stats = query_stats.copy().reset_index(drop=True)
    rng = np.random.default_rng(seed)
    stats["_tie"] = rng.random(len(stats))
    class_counts = stats["query_class"].fillna("__MISSING__").value_counts()
    common_classes = sorted(class_counts[class_counts.ge(n_folds)].index)

    numeric_features = ["query_count", "candidate_count", "Exact", "Partial", "Irrelevant"]
    feature_names = list(numeric_features)
    for query_class in common_classes:
        column = f"class::{query_class}"
        stats[column] = stats["query_class"].fillna("__MISSING__").eq(query_class).astype(float)
        feature_names.append(column)

    targets = stats[feature_names].sum(axis=0).to_numpy(dtype=np.float64) / n_folds
    scales = np.maximum(targets, 1.0)
    weights = np.ones(len(feature_names), dtype=np.float64)
    weights[feature_names.index("query_count")] = 5.0
    weights[feature_names.index("candidate_count")] = 2.0
    for label in ("Exact", "Partial", "Irrelevant"):
        weights[feature_names.index(label)] = 2.0
    for name in feature_names:
        if name.startswith("class::"):
            weights[feature_names.index(name)] = 1.5

    # Large candidate sets and rare classes are assigned first.
    stats["_class_frequency"] = stats["query_class"].fillna("__MISSING__").map(class_counts)
    stats = stats.sort_values(
        ["candidate_count", "_class_frequency", "_tie"],
        ascending=[False, True, True],
        kind="stable",
    ).reset_index(drop=True)

    fold_sums = np.zeros((n_folds, len(feature_names)), dtype=np.float64)
    fold_query_counts = np.zeros(n_folds, dtype=np.int64)
    assignments: dict[str, int] = {}
    maximum_queries = int(np.ceil(len(stats) / n_folds))

    for _, row in stats.iterrows():
        vector = row[feature_names].to_numpy(dtype=np.float64)
        costs = np.full(n_folds, np.inf, dtype=np.float64)
        for fold in range(n_folds):
            if fold_query_counts[fold] >= maximum_queries:
                continue
            before = ((fold_sums[fold] - targets) / scales) ** 2
            after = ((fold_sums[fold] + vector - targets) / scales) ** 2
            costs[fold] = float(np.sum(weights * (after - before)))
            costs[fold] += 1e-9 * fold
        chosen = int(np.argmin(costs))
        assignments[str(row["query_id"])] = chosen
        fold_sums[chosen] += vector
        fold_query_counts[chosen] += 1

    return query_stats["query_id"].map(assignments).astype("int8")


def prepare(source_root: Path, output_root: Path) -> dict:
    source_data = source_root / "dataset"
    paths = {
        "products": source_data / "product.csv",
        "queries": source_data / "query.csv",
        "annotations": source_data / "label.csv",
    }
    for path in paths.values():
        if not path.exists():
            raise FileNotFoundError(path)

    products = pd.read_csv(paths["products"], sep="\t", dtype={"product_id": str})
    products = products.rename(columns={"category hierarchy": "category_hierarchy"})
    queries = pd.read_csv(paths["queries"], sep="\t", dtype={"query_id": str})
    annotations = pd.read_csv(
        paths["annotations"],
        sep="\t",
        dtype={"query_id": str, "product_id": str},
    ).rename(columns={"id": "annotation_id"})

    if len(products) != EXPECTED_PRODUCTS:
        raise RuntimeError(f"Expected {EXPECTED_PRODUCTS} products, found {len(products)}")
    if len(queries) != EXPECTED_QUERIES:
        raise RuntimeError(f"Expected {EXPECTED_QUERIES} queries, found {len(queries)}")
    if len(annotations) != EXPECTED_ANNOTATIONS:
        raise RuntimeError(
            f"Expected {EXPECTED_ANNOTATIONS} annotations, found {len(annotations)}"
        )
    if set(annotations["label"]) != set(LABEL_ORDER):
        raise RuntimeError(f"Unexpected labels: {sorted(annotations['label'].unique())}")
    if products["product_id"].duplicated().any() or queries["query_id"].duplicated().any():
        raise RuntimeError("Product and query IDs must be unique")
    if set(annotations["product_id"]) - set(products["product_id"]):
        raise RuntimeError("Annotations reference unknown product IDs")
    if set(annotations["query_id"]) - set(queries["query_id"]):
        raise RuntimeError("Annotations reference unknown query IDs")

    labels, conflicts = resolve_duplicate_annotations(annotations)
    products["product_text"] = [
        make_product_text(row) for row in products.itertuples(index=False)
    ]
    products = products.sort_values("product_id", kind="stable").reset_index(drop=True)
    queries = queries.sort_values("query_id", kind="stable").reset_index(drop=True)

    label_counts = (
        labels.pivot_table(
            index="query_id",
            columns="label",
            values="product_id",
            aggfunc="size",
            fill_value=0,
        )
        .reindex(columns=["Exact", "Partial", "Irrelevant"], fill_value=0)
        .reset_index()
    )
    query_stats = queries[["query_id", "query_class"]].merge(
        label_counts,
        on="query_id",
        how="left",
        validate="one_to_one",
    )
    query_stats[["Exact", "Partial", "Irrelevant"]] = query_stats[
        ["Exact", "Partial", "Irrelevant"]
    ].fillna(0).astype(int)
    query_stats["candidate_count"] = query_stats[
        ["Exact", "Partial", "Irrelevant"]
    ].sum(axis=1)
    query_stats["query_count"] = 1.0
    query_stats["fold_id"] = balanced_query_folds(query_stats, N_FOLDS, SEED)
    queries = queries.merge(
        query_stats[["query_id", "fold_id", "candidate_count"]],
        on="query_id",
        how="left",
        validate="one_to_one",
    )
    labels = labels.merge(
        queries[["query_id", "fold_id"]],
        on="query_id",
        how="left",
        validate="many_to_one",
    )

    fold_summary = (
        labels.groupby(["fold_id", "label"], observed=True)
        .size()
        .unstack(fill_value=0)
        .reindex(columns=["Exact", "Partial", "Irrelevant"], fill_value=0)
    )
    fold_summary["pairs"] = fold_summary.sum(axis=1)
    fold_summary["queries"] = queries.groupby("fold_id")["query_id"].nunique()
    fold_summary = fold_summary.reset_index()

    output_root.mkdir(parents=True, exist_ok=True)
    products.to_parquet(output_root / "products.parquet", index=False)
    queries.to_parquet(output_root / "queries.parquet", index=False)
    labels.to_parquet(output_root / "query_product_labels.parquet", index=False)
    conflicts.to_csv(output_root / "label_conflicts.csv", index=False)
    query_stats.to_csv(output_root / "query_statistics.csv", index=False)
    fold_summary.to_csv(output_root / "fold_summary.csv", index=False)

    report = {
        "source": "https://github.com/wayfair/WANDS.git",
        "source_revision": repository_revision(source_root),
        "seed": SEED,
        "n_folds": N_FOLDS,
        "fold_protocol": (
            "For outer test fold f, validation fold is (f+1) mod 5 and the "
            "remaining three folds are graph-training folds."
        ),
        "duplicate_resolution": (
            "Keep the annotation with maximum annotation_id; retain duplicate "
            "count, raw labels, IDs, and conflict flag."
        ),
        "counts": {
            "products": int(len(products)),
            "queries": int(len(queries)),
            "raw_annotations": int(len(annotations)),
            "unique_query_product_pairs": int(len(labels)),
            "duplicate_annotation_excess": int(len(annotations) - len(labels)),
            "conflicting_query_product_pairs": int(len(conflicts)),
        },
        "label_counts": {
            label: int(count)
            for label, count in labels["label"].value_counts().sort_index().items()
        },
        "candidate_count": {
            key: float(value)
            for key, value in queries["candidate_count"].describe().items()
        },
        "source_files": {
            name: {"path": str(path), "sha256": sha256(path)}
            for name, path in paths.items()
        },
        "generated_files": [
            str(output_root / name)
            for name in (
                "products.parquet",
                "queries.parquet",
                "query_product_labels.parquet",
                "label_conflicts.csv",
                "query_statistics.csv",
                "fold_summary.csv",
            )
        ],
        "todo": [
            (
                "Classify the 480 WANDS queries as open-ended or detailed if a "
                "direct ESCI query-type comparison is later required."
            )
        ],
    }
    (output_root / "data_report.json").write_text(
        json.dumps(report, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    return report


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--source-root", type=Path, default=Path("datasets/WANDS"))
    parser.add_argument("--output-root", type=Path, default=Path("outputs/wands/data"))
    args = parser.parse_args()
    report = prepare(args.source_root, args.output_root)
    print(json.dumps(report, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
