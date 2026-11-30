"""Materialise the verified four-vertical ESCI split with full metadata.

This module deliberately delegates filtering and splitting to
``data_prep.esci_data_prep``.  It adds only a flat, inspectable data layer for
downstream retrieval and judging; it does not redefine the verified data logic.
"""

from __future__ import annotations

import argparse
import json
import random
import sys
from collections import defaultdict
from pathlib import Path

import pandas as pd

SCRIPT_DIR = Path(__file__).resolve().parent
EMBEDDING_FT_DIR = SCRIPT_DIR.parent
if str(EMBEDDING_FT_DIR) not in sys.path:
    sys.path.insert(0, str(EMBEDDING_FT_DIR))

from data_prep.esci_data_prep import (  # noqa: E402
    ESCI_EVAL_GAINS,
    RANDOM_SEED,
    _split_query_ids,
    load_from_huggingface,
    process_rows,
)

VERTICALS = ("fashion", "electronics", "home", "sports")
EXPECTED = {
    "fashion": {"products": 125_405, "eval_queries": 772},
    "electronics": {"products": 39_075, "eval_queries": 335},
    "home": {"products": 36_104, "eval_queries": 251},
    "sports": {"products": 22_046, "eval_queries": 144},
}
SOURCE_DATASET = "tasksource/esci"
SOURCE_SPLIT = "train"
SOURCE_REVISION = "8113b17a5d4099e20243282c926f1bc1a08a4d13"
SOURCE_ROWS = 2_027_874

PRODUCT_COLUMNS = [
    "vertical",
    "product_id",
    "product_title",
    "product_brand",
    "product_color",
    "product_bullet_point",
    "product_description",
    "product_text",
    "product_locale",
]
QUERY_COLUMNS = [
    "vertical",
    "query_id",
    "query",
    "split",
    "product_locale",
]
CANDIDATE_COLUMNS = [
    "vertical",
    "query_id",
    "query",
    "split",
    "product_id",
    "original_esci_label",
    "original_esci_gain",
    "product_locale",
    "candidate_occurrence",
]


def _clean(value: object) -> str:
    """Return metadata as a stable string without stringifying nulls."""
    return "" if value is None else str(value).strip()


def _write_table(df: pd.DataFrame, stem: Path) -> dict[str, str]:
    """Write one table to CSV and Parquet and return relative paths."""
    stem.parent.mkdir(parents=True, exist_ok=True)
    csv_path = stem.with_suffix(".csv")
    parquet_path = stem.with_suffix(".parquet")
    df.to_csv(csv_path, index=False)
    df.to_parquet(parquet_path, index=False)
    return {"csv": str(csv_path), "parquet": str(parquet_path)}


def materialise(output_dir: Path) -> dict:
    """Load ESCI once, reproduce all verticals, validate, and export tables."""
    rows = load_from_huggingface(None, revision=SOURCE_REVISION)
    if len(rows) != SOURCE_ROWS:
        raise RuntimeError(f"Expected {SOURCE_ROWS} source rows, got {len(rows)}")

    prepared: dict[str, dict] = {}
    all_product_ids: set[str] = set()
    for vertical in VERTICALS:
        pairs_by_query, corpus, stats = process_rows(rows, vertical=vertical)
        random.seed(RANDOM_SEED)
        train_ids, eval_ids = _split_query_ids(pairs_by_query)
        actual = {"products": len(corpus), "eval_queries": len(eval_ids)}
        if actual != EXPECTED[vertical]:
            raise RuntimeError(
                f"Verified count mismatch for {vertical}: expected "
                f"{EXPECTED[vertical]}, got {actual}"
            )
        prepared[vertical] = {
            "pairs": pairs_by_query,
            "corpus": corpus,
            "stats": dict(stats),
            "train_ids": train_ids,
            "eval_ids": eval_ids,
        }
        all_product_ids.update(corpus)

    # Product attributes are invariant for a product ID in this source.  Keep
    # the last source occurrence, matching the existing corpus overwrite rule.
    metadata: dict[str, dict[str, str]] = {}
    for row in rows:
        pid = _clean(row.get("product_id") or row.get("asin"))
        if pid in all_product_ids:
            metadata[pid] = {
                "product_title": _clean(row.get("product_title")),
                "product_brand": _clean(row.get("product_brand")),
                "product_color": _clean(row.get("product_color")),
                "product_bullet_point": _clean(row.get("product_bullet_point")),
                "product_description": _clean(row.get("product_description")),
                "product_locale": _clean(
                    row.get("product_locale") or row.get("query_locale") or "us"
                ).lower(),
            }

    output_dir.mkdir(parents=True, exist_ok=True)
    generated_files: dict[str, dict] = {}
    combined_products: list[pd.DataFrame] = []
    combined_queries: list[pd.DataFrame] = []
    combined_candidates: list[pd.DataFrame] = []
    report_rows: list[dict] = []

    for vertical in VERTICALS:
        item = prepared[vertical]
        pairs_by_query = item["pairs"]
        train_ids = item["train_ids"]
        eval_ids = item["eval_ids"]
        corpus = item["corpus"]

        product_records = []
        for pid, product_text in corpus.items():
            record = {
                "vertical": vertical,
                "product_id": pid,
                **metadata.get(pid, {}),
                "product_text": product_text,
            }
            product_records.append(record)
        products = pd.DataFrame(product_records).reindex(columns=PRODUCT_COLUMNS)
        products = products.sort_values("product_id", kind="stable").reset_index(drop=True)

        query_records = []
        candidate_records = []
        for qid, pairs in pairs_by_query.items():
            split = "train" if qid in train_ids else "eval"
            query_text = pairs[0]["query"]
            locales = [metadata.get(p["product_id"], {}).get("product_locale", "us") for p in pairs]
            locale = next((x for x in locales if x), "us")
            query_records.append(
                {
                    "vertical": vertical,
                    "query_id": str(qid),
                    "query": query_text,
                    "split": split,
                    "product_locale": locale,
                }
            )
            for pair in pairs:
                label = pair["label"]
                candidate_records.append(
                    {
                        "vertical": vertical,
                        "query_id": str(qid),
                        "query": query_text,
                        "split": split,
                        "product_id": pair["product_id"],
                        "original_esci_label": label,
                        "original_esci_gain": ESCI_EVAL_GAINS[label],
                        "product_locale": metadata.get(pair["product_id"], {}).get(
                            "product_locale", "us"
                        ),
                    }
                )

        queries = pd.DataFrame(query_records).reindex(columns=QUERY_COLUMNS)
        queries = queries.sort_values(["split", "query_id"], kind="stable").reset_index(drop=True)
        candidates = pd.DataFrame(candidate_records).reindex(columns=CANDIDATE_COLUMNS)
        candidates = candidates.sort_values(
            ["split", "query_id", "product_id"], kind="stable"
        ).reset_index(drop=True)

        # The verified source pipeline preserves repeated query-product rows.
        # Retain that behaviour and add an occurrence index for auditability;
        # later TREC pooling explicitly deduplicates by query/product.
        candidates["candidate_occurrence"] = candidates.groupby(
            ["vertical", "query_id", "product_id"], sort=False
        ).cumcount()
        duplicate_pairs = int((candidates["candidate_occurrence"] > 0).sum())
        if set(queries.loc[queries["split"] == "eval", "query_id"]) != set(eval_ids):
            raise RuntimeError(f"{vertical}: eval membership changed during materialisation")

        vertical_dir = output_dir / "generated" / vertical
        generated_files[vertical] = {
            "products": _write_table(products, vertical_dir / "products"),
            "queries": _write_table(queries, vertical_dir / "queries"),
            "query_product_labels": _write_table(
                candidates, vertical_dir / "query_product_labels"
            ),
        }
        combined_products.append(products)
        combined_queries.append(queries)
        combined_candidates.append(candidates)
        report_rows.append(
            {
                "vertical": vertical,
                "products": len(products),
                "expected_products": EXPECTED[vertical]["products"],
                "products_match": len(products) == EXPECTED[vertical]["products"],
                "evaluation_queries": int((queries["split"] == "eval").sum()),
                "expected_evaluation_queries": EXPECTED[vertical]["eval_queries"],
                "evaluation_queries_match": int((queries["split"] == "eval").sum())
                == EXPECTED[vertical]["eval_queries"],
                "all_queries": len(queries),
                "train_queries": int((queries["split"] == "train").sum()),
                "query_product_pairs": len(candidates),
                "duplicate_query_product_rows_preserved": duplicate_pairs,
            }
        )

    products_all = pd.concat(combined_products, ignore_index=True)
    queries_all = pd.concat(combined_queries, ignore_index=True)
    labels_all = pd.concat(combined_candidates, ignore_index=True)
    eval_queries = queries_all[queries_all["split"] == "eval"].copy()
    eval_labels = labels_all[labels_all["split"] == "eval"].copy()
    if len(eval_queries) != 1_502:
        raise RuntimeError(f"Expected 1,502 eval rows, got {len(eval_queries)}")
    if eval_queries.duplicated(["vertical", "query_id"]).any():
        raise RuntimeError("Duplicate vertical/query_id rows in eval queries")

    generated_files["combined"] = {
        "products": _write_table(products_all, output_dir / "generated" / "products_all"),
        "queries": _write_table(queries_all, output_dir / "generated" / "queries_all"),
        "evaluation_queries": _write_table(
            eval_queries, output_dir / "generated" / "evaluation_queries"
        ),
        "query_product_labels": _write_table(
            labels_all, output_dir / "generated" / "query_product_labels_all"
        ),
        "evaluation_query_product_labels": _write_table(
            eval_labels, output_dir / "generated" / "evaluation_query_product_labels"
        ),
    }

    report_df = pd.DataFrame(report_rows)
    report_csv = output_dir / "esci_vertical_reproduction.csv"
    report_df.to_csv(report_csv, index=False)
    report = {
        "source_dataset": SOURCE_DATASET,
        "source_split": SOURCE_SPLIT,
        "source_rows": SOURCE_ROWS,
        "filtering_implementation": "embedding_ft/data_prep/esci_data_prep.py::is_vertical/process_rows",
        "filtering_behavior": "existing space-split one-word and two-word query keyword matching",
        "query_split": "existing deterministic 90/10 split by query ID",
        "random_seed": RANDOM_SEED,
        "verticals": report_rows,
        "expected_total_product_records": 222_630,
        "actual_total_product_records": len(products_all),
        "cross_vertical_product_overlap_records": len(products_all)
        - products_all["product_id"].nunique(),
        "expected_total_evaluation_queries": 1_502,
        "actual_total_evaluation_queries": len(eval_queries),
        "all_expected_counts_match": bool(
            report_df["products_match"].all()
            and report_df["evaluation_queries_match"].all()
        ),
        "generated_files": generated_files,
    }
    report_json = output_dir / "esci_vertical_reproduction.json"
    report_json.write_text(json.dumps(report, indent=2), encoding="utf-8")
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output-dir", type=Path, default=Path("outputs/data_prep")
    )
    args = parser.parse_args()
    report = materialise(args.output_dir)
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
