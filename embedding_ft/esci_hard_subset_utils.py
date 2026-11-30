"""Utilities for the official ESCI Task-1 reduced/hard query membership."""

from __future__ import annotations

import os
from pathlib import Path
from typing import Iterable, Mapping

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.ipc as ipc


def locate_cached_esci_train_arrows(cache_root: Path | None = None) -> list[Path]:
    """Locate the cached ``tasksource/esci`` train shards used by data prep."""

    hf_home = Path(os.environ.get("HF_HOME", Path.home() / ".cache/huggingface"))
    dataset_cache = Path(os.environ.get("HF_DATASETS_CACHE", hf_home / "datasets"))
    base = cache_root or (dataset_cache / "tasksource___esci")
    files = sorted(base.glob("**/esci-train*.arrow"))
    if len({path.parent for path in files}) > 1:
        raise RuntimeError(f"Multiple cached ESCI versions under {base}. Set WSDM_ESCI_ARROW_DIR.")
    if not files:
        raise FileNotFoundError(f"No cached ESCI train Arrow shards below {base}")
    return files


def load_small_version_query_flags(
    arrow_files: Iterable[Path] | None = None,
) -> tuple[pd.DataFrame, dict]:
    """Read official ``small_version`` membership without reopening the HF builder.

    The official flag is stored on judgment rows.  We aggregate it to query ID and
    retain an explicit mixed-membership indicator so callers cannot silently make a
    query-level decision for anomalous source rows.
    """

    override = os.environ.get("WSDM_ESCI_ARROW_DIR")
    files = list(arrow_files or locate_cached_esci_train_arrows(Path(override) if override else None))
    query_parts: list[np.ndarray] = []
    flag_parts: list[np.ndarray] = []
    source_rows = 0
    for path in files:
        with pa.memory_map(str(path), "r") as source:
            for batch in ipc.open_stream(source):
                query_index = batch.schema.get_field_index("query_id")
                flag_index = batch.schema.get_field_index("small_version")
                if query_index < 0 or flag_index < 0:
                    raise ValueError(f"Missing query_id/small_version in {path}")
                query_parts.append(
                    batch.column(query_index).to_numpy(zero_copy_only=False)
                )
                flag_parts.append(
                    batch.column(flag_index).to_numpy(zero_copy_only=False)
                )
                source_rows += batch.num_rows

    row_flags = pd.DataFrame(
        {
            "query_id": np.concatenate(query_parts).astype(str),
            "small_version": np.concatenate(flag_parts).astype(np.int8),
        }
    )
    if not row_flags["small_version"].isin([0, 1]).all():
        raise ValueError("small_version contains values outside {0, 1}")
    grouped = (
        row_flags.groupby("query_id", sort=False)["small_version"]
        .agg(["min", "max", "size"])
        .reset_index()
        .rename(
            columns={
                "min": "small_version",
                "max": "small_version_max",
                "size": "source_judgment_rows",
            }
        )
    )
    grouped["mixed_small_version"] = grouped["small_version"].ne(
        grouped["small_version_max"]
    )
    report = {
        "source_arrow_files": [str(path) for path in files],
        "source_rows": int(source_rows),
        "source_query_ids": int(len(grouped)),
        "small_version_row_counts": {
            str(key): int(value)
            for key, value in row_flags["small_version"].value_counts().items()
        },
        "mixed_query_ids": grouped.loc[
            grouped["mixed_small_version"], "query_id"
        ].tolist(),
    }
    return grouped, report


def attach_query_small_version(
    frame: pd.DataFrame,
    query_flags: pd.DataFrame,
    *,
    reject_mixed: bool = True,
) -> pd.DataFrame:
    """Attach query-level Task-1 membership with strict coverage validation."""

    result = frame.copy()
    result["query_id"] = result["query_id"].astype(str)
    columns = ["query_id", "small_version", "mixed_small_version"]
    result = result.merge(
        query_flags[columns], on="query_id", how="left", validate="many_to_one"
    )
    if result["small_version"].isna().any():
        missing = result.loc[result["small_version"].isna(), "query_id"].unique()
        raise RuntimeError(f"Missing small_version for query IDs: {missing[:10]}")
    if reject_mixed and result["mixed_small_version"].any():
        mixed = result.loc[result["mixed_small_version"], "query_id"].unique()
        raise RuntimeError(
            f"Mixed row-level small_version for relevant query IDs: {mixed[:10]}"
        )
    result["small_version"] = result["small_version"].astype(np.int8)
    return result


def build_reduced_products_by_vertical(
    products_by_vertical: Mapping[str, pd.DataFrame],
    all_query_product_labels: pd.DataFrame,
) -> tuple[dict[str, pd.DataFrame], pd.DataFrame]:
    """Build the hard-query candidate-union product universe for each vertical."""

    required = {"vertical", "product_id", "small_version"}
    missing = required - set(all_query_product_labels.columns)
    if missing:
        raise ValueError(f"Missing label columns: {sorted(missing)}")
    hard = all_query_product_labels.loc[
        all_query_product_labels["small_version"].eq(1)
    ]
    reduced: dict[str, pd.DataFrame] = {}
    rows: list[dict] = []
    for vertical, products in products_by_vertical.items():
        product_ids = set(
            hard.loc[hard["vertical"].eq(vertical), "product_id"].astype(str)
        )
        subset = (
            products.loc[products["product_id"].astype(str).isin(product_ids)]
            .sort_values("product_id", kind="stable")
            .reset_index(drop=True)
        )
        missing_ids = product_ids - set(subset["product_id"].astype(str))
        if missing_ids:
            raise RuntimeError(
                f"Reduced {vertical} universe misses {len(missing_ids)} products"
            )
        reduced[vertical] = subset
        rows.append(
            {
                "vertical": vertical,
                "full_products": int(len(products)),
                "reduced_products": int(len(subset)),
                "product_retention_rate": float(len(subset) / len(products)),
            }
        )
    return reduced, pd.DataFrame(rows)
