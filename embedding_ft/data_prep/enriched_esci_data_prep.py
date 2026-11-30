"""Materialise the ESCI-S metadata needed by the four-vertical benchmark.

The raw ESCI-S file is JSON Lines and is intentionally treated as immutable.
This script performs a deterministic ``(ASIN, locale)`` join against the
already-verified ESCI vertical product tables and writes a compact Parquet
layer plus inspectable coverage and duplicate-resolution reports.
"""

from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import hashlib
import json
from pathlib import Path
import re
from typing import Any

import pandas as pd

try:
    import orjson

    def json_loads(value: bytes) -> dict[str, Any]:
        return orjson.loads(value)

except ImportError:  # pragma: no cover - stdlib fallback

    def json_loads(value: bytes) -> dict[str, Any]:
        return json.loads(value)


VERTICALS = ("fashion", "electronics", "home", "sports")
ASIN_PATTERN = re.compile(br'"asin"\s*:\s*"([^"]+)"')
STRUCTURED_FIELDS = ("category", "attrs", "info")


def find_repo_root(start: Path) -> Path:
    for candidate in (start.resolve(), *start.resolve().parents):
        if (candidate / "outputs/data_prep/generated").exists():
            return candidate
    raise RuntimeError("Could not locate brainpowa-research repository root.")


def compact_json(value: Any, expected_type: type) -> str:
    if not isinstance(value, expected_type):
        value = expected_type()
    return json.dumps(value, ensure_ascii=False, separators=(",", ":"))


def metadata_completeness(record: dict[str, Any]) -> tuple[int, int, int, int]:
    """Metadata-only tie-break; labels and retrieval information are never used."""

    category = record.get("category") if isinstance(record.get("category"), list) else []
    attrs = record.get("attrs") if isinstance(record.get("attrs"), dict) else {}
    info = record.get("info") if isinstance(record.get("info"), dict) else {}
    nonempty_scalar = sum(
        bool(record.get(field))
        for field in ("title", "template", "description", "stars", "ratings")
    )
    return (
        int(record.get("type") != "error"),
        int(bool(category or attrs or info)),
        len(category) + len(attrs) + len(info),
        nonempty_scalar,
    )


def serialise_record(
    product_id: str,
    locale: str,
    record: dict[str, Any],
    source_line: int,
    records_seen: int,
) -> dict[str, Any]:
    category = record.get("category") if isinstance(record.get("category"), list) else []
    attrs = record.get("attrs") if isinstance(record.get("attrs"), dict) else {}
    info = record.get("info") if isinstance(record.get("info"), dict) else {}
    return {
        "product_id": product_id,
        "product_locale": locale,
        "enriched_matched": True,
        "enriched_usable_structured": bool(
            record.get("type") != "error" and (category or attrs or info)
        ),
        "record_type": str(record.get("type") or ""),
        "enriched_title": str(record.get("title") or ""),
        "template": str(record.get("template") or ""),
        "category_json": compact_json(category, list),
        "attrs_json": compact_json(attrs, dict),
        "info_json": compact_json(info, dict),
        "stars": str(record.get("stars") or ""),
        "ratings": str(record.get("ratings") or ""),
        "source_line": int(source_line),
        "records_seen": int(records_seen),
        "category_count": int(len(category)),
        "attrs_count": int(len(attrs)),
        "info_count": int(len(info)),
    }


def missing_record(product_id: str, locale: str) -> dict[str, Any]:
    return {
        "product_id": product_id,
        "product_locale": locale,
        "enriched_matched": False,
        "enriched_usable_structured": False,
        "record_type": "",
        "enriched_title": "",
        "template": "",
        "category_json": "[]",
        "attrs_json": "{}",
        "info_json": "{}",
        "stars": "",
        "ratings": "",
        "source_line": -1,
        "records_seen": 0,
        "category_count": 0,
        "attrs_count": 0,
        "info_count": 0,
    }


def materialise(repo_root: Path, source: Path, output_root: Path) -> None:
    product_keys_by_vertical: dict[str, set[tuple[str, str]]] = {}
    expected_keys: set[tuple[str, str]] = set()
    asin_to_locales: defaultdict[str, set[str]] = defaultdict(set)
    for vertical in VERTICALS:
        products = pd.read_parquet(
            repo_root / f"outputs/data_prep/generated/{vertical}/products.parquet",
            columns=["product_id", "product_locale"],
        )
        keys = set(
            zip(
                products["product_id"].astype(str),
                products["product_locale"].astype(str),
            )
        )
        product_keys_by_vertical[vertical] = keys
        expected_keys.update(keys)
        for product_id, locale in keys:
            asin_to_locales[product_id].add(locale)

    selected: dict[tuple[str, str], tuple[tuple[int, ...], int, dict[str, Any]]] = {}
    records_seen: Counter[tuple[str, str]] = Counter()
    raw_locale_counts: Counter[str] = Counter()
    parse_errors = 0
    source_sha256 = hashlib.sha256()
    line_count = 0

    with source.open("rb", buffering=8 * 1024 * 1024) as handle:
        for line_count, line in enumerate(handle, start=1):
            source_sha256.update(line)
            match = ASIN_PATTERN.search(line[:512])
            if match is None:
                continue
            product_id = match.group(1).decode("utf-8", "ignore")
            if product_id not in asin_to_locales:
                continue
            try:
                record = json_loads(line)
            except Exception:
                parse_errors += 1
                continue
            locale = str(record.get("locale") or "")
            raw_locale_counts[locale] += 1
            key = (product_id, locale)
            if key not in expected_keys:
                continue
            records_seen[key] += 1
            # Earlier source line wins only after all metadata-only criteria tie.
            score = (*metadata_completeness(record), -line_count)
            current = selected.get(key)
            if current is None or score > current[0]:
                selected[key] = (score, line_count, record)

    rows = []
    duplicate_rows = []
    attrs_keys: Counter[str] = Counter()
    info_keys: Counter[str] = Counter()
    attrs_values: Counter[tuple[str, str]] = Counter()
    info_values: Counter[tuple[str, str]] = Counter()
    for product_id, locale in sorted(expected_keys):
        item = selected.get((product_id, locale))
        if item is None:
            rows.append(missing_record(product_id, locale))
            continue
        _, source_line, record = item
        seen = int(records_seen[(product_id, locale)])
        rows.append(serialise_record(product_id, locale, record, source_line, seen))
        if seen > 1:
            duplicate_rows.append(
                {
                    "product_id": product_id,
                    "product_locale": locale,
                    "records_seen": seen,
                    "selected_source_line": source_line,
                    "selected_record_type": str(record.get("type") or ""),
                    "selection_rule": "non_error_then_structured_completeness_then_earliest",
                }
            )
        for source_name, counter_keys, counter_values in (
            ("attrs", attrs_keys, attrs_values),
            ("info", info_keys, info_values),
        ):
            values = record.get(source_name)
            if not isinstance(values, dict):
                continue
            for key, value in values.items():
                key_text = str(key).strip()
                value_text = " ".join(str(value).split())
                if key_text:
                    counter_keys[key_text] += 1
                    if value_text:
                        counter_values[(key_text, value_text)] += 1

    enriched = pd.DataFrame(rows)
    output_root.mkdir(parents=True, exist_ok=True)
    enriched.to_parquet(output_root / "products_enriched.parquet", index=False)

    coverage_rows = []
    for vertical, keys in product_keys_by_vertical.items():
        subset = enriched[
            enriched.set_index(["product_id", "product_locale"]).index.isin(keys)
        ]
        coverage_rows.append(
            {
                "vertical": vertical,
                "products": len(keys),
                "matched": int(subset["enriched_matched"].sum()),
                "matched_rate": float(subset["enriched_matched"].mean()),
                "usable_structured": int(subset["enriched_usable_structured"].sum()),
                "usable_structured_rate": float(
                    subset["enriched_usable_structured"].mean()
                ),
                "category_nonempty_rate": float(subset["category_count"].gt(0).mean()),
                "attrs_nonempty_rate": float(subset["attrs_count"].gt(0).mean()),
                "info_nonempty_rate": float(subset["info_count"].gt(0).mean()),
                "mean_category_count": float(subset["category_count"].mean()),
                "mean_attrs_count": float(subset["attrs_count"].mean()),
                "mean_info_count": float(subset["info_count"].mean()),
            }
        )
    coverage = pd.DataFrame(coverage_rows)
    coverage.to_csv(output_root / "join_coverage.csv", index=False)
    pd.DataFrame(duplicate_rows).to_csv(
        output_root / "duplicate_resolution.csv", index=False
    )

    key_rows = []
    for source_name, counter in (("attrs", attrs_keys), ("info", info_keys)):
        for key, count in counter.most_common():
            key_rows.append(
                {"source": source_name, "attribute_key": key, "product_count": count}
            )
    pd.DataFrame(key_rows).to_csv(output_root / "attribute_key_audit.csv", index=False)

    value_rows = []
    for source_name, counter in (("attrs", attrs_values), ("info", info_values)):
        for (key, value), count in counter.most_common(5000):
            value_rows.append(
                {
                    "source": source_name,
                    "attribute_key": key,
                    "attribute_value": value,
                    "product_count": count,
                }
            )
    pd.DataFrame(value_rows).to_csv(
        output_root / "attribute_value_audit.csv", index=False
    )

    summary = {
        "source_path": str(source.relative_to(repo_root)),
        "source_size_bytes": source.stat().st_size,
        "source_sha256": source_sha256.hexdigest(),
        "source_jsonl_records": line_count,
        "join_keys": ["product_id/asin", "product_locale"],
        "expected_unique_product_locale_keys": len(expected_keys),
        "selected_matches": len(selected),
        "matched_rate": len(selected) / len(expected_keys),
        "parse_errors_for_target_asins": parse_errors,
        "duplicate_exact_keys": sum(count > 1 for count in records_seen.values()),
        "duplicate_resolution_rule": (
            "prefer non-error, then non-empty structured metadata, then total "
            "structured-field count, scalar completeness, and earliest source line"
        ),
        "raw_target_record_locales": dict(raw_locale_counts),
        "generated_files": [
            "products_enriched.parquet",
            "join_coverage.csv",
            "duplicate_resolution.csv",
            "attribute_key_audit.csv",
            "attribute_value_audit.csv",
        ],
    }
    (output_root / "metadata_summary.json").write_text(
        json.dumps(summary, indent=2, sort_keys=True), encoding="utf-8"
    )
    print(coverage.to_string(index=False))
    print(json.dumps(summary, indent=2, sort_keys=True))


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--repo-root", type=Path)
    parser.add_argument("--source", type=Path)
    parser.add_argument("--output-root", type=Path)
    args = parser.parse_args()
    repo_root = args.repo_root or find_repo_root(Path.cwd())
    source = args.source or repo_root / "datasets/enriched_ESCI/esci.json"
    output_root = args.output_root or repo_root / "outputs/data_prep/enriched_esci"
    materialise(repo_root, source, output_root)


if __name__ == "__main__":
    main()
