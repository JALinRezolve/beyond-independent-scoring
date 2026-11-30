"""Utilities for the WANDS heterogeneous-graph ablation study.

The functions in this module deliberately avoid relevance labels while building
attribute vocabularies and dimension bins.  Query labels are used only by the
evaluation helpers after a score vector has been produced.
"""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass
import hashlib
import json
import math
from pathlib import Path
import re
from typing import Iterable, Iterator, Mapping, Sequence

import numpy as np
import pandas as pd
from scipy import sparse
from sklearn.feature_extraction.text import CountVectorizer, TfidfTransformer
from sklearn.preprocessing import normalize

from embedding_ft.wands_benchmark_utils import clean_text


ATTRIBUTE_VARIANTS = (
    "A1_all_features_original",
    "A2_taxonomy_only",
    "A3_structured_semantic",
    "A4_structured_semantic_dimension_bins",
    "A5_product_class_only",
    "A6_structured_semantic_no_category_hierarchy",
    "A7_structured_semantic_features_only",
)

WEIGHT_VARIANTS = (
    "B1_idf_l2",
    "B2_binary_l2",
)


_NON_ALNUM = re.compile(r"[^a-z0-9]+")
_NUMBER = re.compile(r"[-+]?(?:\d+(?:\.\d*)?|\.\d+)")

# Checked before semantic patterns.  These fields are mostly operational,
# regulatory, provenance, or free-text metadata rather than product semantics.
EXCLUDED_KEY_PATTERNS = (
    "warranty",
    "compliant",
    "compliance",
    "certified",
    "certification",
    "regulation",
    "restriction",
    "proposition",
    "countryoforigin",
    "assembly",
    "installationrequired",
    "estimatedtimetosetup",
    "toolsrequired",
    "shipping",
    "packaging",
    "package",
    "carton",
    "productcare",
    "careinstruction",
    "supplierintendedandapproveduse",
    "eligibleforreplacementparts",
    "gsaapproved",
    "taacompliant",
)

# Raw continuous measurements are excluded from A3.  A4 represents them with
# per-key metadata-only quantile bins.
DIMENSION_KEY_PATTERNS = (
    "width",
    "height",
    "depth",
    "length",
    "weight",
    "diameter",
    "thickness",
    "clearance",
    "distance",
    "spacing",
)

# Transparent, deterministic semantic families.  This is intentionally based
# on feature-key meaning rather than relevance judgments or retrieval results.
SEMANTIC_KEY_PATTERNS = (
    "producttype",
    "itemtype",
    "category",
    "color",
    "colour",
    "material",
    "style",
    "shape",
    "pattern",
    "finish",
    "texture",
    "tone",
    "theme",
    "design",
    "occasion",
    "holiday",
    "room",
    "compatible",
    "compatibility",
    "capacity",
    "size",
    "woodspecies",
    "species",
    "upholster",
    "fabric",
    "fill",
    "mattress",
    "bedtype",
    "headboard",
    "footboard",
    "framematerial",
    "baseconstruction",
    "construction",
    "orientation",
    "mount",
    "closure",
    "storage",
    "drawer",
    "shelf",
    "door",
    "seat",
    "operationtype",
    "programmable",
    "cookingsetting",
    "foodsetting",
    "features",
    "function",
    "bulb",
    "light",
    "shade",
    "numberof",
    "adjustable",
    "reversible",
    "removable",
    "foldable",
    "stackable",
    "weatherresistant",
    "waterresistant",
    "stainresistant",
    "scratchresistant",
    "slipresistant",
)


def normalize_feature_key(value: object) -> str:
    """Return a compact lower-case key used for rule matching."""

    return _NON_ALNUM.sub("", clean_text(value).casefold())


def normalize_feature_value(value: object) -> str:
    """Normalize feature values without changing their semantic content."""

    return " ".join(clean_text(value).casefold().split())


def parse_feature_pairs(value: object) -> list[tuple[str, str]]:
    """Parse WANDS' pipe-delimited ``key:value`` product feature field."""

    pairs: list[tuple[str, str]] = []
    for raw in clean_text(value).split("|"):
        if ":" not in raw:
            continue
        key, feature_value = raw.split(":", 1)
        key = normalize_feature_key(key)
        feature_value = normalize_feature_value(feature_value)
        if key and feature_value:
            pairs.append((key, feature_value))
    return pairs


def parse_feature_pairs_original(
    value: object,
    maximum_features: int = 192,
) -> list[tuple[str, str]]:
    """Reproduce notebook 04's original feature parsing exactly.

    Unlike the structured variants, the original representation preserves
    punctuation and spaces in the key and stops after 192 valid feature rows.
    """

    pairs: list[tuple[str, str]] = []
    for raw in clean_text(value).split("|"):
        if ":" not in raw:
            continue
        key, feature_value = raw.split(":", 1)
        key = clean_text(key).casefold()
        feature_value = clean_text(feature_value).casefold()
        if not key or not feature_value:
            continue
        pairs.append((key, feature_value))
        if len(pairs) >= maximum_features:
            break
    return pairs


def taxonomy_tokens(
    row: object,
    *,
    include_category_hierarchy: bool = True,
) -> list[str]:
    """Create product-class and optional level-aware category nodes."""

    result: set[str] = set()
    product_class = normalize_feature_value(row.product_class)
    if product_class:
        result.add(f"class::{product_class}")
    if not include_category_hierarchy:
        return sorted(result)
    hierarchy = [
        normalize_feature_value(part)
        for part in clean_text(row.category_hierarchy).split("/")
        if normalize_feature_value(part)
    ]
    for level, category in enumerate(hierarchy):
        result.add(f"category_{level}::{category}")
    return sorted(result)


def classify_feature_key(key: str) -> str:
    """Classify a normalized key as semantic, dimension, or excluded."""

    if not key:
        return "excluded"
    if any(pattern in key for pattern in EXCLUDED_KEY_PATTERNS):
        return "excluded"
    if any(pattern in key for pattern in DIMENSION_KEY_PATTERNS):
        return "dimension"
    if any(pattern in key for pattern in SEMANTIC_KEY_PATTERNS):
        return "semantic"
    return "excluded"


def feature_value_is_usable(value: str, max_length: int = 60) -> bool:
    """Reject malformed, URL-like, and long free-text feature values."""

    if not value or len(value) > max_length:
        return False
    if "http://" in value or "https://" in value or "www." in value:
        return False
    return True


def _length_to_inches(number: float, value: str) -> tuple[float, str]:
    text = value.casefold()
    if re.search(r"\bmm\b", text):
        return number / 25.4, "inch"
    if re.search(r"\bcm\b", text):
        return number / 2.54, "inch"
    if re.search(r"\bmeters?\b|\bmetres?\b", text):
        return number * 39.37007874, "inch"
    if re.search(r"\bft\b|\bfeet\b|\bfoot\b", text):
        return number * 12.0, "inch"
    if re.search(r"\bin(?:ch|ches)?\b", text) or '"' in text:
        return number, "inch"
    return number, "source_native"


def _weight_to_pounds(number: float, value: str) -> tuple[float, str]:
    text = value.casefold()
    if re.search(r"\bkg\b|\bkilograms?\b", text):
        return number * 2.2046226218, "pound"
    if re.search(r"\bgrams?\b|\bg\b", text):
        return number / 453.59237, "pound"
    if re.search(r"\boz\b|\bounces?\b", text):
        return number / 16.0, "pound"
    if re.search(r"\blbs?\b|\bpounds?\b", text):
        return number, "pound"
    return number, "source_native"


def parse_dimension_value(key: str, value: str) -> tuple[float, str] | None:
    """Extract a finite non-negative measurement and normalize explicit units.

    Unit-free values remain in the source-native scale.  Bins are learned
    separately per feature key, so different feature families never share
    numeric boundaries.
    """

    match = _NUMBER.search(value.replace(",", ""))
    if match is None:
        return None
    number = float(match.group(0))
    if not math.isfinite(number) or number < 0:
        return None
    if "weight" in key:
        return _weight_to_pounds(number, value)
    return _length_to_inches(number, value)


@dataclass(frozen=True)
class DimensionBin:
    key: str
    bin_index: int
    lower: float
    upper: float
    unit: str


def build_dimension_bins(
    products: pd.DataFrame,
    n_bins: int = 5,
    minimum_observations: int = 20,
    minimum_unique_values: int = 4,
) -> tuple[dict[str, np.ndarray], pd.DataFrame]:
    """Build metadata-only per-key quantile bins for dimensional features."""

    values_by_key: dict[str, list[float]] = defaultdict(list)
    units_by_key: dict[str, dict[str, int]] = defaultdict(lambda: defaultdict(int))
    for row in products.itertuples(index=False):
        for key, value in parse_feature_pairs(row.product_features):
            if classify_feature_key(key) != "dimension":
                continue
            parsed = parse_dimension_value(key, value)
            if parsed is None:
                continue
            number, unit = parsed
            values_by_key[key].append(number)
            units_by_key[key][unit] += 1

    boundaries: dict[str, np.ndarray] = {}
    rows: list[dict] = []
    quantiles = np.linspace(0.0, 1.0, n_bins + 1)
    for key in sorted(values_by_key):
        values = np.asarray(values_by_key[key], dtype=np.float64)
        if len(values) < minimum_observations:
            continue
        if len(np.unique(values)) < minimum_unique_values:
            continue
        edges = np.unique(np.quantile(values, quantiles))
        if len(edges) < 3:
            continue
        boundaries[key] = edges
        dominant_unit = max(
            units_by_key[key].items(),
            key=lambda item: (item[1], item[0]),
        )[0]
        for index, (lower, upper) in enumerate(zip(edges[:-1], edges[1:])):
            rows.append(
                {
                    "feature_key": key,
                    "bin_index": index,
                    "lower": float(lower),
                    "upper": float(upper),
                    "dominant_unit": dominant_unit,
                    "observations": int(len(values)),
                    "unique_values": int(len(np.unique(values))),
                }
            )
    return boundaries, pd.DataFrame(rows)


def dimension_bin_token(
    key: str,
    value: str,
    boundaries: Mapping[str, np.ndarray],
) -> str | None:
    """Map a dimensional value into a per-key quantile-bin attribute node."""

    edges = boundaries.get(key)
    if edges is None:
        return None
    parsed = parse_dimension_value(key, value)
    if parsed is None:
        return None
    number, _ = parsed
    index = int(np.searchsorted(edges[1:-1], number, side="right"))
    index = min(max(index, 0), len(edges) - 2)
    return f"dimension_bin::{key}=q{index}"


def _identity(values: Iterable[str]) -> Iterable[str]:
    return values


def _documents(
    products: pd.DataFrame,
    variant: str,
    dimension_boundaries: Mapping[str, np.ndarray] | None,
    part: str,
) -> Iterator[list[str]]:
    """Yield token documents without retaining all product features in RAM."""

    for row in products.itertuples(index=False):
        if variant == "A7_structured_semantic_features_only":
            # Preserve exactly the A6 semantic-feature extraction and filtering
            # while removing every taxonomy node, including product class.
            taxonomy = []
        else:
            include_category_hierarchy = variant not in {
                "A5_product_class_only",
                "A6_structured_semantic_no_category_hierarchy",
            }
            taxonomy = taxonomy_tokens(
                row,
                include_category_hierarchy=include_category_hierarchy,
            )
        if variant in {"A2_taxonomy_only", "A5_product_class_only"}:
            yield taxonomy
            continue

        feature_tokens: set[str] = set()
        if variant == "A1_all_features_original":
            for key, value in parse_feature_pairs_original(row.product_features):
                feature_tokens.add(f"feature::{key}={value}")
            yield sorted(set(taxonomy).union(feature_tokens))
            continue
        for key, value in parse_feature_pairs(row.product_features):
            classification = classify_feature_key(key)
            if classification == "semantic" and feature_value_is_usable(value):
                feature_tokens.add(f"feature::{key}={value}")
            elif (
                variant == "A4_structured_semantic_dimension_bins"
                and classification == "dimension"
                and dimension_boundaries is not None
            ):
                token = dimension_bin_token(key, value, dimension_boundaries)
                if token is not None:
                    feature_tokens.add(token)

        if part == "taxonomy":
            yield taxonomy
        elif part == "features":
            yield sorted(feature_tokens)
        else:
            yield sorted(set(taxonomy).union(feature_tokens))


def _fit_count_vectorizer(
    documents: Iterable[list[str]],
    min_df: int,
    max_df: float,
    n_documents: int,
) -> tuple[sparse.csr_matrix, np.ndarray]:
    vectorizer = CountVectorizer(
        analyzer=_identity,
        lowercase=False,
        binary=True,
        min_df=min_df,
        max_df=max_df,
        dtype=np.float32,
    )
    try:
        matrix = vectorizer.fit_transform(documents).tocsr().astype(np.float32)
    except ValueError as error:
        if "no terms remain" not in str(error).casefold() and "empty vocabulary" not in str(
            error
        ).casefold():
            raise
        matrix = sparse.csr_matrix((n_documents, 0), dtype=np.float32)
        return matrix, np.asarray([], dtype=object)
    return matrix, vectorizer.get_feature_names_out()


def product_sequence_hash(products: pd.DataFrame) -> str:
    digest = hashlib.sha256()
    for product_id in products["product_id"].astype(str):
        digest.update(product_id.encode("utf-8"))
        digest.update(b"\0")
    return digest.hexdigest()


def build_variant_count_matrix(
    products: pd.DataFrame,
    variant: str,
    cache_root: Path,
    dimension_boundaries: Mapping[str, np.ndarray] | None = None,
    cache_version: str = "v1",
) -> tuple[sparse.csr_matrix, np.ndarray, dict]:
    """Build or load a binary product-attribute incidence matrix.

    A1, A2, and A5 preserve the original ``min_df=2, max_df=0.20``
    behavior. A3, A4, A6, and A7 retain their available taxonomy nodes (none
    for A7) and apply ``min_df=2, max_df=0.50`` only to filtered feature nodes.
    """

    if variant not in ATTRIBUTE_VARIANTS:
        raise ValueError(f"Unknown attribute variant: {variant}")
    cache_root.mkdir(parents=True, exist_ok=True)
    stem = f"hetero_ablation_{cache_version}_{variant}"
    matrix_path = cache_root / f"{stem}_counts.npz"
    names_path = cache_root / f"{stem}_feature_names.json"
    report_path = cache_root / f"{stem}_report.json"
    expected_hash = product_sequence_hash(products)

    if matrix_path.exists() and names_path.exists() and report_path.exists():
        report = json.loads(report_path.read_text(encoding="utf-8"))
        if (
            report.get("product_sequence_sha256") == expected_hash
            and int(report.get("products", -1)) == len(products)
        ):
            matrix = sparse.load_npz(matrix_path).tocsr().astype(np.float32)
            names = np.asarray(
                json.loads(names_path.read_text(encoding="utf-8")),
                dtype=object,
            )
            if matrix.shape == (len(products), len(names)):
                return matrix, names, report

    if variant in {
        "A1_all_features_original",
        "A2_taxonomy_only",
        "A5_product_class_only",
    }:
        matrix, names = _fit_count_vectorizer(
            _documents(products, variant, dimension_boundaries, part="combined"),
            min_df=2,
            max_df=0.20,
            n_documents=len(products),
        )
    else:
        taxonomy_matrix, taxonomy_names = _fit_count_vectorizer(
            _documents(products, variant, dimension_boundaries, part="taxonomy"),
            min_df=1,
            max_df=1.0,
            n_documents=len(products),
        )
        feature_matrix, feature_names = _fit_count_vectorizer(
            _documents(products, variant, dimension_boundaries, part="features"),
            min_df=2,
            max_df=0.50,
            n_documents=len(products),
        )
        matrix = sparse.hstack(
            [taxonomy_matrix, feature_matrix],
            format="csr",
            dtype=np.float32,
        )
        names = np.concatenate([taxonomy_names, feature_names])

    row_nnz = np.diff(matrix.indptr)
    report = {
        "variant": variant,
        "cache_version": cache_version,
        "products": int(len(products)),
        "nodes": int(matrix.shape[1]),
        "edges": int(matrix.nnz),
        "zero_degree_products": int(np.count_nonzero(row_nnz == 0)),
        "mean_attributes_per_product": float(row_nnz.mean()),
        "median_attributes_per_product": float(np.median(row_nnz)),
        "max_attributes_per_product": int(row_nnz.max(initial=0)),
        "product_sequence_sha256": expected_hash,
    }
    sparse.save_npz(matrix_path, matrix)
    names_path.write_text(
        json.dumps(names.tolist(), ensure_ascii=False),
        encoding="utf-8",
    )
    report_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    return matrix, names, report


def apply_edge_weighting(
    count_matrix: sparse.csr_matrix,
    weighting: str,
) -> sparse.csr_matrix:
    """Apply one of the two L2-normalized edge-weight variants."""

    count_matrix = count_matrix.tocsr().astype(np.float32)
    if weighting == "B1_idf_l2":
        result = TfidfTransformer(
            norm="l2",
            use_idf=True,
            smooth_idf=True,
            sublinear_tf=False,
        ).fit_transform(count_matrix)
    elif weighting == "B2_binary_l2":
        result = normalize(count_matrix, norm="l2", axis=1, copy=True)
    else:
        raise ValueError(f"Unknown weighting variant: {weighting}")
    return result.tocsr().astype(np.float32)


def audit_feature_keys(products: pd.DataFrame) -> pd.DataFrame:
    """Produce an inspectable metadata-only feature-key audit."""

    stats: dict[str, dict] = {}
    for row in products.itertuples(index=False):
        seen_keys: set[str] = set()
        for key, value in parse_feature_pairs(row.product_features):
            item = stats.setdefault(
                key,
                {
                    "occurrences": 0,
                    "document_frequency": 0,
                    "numeric_values": 0,
                    "yes_no_values": 0,
                    "value_length_total": 0,
                    "value_hashes": set(),
                    "examples": [],
                },
            )
            item["occurrences"] += 1
            item["value_length_total"] += len(value)
            item["value_hashes"].add(
                int.from_bytes(
                    hashlib.blake2b(value.encode("utf-8"), digest_size=8).digest(),
                    "little",
                )
            )
            if _NUMBER.fullmatch(value.replace(",", "")):
                item["numeric_values"] += 1
            if value in {"yes", "no", "true", "false"}:
                item["yes_no_values"] += 1
            if value not in item["examples"] and len(item["examples"]) < 5:
                item["examples"].append(value)
            seen_keys.add(key)
        for key in seen_keys:
            stats[key]["document_frequency"] += 1

    rows: list[dict] = []
    for key in sorted(stats):
        item = stats[key]
        occurrences = item["occurrences"]
        rows.append(
            {
                "feature_key": key,
                "classification": classify_feature_key(key),
                "occurrences": occurrences,
                "document_frequency": item["document_frequency"],
                "document_proportion": item["document_frequency"] / len(products),
                "unique_value_hashes": len(item["value_hashes"]),
                "unique_value_ratio": len(item["value_hashes"]) / occurrences,
                "numeric_value_proportion": item["numeric_values"] / occurrences,
                "yes_no_value_proportion": item["yes_no_values"] / occurrences,
                "mean_value_length": item["value_length_total"] / occurrences,
                "examples": " | ".join(item["examples"]),
            }
        )
    return pd.DataFrame(rows)


def per_query_ndcg_multi(
    pairs: pd.DataFrame,
    scores: np.ndarray,
    config_id: str,
    gain_schemes: Mapping[str, Mapping[str, float]],
    cutoffs: Sequence[int],
) -> pd.DataFrame:
    """Compute linear-gain nDCG for multiple cutoffs with one sort per query."""

    scores = np.asarray(scores, dtype=np.float64)
    if len(scores) != len(pairs):
        raise ValueError("scores must align one-to-one with pairs")
    rows: list[dict] = []
    cutoffs = tuple(sorted({int(k) for k in cutoffs}))
    for query_id, group in pairs.groupby("query_id", sort=False):
        positions = group.index.to_numpy()
        product_ids = group["product_id"].astype(str).to_numpy()
        order = np.lexsort((product_ids, -scores[positions]))
        discounts = 1.0 / np.log2(np.arange(2, len(group) + 2))
        for scheme, gain_map in gain_schemes.items():
            gains = group["label"].map(gain_map).to_numpy(dtype=np.float64)
            ranked = gains[order]
            ideal = np.sort(gains)[::-1]
            cumulative = np.cumsum(ranked * discounts)
            ideal_cumulative = np.cumsum(ideal * discounts)
            for cutoff in cutoffs:
                effective = min(cutoff, len(group))
                idcg = float(ideal_cumulative[effective - 1])
                ndcg = (
                    float(cumulative[effective - 1] / idcg)
                    if idcg > 0
                    else math.nan
                )
                rows.append(
                    {
                        "config_id": config_id,
                        "gain_scheme": scheme,
                        "cutoff": cutoff,
                        "query_id": str(query_id),
                        "query": group["query"].iloc[0],
                        "query_class": group["query_class"].iloc[0],
                        "fold_id": int(group["fold_id"].iloc[0]),
                        "candidate_count": int(len(group)),
                        "ndcg": ndcg,
                    }
                )
    return pd.DataFrame(rows)


def paired_bootstrap_difference(
    left: np.ndarray,
    right: np.ndarray,
    iterations: int = 10_000,
    seed: int = 42,
) -> dict:
    """Paired query bootstrap for the mean ``left - right`` difference."""

    left = np.asarray(left, dtype=np.float64)
    right = np.asarray(right, dtype=np.float64)
    valid = np.isfinite(left) & np.isfinite(right)
    differences = left[valid] - right[valid]
    if len(differences) == 0:
        raise ValueError("No finite paired observations")
    rng = np.random.default_rng(seed)
    bootstrap = np.empty(iterations, dtype=np.float64)
    for start in range(0, iterations, 1_000):
        width = min(1_000, iterations - start)
        indices = rng.integers(0, len(differences), size=(width, len(differences)))
        bootstrap[start : start + width] = differences[indices].mean(axis=1)
    p_lower = float(np.mean(bootstrap <= 0.0))
    p_upper = float(np.mean(bootstrap >= 0.0))
    return {
        "n_queries": int(len(differences)),
        "mean_difference": float(differences.mean()),
        "ci95_low": float(np.quantile(bootstrap, 0.025)),
        "ci95_high": float(np.quantile(bootstrap, 0.975)),
        "p_value_two_sided": float(min(1.0, 2.0 * min(p_lower, p_upper))),
        "wins": int(np.count_nonzero(differences > 1e-12)),
        "ties": int(np.count_nonzero(np.abs(differences) <= 1e-12)),
        "losses": int(np.count_nonzero(differences < -1e-12)),
    }


def holm_adjust(p_values: Sequence[float]) -> np.ndarray:
    """Return Holm step-down adjusted p-values."""

    values = np.asarray(p_values, dtype=np.float64)
    order = np.argsort(values)
    adjusted_sorted = np.maximum.accumulate(
        (len(values) - np.arange(len(values))) * values[order]
    )
    adjusted_sorted = np.minimum(adjusted_sorted, 1.0)
    adjusted = np.empty_like(adjusted_sorted)
    adjusted[order] = adjusted_sorted
    return adjusted
