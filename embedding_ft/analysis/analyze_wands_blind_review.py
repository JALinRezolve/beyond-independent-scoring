"""Statistical helpers for the WANDS whole-catalog check (paper Table 7).

``paper/scripts/whole_catalog.py`` uses these helpers to compute calibration
accuracy, useful rates and query-cluster bootstrap intervals from the archived
grades in ``artifacts/wands/full_catalog_sanity/ratings.csv``.
"""

from __future__ import annotations

import math
from typing import Sequence

import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    cohen_kappa_score,
    confusion_matrix,
    f1_score,
    precision_recall_fscore_support,
)


GRADE_ORDER = ("Good", "More-or-less", "Bad")
GRADE_TO_GAIN = {"Good": 2, "More-or-less": 1, "Bad": 0}
WANDS_TO_GRADE = {
    "Exact": "Good",
    "Partial": "More-or-less",
    "Irrelevant": "Bad",
}
REQUIRED_PREDICTION_COLUMNS = (
    "judgment_id",
    "predicted_grade",
    "numeric_gain",
    "confidence",
    "reason",
    "matched_requirements",
    "missing_or_violated_requirements",
    "annotation_source",
    "prompt_version",
    "batch_id",
)
FORBIDDEN_BLIND_COLUMNS = {
    "source_kind",
    "retrieval_membership",
    "in_hybrid_top20",
    "in_graph_top20",
    "hybrid_rank",
    "graph_rank",
    "hybrid_score",
    "graph_score",
    "existing_wands_label",
    "hidden_sanity_grade",
}
BOOTSTRAP_REPLICATES = 100_000
RANDOM_SEED = 42


def validate_prediction_frame(
    blind: pd.DataFrame,
    predictions: pd.DataFrame,
    *,
    canonical_source: str,
) -> tuple[pd.DataFrame, dict[str, object]]:
    """Validate a complete method-blind prediction pass and normalize provenance."""

    missing = set(REQUIRED_PREDICTION_COLUMNS).difference(predictions.columns)
    if missing:
        raise ValueError(f"Prediction columns missing: {sorted(missing)}")
    leaked = FORBIDDEN_BLIND_COLUMNS.intersection(predictions.columns)
    if leaked:
        raise ValueError(f"Prediction file leaks hidden fields: {sorted(leaked)}")

    frame = predictions[list(REQUIRED_PREDICTION_COLUMNS)].copy()
    if len(frame) != len(blind):
        raise ValueError(f"Expected {len(blind)} rows, found {len(frame)}")
    if frame["judgment_id"].duplicated().any():
        raise ValueError("Prediction IDs are duplicated")
    if frame["judgment_id"].astype(str).tolist() != blind[
        "judgment_id"
    ].astype(str).tolist():
        raise ValueError("Prediction IDs do not exactly match the blind input order")
    if not frame["predicted_grade"].isin(GRADE_ORDER).all():
        raise ValueError("Predictions contain an invalid grade")

    expected_gain = frame["predicted_grade"].map(GRADE_TO_GAIN)
    numeric_gain = pd.to_numeric(frame["numeric_gain"], errors="coerce")
    if numeric_gain.isna().any() or not numeric_gain.eq(expected_gain).all():
        raise ValueError("Numeric gains do not match grades")
    confidence = pd.to_numeric(frame["confidence"], errors="coerce")
    if confidence.isna().any() or not confidence.between(0.0, 1.0).all():
        raise ValueError("Confidence must be in [0, 1]")
    for column in (
        "reason",
        "matched_requirements",
        "missing_or_violated_requirements",
        "prompt_version",
        "batch_id",
    ):
        if frame[column].fillna("").astype(str).str.strip().eq("").any():
            raise ValueError(f"Blank required text in {column}")

    reported_sources = sorted(
        frame["annotation_source"].fillna("").astype(str).unique().tolist()
    )
    frame.insert(
        frame.columns.get_loc("annotation_source"),
        "annotation_source_reported",
        frame["annotation_source"].astype(str),
    )
    frame["annotation_source"] = canonical_source
    frame["numeric_gain"] = numeric_gain.astype(np.int8)
    frame["confidence"] = confidence.astype(float)
    validation = {
        "rows": int(len(frame)),
        "unique_ids": int(frame["judgment_id"].nunique()),
        "exact_blind_order_match": True,
        "grade_gain_consistency": True,
        "confidence_valid": True,
        "forbidden_hidden_fields_present": False,
        "reported_annotation_sources": reported_sources,
        "canonical_annotation_source": canonical_source,
        "provenance_normalized": reported_sources != [canonical_source],
        "provenance_basis": (
            "User attested that this pass was produced by DeepSeek-V4-Flash "
            "(deep thinking); semantic labels were not changed."
            if canonical_source == "deepseek_v4_flash_deep_thinking"
            else "Existing repository provenance."
        ),
    }
    return frame, validation


def wilson_interval(successes: int, total: int, z: float = 1.959963984540054) -> tuple[float, float]:
    """Return a Wilson 95% interval for a binomial proportion."""

    if total <= 0:
        return math.nan, math.nan
    proportion = successes / total
    denominator = 1.0 + z**2 / total
    center = (proportion + z**2 / (2.0 * total)) / denominator
    half_width = (
        z
        * math.sqrt(
            proportion * (1.0 - proportion) / total + z**2 / (4.0 * total**2)
        )
        / denominator
    )
    return center - half_width, center + half_width


def calibration_metrics(
    truth: pd.Series,
    predicted: pd.Series,
    *,
    rater: str,
) -> tuple[dict[str, object], list[dict[str, object]]]:
    """Compute three-class and useful-vs-Bad calibration metrics."""

    truth = truth.astype(str)
    predicted = predicted.astype(str)
    if len(truth) != len(predicted) or len(truth) == 0:
        raise ValueError("Calibration truth/prediction lengths are invalid")
    precision, recall, class_f1, support = precision_recall_fscore_support(
        truth,
        predicted,
        labels=list(GRADE_ORDER),
        zero_division=0,
    )
    truth_gain = truth.map(GRADE_TO_GAIN)
    predicted_gain = predicted.map(GRADE_TO_GAIN)
    truth_useful = truth.ne("Bad")
    predicted_useful = predicted.ne("Bad")
    matrix = confusion_matrix(truth_useful, predicted_useful, labels=[True, False])
    true_useful_pred_useful = int(matrix[0, 0])
    true_useful_pred_bad = int(matrix[0, 1])
    true_bad_pred_useful = int(matrix[1, 0])
    true_bad_pred_bad = int(matrix[1, 1])
    binary_correct = int((truth_useful == predicted_useful).sum())
    ci_low, ci_high = wilson_interval(binary_correct, len(truth))
    useful_precision = true_useful_pred_useful / max(
        true_useful_pred_useful + true_bad_pred_useful, 1
    )
    useful_recall = true_useful_pred_useful / max(
        true_useful_pred_useful + true_useful_pred_bad, 1
    )
    bad_specificity = true_bad_pred_bad / max(
        true_bad_pred_bad + true_bad_pred_useful, 1
    )
    useful_f1 = (
        2 * useful_precision * useful_recall / (useful_precision + useful_recall)
        if useful_precision + useful_recall
        else 0.0
    )
    summary = {
        "rater": rater,
        "calibration_pairs": int(len(truth)),
        "three_class_accuracy": float(accuracy_score(truth, predicted)),
        "macro_f1": float(
            f1_score(
                truth,
                predicted,
                labels=list(GRADE_ORDER),
                average="macro",
                zero_division=0,
            )
        ),
        "unweighted_kappa": float(cohen_kappa_score(truth, predicted)),
        "quadratic_weighted_kappa": float(
            cohen_kappa_score(truth_gain, predicted_gain, weights="quadratic")
        ),
        "binary_useful_accuracy": float(binary_correct / len(truth)),
        "binary_accuracy_ci95_low": ci_low,
        "binary_accuracy_ci95_high": ci_high,
        "binary_useful_kappa": float(
            cohen_kappa_score(truth_useful, predicted_useful)
        ),
        "useful_precision": useful_precision,
        "useful_recall": useful_recall,
        "bad_specificity": bad_specificity,
        "useful_f1": useful_f1,
        "true_useful_predicted_useful": true_useful_pred_useful,
        "true_useful_predicted_bad": true_useful_pred_bad,
        "true_bad_predicted_useful": true_bad_pred_useful,
        "true_bad_predicted_bad": true_bad_pred_bad,
    }
    per_class = [
        {
            "rater": rater,
            "grade": grade,
            "support": int(support[index]),
            "precision": float(precision[index]),
            "recall": float(recall[index]),
            "f1": float(class_f1[index]),
        }
        for index, grade in enumerate(GRADE_ORDER)
    ]
    return summary, per_class


def fleiss_kappa(labels: pd.DataFrame, *, binary: bool) -> float:
    """Compute Fleiss' kappa for a complete item-by-rater label matrix."""

    if labels.empty or labels.isna().any().any():
        raise ValueError("Fleiss kappa requires a non-empty complete label matrix")
    categories: Sequence[object]
    values = labels.copy()
    if binary:
        values = values.ne("Bad")
        categories = (False, True)
    else:
        categories = GRADE_ORDER
    counts = np.asarray(
        [
            [int(row.eq(category).sum()) for category in categories]
            for _, row in values.iterrows()
        ],
        dtype=np.float64,
    )
    n_items = counts.shape[0]
    n_raters = float(counts[0].sum())
    item_agreement = ((counts**2).sum(axis=1) - n_raters) / (
        n_raters * (n_raters - 1.0)
    )
    observed = float(item_agreement.mean())
    category_rates = counts.sum(axis=0) / (n_items * n_raters)
    expected = float((category_rates**2).sum())
    return (observed - expected) / (1.0 - expected)


def cluster_bootstrap_difference(
    frame: pd.DataFrame,
    *,
    value_column: str,
    method_column: str = "method",
    cluster_column: str = "query_id",
    graph_value: str = "graph_only",
    hybrid_value: str = "hybrid_only",
    replicates: int = BOOTSTRAP_REPLICATES,
    seed: int = RANDOM_SEED,
) -> dict[str, object]:
    """Bootstrap Graph-minus-Hybrid means by resampling complete query clusters."""

    required = {value_column, method_column, cluster_column}
    if missing := required.difference(frame.columns):
        raise ValueError(f"Cluster bootstrap columns missing: {sorted(missing)}")
    clusters = np.asarray(sorted(frame[cluster_column].astype(str).unique()))
    if len(clusters) < 2:
        raise ValueError("At least two query clusters are required")
    rng = np.random.default_rng(seed)
    multiplicities = rng.multinomial(
        len(clusters),
        [1.0 / len(clusters)] * len(clusters),
        size=replicates,
    )
    sums: list[np.ndarray] = []
    counts: list[np.ndarray] = []
    for method in (graph_value, hybrid_value):
        cluster_sums: list[float] = []
        cluster_counts: list[int] = []
        for cluster in clusters:
            values = pd.to_numeric(
                frame.loc[
                    frame[cluster_column].astype(str).eq(cluster)
                    & frame[method_column].eq(method),
                    value_column,
                ],
                errors="coerce",
            ).dropna()
            cluster_sums.append(float(values.sum()))
            cluster_counts.append(int(len(values)))
        sums.append(multiplicities @ np.asarray(cluster_sums))
        counts.append(multiplicities @ np.asarray(cluster_counts))
    with np.errstate(divide="ignore", invalid="ignore"):
        bootstrap = sums[0] / counts[0] - sums[1] / counts[1]
    bootstrap = bootstrap[np.isfinite(bootstrap)]
    if bootstrap.size == 0:
        raise ValueError("No valid bootstrap replicates")
    means = frame.groupby(method_column, observed=True)[value_column].mean()
    point = float(means.loc[graph_value] - means.loc[hybrid_value])
    low, high = np.quantile(bootstrap, [0.025, 0.975])
    sign_p = min(
        1.0,
        2.0 * min(float((bootstrap <= 0).mean()), float((bootstrap >= 0).mean())),
    )
    return {
        "query_clusters": int(len(clusters)),
        "bootstrap_replicates": int(bootstrap.size),
        "graph_minus_hybrid": point,
        "ci95_low": float(low),
        "ci95_high": float(high),
        "two_sided_bootstrap_sign_p": sign_p,
    }


def grade_summary(
    frame: pd.DataFrame,
    *,
    grade_column: str,
    source: str,
    scope: str,
    unit: str = "pairs",
) -> list[dict[str, object]]:
    """Summarize Good/More-or-less/Bad composition by retrieval membership."""

    rows: list[dict[str, object]] = []
    for method in ("graph_only", "hybrid_only"):
        subset = frame.loc[frame["method"].eq(method)]
        counts = subset[grade_column].value_counts()
        good = int(counts.get("Good", 0))
        more = int(counts.get("More-or-less", 0))
        bad = int(counts.get("Bad", 0))
        total = good + more + bad
        rows.append(
            {
                "source": source,
                "scope": scope,
                "method": method,
                "unit": unit,
                "items": total,
                "Good": good,
                "More_or_less": more,
                "Bad": bad,
                "useful": good + more,
                "useful_rate": (good + more) / total if total else math.nan,
                "mean_gain_0_to_2": float(
                    subset[grade_column].map(GRADE_TO_GAIN).mean()
                ),
                "queries": int(subset["query_id"].nunique()),
            }
        )
    return rows
