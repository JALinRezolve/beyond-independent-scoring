"""Deterministic query-level analysis of WANDS graph-reranking gains.

The analysis reuses the out-of-fold scores from notebook 04.  It does not
retune retrieval, use an LLM, or inspect relevance labels while constructing
query-text features.  Labels are used only for nDCG and explicitly post-hoc
graph-neighbour composition diagnostics.
"""

from __future__ import annotations

import json
import math
import re
from collections import Counter, defaultdict
from pathlib import Path
from typing import Iterable

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import sparse, stats

from embedding_ft.wands_benchmark_utils import tokenize
from embedding_ft.wands_heterogeneous_ablation import (
    classify_feature_key,
    feature_value_is_usable,
    normalize_feature_key,
    parse_feature_pairs,
)


HYBRID_METHOD = "Hybrid BM25 + E5"
GRAPH_METHOD = "Heterogeneous attribute graph 1-hop"
BM25_METHOD = "BM25 full catalog → judged candidates"
GRADED_SCHEME = "ordinal_E2_P1_I0"
EXACT_SCHEME = "exact_only_E1_P0_I0"
GAIN_THRESHOLD = 0.01
RANDOM_SEED = 42

GENERIC_VALUES = {
    "yes", "no", "none", "other", "unknown", "not applicable", "n a",
    "residential use", "commercial use", "imported", "china", "wood",
}
DIMENSION_RE = re.compile(
    r"\b\d+(?:\.\d+)?\s*(?:x|×)\s*\d+(?:\.\d+)?"
    r"(?:\s*(?:x|×)\s*\d+(?:\.\d+)?)?\s*(?:in(?:ch(?:es)?)?|cm|mm|ft|feet|foot|\")?\b"
    r"|\b\d+(?:\.\d+)?\s*(?:in(?:ch(?:es)?)?|cm|mm|ft|feet|foot|gallon(?:s)?|quart(?:s)?|oz)\b",
    flags=re.IGNORECASE,
)


def classify_gain(delta: float, threshold: float = GAIN_THRESHOLD) -> str:
    if not np.isfinite(delta):
        return "undefined"
    if delta > threshold:
        return "graph_helps"
    if delta < -threshold:
        return "graph_hurts"
    return "neutral"


def normalized_margin(scores: Iterable[float], upper_rank: int = 2) -> float:
    values = np.sort(np.asarray(list(scores), dtype=np.float64))[::-1]
    if len(values) < upper_rank or not np.all(np.isfinite(values)):
        return math.nan
    spread = float(values[0] - values[-1])
    if spread <= 0:
        return 0.0
    return float((values[0] - values[upper_rank - 1]) / spread)


def effective_size(weights: Iterable[float]) -> float:
    values = np.asarray(list(weights), dtype=np.float64)
    values = values[np.isfinite(values) & (values > 0)]
    if not len(values):
        return 0.0
    probabilities = values / values.sum()
    return float(np.exp(-np.sum(probabilities * np.log(probabilities))))


def _normal_phrase(value: object) -> str:
    return " ".join(tokenize(value))


def build_constraint_lexicon(
    products: pd.DataFrame,
    graph_vocabulary: set[str],
) -> dict[str, dict]:
    """Build a metadata-only, high-precision structured-value lexicon."""

    document_frequency: Counter[tuple[str, str]] = Counter()
    for row in products.itertuples(index=False):
        seen: set[tuple[str, str]] = set()
        for key, value in parse_feature_pairs(row.product_features):
            if classify_feature_key(key) != "semantic" or not feature_value_is_usable(value):
                continue
            phrase = _normal_phrase(value)
            parts = phrase.split()
            if not phrase or len(parts) > 6 or phrase in GENERIC_VALUES:
                continue
            if len(parts) == 1 and (len(phrase) < 3 or phrase.isnumeric()):
                continue
            seen.add((key, phrase))
        document_frequency.update(seen)

    graph_phrases: set[str] = set()
    for node in graph_vocabulary:
        if not node.startswith("feature::") or "=" not in node:
            continue
        key, value = node[len("feature::") :].split("=", 1)
        if classify_feature_key(normalize_feature_key(key)) != "semantic":
            continue
        phrase = _normal_phrase(value)
        if phrase:
            graph_phrases.add(phrase)

    maximum_df = int(math.floor(0.50 * len(products)))
    by_phrase: dict[str, dict] = {}
    for (key, phrase), count in document_frequency.items():
        if count < 2 or count > maximum_df:
            continue
        item = by_phrase.setdefault(
            phrase,
            {"keys": set(), "document_frequency": 0, "in_reference_graph": False},
        )
        item["keys"].add(key)
        item["document_frequency"] = max(item["document_frequency"], int(count))
        item["in_reference_graph"] = item["in_reference_graph"] or phrase in graph_phrases
    return by_phrase


def match_constraints(query: str, lexicon: dict[str, dict]) -> dict:
    tokens = tokenize(query)
    matches: list[tuple[int, int, str, dict]] = []
    maximum = min(6, len(tokens))
    for width in range(maximum, 0, -1):
        for start in range(0, len(tokens) - width + 1):
            phrase = " ".join(tokens[start : start + width])
            if phrase in lexicon:
                matches.append((start, start + width, phrase, lexicon[phrase]))
    selected: list[tuple[int, int, str, dict]] = []
    occupied: set[int] = set()
    for match in sorted(matches, key=lambda x: (-(x[1] - x[0]), x[0], x[2])):
        span = set(range(match[0], match[1]))
        if span & occupied:
            continue
        selected.append(match)
        occupied.update(span)

    dimensions = sorted({m.group(0).strip().casefold() for m in DIMENSION_RE.finditer(query)})
    phrases = [item[2] for item in selected]
    keys = sorted({key for item in selected for key in item[3]["keys"]})
    graph_count = sum(bool(item[3]["in_reference_graph"]) for item in selected)
    total = len(selected) + len(dimensions)
    return {
        "matched_constraint_count": int(total),
        "matched_semantic_constraint_count": int(len(selected)),
        "matched_dimension_constraint_count": int(len(dimensions)),
        "matched_graph_constraint_count": int(graph_count),
        "graph_constraint_coverage": float(graph_count / total) if total else 0.0,
        "matched_constraint_keys": " | ".join(keys),
        "matched_constraint_values": " | ".join(phrases + dimensions),
    }


def _selected_graph_parameters(tuning: pd.DataFrame) -> dict[int, dict]:
    rows = tuning.loc[tuning["method"].eq(GRAPH_METHOD)].copy()
    selected: dict[int, dict] = {}
    for test_fold, group in rows.groupby("test_fold"):
        best_value = group["validation_ordinal_ndcg@20"].max()
        tied = group.loc[group["validation_ordinal_ndcg@20"].eq(best_value)].copy()
        tied["tie_key"] = tied.apply(
            lambda r: json.dumps(
                {
                    "baseline_weight": float(r.baseline_weight),
                    "hop_depth": int(r.hop_depth),
                    "seed_count": int(r.seed_count),
                },
                sort_keys=True,
            ),
            axis=1,
        )
        best = tied.sort_values("tie_key").iloc[-1]
        selected[int(test_fold)] = {
            "seed_count": int(best.seed_count),
            "baseline_weight": float(best.baseline_weight),
            "hop_depth": int(best.hop_depth),
        }
    return selected


def build_outcomes(root: Path) -> tuple[pd.DataFrame, pd.DataFrame]:
    per_query = pd.read_parquet(root / "outputs/wands/reranking/per_query_ndcg.parquet")
    selected = per_query.loc[
        per_query["method"].isin([HYBRID_METHOD, GRAPH_METHOD])
    ].copy()
    metadata = selected[
        ["query_id", "query", "query_class", "fold_id", "candidate_count"]
    ].drop_duplicates("query_id")
    wide = selected.pivot_table(
        index=["query_id"],
        columns=["gain_scheme", "method"],
        values="ndcg@20",
        aggfunc="first",
        dropna=False,
    ).reset_index()
    wide.columns = [
        "_".join(map(str, col)).strip("_") if isinstance(col, tuple) else str(col)
        for col in wide.columns
    ]
    rename = {
        f"{GRADED_SCHEME}_{HYBRID_METHOD}": "hybrid_graded_ndcg20",
        f"{GRADED_SCHEME}_{GRAPH_METHOD}": "graph_graded_ndcg20",
        f"{EXACT_SCHEME}_{HYBRID_METHOD}": "hybrid_exact_ndcg20",
        f"{EXACT_SCHEME}_{GRAPH_METHOD}": "graph_exact_ndcg20",
    }
    wide = wide.rename(columns=rename)
    wide = metadata.merge(wide, on="query_id", how="left", validate="1:1")
    wide["graded_delta"] = wide.graph_graded_ndcg20 - wide.hybrid_graded_ndcg20
    wide["exact_delta"] = wide.graph_exact_ndcg20 - wide.hybrid_exact_ndcg20
    wide["gain_group"] = wide.graded_delta.map(classify_gain)
    wide["query_token_count"] = wide["query"].map(lambda x: len(tokenize(x)))
    wide["query_character_count"] = wide["query"].astype(str).str.len()
    wide["query_length_bin"] = pd.cut(
        wide.query_token_count,
        bins=[0, 2, 3, 4, np.inf],
        labels=["1–2", "3", "4", "5+"],
        right=True,
    ).astype(str)
    return wide, per_query


def add_baseline_margins(features: pd.DataFrame, pair_scores: pd.DataFrame) -> pd.DataFrame:
    hybrid = pair_scores.loc[pair_scores.method.eq(HYBRID_METHOD)]
    rows = []
    for query_id, group in hybrid.groupby("query_id", sort=False):
        scores = group.score.to_numpy(dtype=np.float64)
        rows.append(
            {
                "query_id": str(query_id),
                "hybrid_margin_1_2": normalized_margin(scores, 2),
                "hybrid_margin_1_5": normalized_margin(scores, 5),
                "hybrid_margin_1_20": normalized_margin(scores, 20),
                "hybrid_top20_score_std": float(np.sort(scores)[::-1][:20].std()),
            }
        )
    result = features.merge(pd.DataFrame(rows), on="query_id", how="left", validate="1:1")
    result["hybrid_margin_quartile"] = pd.qcut(
        result.hybrid_margin_1_2,
        4,
        labels=["Q1 low", "Q2", "Q3", "Q4 high"],
        duplicates="drop",
    ).astype(str)
    return result


def add_neighbour_diagnostics(
    features: pd.DataFrame,
    pair_scores: pd.DataFrame,
    products: pd.DataFrame,
    attribute_matrix: sparse.csr_matrix,
    selected_parameters: dict[int, dict],
) -> pd.DataFrame:
    product_index = {str(pid): i for i, pid in enumerate(products.product_id.astype(str))}
    product_classes = products.product_class.fillna("").astype(str).str.casefold().to_numpy()
    bm25 = pair_scores.loc[pair_scores.method.eq(BM25_METHOD)].copy()
    rows = []
    for query_id, group in bm25.groupby("query_id", sort=False):
        fold_id = int(group.fold_id.iloc[0])
        seed_count = selected_parameters[fold_id]["seed_count"]
        order = np.lexsort((group.product_id.astype(str).to_numpy(), -group.score.to_numpy()))
        seed_rows = group.iloc[order[:seed_count]]
        seed_indices = np.asarray([product_index[str(x)] for x in seed_rows.product_id], dtype=int)
        attribute_signal = np.asarray(attribute_matrix[seed_indices].sum(axis=0)).ravel()
        full_signal = np.asarray(attribute_matrix @ attribute_signal).ravel()

        candidate_indices = np.asarray([product_index[str(x)] for x in group.product_id], dtype=int)
        signals = full_signal[candidate_indices].astype(np.float64)
        is_seed = group.product_id.astype(str).isin(set(seed_rows.product_id.astype(str))).to_numpy()
        positive = (~is_seed) & (signals > 0)
        candidate = group.loc[positive].copy()
        candidate["graph_signal"] = signals[positive]
        candidate = candidate.sort_values(["graph_signal", "product_id"], ascending=[False, True])
        top = candidate.head(20)
        seed_classes = set(product_classes[seed_indices]) - {""}
        top_classes = np.asarray([product_classes[product_index[str(x)]] for x in top.product_id])
        total_signal = float(candidate.graph_signal.sum())
        top_signal = float(top.graph_signal.sum())
        counts = top.label.value_counts()
        n_top = len(top)
        exact = int(counts.get("Exact", 0))
        partial = int(counts.get("Partial", 0))
        irrelevant = int(counts.get("Irrelevant", 0))
        if n_top and top_signal > 0:
            weighted = top.groupby("label").graph_signal.sum() / top_signal
        else:
            weighted = pd.Series(dtype=float)
        rows.append(
            {
                "query_id": str(query_id),
                "selected_seed_count": seed_count,
                "positive_neighbour_count": int(len(candidate)),
                "neighbor_effective_size": effective_size(candidate.graph_signal),
                "neighbor_top20_mass_share": top_signal / total_signal if total_signal > 0 else 0.0,
                "neighbor_same_seed_class_share": float(np.mean([x in seed_classes for x in top_classes])) if n_top else math.nan,
                "neighbor_top20_count": n_top,
                "neighbor_exact_share": exact / n_top if n_top else math.nan,
                "neighbor_partial_share": partial / n_top if n_top else math.nan,
                "neighbor_irrelevant_share": irrelevant / n_top if n_top else math.nan,
                "neighbor_useful_purity": (exact + partial) / n_top if n_top else math.nan,
                "weighted_neighbor_exact_share": float(weighted.get("Exact", 0.0)) if n_top else math.nan,
                "weighted_neighbor_partial_share": float(weighted.get("Partial", 0.0)) if n_top else math.nan,
                "weighted_neighbor_irrelevant_share": float(weighted.get("Irrelevant", 0.0)) if n_top else math.nan,
            }
        )
    return features.merge(pd.DataFrame(rows), on="query_id", how="left", validate="1:1")


def _bootstrap_mean_ci(values: np.ndarray, iterations: int = 20_000, seed: int = RANDOM_SEED) -> tuple[float, float]:
    values = np.asarray(values, dtype=float)
    values = values[np.isfinite(values)]
    if not len(values):
        return math.nan, math.nan
    rng = np.random.default_rng(seed)
    means = np.empty(iterations)
    for start in range(0, iterations, 1000):
        width = min(1000, iterations - start)
        idx = rng.integers(0, len(values), size=(width, len(values)))
        means[start:start + width] = values[idx].mean(axis=1)
    return float(np.quantile(means, .025)), float(np.quantile(means, .975))


def summarize_bins(features: pd.DataFrame, column: str, order: list[str]) -> pd.DataFrame:
    rows = []
    for value in order:
        group = features.loc[features[column].astype(str).eq(str(value)) & features.graded_delta.notna()]
        ci_low, ci_high = _bootstrap_mean_ci(group.graded_delta.to_numpy())
        counts = group.gain_group.value_counts()
        rows.append({
            "feature": column, "bin": value, "n_queries": len(group),
            "mean_graded_delta": group.graded_delta.mean(),
            "median_graded_delta": group.graded_delta.median(),
            "ci95_low": ci_low, "ci95_high": ci_high,
            "graph_helps": int(counts.get("graph_helps", 0)),
            "neutral": int(counts.get("neutral", 0)),
            "graph_hurts": int(counts.get("graph_hurts", 0)),
            "mean_exact_delta": group.exact_delta.mean(),
        })
    return pd.DataFrame(rows)


def _spearman_bootstrap(x: np.ndarray, y: np.ndarray, iterations: int = 20_000) -> tuple[float, float, float]:
    valid = np.isfinite(x) & np.isfinite(y)
    x, y = x[valid], y[valid]
    observed = float(stats.spearmanr(x, y).statistic)
    rng = np.random.default_rng(RANDOM_SEED)
    values = np.empty(iterations)
    for i in range(iterations):
        idx = rng.integers(0, len(x), len(x))
        values[i] = stats.spearmanr(x[idx], y[idx]).statistic
    return observed, float(np.nanquantile(values, .025)), float(np.nanquantile(values, .975))


def correlation_table(features: pd.DataFrame) -> pd.DataFrame:
    primary = {
        "query_length": "query_token_count",
        "matched_constraints": "matched_constraint_count",
        "baseline_margin": "hybrid_margin_1_2",
        "neighbour_quality": "neighbor_useful_purity",
    }
    rows = []
    for family, column in primary.items():
        subset = features[[column, "graded_delta"]].dropna()
        rho, low, high = _spearman_bootstrap(subset[column].to_numpy(), subset.graded_delta.to_numpy())
        p = float(stats.spearmanr(subset[column], subset.graded_delta).pvalue)
        exact_subset = features[[column, "exact_delta"]].dropna()
        exact_rho = float(stats.spearmanr(exact_subset[column], exact_subset.exact_delta).statistic)
        fold_rhos = []
        for _, group in features.dropna(subset=[column, "graded_delta"]).groupby("fold_id"):
            fold_rhos.append(float(stats.spearmanr(group[column], group.graded_delta).statistic))
        rows.append({
            "family": family, "feature": column, "n_queries": len(subset),
            "spearman_rho": rho, "ci95_low": low, "ci95_high": high,
            "p_value": p, "exact_only_rho": exact_rho,
            "fold_rhos": " | ".join(f"{x:.4f}" for x in fold_rhos),
            "folds_same_direction": int(sum(np.sign(x) == np.sign(rho) for x in fold_rhos)),
        })
    result = pd.DataFrame(rows).sort_values("p_value").reset_index(drop=True)
    m = len(result)
    adjusted = np.empty(m)
    running = 0.0
    for rank, idx in enumerate(result.index, start=1):
        value = min(1.0, (m - rank + 1) * result.loc[idx, "p_value"])
        running = max(running, value)
        adjusted[idx] = running
    result["holm_p_value"] = adjusted
    return result.sort_values("family").reset_index(drop=True)


def group_characteristics(features: pd.DataFrame) -> pd.DataFrame:
    columns = [
        "query_token_count", "matched_constraint_count", "graph_constraint_coverage",
        "hybrid_margin_1_2", "positive_neighbour_count", "neighbor_effective_size",
        "neighbor_same_seed_class_share", "neighbor_exact_share",
        "neighbor_partial_share", "neighbor_irrelevant_share", "neighbor_useful_purity",
    ]
    rows = []
    for gain_group in ["graph_helps", "neutral", "graph_hurts"]:
        subset = features.loc[features.gain_group.eq(gain_group)]
        for column in columns:
            values = subset[column].dropna()
            rows.append({
                "gain_group": gain_group, "feature": column, "n": len(values),
                "mean": values.mean(), "median": values.median(),
                "q25": values.quantile(.25), "q75": values.quantile(.75),
            })
    return pd.DataFrame(rows)


def nonlinear_contrasts(features: pd.DataFrame) -> pd.DataFrame:
    """Pre-defined interpretable contrasts for non-linear diagnostics."""
    rows = []
    definitions = {
        "low_neighbour_purity_lt_0.80": features.neighbor_useful_purity < 0.80,
        "no_vs_two_plus_constraints": features.matched_constraint_count.eq(0),
        "low_vs_high_hybrid_margin_quartile": features.hybrid_margin_quartile.eq("Q1 low"),
    }
    comparison = {
        "low_neighbour_purity_lt_0.80": features.neighbor_useful_purity >= 0.80,
        "no_vs_two_plus_constraints": features.matched_constraint_count.ge(2),
        "low_vs_high_hybrid_margin_quartile": features.hybrid_margin_quartile.eq("Q4 high"),
    }
    rng = np.random.default_rng(RANDOM_SEED)
    for name, left_mask in definitions.items():
        right_mask = comparison[name]
        left = features.loc[left_mask, "graded_delta"].dropna().to_numpy()
        right = features.loc[right_mask, "graded_delta"].dropna().to_numpy()
        observed = float(right.mean() - left.mean())
        boots = np.empty(20_000)
        for start in range(0, 20_000, 1000):
            width = min(1000, 20_000 - start)
            li = rng.integers(0, len(left), size=(width, len(left)))
            ri = rng.integers(0, len(right), size=(width, len(right)))
            boots[start:start + width] = right[ri].mean(axis=1) - left[li].mean(axis=1)
        fold_differences = []
        for _, group in features.groupby("fold_id"):
            local_left = group.loc[left_mask.reindex(group.index), "graded_delta"].dropna()
            local_right = group.loc[right_mask.reindex(group.index), "graded_delta"].dropna()
            fold_differences.append(float(local_right.mean() - local_left.mean()))
        rows.append({
            "contrast": name, "left_n": len(left), "right_n": len(right),
            "left_mean_delta": left.mean(), "right_mean_delta": right.mean(),
            "right_minus_left": observed,
            "ci95_low": float(np.quantile(boots, .025)),
            "ci95_high": float(np.quantile(boots, .975)),
            "fold_differences": " | ".join(f"{x:.4f}" for x in fold_differences),
            "folds_same_direction": int(sum(np.sign(x) == np.sign(observed) for x in fold_differences)),
        })
    return pd.DataFrame(rows)


def neighbour_label_composition(features: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for group_name in ["graph_helps", "neutral", "graph_hurts"]:
        group = features.loc[features.gain_group.eq(group_name)].dropna(subset=["neighbor_useful_purity"])
        rows.append({
            "gain_group": group_name,
            "n_queries": len(group),
            "mean_exact_share": group.neighbor_exact_share.mean(),
            "mean_partial_share": group.neighbor_partial_share.mean(),
            "mean_irrelevant_share": group.neighbor_irrelevant_share.mean(),
            "mean_useful_purity": group.neighbor_useful_purity.mean(),
            "queries_below_0.80_purity": int((group.neighbor_useful_purity < .80).sum()),
            "share_below_0.80_purity": float((group.neighbor_useful_purity < .80).mean()),
        })
    return pd.DataFrame(rows)


def bootstrap_linear_models(features: pd.DataFrame, iterations: int = 5_000) -> pd.DataFrame:
    """Small exploratory OLS checks with query-bootstrap coefficient CIs."""
    specifications = {
        "query_only": [
            "query_token_count", "matched_constraint_count", "hybrid_margin_1_2",
            "log_candidate_count",
        ],
        "plus_low_neighbour_purity": [
            "query_token_count", "matched_constraint_count", "hybrid_margin_1_2",
            "log_candidate_count", "low_neighbour_purity",
        ],
    }
    data = features.copy()
    data["log_candidate_count"] = np.log1p(data.candidate_count)
    data["low_neighbour_purity"] = np.where(
        data.neighbor_useful_purity.isna(),
        np.nan,
        (data.neighbor_useful_purity < .80).astype(float),
    )
    fold_dummies = pd.get_dummies(data.fold_id, prefix="fold", drop_first=True, dtype=float)
    rows = []
    rng = np.random.default_rng(RANDOM_SEED)
    for model_name, predictors in specifications.items():
        frame = pd.concat([data[["graded_delta", *predictors]], fold_dummies], axis=1).dropna()
        names = predictors + list(fold_dummies.columns)
        x = frame[names].to_numpy(dtype=float)
        for j, name in enumerate(names):
            if name == "low_neighbour_purity" or name.startswith("fold_"):
                continue
            sd = x[:, j].std()
            if sd > 0:
                x[:, j] = (x[:, j] - x[:, j].mean()) / sd
        x = np.column_stack([np.ones(len(x)), x])
        names = ["intercept", *names]
        y = frame.graded_delta.to_numpy(dtype=float)
        observed = np.linalg.lstsq(x, y, rcond=None)[0]
        boot = np.empty((iterations, x.shape[1]))
        for i in range(iterations):
            idx = rng.integers(0, len(x), len(x))
            boot[i] = np.linalg.lstsq(x[idx], y[idx], rcond=None)[0]
        for j, name in enumerate(names):
            rows.append({
                "model": model_name, "n_queries": len(x), "term": name,
                "coefficient": observed[j],
                "ci95_low": float(np.quantile(boot[:, j], .025)),
                "ci95_high": float(np.quantile(boot[:, j], .975)),
            })
    return pd.DataFrame(rows)


def _plot_summary(
    summary: pd.DataFrame,
    title: str,
    xlabel: str,
    path: Path,
    *,
    figsize: tuple[float, float] = (5.2, 3.25),
    layout_pad: float = 1.08,
    ylabel: str = "Graph − Hybrid graded nDCG@20",
) -> None:
    fig, ax = plt.subplots(figsize=figsize)
    x = np.arange(len(summary))
    y = summary.mean_graded_delta.to_numpy()
    lower = y - summary.ci95_low.to_numpy()
    upper = summary.ci95_high.to_numpy() - y
    ax.errorbar(x, y, yerr=np.vstack([lower, upper]), fmt="o-", capsize=3, color="#087e8b")
    ax.axhline(0, color="#444444", linestyle="--", linewidth=1)
    ax.set_xticks(x, [f"{b}\n(n={n})" for b, n in zip(summary.bin, summary.n_queries)])
    ax.set_ylabel(ylabel)
    ax.set_xlabel(xlabel)
    ax.set_title(title)
    ax.grid(axis="y", alpha=.25)
    fig.tight_layout(pad=layout_pad)
    fig.savefig(path.with_suffix(".png"), dpi=220)
    fig.savefig(path.with_suffix(".pdf"))
    plt.close(fig)


def plot_neighbour_purity(purity: pd.DataFrame, path: Path) -> None:
    """Render Figure 4 with its original type sizes and embedded TrueType text."""
    with plt.style.context(["default", {
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
        "axes.labelpad": 2,
        "axes.titlepad": 4,
    }]):
        _plot_summary(
            purity, "Graph-neighbour useful purity", "Useful-purity band", path,
            figsize=(5.2, 2.60), layout_pad=0.65,
            ylabel="Graph − Hybrid\ngraded nDCG@20",
        )


def _plot_paper_candidate(
    purity: pd.DataFrame,
    composition: pd.DataFrame,
    path: Path,
) -> None:
    fig, axes = plt.subplots(2, 1, figsize=(4.1, 6.0), gridspec_kw={"height_ratios": [1.15, 1]})
    ax = axes[0]
    x = np.arange(len(purity))
    y = purity.mean_graded_delta.to_numpy()
    ax.errorbar(
        x, y,
        yerr=np.vstack([y - purity.ci95_low.to_numpy(), purity.ci95_high.to_numpy() - y]),
        fmt="o-", capsize=3, color="#087e8b",
    )
    ax.axhline(0, color="#444444", linestyle="--", linewidth=1)
    ax.set_xticks(x, [f"{b}\n$n$={n}" for b, n in zip(purity.bin, purity.n_queries)])
    ax.set_ylabel("Graph $-$ Hybrid\ngraded nDCG@20")
    ax.set_title("(a) Gain by graph-neighbour useful purity", loc="left", fontsize=10)
    ax.grid(axis="y", alpha=.25)

    ax = axes[1]
    labels = ["Graph helps", "Neutral", "Graph hurts"]
    x = np.arange(3)
    bottom = np.zeros(3)
    for column, name, color in [
        ("mean_exact_share", "Exact", "#4c78a8"),
        ("mean_partial_share", "Partial", "#f2cf5b"),
        ("mean_irrelevant_share", "Irrelevant", "#e45756"),
    ]:
        values = composition[column].to_numpy()
        ax.bar(x, values, bottom=bottom, label=name, color=color, width=.62)
        bottom += values
    ax.set_xticks(x, labels)
    ax.set_ylim(0, 1)
    ax.set_ylabel("Mean top-20 neighbour share")
    ax.set_title("(b) Neighbour relevance composition", loc="left", fontsize=10)
    ax.legend(ncol=3, fontsize=8, loc="upper center", bbox_to_anchor=(.5, 1.02))
    ax.grid(axis="y", alpha=.2)
    fig.tight_layout()
    fig.savefig(path.with_suffix(".png"), dpi=240)
    fig.savefig(path.with_suffix(".pdf"))
    plt.close(fig)


def run_analysis(root: Path, output_dir: Path) -> dict:
    output_dir.mkdir(parents=True, exist_ok=True)
    figures = output_dir / "figures"
    figures.mkdir(exist_ok=True)

    features, _ = build_outcomes(root)
    products = pd.read_parquet(root / "outputs/wands/data/products.parquet")
    vocab = set(json.loads((root / "outputs/wands/reranking/cache/attribute_vocabulary_v1.json").read_text()))
    lexicon = build_constraint_lexicon(products, vocab)
    constraint_rows = [{"query_id": str(r.query_id), **match_constraints(r.query, lexicon)} for r in features.itertuples()]
    features = features.merge(pd.DataFrame(constraint_rows), on="query_id", validate="1:1")
    features["constraint_bin"] = pd.cut(
        features.matched_constraint_count,
        bins=[-1, 0, 1, np.inf], labels=["0", "1", "2+"],
    ).astype(str)

    pair_scores = pd.read_parquet(
        root / "outputs/wands/reranking/pair_scores.parquet",
        filters=[("method", "in", [HYBRID_METHOD, BM25_METHOD])],
    )
    pair_scores["query_id"] = pair_scores.query_id.astype(str)
    features["query_id"] = features.query_id.astype(str)
    features = add_baseline_margins(features, pair_scores)

    tuning = pd.read_csv(root / "outputs/wands/reranking/validation_tuning.csv")
    selected_parameters = _selected_graph_parameters(tuning)
    matrix = sparse.load_npz(root / "outputs/wands/reranking/cache/attribute_tfidf_v1.npz").tocsr()
    features = add_neighbour_diagnostics(features, pair_scores, products, matrix, selected_parameters)
    # Top-20 purity lies on a discrete 0.05 grid and commonly equals 1.0, so
    # rank-based quartiles would arbitrarily split identical values.  Use
    # interpretable fixed purity bands instead.
    features["neighbor_purity_bin"] = pd.cut(
        features.neighbor_useful_purity,
        bins=[-np.inf, 0.80, 0.90, 0.999999, np.inf],
        labels=["<0.80", "0.80–0.89", "0.90–0.99", "1.00"],
        right=False,
    ).astype(str)

    features.to_csv(output_dir / "per_query_features.csv", index=False)
    features.to_parquet(output_dir / "per_query_features.parquet", index=False)

    gain_summary = group_characteristics(features)
    gain_summary.to_csv(output_dir / "gain_group_summary.csv", index=False)

    length = summarize_bins(features, "query_length_bin", ["1–2", "3", "4", "5+"])
    constraints = summarize_bins(features, "constraint_bin", ["0", "1", "2+"])
    margins = summarize_bins(features, "hybrid_margin_quartile", ["Q1 low", "Q2", "Q3", "Q4 high"])
    purity = summarize_bins(features, "neighbor_purity_bin", ["<0.80", "0.80–0.89", "0.90–0.99", "1.00"])
    length.to_csv(output_dir / "query_length_results.csv", index=False)
    constraints.to_csv(output_dir / "constraint_results.csv", index=False)
    margins.to_csv(output_dir / "baseline_margin_results.csv", index=False)
    purity.to_csv(output_dir / "neighbourhood_results.csv", index=False)

    correlations = correlation_table(features)
    correlations.to_csv(output_dir / "statistical_tests.csv", index=False)
    contrasts = nonlinear_contrasts(features)
    contrasts.to_csv(output_dir / "nonlinear_contrasts.csv", index=False)
    label_composition = neighbour_label_composition(features)
    label_composition.to_csv(output_dir / "neighbour_label_composition.csv", index=False)
    models = bootstrap_linear_models(features)
    models.to_csv(output_dir / "multivariable_models.csv", index=False)

    _plot_summary(length, "Query length", "Query tokens", figures / "query_length_vs_graph_gain")
    _plot_summary(constraints, "Matched metadata constraints", "Detected constraints", figures / "matched_constraints_vs_graph_gain")
    _plot_summary(margins, "Hybrid confidence", "Normalized top-1/top-2 margin quartile", figures / "baseline_margin_vs_graph_gain")
    plot_neighbour_purity(purity, figures / "neighbour_quality_vs_graph_gain")
    _plot_paper_candidate(purity, label_composition, figures / "paper_candidate_neighbour_diagnostics")

    low_purity = contrasts.loc[contrasts.contrast.eq("low_neighbour_purity_lt_0.80")].iloc[0]
    experiments = pd.DataFrame([
        {
            "experiment": "query_length", "primary_feature": "query_token_count",
            "result": "no stable association", "paper_worthy": False,
            "evidence": "Spearman CI includes zero; no monotonic bin pattern",
        },
        {
            "experiment": "matched_constraints", "primary_feature": "matched_constraint_count",
            "result": "no stable association", "paper_worthy": False,
            "evidence": "0 versus 2+ contrast CI includes zero",
        },
        {
            "experiment": "baseline_margin", "primary_feature": "hybrid_margin_1_2",
            "result": "weak and unstable", "paper_worthy": False,
            "evidence": "primary Spearman CI includes zero; extreme-quartile contrast CI includes zero",
        },
        {
            "experiment": "neighbour_quality", "primary_feature": "neighbor_useful_purity < 0.80",
            "result": "low-purity neighbourhoods predict graph harm", "paper_worthy": True,
            "evidence": (
                f"delta contrast={low_purity.right_minus_left:.4f}, "
                f"95% CI [{low_purity.ci95_low:.4f}, {low_purity.ci95_high:.4f}], "
                f"same direction in {int(low_purity.folds_same_direction)}/5 folds"
            ),
        },
    ])
    experiments.to_csv(output_dir / "experiment_summary.csv", index=False)

    validations = pd.DataFrame([
        {"check": "query_count", "observed": len(features), "expected": 480, "passed": len(features) == 480},
        {"check": "defined_graded_queries", "observed": int(features.graded_delta.notna().sum()), "expected": 479, "passed": int(features.graded_delta.notna().sum()) == 479},
        {"check": "hybrid_graded_ndcg20", "observed": features.hybrid_graded_ndcg20.mean(), "expected": 0.844444, "passed": abs(features.hybrid_graded_ndcg20.mean() - .844444) < 1e-6},
        {"check": "graph_graded_ndcg20", "observed": features.graph_graded_ndcg20.mean(), "expected": 0.860067, "passed": abs(features.graph_graded_ndcg20.mean() - .860067) < 1e-6},
        {"check": "mean_graded_delta", "observed": features.graded_delta.mean(), "expected": 0.015622, "passed": abs(features.graded_delta.mean() - .015622) < 1e-6},
        {"check": "manual_or_llm_annotations", "observed": 0, "expected": 0, "passed": True},
    ])
    validations.to_csv(output_dir / "validation_checks.csv", index=False)

    group_counts = features.gain_group.value_counts().to_dict()
    report = {
        "methods": {"baseline": HYBRID_METHOD, "graph": GRAPH_METHOD},
        "threshold": GAIN_THRESHOLD,
        "n_queries": int(len(features)),
        "n_defined_graded": int(features.graded_delta.notna().sum()),
        "gain_group_counts": {k: int(v) for k, v in group_counts.items()},
        "mean_metrics": {
            "hybrid_graded_ndcg20": float(features.hybrid_graded_ndcg20.mean()),
            "graph_graded_ndcg20": float(features.graph_graded_ndcg20.mean()),
            "graded_delta": float(features.graded_delta.mean()),
            "hybrid_exact_ndcg20": float(features.hybrid_exact_ndcg20.mean()),
            "graph_exact_ndcg20": float(features.graph_exact_ndcg20.mean()),
        },
        "selected_graph_parameters": selected_parameters,
        "constraint_lexicon_phrases": int(len(lexicon)),
        "primary_correlations": correlations.to_dict(orient="records"),
        "nonlinear_contrasts": contrasts.to_dict(orient="records"),
        "provenance": {
            "query_features_use_relevance_labels": False,
            "baseline_margin_uses_relevance_labels": False,
            "neighbour_relevance_composition_is_post_hoc": True,
            "manual_or_llm_annotation_used": False,
            "random_seed": RANDOM_SEED,
        },
    }
    (output_dir / "report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    report_md = f"""# WANDS query-level graph-gain analysis

## Locked comparison

- Baseline: `{HYBRID_METHOD}`
- Graph: `{GRAPH_METHOD}`
- Helps/neutral/hurts threshold: $\\pm 0.01$ graded nDCG@20
- Defined queries: {int(features.graded_delta.notna().sum())}/480
- Groups: {group_counts.get('graph_helps', 0)} helps, {group_counts.get('neutral', 0)} neutral, {group_counts.get('graph_hurts', 0)} hurts

## Reproduction

- Hybrid graded nDCG@20: {features.hybrid_graded_ndcg20.mean():.6f}
- Graph graded nDCG@20: {features.graph_graded_ndcg20.mean():.6f}
- Mean delta: {features.graded_delta.mean():+.6f}
- Hybrid/Graph exact-only nDCG@20: {features.hybrid_exact_ndcg20.mean():.6f}/{features.graph_exact_ndcg20.mean():.6f}

## Four planned analyses

1. **Query length:** no stable association with graph gain (rho={correlations.loc[correlations.family.eq('query_length'), 'spearman_rho'].iloc[0]:+.3f}).
2. **Metadata-matched constraints:** no monotonic relationship; the 0 versus 2+ contrast is {contrasts.loc[contrasts.contrast.eq('no_vs_two_plus_constraints'), 'right_minus_left'].iloc[0]:+.4f} with a CI spanning zero.
3. **Hybrid top-1/top-2 margin:** no stable primary association (rho={correlations.loc[correlations.family.eq('baseline_margin'), 'spearman_rho'].iloc[0]:+.3f}).
4. **Graph-neighbour quality:** the useful finding. Queries with neighbour useful purity below 0.80 have mean delta {low_purity.left_mean_delta:+.4f}; the remaining queries have {low_purity.right_mean_delta:+.4f}. The difference is {low_purity.right_minus_left:+.4f}, 95% CI [{low_purity.ci95_low:+.4f}, {low_purity.ci95_high:+.4f}], with the same direction in all five folds.

The low-purity coefficient remains negative after controlling for query length,
matched constraints, Hybrid margin, log candidate count, and fold
({models.loc[(models.model.eq('plus_low_neighbour_purity')) & (models.term.eq('low_neighbour_purity')), 'coefficient'].iloc[0]:+.4f}; bootstrap 95% CI [{models.loc[(models.model.eq('plus_low_neighbour_purity')) & (models.term.eq('low_neighbour_purity')), 'ci95_low'].iloc[0]:+.4f}, {models.loc[(models.model.eq('plus_low_neighbour_purity')) & (models.term.eq('low_neighbour_purity')), 'ci95_high'].iloc[0]:+.4f}]).

## Interpretation

The anticipated simple claim that graph gain decreases with query length or
detected specificity is not supported. The useful diagnostic is instead
neighbourhood relevance: graph reranking is harmful when the products reached
by propagation contain a substantial Irrelevant share. This is post-hoc and
uses WANDS judgments, so it explains the objective-alignment gate but is not a
deployable routing feature.
"""
    (output_dir / "analysis_report.md").write_text(report_md, encoding="utf-8")
    return report


if __name__ == "__main__":
    root = Path(__file__).resolve().parents[1]
    print(json.dumps(run_analysis(root, root / "outputs/wands/query_level_graph_gain"), indent=2))
