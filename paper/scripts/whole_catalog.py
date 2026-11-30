"""Recompute Table 7 from the archived retrieval pool and method-blind ratings."""

from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

from embedding_ft.analysis.analyze_wands_blind_review import (
    GRADE_ORDER,
    WANDS_TO_GRADE,
    calibration_metrics,
    cluster_bootstrap_difference,
    grade_summary,
)

ROOT = Path(__file__).resolve().parents[2]
IDS = ["query_id", "product_id"]
RATERS = ("ChatGPT-5.6-Sol", "DeepSeek-V4-Flash", "Human 1", "Human 2")
METHODS = ("graph_only", "hybrid_only")


def recompute(input_dir: Path, output_dir: Path) -> None:
    pool = pd.read_csv(input_dir / "pool.csv", dtype=str)
    ratings = pd.read_csv(input_dir / "ratings.csv", dtype=str)
    pool = pool.rename(columns={"retrieval_membership": "method"})
    if pool.duplicated(IDS).any() or ratings.duplicated([*IDS, "rater"]).any():
        raise ValueError("Duplicate query–product pairs or ratings")
    if set(ratings.rater) != set(RATERS):
        raise ValueError("Unexpected rater roster")
    for column in ("predicted_grade", "hidden_sanity_grade"):
        if not ratings[column].dropna().isin(GRADE_ORDER).all():
            raise ValueError(f"Invalid grades in {column}")

    calibration = ratings.loc[ratings.hidden_sanity_grade.notna()]
    new = ratings.loc[ratings.hidden_sanity_grade.isna()].merge(
        pool[IDS + ["method", "existing_wands_label"]],
        on=IDS, validate="many_to_one", indicator=True, how="left",
    )
    if not new["_merge"].eq("both").all() or new.existing_wands_label.notna().any():
        raise ValueError("New ratings must match unlabelled items in the original pool")
    unlabelled_ids = pd.MultiIndex.from_frame(pool.loc[pool.existing_wands_label.isna(), IDS])
    for rater in RATERS[:2]:
        llm = new.loc[new.rater.eq(rater)].dropna(subset=["predicted_grade"])
        if not unlabelled_ids.difference(pd.MultiIndex.from_frame(llm[IDS])).empty:
            raise ValueError(f"{rater} did not rate every unlabelled item")
    gold = pool.loc[pool.existing_wands_label.notna() & pool.method.isin(METHODS)].copy()
    gold["grade"] = gold.existing_wands_label.map(WANDS_TO_GRADE)
    if gold.grade.isna().any():
        raise ValueError("Invalid WANDS grade")

    calibration_rows = []
    result_rows = grade_summary(
        gold, grade_column="grade", source="WANDS-labelled", scope="originally_labelled",
    )
    for rater in RATERS:
        valid = calibration.loc[calibration.rater.eq(rater)].dropna(subset=["predicted_grade"])
        summary, _ = calibration_metrics(valid.hidden_sanity_grade, valid.predicted_grade, rater=rater)
        calibration_rows.append(summary)
        result_rows.extend(grade_summary(
            new.loc[new.rater.eq(rater)],
            grade_column="predicted_grade", source=rater, scope="previously_unlabelled",
        ))

    pooled = new.loc[new.method.isin(METHODS)].pivot(
        index=[*IDS, "method"], columns="rater", values="predicted_grade",
    ).reset_index()
    human = pooled.dropna(subset=["Human 1", "Human 2"]).copy()
    human["useful"] = (human["Human 1"].ne("Bad").astype(float) + human["Human 2"].ne("Bad")) / 2
    comparisons = [{
        "source": "Mean human vote",
        **cluster_bootstrap_difference(human, value_column="useful"),
    }]
    for rater in RATERS[:2]:
        subset = pooled.dropna(subset=[rater]).assign(useful=lambda x: x[rater].ne("Bad"))
        comparisons.append({
            "source": rater,
            **cluster_bootstrap_difference(subset, value_column="useful"),
        })

    output_dir.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(calibration_rows).to_csv(output_dir / "calibration.csv", index=False)
    summary = pd.DataFrame(result_rows).pivot(index="source", columns="method", values=["items", "useful", "useful_rate"])
    panel = pd.DataFrame({
        "graph_only_n": summary[("items", "graph_only")].astype(int),
        "hybrid_only_n": summary[("items", "hybrid_only")].astype(int),
        "graph_only_useful": summary[("useful", "graph_only")].astype(int),
        "hybrid_only_useful": summary[("useful", "hybrid_only")].astype(int),
        "graph_only_rate": summary[("useful_rate", "graph_only")],
        "hybrid_only_rate": summary[("useful_rate", "hybrid_only")],
    })
    panel["difference_pp"] = 100 * (panel.graph_only_rate - panel.hybrid_only_rate)
    panel.loc[["WANDS-labelled", "Human 1", "Human 2", *RATERS[:2]]].to_csv(
        output_dir / "useful_rates.csv",
    )
    pd.DataFrame(comparisons).to_csv(output_dir / "cluster_intervals.csv", index=False)
    pd.DataFrame([{
        "queries": pool.query_id.nunique(),
        "pooled_pairs": len(pool),
        "labelled_pairs": int(pool.existing_wands_label.notna().sum()),
        "unlabelled_pairs": int(pool.existing_wands_label.isna().sum()),
    }]).to_csv(output_dir / "pool_counts.csv", index=False)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=ROOT / "artifacts/wands/full_catalog_sanity")
    parser.add_argument("--output", type=Path, default=ROOT / "outputs/paper/table7")
    args = parser.parse_args()
    recompute(args.input, args.output)


if __name__ == "__main__":
    main()
