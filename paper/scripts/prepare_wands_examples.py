"""Recover the three manually selected Table 5 examples from WANDS scores."""

from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

from paper.scripts.followup_analysis import GRAPH_METHOD, HYBRID_METHOD, load_pair_scores

ROOT = Path(__file__).resolve().parents[2]
EXAMPLES = {
    "47": ("porcelain loaf pan", "nordic ware meat loaf pan and lifting trivet"),
    "56": ("royal blue counter height chairs", "frist 24 '' counter stool"),
    "194": ("black frame 22 x 36", "jurgens mahogany picture frame"),
}


def select_examples(scores: pd.DataFrame, products: pd.DataFrame) -> pd.DataFrame:
    products = products[["product_id", "product_name"]].astype(str)
    examples = []
    for query_id, (query, highlight) in EXAMPLES.items():
        pairs = scores.loc[scores.query_id.eq(query_id)].merge(products, on="product_id", how="left", validate="one_to_one")
        if pairs.product_name.str.casefold().eq(highlight).sum() != 1:
            raise ValueError(f"Expected one highlighted product for query {query_id}")
        for method in (HYBRID_METHOD, GRAPH_METHOD):
            ranked = pairs.sort_values([method, "product_id"], ascending=[False, True]).assign(
                query=query, method=method,
                rank=lambda x: range(1, len(x) + 1),
                highlight=lambda x: x.product_name.str.casefold().eq(highlight).fillna(False),
            )
            examples.append(ranked.loc[ranked["rank"].le(4) | ranked.highlight,
                ["query_id", "query", "method", "rank", "product_id", "product_name", "label", "highlight"]])
    return pd.concat(examples, ignore_index=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--wands-root", type=Path, default=ROOT / "outputs/wands")
    parser.add_argument("--output", type=Path, default=ROOT / "outputs/paper/table5_examples.csv")
    args = parser.parse_args()
    scores = load_pair_scores(args.wands_root / "reranking/pair_scores.parquet")
    products = pd.read_parquet(args.wands_root / "data/products.parquet")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    select_examples(scores, products).to_csv(args.output, index=False)


if __name__ == "__main__":
    main()
