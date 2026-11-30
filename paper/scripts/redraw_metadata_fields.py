#!/usr/bin/env python3
"""Redraw the WANDS catalog-field diagnostic for the WSDM paper."""

from __future__ import annotations

from pathlib import Path

import argparse

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


PAPER_ROOT = Path(__file__).resolve().parents[1]
RESEARCH_ROOT = PAPER_ROOT.parent
INPUT = RESEARCH_ROOT / "outputs" / "wands" / "heterogeneous_ablation" / "ndcg_summary.csv"
OUTPUT_STEM = RESEARCH_ROOT / "outputs/paper/figures" / "metadata_fields_v2"

HYBRID_NDCG = 0.8444442533494844

# These are the four Table 2 field diagnostics. Each row is the strongest
# fixed configuration for that attribute family in the exploratory grid.
CONFIGS = [
    ("Class only graph", "A5", "A5__B1__C2__D2", 2),
    ("Feature only graph", "A7", "A7__B2__C2__D1", 1),
    ("Class+feature graph", "A6", "A6__B2__C2__D1", 1),
    ("Class+feature+hierarchy", "A3", "A3__B2__C2__D1", 1),
]


def load_rows(path: Path) -> pd.DataFrame:
    """Load the four plotted configurations and verify their provenance."""

    data = pd.read_csv(path)
    data = data[
        (data["gain_scheme"] == "graded_E2_P1_I0")
        & (data["cutoff"] == 20)
        & (data["aggregation"] == "overall")
    ].copy()

    rows: list[dict[str, object]] = []
    for label, factor, config_id, hops in CONFIGS:
        hit = data[data["config_id"] == config_id]
        if len(hit) != 1:
            raise ValueError(f"Expected one row for {config_id}, found {len(hit)}")

        family = data[data["factor_a"] == factor]
        best = float(family["mean_ndcg"].max())
        score = float(hit["mean_ndcg"].iloc[0])
        if not np.isclose(score, best, atol=1e-12):
            raise ValueError(f"{config_id} is no longer the best {factor} configuration")
        if int(hit["hop_depth"].iloc[0]) != hops:
            raise ValueError(f"Unexpected hop depth for {config_id}")

        rows.append(
            {
                "method": label,
                "config_id": config_id,
                "hops": hops,
                "ndcg": score,
                "gain": score - HYBRID_NDCG,
            }
        )

    return pd.DataFrame(rows)


def configure_style() -> None:
    mpl.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 8.2,
            "axes.labelsize": 8.2,
            "xtick.labelsize": 7.5,
            "ytick.labelsize": 7.8,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.spines.left": False,
            "axes.edgecolor": "#4B5563",
            "axes.linewidth": 0.7,
            "grid.color": "#DCE3EA",
            "grid.linewidth": 0.65,
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
        }
    )


def draw(data: pd.DataFrame, output_stem: Path) -> None:
    """Create a compact single-column field-comparison plot."""

    configure_style()
    fig, axis = plt.subplots(figsize=(3.35, 1.05))

    y = np.arange(len(data))[::-1]
    gains = data["gain"].to_numpy()
    colors = ["#607D9A", "#218A8D", "#218A8D", "#218A8D"]

    axis.axvline(0, color="#606B78", linewidth=0.9, linestyle=(0, (3, 2)), zorder=1)
    axis.hlines(y, 0, gains, color="#C7D2DE", linewidth=2.0, zorder=1)
    axis.scatter(
        gains,
        y,
        s=34,
        color=colors,
        edgecolor="white",
        linewidth=0.75,
        zorder=3,
    )

    for yy, gain in zip(y, gains):
        axis.text(
            gain + 0.00035,
            yy,
            f"+{gain:.4f}",
            va="center",
            ha="left",
            fontsize=7.4,
            color="#26313D",
        )

    axis.set_yticks(y, data["method"].tolist())
    axis.tick_params(axis="y", length=0, pad=5)
    axis.set_xlim(-0.0005, 0.0242)
    axis.set_xticks([0, 0.005, 0.010, 0.015, 0.020])
    axis.xaxis.set_major_formatter(mpl.ticker.FormatStrFormatter("%.3f"))
    axis.set_xlabel("Graded nDCG@20 gain over hybrid")
    axis.grid(axis="x")
    axis.set_axisbelow(True)

    axis.margins(y=0.12)
    fig.subplots_adjust(left=0.49, right=0.97, top=0.97, bottom=0.43)
    fig.savefig(output_stem.with_suffix(".pdf"), bbox_inches="tight", pad_inches=0.02)
    fig.savefig(output_stem.with_suffix(".png"), dpi=300, bbox_inches="tight", pad_inches=0.02)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=INPUT)
    parser.add_argument("--output-stem", type=Path, default=OUTPUT_STEM)
    args = parser.parse_args()
    args.output_stem.parent.mkdir(parents=True, exist_ok=True)
    data = load_rows(args.input)
    draw(data, args.output_stem)
    print(data.to_string(index=False))
    print(f"Wrote {args.output_stem.with_suffix('.pdf')}")
    print(f"Wrote {args.output_stem.with_suffix('.png')}")


if __name__ == "__main__":
    main()
