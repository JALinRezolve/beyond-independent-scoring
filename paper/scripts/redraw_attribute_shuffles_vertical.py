#!/usr/bin/env python3
"""Draw a single-column, vertically stacked version of Figure 3."""

from __future__ import annotations

from pathlib import Path

import argparse

import matplotlib as mpl
import matplotlib.pyplot as plt
import pandas as pd


PAPER_ROOT = Path(__file__).resolve().parents[1]
RESEARCH_ROOT = PAPER_ROOT.parent
INPUT = (
    RESEARCH_ROOT
    / "outputs"
    / "wands"
    / "attribute_corruption"
    / "corruption_curve_summary.csv"
)
OUTPUT_STEM = RESEARCH_ROOT / "outputs/paper/figures" / "attribute_shuffles_vertical_v2"
HYBRID_NDCG = 0.8444442533494844


def configure_style() -> None:
    mpl.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 8.2,
            "axes.labelsize": 8.2,
            "axes.titlesize": 9.0,
            "legend.fontsize": 7.1,
            "xtick.labelsize": 7.5,
            "ytick.labelsize": 7.5,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.edgecolor": "#44546A",
            "axes.linewidth": 0.7,
            "grid.color": "#D9E0E8",
            "grid.linewidth": 0.6,
            "grid.alpha": 0.9,
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
        }
    )


def load_data(path: Path) -> pd.DataFrame:
    data = pd.read_csv(path)
    return data[
        (data["selection_mode"] == "headline_fixed")
        & (data["query_scope"] == "overall")
        & (data["gain_scheme"] == "graded_E2_P1_I0")
        & (data["cutoff"] == 20)
    ].copy()


def draw(data: pd.DataFrame, output_stem: Path) -> None:
    configure_style()

    class_only_specs = [
        ("a5_class_global", "Global class shuffle", "#258892", "o"),
        ("a5_class_within_category", "Within-category shuffle", "#D08727", "s"),
    ]
    class_feature_specs = [
        ("a6_class_global", "Shuffle class", "#7A6FA8", "o"),
        ("a6_feature_key_preserving", "Shuffle feature values", "#258892", "s"),
        ("a6_joint_global", "Shuffle class + features", "#C95D63", "^"),
    ]

    figure, axes = plt.subplots(
        2,
        1,
        figsize=(3.35, 2.85),
        sharex=True,
    )
    panels = [
        (axes[0], class_only_specs, "Class only graph", (0.829, 0.863), "upper right"),
        (axes[1], class_feature_specs, "Class+feature graph", (0.852, 0.868), "lower right"),
    ]

    for axis, specs, title, (y_min, y_max), legend_location in panels:
        for family, label, color, marker in specs:
            rows = data[data["family_id"] == family].sort_values("requested_rate")
            if rows.empty:
                raise ValueError(f"No rows found for {family}")
            axis.plot(
                100 * rows["mean_realized_target_rate"],
                rows["mean_ndcg"],
                color=color,
                marker=marker,
                markersize=4.3,
                linewidth=1.6,
                label=label,
            )

        axis.set_xlim(-2, 102)
        axis.set_ylim(y_min, y_max)
        axis.yaxis.set_major_locator(mpl.ticker.MaxNLocator(nbins=4))
        if y_min <= HYBRID_NDCG <= y_max:
            axis.axhspan(y_min, HYBRID_NDCG, color="#C95D63", alpha=0.08, zorder=0)
            axis.axhline(
                HYBRID_NDCG,
                color="#59636F",
                linestyle=(0, (4, 2)),
                linewidth=1.0,
                label="Hybrid",
            )
        axis.set_title(title, pad=4)
        axis.set_xticks([0, 25, 50, 75, 100])
        axis.xaxis.set_major_formatter(mpl.ticker.PercentFormatter(100, decimals=0))
        axis.grid(axis="y")
        axis.set_axisbelow(True)
        axis.legend(
            frameon=False,
            loc=legend_location,
            handlelength=1.8,
            borderaxespad=0.25,
            labelspacing=0.25,
        )

    axes[1].set_xlabel("Attribute assignments changed")
    axes[0].tick_params(axis="x", labelbottom=False)
    figure.supylabel("WANDS graded nDCG@20", x=0.02, fontsize=8.2)
    figure.subplots_adjust(left=0.23, right=0.98, top=0.97, bottom=0.12, hspace=0.24)

    figure.savefig(output_stem.with_suffix(".pdf"), bbox_inches="tight", pad_inches=0.02)
    figure.savefig(
        output_stem.with_suffix(".png"),
        dpi=300,
        bbox_inches="tight",
        pad_inches=0.02,
    )
    plt.close(figure)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=INPUT)
    parser.add_argument("--output-stem", type=Path, default=OUTPUT_STEM)
    args = parser.parse_args()
    args.output_stem.parent.mkdir(parents=True, exist_ok=True)
    draw(load_data(args.input), args.output_stem)
    print(f"Wrote {args.output_stem.with_suffix('.pdf')}")
    print(f"Wrote {args.output_stem.with_suffix('.png')}")


if __name__ == "__main__":
    main()
