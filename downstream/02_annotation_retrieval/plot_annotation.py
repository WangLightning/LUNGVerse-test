# -*- coding: utf-8 -*-
"""Draw the six-dataset hierarchical F1 table.

Reads results/tables/metrics_annotation.csv. Writes results/figures/scores_annotation.png.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
import pandas as pd
import yaml
from matplotlib.colors import Normalize
from plottable import ColumnDefinition, Table

HERE = Path(__file__).resolve().parent
CM = 1 / 2.54
BAR_MIN = 0.65
BAR_LEFT = 0.018
BAR_TRACK = 0.70
BAR_HEIGHT = 0.78
TEXT_PAD = 0.02


def load_config(path: Path) -> dict:
    with path.open(encoding="utf-8") as handle:
        return yaml.safe_load(handle)


def style() -> None:
    mpl.rcParams.update({
        "font.family": "sans-serif",
        "font.sans-serif": ["Arial", "DejaVu Sans"],
        "font.size": 7,
        "svg.fonttype": "none",
    })


def score_bar(ax, value, font_size=7, cmap=None, **kwargs):
    del kwargs
    value = float(value)
    fraction = min(max((value - BAR_MIN) / (1.0 - BAR_MIN), 0.0), 1.0)
    end = BAR_LEFT + fraction * BAR_TRACK
    color = "#2C7FB8" if cmap is None else cmap(value)
    ax.barh(0.5, end - BAR_LEFT, left=BAR_LEFT, height=BAR_HEIGHT, color=color, zorder=0.2)
    ax.text(end + TEXT_PAD, 0.5, f"{value:.3f}", ha="left", va="center", fontsize=font_size, color="black", clip_on=False)
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")


def plot_table(frame: pd.DataFrame, path: Path, dpi: int) -> None:
    shown = frame.copy()
    shown.insert(0, "Method", shown.index)
    columns = [column for column in frame.columns]

    def bar_kw(column: str) -> dict:
        series = shown[column].astype(float)
        norm = Normalize(vmin=float(series.min()), vmax=float(series.max()))

        def cmap(value, normalizer=norm):
            tone = 0.18 + 0.82 * float(normalizer(float(value)))
            return mpl.cm.YlGnBu(tone)

        return {"font_size": 7, "cmap": cmap}

    definitions = [
        ColumnDefinition("Method", width=4.2, textprops={"ha": "left", "fontsize": 7}),
    ]
    for column in columns:
        definitions.append(
            ColumnDefinition(
                column,
                title=column,
                width=2.22,
                textprops={"ha": "center", "fontsize": 7},
                plot_fn=score_bar,
                plot_kw=bar_kw(column),
                group="Hierarchical F1" if column != "Mean" else None,
                border="left" if column == "Mean" else None,
            )
        )
    width, height = 19.98, 9.2
    fig, ax = plt.subplots(figsize=(width * CM, height * CM))
    Table(
        shown,
        cell_kw={"linewidth": 0, "edgecolor": "k"},
        column_definitions=definitions,
        ax=ax,
        row_dividers=True,
        footer_divider=True,
        textprops={"fontsize": 7, "ha": "center"},
        row_divider_kw={"linewidth": 1, "linestyle": (0, (1, 5))},
        col_label_divider_kw={"linewidth": 1, "linestyle": "-"},
        column_border_kw={"linewidth": 1, "linestyle": "-"},
        footer_divider_kw={"linewidth": 1, "linestyle": "-"},
        index_col="Method",
    )
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=dpi, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print(f"wrote {path}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Plot the hierarchical F1 table")
    parser.add_argument("--config", type=Path, default=HERE / "config.yaml")
    parser.add_argument("--root", type=Path, required=True, help="Unused. The table is read from results/tables.")
    args = parser.parse_args()
    style()
    cfg = load_config(args.config)
    source = HERE / "results" / "tables" / "metrics_annotation.csv"
    frame = pd.read_csv(source, index_col=0)
    frame.index = frame.index.str.replace("LungAtlas", "LUNGAtlas", regex=False)
    frame = frame.sort_values("Mean", ascending=False)
    frame.to_csv(source)
    plot_table(frame, HERE / "results" / "figures" / "scores_annotation.png", int(cfg["figures"]["dpi"]))
    print(frame.loc["LUNGVerse (LUNGAtlas)", "Mean"])


if __name__ == "__main__":
    main()
