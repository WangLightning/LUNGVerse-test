# -*- coding: utf-8 -*-
"""Draw the eight-metric scIB table for each cohort.

Reads results/tables/metrics_<cohort>.csv. Writes results/figures/scores_<cohort>.png.
Bio conservation is the mean of the four bio metrics. Batch correction is the mean
of the four batch metrics. Total is 0.6 * bio + 0.4 * batch.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
import pandas as pd
import yaml
from plottable import ColumnDefinition, Table
from plottable.cmap import normed_cmap
from plottable.plots import bar

HERE = Path(__file__).resolve().parent
CM = 1 / 2.54
TITLES = {
    "Leiden NMI": "NMI",
    "Leiden ARI": "ARI",
    "Silhouette label": "ASW",
    "KBET": "kBET",
    "Graph connectivity": "GC",
    "Bio conservation": "Bio",
    "Batch correction": "Batch",
}
NEUTRAL = {"cLISI"}
NEUTRAL_FILL = "#EDEDED"


def load_config(path: Path) -> dict:
    with path.open(encoding="utf-8") as handle:
        return yaml.safe_load(handle)


def style() -> None:
    mpl.rcParams.update({
        "font.family": "sans-serif",
        "font.sans-serif": ["Arial", "DejaVu Sans"],
        "font.size": 7,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "svg.fonttype": "none",
    })


def labels(cfg: dict) -> dict[str, str]:
    return {item["id"]: item["label"] for item in cfg["models"]}


def scored_table(cfg: dict, frame: pd.DataFrame) -> pd.DataFrame:
    """Return one row per published model, sorted by total score."""
    name = labels(cfg)
    missing = [model_id for model_id in name if model_id not in frame.index]
    if missing:
        raise KeyError(f"metrics table is missing {missing}")
    use = frame.loc[list(name), cfg["metrics"]].astype(float).copy()
    use["Bio conservation"] = use[cfg["bio_metrics"]].mean(axis=1)
    use["Batch correction"] = use[cfg["batch_metrics"]].mean(axis=1)
    use["Total"] = cfg["bio_weight"] * use["Bio conservation"] + cfg["batch_weight"] * use["Batch correction"]
    use.index = [name[model_id] for model_id in use.index]
    return use.sort_values("Total", ascending=False)


def plot_table(cfg: dict, scored: pd.DataFrame, path: Path) -> None:
    width, height = cfg["figures"]["table_cm"]
    metric_groups = {column: "Bio conservation" for column in cfg["bio_metrics"]}
    metric_groups.update({column: "Batch correction" for column in cfg["batch_metrics"]})
    for column in ("Bio conservation", "Batch correction", "Total"):
        metric_groups[column] = "Aggregate score"
    shown = scored[list(metric_groups)]
    shown = shown.copy()
    shown.insert(0, "Method", shown.index)

    def column_color(column, values):
        if column in NEUTRAL:
            return lambda _value: NEUTRAL_FILL
        return normed_cmap(values, cmap=mpl.cm.PRGn, num_stds=2.5)

    def bar_text(ax, value, textprops=None, **kwargs):
        props = dict(textprops or {})
        if float(value) > 0.5:
            props["color"] = "white"
        return bar(ax, value, textprops=props, **kwargs)

    definitions = [
        ColumnDefinition(
            "Method",
            width=2.6,
            textprops={"ha": "left", "weight": "bold", "fontsize": 5.5},
        )
    ]
    for column in cfg["metrics"]:
        definitions.append(
            ColumnDefinition(
                column,
                title=TITLES.get(column, column),
                width=1,
                textprops={"ha": "center", "fontsize": 4.5, "bbox": {"boxstyle": "circle", "pad": 0.12}},
                cmap=column_color(column, shown[column]),
                group=metric_groups[column],
                formatter="{:.2f}",
            )
        )
    for index, column in enumerate(("Bio conservation", "Batch correction", "Total")):
        definitions.append(
            ColumnDefinition(
                column,
                title=TITLES.get(column, column),
                width=1.25,
                textprops={"ha": "center", "fontsize": 4.5},
                plot_fn=bar_text,
                plot_kw={
                    "cmap": mpl.cm.YlGnBu,
                    "plot_bg_bar": False,
                    "annotate": True,
                    "height": 0.9,
                    "formatter": "{:.2f}",
                    "textprops": {"fontsize": 4.5},
                },
                group="Aggregate score",
                border="left" if index == 0 else None,
            )
        )
    fig, ax = plt.subplots(figsize=(width * CM, height * CM))
    Table(
        shown,
        cell_kw={"linewidth": 0, "edgecolor": "k"},
        column_definitions=definitions,
        ax=ax,
        row_dividers=True,
        footer_divider=True,
        textprops={"fontsize": 5.0, "ha": "center"},
        row_divider_kw={"linewidth": 0.75, "linestyle": (0, (1, 5))},
        col_label_divider_kw={"linewidth": 0.75, "linestyle": "-"},
        column_border_kw={"linewidth": 0.75, "linestyle": "-"},
        footer_divider_kw={"linewidth": 0.75, "linestyle": "-"},
        index_col="Method",
    ).autoset_fontcolors(colnames=shown.columns)
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=cfg["figures"]["dpi"], bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print(f"wrote {path}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Plot the eight-metric scIB tables")
    parser.add_argument("--config", type=Path, default=HERE / "config.yaml")
    args = parser.parse_args()
    style()
    cfg = load_config(args.config)
    out = HERE / "results" / "figures"
    for cohort in ("healthy", "disease"):
        frame = pd.read_csv(HERE / "results" / "tables" / f"metrics_{cohort}.csv", index_col=0)
        scored = scored_table(cfg, frame)
        plot_table(cfg, scored, out / f"scores_{cohort}.png")
        print(cohort, scored.loc["LUNGVerse", ["Bio conservation", "Batch correction", "Total"]].round(3).to_dict())


if __name__ == "__main__":
    main()
