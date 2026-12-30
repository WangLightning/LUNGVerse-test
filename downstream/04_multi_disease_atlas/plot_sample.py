# -*- coding: utf-8 -*-
"""Sample atlas figures: UMAP, radial trees, disease tree, separation, and S12.

Sample identifiers are never drawn. Coordinate columns stay under root.
The scIB total is 0.6 * bio + 0.4 * batch, shown to two decimals.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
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


def root_of(cfg: dict, override: Path | None) -> Path:
    """Require an absolute --root. config does not store a filesystem path."""
    del cfg
    if override is None:
        raise ValueError("--root is required")
    root = Path(override)
    if not root.is_absolute():
        raise ValueError(f"root must be absolute, got {root}")
    return root


def resolve(root: Path, path: str) -> Path:
    candidate = Path(path)
    return candidate if candidate.is_absolute() else root / candidate


def style() -> None:
    mpl.rcParams.update({
        "font.family": "sans-serif",
        "font.sans-serif": ["Arial", "DejaVu Sans"],
        "font.size": 7,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "svg.fonttype": "none",
    })


def save(fig, path: Path, dpi: int) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=dpi, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print(f"wrote {path}")


def color_handles(labels: pd.Series, colors: pd.Series):
    pairs = pd.DataFrame({"label": labels, "color": colors}).drop_duplicates("label")
    return [
        plt.Line2D([0], [0], marker="o", color="none", markerfacecolor=row.color,
                   markeredgecolor="none", markersize=4, label=row.label)
        for row in pairs.itertuples(index=False)
    ]


def plot_sample_umap(frame: pd.DataFrame, path: Path, dpi: int) -> None:
    fig, ax = plt.subplots(figsize=(7.2 * CM, 6.4 * CM))
    drawn = frame.sort_values("draw_order") if "draw_order" in frame.columns else frame
    ax.scatter(drawn["x"], drawn["y"], c=drawn["color_hex"], s=8, linewidths=0)
    ax.set_xticks([])
    ax.set_yticks([])
    ax.set_aspect("equal")
    for spine in ax.spines.values():
        spine.set_visible(False)
    fig.legend(handles=color_handles(frame["label"], frame["color_hex"]), loc="center left",
               bbox_to_anchor=(0.98, 0.5), frameon=False, fontsize=5.5)
    save(fig, path, dpi)


def plot_radial(frame: pd.DataFrame, path: Path, dpi: int) -> None:
    nodes = frame.loc[frame["record_type"].eq("node")].copy()
    nodes["node_id"] = nodes["node_id"].astype(float)
    lookup = nodes.set_index("node_id")
    edges = frame.loc[frame["record_type"].eq("edge")]
    fig, ax = plt.subplots(figsize=(7.4 * CM, 7.4 * CM))
    for row in edges.itertuples(index=False):
        a = lookup.loc[float(row.source)]
        b = lookup.loc[float(row.target)]
        ax.plot(
            [a.radius * np.cos(a.angle), b.radius * np.cos(b.angle)],
            [a.radius * np.sin(a.angle), b.radius * np.sin(b.angle)],
            color="#bdbdbd", lw=0.25, solid_capstyle="round",
        )
    leaves = nodes.loc[np.isclose(nodes["radius"], nodes["radius"].max())]
    ax.scatter(
        leaves["radius"] * np.cos(leaves["angle"]),
        leaves["radius"] * np.sin(leaves["angle"]),
        c=leaves["color_hex"], s=1.6, linewidths=0,
    )
    ax.set_aspect("equal")
    ax.axis("off")
    fig.legend(
        handles=color_handles(leaves["color_label"], leaves["color_hex"]),
        loc="lower center", frameon=False, ncol=3, fontsize=5.5, bbox_to_anchor=(0.5, -0.02),
    )
    save(fig, path, dpi)


def plot_disease_tree(frame: pd.DataFrame, order: list[str], path: Path, table_path: Path, dpi: int) -> None:
    segments = frame.loc[frame["record_type"].eq("segment")]
    leaves = frame.loc[frame["record_type"].eq("leaf")].copy()
    missing = [name for name in order if name not in set(leaves["label"])]
    if missing or len(order) != len(leaves):
        raise ValueError(f"disease tree leaves do not match the configured order: {missing}")
    tips = segments.loc[np.isclose(segments["x"], 0)].drop_duplicates("y").sort_values("y", ascending=False)
    if len(tips) != len(order):
        raise ValueError(f"expected {len(order)} leaf tips, found {len(tips)}")
    palette = {
        "COVID-19": "#1f77b4", "Adjacent": "#bcbd22", "Healthy": "#2ca02c",
        "Cancer": "#d62728", "ILD": "#ff7f0e", "COPD": "#9467bd",
        "TB": "#17becf", "LAM": "#8c564b", "Cystic fibrosis": "#e377c2",
    }
    groups = leaves.set_index("label")["group"]
    fig, ax = plt.subplots(figsize=(11.2 * CM, 8.2 * CM))
    for _, block in segments.groupby("segment_id"):
        ordered = block.sort_values("point")
        ax.plot(ordered["x"], ordered["y"], color="#4d4d4d", lw=0.6)
    for y, name in zip(tips["y"], order):
        ax.text(
            -0.012, y, name, ha="right", va="center", fontsize=5.5,
            color=palette.get(str(groups.loc[name]), "#333333"), clip_on=False,
        )
    ax.set_xlim(-0.02, float(segments["x"].max()) * 1.04)
    ax.axis("off")
    public = pd.DataFrame({"label": order, "group": [groups.loc[name] for name in order]})
    public.to_csv(table_path, index=False)
    save(fig, path, dpi)
    print(f"wrote {table_path}")


def plot_separation(frame: pd.DataFrame, path: Path, table_path: Path, dpi: int) -> None:
    rows = frame.sort_values("order_row")["row_label"].drop_duplicates().tolist()
    cols = frame.sort_values("order_col")["col_label"].drop_duplicates().tolist()
    row_pos = {name: i for i, name in enumerate(rows)}
    col_pos = {name: i for i, name in enumerate(cols)}
    size = 18 + 70 * frame["size_value"] / frame["size_value"].max()
    fig, ax = plt.subplots(figsize=(8.6 * CM, 7.2 * CM))
    points = ax.scatter(
        frame["col_label"].map(col_pos), frame["row_label"].map(row_pos),
        s=size, c=frame["color_value"], cmap="Reds", linewidths=0,
    )
    ax.set_xticks(range(len(cols)))
    ax.set_xticklabels(cols, rotation=40, ha="right", fontsize=5.5)
    ax.set_yticks(range(len(rows)))
    ax.set_yticklabels(rows, fontsize=5.5)
    ax.set_xlim(-0.6, len(cols) - 0.4)
    ax.set_ylim(len(rows) - 0.4, -0.6)
    colorbar = fig.colorbar(points, ax=ax, fraction=0.04, pad=0.02)
    colorbar.set_label("-log10 q", fontsize=6)
    colorbar.ax.tick_params(labelsize=5)
    public = frame[["row_label", "col_label", "value", "q"]].rename(
        columns={"row_label": "compartment", "col_label": "disease", "value": "separation"}
    )
    public.to_csv(table_path, index=False)
    save(fig, path, dpi)
    print(f"wrote {table_path}")


def scored_table(cfg: dict, frame: pd.DataFrame) -> pd.DataFrame:
    labels = {item["id"]: item["label"] for item in cfg["representations"]}
    wide = frame.pivot(index="method", columns="metric", values="value")
    missing = [key for key in labels if key not in wide.index]
    if missing:
        raise KeyError(f"metrics table is missing {missing}")
    use = wide.loc[list(labels), cfg["metrics"]].astype(float).copy()
    use["Bio conservation"] = use[cfg["bio_metrics"]].mean(axis=1)
    use["Batch correction"] = use[cfg["batch_metrics"]].mean(axis=1)
    use["Total"] = cfg["bio_weight"] * use["Bio conservation"] + cfg["batch_weight"] * use["Batch correction"]
    use.index = [labels[key] for key in use.index]
    return use.sort_values("Total", ascending=False)


def plot_scores(cfg: dict, scored: pd.DataFrame, path: Path) -> None:
    width, height = cfg["figures"]["table_cm"]
    shown = scored.copy()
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

    definitions = [ColumnDefinition("Method", width=2.8, textprops={"ha": "left", "weight": "bold", "fontsize": 5.5})]
    groups = {column: "Bio conservation" for column in cfg["bio_metrics"]}
    groups.update({column: "Batch correction" for column in cfg["batch_metrics"]})
    for column in cfg["metrics"]:
        definitions.append(ColumnDefinition(
            column, title=TITLES.get(column, column), width=1,
            textprops={"ha": "center", "fontsize": 4.5, "bbox": {"boxstyle": "circle", "pad": 0.12}},
            cmap=column_color(column, shown[column]), group=groups[column], formatter="{:.2f}",
        ))
    for index, column in enumerate(("Bio conservation", "Batch correction", "Total")):
        definitions.append(ColumnDefinition(
            column, title=TITLES.get(column, column), width=1.2,
            textprops={"ha": "center", "fontsize": 4.5}, plot_fn=bar_text,
            plot_kw={
                "cmap": mpl.cm.YlGnBu, "plot_bg_bar": False, "annotate": True, "height": 0.9,
                "formatter": "{:.2f}", "textprops": {"fontsize": 4.5},
            },
            group="Aggregate score", border="left" if index == 0 else None,
        ))
    fig, ax = plt.subplots(figsize=(width * CM, height * CM))
    Table(
        shown, cell_kw={"linewidth": 0, "edgecolor": "k"}, column_definitions=definitions, ax=ax,
        row_dividers=True, footer_divider=True, textprops={"fontsize": 5.0, "ha": "center"},
        row_divider_kw={"linewidth": 0.75, "linestyle": (0, (1, 5))},
        col_label_divider_kw={"linewidth": 0.75, "linestyle": "-"},
        column_border_kw={"linewidth": 0.75, "linestyle": "-"},
        footer_divider_kw={"linewidth": 0.75, "linestyle": "-"},
        index_col="Method",
    ).autoset_fontcolors(colnames=shown.columns)
    save(fig, path, cfg["figures"]["dpi"])


def plot_accuracy(frame: pd.DataFrame, path: Path, dpi: int) -> None:
    tasks = frame["task_label"].drop_duplicates().tolist()
    methods = frame["method_label"].drop_duplicates().tolist()
    fig, axes = plt.subplots(1, len(tasks), figsize=(12.5 * CM, 4.6 * CM), sharey=False)
    if len(tasks) == 1:
        axes = [axes]
    colors = ["#E31A1C", "#FC9272", "#FB6A4A", "#BDBDBD", "#737373"]
    for ax, task in zip(axes, tasks):
        block = frame.loc[frame["task_label"].eq(task)].set_index("method_label").loc[methods]
        ax.bar(range(len(methods)), block["balanced_accuracy"], color=colors[:len(methods)], width=0.72)
        ax.axhline(float(block["baseline"].iloc[0]), color="#666666", lw=0.6, ls="--")
        ax.set_xticks(range(len(methods)))
        ax.set_xticklabels(methods, rotation=40, ha="right", fontsize=5)
        ax.set_title(task, fontsize=6)
        ax.set_ylim(0, 1)
        ax.tick_params(labelsize=5)
    axes[0].set_ylabel("Balanced accuracy")
    save(fig, path, dpi)


DISEASE_COLOR = {
    "Healthy": "#2ca02c", "Cancer": "#d62728", "Adjacent": "#bcbd22", "ILD": "#ff7f0e",
    "COVID-19": "#1f77b4", "COPD": "#9467bd", "LAM": "#8c564b", "TB": "#17becf",
    "Cystic fibrosis": "#e377c2",
}


def plot_representations(frame: pd.DataFrame, path: Path, cfg: dict) -> None:
    labels = [item["label"] for item in cfg["representations"]]
    colors = frame["disease_group"].map(DISEASE_COLOR).fillna("#333333")
    fig, axes = plt.subplots(1, len(labels), figsize=(16.2 * CM, 4.2 * CM))
    for ax, label in zip(axes, labels):
        block = frame.loc[frame["method_label"].eq(label)]
        ax.scatter(block["umap1"], block["umap2"], c=colors.loc[block.index], s=3, linewidths=0)
        ax.set_title(label, fontsize=6)
        ax.set_xticks([])
        ax.set_yticks([])
        ax.set_aspect("equal")
        for spine in ax.spines.values():
            spine.set_visible(False)
    handles = color_handles(pd.Series(list(DISEASE_COLOR)), pd.Series(list(DISEASE_COLOR.values())))
    fig.legend(handles=handles, loc="lower center", frameon=False, ncol=5, fontsize=5, bbox_to_anchor=(0.5, -0.08))
    fig.tight_layout(rect=(0, 0.08, 1, 1))
    save(fig, path, cfg["figures"]["scatter_dpi"])


def main() -> None:
    parser = argparse.ArgumentParser(description="Plot the sample atlas")
    parser.add_argument("--config", type=Path, default=HERE / "config.yaml")
    parser.add_argument("--root", type=Path, required=True)
    args = parser.parse_args()
    style()
    cfg = load_config(args.config)
    root = root_of(cfg, args.root)
    figures = HERE / "results" / "figures"
    tables = HERE / "results" / "tables"
    tables.mkdir(parents=True, exist_ok=True)
    dpi = cfg["figures"]["dpi"]
    plot_sample_umap(
        pd.read_csv(resolve(root, cfg["sample"]["umap"]), usecols=["x", "y", "label", "color_hex", "draw_order"]),
        figures / "umap_disease_samples.png", dpi,
    )
    for key, name in (
        ("tree_group", "tree_group.png"),
        ("tree_disease", "tree_disease.png"),
        ("tree_dataset", "tree_dataset.png"),
    ):
        plot_radial(pd.read_csv(resolve(root, cfg["sample"][key])), figures / name, dpi)
    plot_disease_tree(
        pd.read_csv(resolve(root, cfg["sample"]["disease_tree"])),
        cfg["disease_tree_top_to_bottom"],
        figures / "disease_tree.png", tables / "disease_tree.csv", dpi,
    )
    plot_separation(
        pd.read_csv(resolve(root, cfg["sample"]["separation"])),
        figures / "separation.png", tables / "separation.csv", dpi,
    )
    metrics = pd.read_csv(resolve(root, cfg["sample"]["metrics"]))
    scored = scored_table(cfg, metrics)
    scored.index.name = "method"
    scored.to_csv(tables / "metrics_sample.csv")
    plot_scores(cfg, scored, figures / "scores_sample.png")
    print(scored.loc["LUNGVerse sample atlas", ["Bio conservation", "Batch correction", "Total"]].round(3).to_dict())
    accuracy = pd.read_csv(resolve(root, cfg["sample"]["accuracy"]))
    accuracy[["task_label", "method_label", "k", "balanced_accuracy", "n_donors", "baseline"]].to_csv(
        tables / "accuracy.csv", index=False
    )
    plot_accuracy(accuracy, figures / "accuracy.png", dpi)
    reps = pd.read_csv(resolve(root, cfg["sample"]["representations"]))
    plot_representations(reps, figures / "umap_representations.png", cfg)


if __name__ == "__main__":
    main()
