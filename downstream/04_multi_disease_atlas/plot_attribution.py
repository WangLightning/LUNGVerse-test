# -*- coding: utf-8 -*-
"""Gene-attribution boxplots for Fig. 5g and Supplementary Fig. S13.

Each input table has one attribution value per cell and gene. Public tables
keep the gene, symbol, and median only.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
import pandas as pd
import yaml

HERE = Path(__file__).resolve().parent
CM = 1 / 2.54
POS = "#f4c7c3"
NEG = "#c6dbef"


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


def style() -> None:
    mpl.rcParams.update({
        "font.family": "sans-serif",
        "font.sans-serif": ["Arial", "DejaVu Sans"],
        "font.size": 7,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "svg.fonttype": "none",
    })


def compartment_name(cfg: dict, slug: str) -> str:
    cluster = int(slug.rsplit("_C", 1)[1])
    names = {int(item["index"]): item["name"] for item in cfg["compartments"]}
    return names.get(cluster, slug)


def disease_name(slug: str) -> str:
    text = slug.rsplit("_C", 1)[0].replace("_", " ")
    if text == "COVID 19":
        return "COVID-19"
    return text


def ordered(frame: pd.DataFrame, top: int) -> pd.DataFrame:
    medians = frame.groupby(["gene", "symbol"], sort=False)["value"].median().reset_index(name="median")
    medians = medians.head(top) if len(medians) > top else medians
    positive = medians.loc[medians["median"] > 0].sort_values("median", ascending=False)
    negative = medians.loc[medians["median"] <= 0].sort_values("median", ascending=False)
    return pd.concat([positive, negative], ignore_index=True)


def plot_panel(frame: pd.DataFrame, title: str, path: Path, dpi: int) -> pd.DataFrame:
    summary = ordered(frame, top=frame["symbol"].nunique())
    series = []
    colors = []
    for row in summary.itertuples(index=False):
        values = frame.loc[frame["gene"].eq(row.gene), "value"].to_numpy(float)
        series.append(values)
        colors.append(POS if row.median > 0 else NEG)
    fig, ax = plt.subplots(figsize=(7.4 * CM, 4.6 * CM))
    boxes = ax.boxplot(
        series, vert=True, widths=0.55, whis=1.5, showfliers=False,
        patch_artist=True, medianprops={"color": "black", "lw": 0.8},
    )
    for patch, color in zip(boxes["boxes"], colors):
        patch.set_facecolor(color)
        patch.set_edgecolor("#333333")
        patch.set_linewidth(0.4)
    for element in ("whiskers", "caps"):
        for line in boxes[element]:
            line.set_color("#333333")
            line.set_linewidth(0.4)
    ax.set_xticks(range(1, len(summary) + 1))
    ax.set_xticklabels(summary["symbol"], rotation=40, ha="right", fontsize=6, fontstyle="italic")
    ax.set_ylabel("Attribution")
    ax.set_title(title, fontsize=7)
    ax.axhline(0, color="#bdbdbd", lw=0.4)
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=dpi, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print(f"wrote {path}")
    return summary[["gene", "symbol", "median"]]


def main() -> None:
    parser = argparse.ArgumentParser(description="Plot gene-attribution boxplots")
    parser.add_argument("--config", type=Path, default=HERE / "config.yaml")
    parser.add_argument("--root", type=Path, required=True)
    args = parser.parse_args()
    style()
    cfg = load_config(args.config)
    root = root_of(cfg, args.root)
    directory = root / cfg["attribution"]["directory"]
    main_panels = {item["slug"]: item["title"] for item in cfg["attribution"]["main"]}
    allowed = set(cfg["attribution"]["supplement_diseases"])
    figures = HERE / "results" / "figures"
    tables = HERE / "results" / "tables"
    dpi = cfg["figures"]["dpi"]
    written = []
    for path in sorted(directory.glob("*.csv")):
        slug = path.stem
        disease = disease_name(slug)
        if slug not in main_panels and disease not in allowed:
            continue
        frame = pd.read_csv(path, usecols=["gene", "symbol", "value"])
        if slug in main_panels:
            title = main_panels[slug]
            figure = figures / f"attribution_{slug}.png"
        else:
            title = f"{disease}, {compartment_name(cfg, slug)}"
            figure = figures / "supplement" / f"attribution_{slug}.png"
        summary = plot_panel(frame, title, figure, dpi)
        written.append(summary.assign(panel=slug, title=title))
    if not written:
        raise FileNotFoundError(f"no attribution tables in {directory}")
    pd.concat(written, ignore_index=True).to_csv(tables / "attribution_medians.csv", index=False)
    print(f"panels {len(written)}")


if __name__ == "__main__":
    main()
