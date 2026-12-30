# -*- coding: utf-8 -*-
"""Draw the three C2 module networks and their GO enrichment bars.

Edge layout is read from root and is not written into results/.
Enrichment tables are small summaries and are written under results/tables/.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
import pandas as pd
import yaml
from matplotlib.lines import Line2D

HERE = Path(__file__).resolve().parent
CM = 1 / 2.54
PALE = "#D6E6F2"
NODE = "#D6EAF8"
DARK = "#1B4F72"


def load_config(path: Path) -> dict:
    with path.open(encoding="utf-8") as handle:
        return yaml.safe_load(handle)


def resolve(root: Path, path: str) -> Path:
    candidate = Path(path)
    return candidate if candidate.is_absolute() else root / candidate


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


def draw_side(ax, title: str, part: pd.DataFrame) -> None:
    edges = part[part["row_type"] == "edge"]
    nodes = part[part["row_type"] == "node"]
    for layer, color, width in (("pale", PALE, 0.7), ("bold", DARK, 2.0)):
        chosen = edges[edges["edge_layer"] == layer]
        for edge in chosen.itertuples(index=False):
            ax.plot([edge.x_a, edge.x_b], [edge.y_a, edge.y_b], color=color, lw=width,
                    solid_capstyle="round", zorder=1)
    ordinary = nodes[nodes["labeled"].fillna(0).astype(float) < 0.5]
    labeled = nodes[nodes["labeled"].fillna(0).astype(float) >= 0.5]
    if len(ordinary):
        ax.scatter(ordinary["x"], ordinary["y"], s=8, c=NODE, linewidths=0, zorder=2)
    if len(labeled):
        ax.scatter(labeled["x"], labeled["y"], s=18, c=DARK, linewidths=0, zorder=3)
        for node in labeled.itertuples(index=False):
            ax.text(node.x, node.y, str(node.symbol), fontsize=5, ha="center", va="bottom", zorder=4)
    ax.set_title(title, fontsize=7, pad=2)
    ax.set_xticks([])
    ax.set_yticks([])
    for spine in ax.spines.values():
        spine.set_visible(False)
    ax.set_aspect("equal")


def plot_module(frame: pd.DataFrame, label: str, path: Path, dpi: int) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(13.2 * CM, 6.8 * CM))
    draw_side(axes[0], f"{label}  Distal-biased", frame[frame["side"] == "Distal-biased"])
    draw_side(axes[1], f"{label}  Airway-biased", frame[frame["side"] == "Airway-biased"])
    fig.legend(handles=[
        Line2D([0], [0], color=PALE, lw=1.4, label="Module link"),
        Line2D([0], [0], color=DARK, lw=2.4, label="Stronger in this bias"),
    ], frameon=False, loc="lower center", ncol=2, bbox_to_anchor=(0.5, -0.02))
    fig.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=dpi, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print(f"wrote {path}")


def plot_enrichment(frame: pd.DataFrame, path: Path, dpi: int) -> None:
    scored = frame.dropna(subset=["neg_log10_q"]).sort_values("neg_log10_q", ascending=True)
    fig, ax = plt.subplots(figsize=(7.2 * CM, 5.2 * CM))
    y = range(len(scored))
    ax.barh(list(y), scored["neg_log10_q"], color=DARK, height=0.62)
    ax.set_yticks(list(y))
    ax.set_yticklabels(scored["term_clean"].astype(str), fontsize=6)
    ax.set_xlabel(r"Significance ($-\log_{10} q$)", fontsize=6)
    ax.tick_params(axis="x", labelsize=6)
    ax.set_xlim(0, max(float(scored["neg_log10_q"].max()) * 1.08, 4.4))
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=dpi, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print(f"wrote {path}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Plot C2 module networks and GO enrichment")
    parser.add_argument("--config", type=Path, default=HERE / "config.yaml")
    parser.add_argument("--root", type=Path, required=True, help="Absolute data root. Overrides config root.")
    args = parser.parse_args()
    style()
    cfg = load_config(args.config)
    root = root_of(cfg, args.root)
    figures = HERE / "results" / "figures"
    tables = HERE / "results" / "tables"
    dpi = int(cfg["figures"]["dpi"])
    edges_dir = resolve(root, cfg["network"]["edges"])
    enrichment_dir = resolve(root, cfg["network"]["enrichment"])
    for item in cfg["modules"]:
        module_id = item["id"]
        label = item["label"]
        edges = pd.read_csv(edges_dir / f"{module_id}.csv")
        enrichment = pd.read_csv(enrichment_dir / f"{module_id}_enrichment.csv")
        plot_module(edges, label, figures / f"network_{label}.png", dpi)
        plot_enrichment(enrichment, figures / f"enrichment_{label}.png", dpi)
        keep = [column for column in enrichment.columns if column != "genes"]
        tables.mkdir(parents=True, exist_ok=True)
        enrichment.loc[:, keep].to_csv(tables / f"enrichment_{label}.csv", index=False)
        print(f"wrote {tables / f'enrichment_{label}.csv'}")


if __name__ == "__main__":
    main()
