# -*- coding: utf-8 -*-
"""Cell-atlas UMAPs for Fig. 5b, the cell half of Fig. 5c, and S11a.

Coordinates are read from root and are not written into results/.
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


def paint(frame: pd.DataFrame) -> pd.DataFrame:
    if "draw_order" in frame.columns:
        return frame.sort_values("draw_order")
    return frame


def scatter(ax, frame: pd.DataFrame, size: float) -> None:
    drawn = paint(frame)
    ax.scatter(
        drawn["x"], drawn["y"], c=drawn["color_hex"], s=size,
        linewidths=0, rasterized=True,
    )
    ax.set_xticks([])
    ax.set_yticks([])
    ax.set_aspect("equal")
    for spine in ax.spines.values():
        spine.set_visible(False)


def legend(fig, frame: pd.DataFrame, order: list[str] | None, ncol: int) -> None:
    colors = frame.groupby("label", sort=False)["color_hex"].first().to_dict()
    names = order if order else list(dict.fromkeys(frame["label"]))
    names = [name for name in names if name in colors]
    extra = [name for name in colors if name not in names]
    handles = [
        plt.Line2D([0], [0], marker="o", color="none", markerfacecolor=colors[name],
                   markeredgecolor="none", markersize=4, label=name)
        for name in names + extra
    ]
    fig.legend(
        handles=handles, loc="lower center", frameon=False, ncol=ncol,
        fontsize=5.5, bbox_to_anchor=(0.5, -0.02),
    )


def one_panel(frame, path, cfg, order, ncol, title: str | None = None) -> None:
    fig, ax = plt.subplots(figsize=(8.2 * CM, 8.6 * CM))
    scatter(ax, frame, cfg["figures"]["point_size"])
    if title:
        ax.set_title(title, fontsize=7)
    legend(fig, frame, order, ncol)
    fig.tight_layout(rect=(0, 0.08, 1, 1))
    save(fig, path, cfg["figures"]["scatter_dpi"])


def main() -> None:
    parser = argparse.ArgumentParser(description="Plot the cell atlas UMAPs")
    parser.add_argument("--config", type=Path, default=HERE / "config.yaml")
    parser.add_argument("--root", type=Path, required=True)
    args = parser.parse_args()
    style()
    cfg = load_config(args.config)
    root = root_of(cfg, args.root)
    out = HERE / "results" / "figures"
    compartments = [item["name"] for item in cfg["compartments"]]
    one_panel(
        pd.read_csv(resolve(root, cfg["cell"]["compartments"]), usecols=["x", "y", "label", "color_hex", "draw_order"]),
        out / "umap_compartments.png", cfg, compartments, 2,
    )
    one_panel(
        pd.read_csv(resolve(root, cfg["cell"]["disease"]), usecols=["x", "y", "label", "color_hex", "draw_order"]),
        out / "umap_disease_cells.png", cfg, None, 3,
    )
    one_panel(
        pd.read_csv(resolve(root, cfg["cell"]["celltype"]), usecols=["x", "y", "label", "color_hex", "draw_order"]),
        out / "umap_celltype.png", cfg, None, 2,
    )
    one_panel(
        pd.read_csv(resolve(root, cfg["cell"]["dataset"]), usecols=["x", "y", "label", "color_hex", "draw_order"]),
        out / "umap_dataset.png", cfg, None, 3,
    )


if __name__ == "__main__":
    main()
