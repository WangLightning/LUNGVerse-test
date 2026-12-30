# -*- coding: utf-8 -*-
"""Draw the epithelial trajectory, state, and fate figures.

Reads stored coordinates and summary tables from root. Writes PNG figures and
small summary tables. Cell identifiers are not written into results/.
Diffusion pseudotime arrows are recomputed from the stored coordinates.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import yaml
from matplotlib.cm import ScalarMappable
from matplotlib.colors import Normalize
from matplotlib.patches import Patch, Wedge
from scipy.interpolate import griddata
from scipy.ndimage import binary_erosion, gaussian_filter
from scipy.spatial import cKDTree

HERE = Path(__file__).resolve().parent
CM = 1 / 2.54
DROP = {"cell_id", "obs_name", "barcode"}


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


def save_figure(fig, path: Path, dpi: int) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=dpi, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print(f"wrote {path}")


def save_table(frame: pd.DataFrame, path: Path) -> None:
    keep = [column for column in frame.columns if column.lower() not in DROP]
    path.parent.mkdir(parents=True, exist_ok=True)
    frame.loc[:, keep].to_csv(path, index=False)
    print(f"wrote {path}")


def bare(ax) -> None:
    ax.set_xticks([])
    ax.set_yticks([])
    for spine in ax.spines.values():
        spine.set_visible(False)
    ax.set_aspect("equal")


def scatter_frame(ax, frame: pd.DataFrame, size: float) -> None:
    ordered = frame.sort_values("draw_order") if "draw_order" in frame.columns else frame
    ax.scatter(ordered["x"], ordered["y"], c=ordered["color_hex"], s=size, linewidths=0, rasterized=True)
    bare(ax)


def categorical_legend(ax, frame: pd.DataFrame, ncol: int) -> None:
    colors = frame.groupby(frame["label"].astype(str), sort=False)["color_hex"].first()
    handles = [
        mpl.lines.Line2D(
            [0], [0], marker="o", color="none", markerfacecolor=color,
            markeredgecolor="none", markersize=4, label=name,
        )
        for name, color in colors.items()
    ]
    ax.legend(handles=handles, frameon=False, fontsize=5, loc="upper center",
              bbox_to_anchor=(0.5, -0.02), ncol=ncol)


def continuous_bar(fig, ax, values, cmap: str, vmin: float, vmax: float, ticks=None) -> None:
    mappable = ScalarMappable(norm=Normalize(vmin=vmin, vmax=vmax), cmap=cmap)
    cbar = fig.colorbar(mappable, ax=ax, fraction=0.046, pad=0.02)
    if ticks is not None:
        cbar.set_ticks(ticks)
    cbar.ax.tick_params(labelsize=6)


def trim_left_rim(u, v, n_cut: int):
    if n_cut <= 0:
        return u, v
    on = np.hypot(u, v) > 0
    for row in range(on.shape[0]):
        cols = np.flatnonzero(on[row])
        if cols.size == 0:
            continue
        cut = [int(cols[0])]
        for col in cols[1:]:
            col = int(col)
            if col == cut[-1] + 1 and len(cut) < n_cut:
                cut.append(col)
            else:
                break
        u[row, cut] = 0.0
        v[row, cut] = 0.0
    return u, v


def stream_field(coords, values, drop_mask=None, grid_n=40, smooth=1.2):
    """Gradient of a smoothed pseudotime surface on the stored UMAP."""
    x, y = coords[:, 0], coords[:, 1]
    pad_x = 0.04 * (x.max() - x.min() + 1e-6)
    pad_y = 0.04 * (y.max() - y.min() + 1e-6)
    xi = np.linspace(x.min() - pad_x, x.max() + pad_x, grid_n)
    yi = np.linspace(y.min() - pad_y, y.max() + pad_y, grid_n)
    gx, gy = np.meshgrid(xi, yi)
    finite = np.isfinite(values)
    grid = griddata(coords[finite], values[finite], (gx, gy), method="linear", fill_value=np.nan)
    fill = float(np.nanmean(values[finite])) if finite.any() else 0.0
    filled = gaussian_filter(np.where(np.isfinite(grid), grid, fill), sigma=smooth)
    v, u = np.gradient(filled, yi, xi)
    tree = cKDTree(coords[finite])
    dist, nn = tree.query(np.column_stack([gx.ravel(), gy.ravel()]))
    dist = dist.reshape(gx.shape)
    nn = nn.reshape(gx.shape)
    finite_grid = np.isfinite(grid)
    cutoff = float(np.percentile(dist[finite_grid], 85)) if finite_grid.any() else 0.0
    far = ~finite_grid | (dist > cutoff)
    if drop_mask is not None:
        far = far | np.asarray(drop_mask, dtype=bool)[finite][nn]
    keep = binary_erosion(~far, iterations=1)
    far = far | ~keep
    u = np.where(far, 0.0, u)
    v = np.where(far, 0.0, v)
    speed = np.hypot(u, v)
    positive = speed > 0
    tiny = np.nanpercentile(speed[positive], 10) if positive.any() else 0.0
    u = np.where(speed < tiny, 0.0, u)
    v = np.where(speed < tiny, 0.0, v)
    return xi, yi, *trim_left_rim(u, v, 3)


def separated_terminal(coords, labels, values) -> np.ndarray | None:
    """Mask the highest-pseudotime state when its center sits outside the rest."""
    labels = np.asarray(labels).astype(str)
    medians = pd.DataFrame({"label": labels, "value": values}).groupby("label")["value"].median()
    terminal = labels == str(medians.idxmax())
    if int(terminal.sum()) < 50 or int((~terminal).sum()) < 50:
        return None
    lo = np.quantile(coords[~terminal], 0.02, axis=0)
    hi = np.quantile(coords[~terminal], 0.98, axis=0)
    center = np.median(coords[terminal], axis=0)
    if np.all((center >= lo) & (center <= hi)):
        return None
    return terminal


def plot_umap(frame, path, dpi, title, size=0.35, legend_ncol=4, cmap=None, ticks=None) -> None:
    fig, ax = plt.subplots(figsize=(5.2 * CM, 5.0 * CM))
    scatter_frame(ax, frame, size)
    ax.set_title(title, fontsize=7, pad=2)
    numeric = pd.to_numeric(frame["label"], errors="coerce")
    if cmap is not None and numeric.notna().mean() > 0.9:
        continuous_bar(fig, ax, numeric, cmap, float(np.nanmin(numeric)), float(np.nanmax(numeric)), ticks)
    elif frame["label"].nunique() <= 12:
        categorical_legend(ax, frame, legend_ncol)
    save_figure(fig, path, dpi)


def plot_dpt(cfg, epi, figures, dpi) -> None:
    dpt = pd.read_csv(resolve_root(epi, "umap_dpt"))
    states = pd.read_csv(resolve_root(epi, "umap_states"), usecols=["cell_id", "label"])
    merged = dpt.merge(states, on="cell_id", suffixes=("", "_state"))
    coords = merged[["x", "y"]].to_numpy(dtype=np.float64)
    values = pd.to_numeric(merged["label"], errors="coerce").to_numpy(dtype=np.float64)
    drop = separated_terminal(coords, merged["label_state"], values)
    fig, ax = plt.subplots(figsize=(5.2 * CM, 5.0 * CM))
    ordered = np.argsort(np.nan_to_num(values, nan=np.nanmin(values)))
    ax.scatter(coords[ordered, 0], coords[ordered, 1], c=merged["color_hex"].to_numpy()[ordered],
               s=0.35, linewidths=0, rasterized=True)
    xi, yi, u, v = stream_field(coords, values, drop)
    ax.streamplot(xi, yi, u, v, color="0.15", density=1.4, linewidth=0.5, arrowsize=0.5,
                  arrowstyle="-|>", minlength=0.12, maxlength=4.0, zorder=3)
    bare(ax)
    ax.set_title("Pseudotime", fontsize=7, pad=2)
    continuous_bar(fig, ax, values, "viridis", 0.0, 1.0, [0, 0.5, 1])
    save_figure(fig, figures / "umap_epithelial_dpt.png", dpi)


def plot_curve(frame, path, dpi, xlabel, ylabel, rho_text=None) -> None:
    fig, ax = plt.subplots(figsize=(5.0 * CM, 3.6 * CM))
    fit = frame[frame["record_type"] == "fit"] if "record_type" in frame.columns else frame
    ax.fill_between(fit["x"], fit["lo"], fit["hi"], color="#fdae6b", alpha=0.35, linewidth=0)
    ax.plot(fit["x"], fit["median"], color="#d62728", lw=1.1)
    ax.set_xlabel(xlabel, fontsize=6)
    ax.set_ylabel(ylabel, fontsize=6)
    ax.tick_params(labelsize=6)
    if rho_text:
        ax.text(0.04, 0.92, rho_text, transform=ax.transAxes, fontsize=6, va="top")
    save_figure(fig, path, dpi)


def plot_comparators(frame, rho, path, dpi) -> None:
    names = list(dict.fromkeys(frame["panel"].astype(str)))
    rho_map = {}
    if rho is not None:
        rho_map = dict(zip(rho.iloc[:, 0].astype(str), rho["spearman_rho"]))
    ncol = 4
    nrow = int(np.ceil(len(names) / ncol))
    fig, axes = plt.subplots(nrow, ncol, figsize=(14.5 * CM, 3.2 * nrow * CM), sharex=True, sharey=True)
    for ax, name in zip(np.ravel(axes), names):
        part = frame[frame["panel"].astype(str) == name]
        fit = part[part["record_type"] == "fit"] if "record_type" in part.columns else part
        ax.fill_between(fit["x"], fit["lo"], fit["hi"], color="#fdae6b", alpha=0.35, linewidth=0)
        ax.plot(fit["x"], fit["median"], color="#d62728", lw=0.9)
        label = "CONCORD" if name == "Concord" else name
        value = rho_map.get(name)
        title = f"{label}  ρ={value:.2f}" if value is not None else label
        ax.set_title(title, fontsize=6, pad=1)
        ax.tick_params(labelsize=5)
    for ax in np.ravel(axes)[len(names):]:
        ax.set_axis_off()
    fig.supxlabel("Pseudotime", fontsize=7)
    fig.supylabel("Developmental stage (pcw)", fontsize=7)
    save_figure(fig, path, dpi)


def plot_heatmap(frame, path, dpi, cmap, vmin, vmax, cbar_label) -> None:
    rows = frame.sort_values(["order_row", "order_col"])
    row_index = rows["order_row"].to_numpy(dtype=int)
    col_index = rows["order_col"].to_numpy(dtype=int)
    matrix = np.full((int(row_index.max()) + 1, int(col_index.max()) + 1), np.nan)
    matrix[row_index, col_index] = rows["value"].to_numpy(dtype=float)
    row_names = rows.groupby("order_row", sort=True)["row_label"].first().astype(str).tolist()
    col_names = rows.groupby("order_col", sort=True)["col_label"].first().astype(str).tolist()
    fig_w = max(6.5, 0.18 * len(col_names) + 2.4)
    fig, ax = plt.subplots(figsize=(fig_w * CM, (0.38 * len(row_names) + 1.6) * CM))
    image = ax.imshow(matrix, aspect="auto", cmap=cmap, vmin=vmin, vmax=vmax, interpolation="nearest")
    ax.set_yticks(range(len(row_names)))
    ax.set_yticklabels(row_names, fontsize=6)
    if len(col_names) <= 12:
        ax.set_xticks(range(len(col_names)))
        ax.set_xticklabels(col_names, fontsize=6, rotation=90)
    else:
        ax.set_xticks([])
        ax.set_xlabel("Pseudotime", fontsize=6)
    cbar = fig.colorbar(image, ax=ax, fraction=0.03, pad=0.02)
    cbar.set_label(cbar_label, fontsize=6)
    cbar.ax.tick_params(labelsize=6)
    save_figure(fig, path, dpi)


def plot_composition(frame, path, dpi, colors: dict[str, str]) -> None:
    rows = list(dict.fromkeys(frame["row_label"].astype(str)))
    cols = list(dict.fromkeys(frame.sort_values("order_col")["col_label"].astype(str)))
    matrix = frame.pivot(index="row_label", columns="col_label", values="value").loc[rows, cols]
    fig, ax = plt.subplots(figsize=(8.2 * CM, 5.4 * CM))
    left = np.zeros(len(rows))
    y = np.arange(len(rows))
    for name in cols:
        width = matrix[name].to_numpy(dtype=float)
        ax.barh(y, width, left=left, color=colors.get(name, "#999999"), height=0.72, label=name)
        left = left + width
    ax.set_yticks(y)
    ax.set_yticklabels(rows, fontsize=6)
    ax.set_xlabel("Proportion", fontsize=6)
    ax.set_xlim(0, 1)
    ax.invert_yaxis()
    ax.legend(frameon=False, fontsize=5, loc="center left", bbox_to_anchor=(1.0, 0.5))
    save_figure(fig, path, dpi)


def plot_paga(frame, colors: dict[str, str], path, dpi) -> None:
    nodes = frame[frame["record_type"] == "node"].copy()
    edges = frame[frame["record_type"] == "edge"].copy()
    fig, ax = plt.subplots(figsize=(6.2 * CM, 5.6 * CM))
    for edge in edges.itertuples(index=False):
        ax.plot([edge.x, edge.x_end], [edge.y, edge.y_end], color="#333333",
                lw=0.6 + 3.5 * float(edge.weight), alpha=0.75, solid_capstyle="round", zorder=1)
    ax.scatter(nodes["x"], nodes["y"], s=180, c=nodes["cluster"].map(colors), zorder=2, linewidths=0)
    for node in nodes.itertuples(index=False):
        ax.text(node.x, node.y, str(node.cluster), ha="center", va="center", fontsize=5, color="white", zorder=3)
    bare(ax)
    ax.set_title("PAGA", fontsize=7, pad=2)
    save_figure(fig, path, dpi)


def plot_markers(frame, path, dpi) -> None:
    genes = list(dict.fromkeys(frame.sort_values("order_col")["gene"].astype(str)))
    states = list(dict.fromkeys(frame.sort_values("order_row")["row_label"].astype(str)))
    fig_w = max(8.0, 0.32 * len(genes) + 1.8)
    fig, ax = plt.subplots(figsize=(fig_w * CM, (0.42 * len(states) + 1.8) * CM))
    gene_x = {gene: index for index, gene in enumerate(genes)}
    state_y = {state: index for index, state in enumerate(states)}
    ax.scatter(
        frame["gene"].map(gene_x),
        frame["row_label"].map(state_y),
        s=frame["size"].clip(lower=4),
        c=frame["color_hex"],
        linewidths=0,
    )
    ax.set_xticks(range(len(genes)))
    ax.set_xticklabels(genes, rotation=90, fontsize=5)
    ax.set_yticks(range(len(states)))
    ax.set_yticklabels(states, fontsize=6)
    ax.set_xlim(-0.6, len(genes) - 0.4)
    ax.set_ylim(len(states) - 0.4, -0.6)
    for spine in ax.spines.values():
        spine.set_visible(False)
    ax.tick_params(length=0)
    save_figure(fig, path, dpi)


def plot_genes(frame, path, dpi) -> None:
    distal = frame[frame["side"] == "distal"].reset_index(drop=True)
    airway = frame[frame["side"] == "airway"].reset_index(drop=True)
    n = max(len(distal), len(airway))
    lim = float(max(distal["logFC"].abs().max(), airway["logFC"].abs().max()))
    fig, ax = plt.subplots(figsize=(7.4 * CM, 4.8 * CM))
    ax.axvline(0, color="#888888", lw=0.45)
    for index, row in distal.iterrows():
        y = n - 1 - index
        width = abs(float(row.logFC))
        ax.barh(y, -width, height=0.72, color="#2166ac")
        ax.text(-lim * 1.12, y, row.gene, ha="right", va="center", fontsize=6, clip_on=False)
    for index, row in airway.iterrows():
        y = n - 1 - index
        width = abs(float(row.logFC))
        ax.barh(y, width, height=0.72, color="#b2182b")
        ax.text(lim * 1.12, y, row.gene, ha="left", va="center", fontsize=6, clip_on=False)
    ax.set_xlim(-lim * 1.85, lim * 1.85)
    ax.set_yticks([])
    ticks = [tick for tick in (-0.4, -0.2, 0.0, 0.2, 0.4) if abs(tick) <= lim * 1.05 + 1e-6]
    ax.set_xticks(ticks)
    ax.set_xticklabels([f"{abs(tick):.1f}" for tick in ticks])
    ax.set_xlabel("Absolute limma coefficient", fontsize=6)
    ax.text(0.02, 1.02, "Distal", transform=ax.transAxes, fontsize=6, fontweight="bold", ha="left")
    ax.text(0.98, 1.02, "Airway", transform=ax.transAxes, fontsize=6, fontweight="bold", ha="right")
    save_figure(fig, path, dpi)


def plot_fate(cfg, frame, path, dpi) -> None:
    colors = {item["id"]: item["color"] for item in cfg["states"]}
    fate_color = {item["id"]: colors[item["state"]] for item in cfg["fates"]}
    cells = frame[frame["record_type"] == "cell"].copy()
    means = frame[frame["record_type"] == "mean"].copy()
    edges = frame[frame["record_type"] == "edge"].copy()
    order = np.random.default_rng(0).permutation(len(cells))
    drawn = cells.iloc[order]
    fig, ax = plt.subplots(figsize=(6.4 * CM, 6.2 * CM))
    ax.scatter(drawn["umap1"], drawn["umap2"], c=drawn["cluster"].astype(str).map(colors),
               s=0.15, linewidths=0, rasterized=True)
    centers = cells.groupby(cells["cluster"].astype(str))[["umap1", "umap2"]].median()
    for edge in edges.itertuples(index=False):
        a, b = str(edge.cluster_a), str(edge.cluster_b)
        ax.plot(
            [centers.loc[a, "umap1"], centers.loc[b, "umap1"]],
            [centers.loc[a, "umap2"], centers.loc[b, "umap2"]],
            color="#333333", lw=0.6 + 3.5 * float(edge.paga_connectivity),
            alpha=0.75, solid_capstyle="round", zorder=3,
        )
    span = float(cells["umap1"].max() - cells["umap1"].min())
    sizes = cells["cluster"].astype(str).value_counts()
    fate_ids = [item["id"] for item in cfg["fates"]]
    for cluster, center in centers.iterrows():
        probs = means.loc[means["cluster"].astype(str) == cluster, fate_ids]
        if probs.empty:
            continue
        values = probs.iloc[0].to_numpy(dtype=float)
        values = values / values.sum()
        radius = span * (0.02 + 0.016 * np.sqrt(sizes[cluster] / sizes.max()))
        start = 0.0
        for fate_id, value in zip(fate_ids, values):
            end = start + 360.0 * float(value)
            ax.add_patch(Wedge(
                (center.umap1, center.umap2), radius, start, end,
                facecolor=fate_color[fate_id], edgecolor="white", linewidth=0.2, zorder=4,
            ))
            start = end
    bare(ax)
    handles = [Patch(facecolor=fate_color[item["id"]], edgecolor="none", label=item["label"]) for item in cfg["fates"]]
    ax.legend(handles=handles, frameon=False, fontsize=5, loc="upper center",
              bbox_to_anchor=(0.5, -0.02), ncol=2, title="Terminal fate", title_fontsize=6)
    save_figure(fig, path, dpi)


def plot_programs(frame, path, dpi) -> None:
    panels = list(dict.fromkeys(frame["panel"].astype(str)))
    ncol, nrow = 5, 2
    fig, axes = plt.subplots(nrow, ncol, figsize=(16.0 * CM, 7.2 * CM))
    for ax, name in zip(np.ravel(axes), panels):
        part = frame[frame["panel"].astype(str) == name]
        scatter_frame(ax, part, 0.12)
        ax.set_title(name, fontsize=6, pad=1)
    for ax in np.ravel(axes)[len(panels):]:
        ax.set_axis_off()
    save_figure(fig, path, dpi)


# Filled in main so the helpers above can stay free of the config object.
def resolve_root(epi, key):
    raise RuntimeError("resolve_root is bound in main")


def main() -> None:
    global resolve_root
    parser = argparse.ArgumentParser(description="Plot epithelial pseudotime, states, and fate figures")
    parser.add_argument("--config", type=Path, default=HERE / "config.yaml")
    parser.add_argument("--root", type=Path, required=True, help="Absolute data root. Overrides config root.")
    args = parser.parse_args()
    style()
    cfg = load_config(args.config)
    root = root_of(cfg, args.root)
    epi = cfg["epithelium"]

    def resolve_root(section, key):
        return resolve(root, section[key])

    figures = HERE / "results" / "figures"
    tables = HERE / "results" / "tables"
    dpi = int(cfg["figures"]["dpi"])
    scatter = int(cfg["figures"]["scatter_dpi"])
    state_colors = {item["id"]: item["color"] for item in cfg["states"]}

    pcw = pd.read_csv(resolve_root(epi, "umap_pcw"))
    plot_umap(pcw, figures / "umap_epithelial_pcw.png", scatter, "Developmental stage (pcw)",
              cmap="viridis", ticks=[4, 8, 12, 16, 20])
    plot_dpt(cfg, epi, figures, scatter)

    curve = pd.read_csv(resolve_root(epi, "dpt_vs_pcw"))
    plot_curve(
        curve, figures / "dpt_vs_pcw.png", dpi,
        "Pseudotime", "Developmental stage (pcw)",
        rf"$\rho$ = {cfg['spearman_label']}",
    )
    save_table(curve.rename(columns={"x": "pseudotime"}), tables / "dpt_vs_pcw.csv")

    programs = pd.read_csv(resolve_root(epi, "programs_pseudotime"))
    plot_heatmap(programs, figures / "programs_pseudotime.png", dpi, "RdYlBu_r", -2, 2, "Row z-score")
    save_table(programs, tables / "programs_pseudotime.csv")

    states = pd.read_csv(resolve_root(epi, "umap_states"))
    plot_umap(states, figures / "umap_epithelial_states.png", scatter, "Epithelial states", legend_ncol=4)

    bias = pd.read_csv(resolve_root(epi, "umap_bias"))
    plot_umap(bias, figures / "umap_fate_bias.png", scatter, "Cell fate in C2", cmap="RdBu_r", ticks=[-1, 0, 1])

    genes = pd.read_csv(resolve_root(epi, "genes"))
    plot_genes(genes, figures / "fate_genes.png", dpi)
    save_table(genes, tables / "fate_genes.csv")

    comparators = pd.read_csv(resolve_root(epi, "dpt_comparators"))
    rho = pd.read_csv(resolve_root(epi, "dpt_rho"))
    rho = rho.copy()
    rho.iloc[:, 0] = rho.iloc[:, 0].replace({"Concord": "CONCORD"})
    renamed = comparators.copy()
    renamed["panel"] = renamed["panel"].replace({"Concord": "CONCORD"})
    plot_comparators(renamed, rho, figures / "dpt_vs_pcw_comparators.png", dpi)
    save_table(
        renamed.rename(columns={"x": "pseudotime"}).drop(
            columns=[c for c in renamed.columns if c.lower() in DROP], errors="ignore",
        ),
        tables / "dpt_vs_pcw_comparators.csv",
    )
    save_table(rho, tables / "dpt_comparator_rho.csv")

    program_umap = pd.read_csv(resolve_root(epi, "umap_programs"))
    plot_programs(program_umap, figures / "umap_programs.png", scatter)

    cyto = pd.read_csv(resolve_root(epi, "umap_cytotrace2"))
    plot_umap(cyto, figures / "umap_cytotrace2.png", scatter, "CytoTRACE2", cmap="viridis")
    cyto_curve = pd.read_csv(resolve_root(epi, "cytotrace2_vs_dpt"))
    plot_curve(cyto_curve, figures / "cytotrace2_vs_dpt.png", dpi, "Pseudotime", "CytoTRACE2")
    save_table(cyto_curve.rename(columns={"x": "pseudotime"}), tables / "cytotrace2_vs_dpt.csv")

    composition = pd.read_csv(resolve_root(epi, "composition"))
    plot_composition(composition, figures / "cluster_composition.png", dpi, cfg["dataset_colors"])
    save_table(composition, tables / "cluster_composition.csv")

    paga = pd.read_csv(resolve_root(epi, "paga"))
    plot_paga(paga, state_colors, figures / "cluster_paga.png", dpi)
    paga_out = paga.copy()
    paga_out = paga_out.drop(columns=[c for c in ("x", "y", "x_end", "y_end") if c in paga_out.columns])
    save_table(paga_out, tables / "cluster_paga.csv")

    markers = pd.read_csv(resolve_root(epi, "markers"))
    plot_markers(markers, figures / "marker_dotplot.png", dpi)
    save_table(markers.drop(columns=["color_hex"], errors="ignore"), tables / "marker_dotplot.csv")

    state_programs = pd.read_csv(resolve_root(epi, "state_programs"))
    plot_heatmap(state_programs, figures / "cluster_programs.png", dpi, "RdYlBu_r", -2, 2, "State z-score")
    save_table(state_programs, tables / "cluster_programs.csv")

    fate = pd.read_csv(resolve_root(epi, "fate"))
    plot_fate(cfg, fate, figures / "fate_probabilities.png", scatter)
    means = fate.loc[fate["record_type"] == "mean", ["cluster", "distal", "secretory", "ciliated", "NE"]]
    save_table(means, tables / "fate_probabilities.csv")


if __name__ == "__main__":
    main()
