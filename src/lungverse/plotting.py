"""Neighbors, UMAP, and a simple UMAP plot."""
from __future__ import annotations

from pathlib import Path


def _scanpy():
    try:
        import scanpy as sc
    except ImportError as exc:
        raise ImportError("Install the package dependencies: pip install -e .") from exc
    return sc


def prepare_scanpy_umap() -> None:
    """Keep neighbor graphs usable with current SciPy and UMAP."""
    import numpy as np
    import scipy.sparse as sp
    import umap.umap_ as umap_mod

    if not hasattr(sp.csr_array, "getnnz"):
        def getnnz(self, axis=None):
            backed = sp.csr_matrix((self.data, self.indices, self.indptr), shape=self.shape)
            return backed.getnnz(axis=axis)

        sp.csr_array.getnnz = getnnz

    if getattr(umap_mod.fuzzy_simplicial_set, "_lungverse_contiguous", False):
        return
    original = umap_mod.fuzzy_simplicial_set

    def fuzzy_simplicial_set(*args, **kwargs):
        if kwargs.get("knn_dists") is not None:
            kwargs["knn_dists"] = np.ascontiguousarray(kwargs["knn_dists"], dtype=np.float32)
        if kwargs.get("knn_indices") is not None:
            kwargs["knn_indices"] = np.ascontiguousarray(kwargs["knn_indices"])
        return original(*args, **kwargs)

    fuzzy_simplicial_set._lungverse_contiguous = True
    umap_mod.fuzzy_simplicial_set = fuzzy_simplicial_set


def neighbors_umap(adata, use_rep: str = "X_lungverse", n_neighbors: int = 15, random_state: int = 0) -> None:
    sc = _scanpy()
    prepare_scanpy_umap()
    sc.pp.neighbors(adata, use_rep=use_rep, n_neighbors=n_neighbors, random_state=random_state)
    sc.tl.umap(adata, random_state=random_state)


def plot_umap(adata, color=None, show: bool = True, save: str | Path | None = None, title=None):
    import matplotlib.pyplot as plt

    sc = _scanpy()
    fig = sc.pl.umap(adata, color=color, show=False, return_fig=True, title=title)
    if save is not None:
        path = Path(save)
        path.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(path, dpi=200, bbox_inches="tight")
    if show:
        plt.show()
        plt.close(fig)
        return None
    return fig
