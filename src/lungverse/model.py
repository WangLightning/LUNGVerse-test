"""High-level interface: check, embed, and UMAP."""
from __future__ import annotations

import warnings
from pathlib import Path

import numpy as np

from lungverse._version import __version__
from lungverse.inference import embed_matrix
from lungverse.modeling import LUNGVerseEncoder
from lungverse.preprocess import InputReport, LUNGVerseWarning, resolve_genes
from lungverse.vocab import GeneVocab


def _probe_device(device: str) -> tuple[str, str | None]:
    """Return (device_to_use, warning_message_or_None)."""
    import torch

    if not str(device).startswith("cuda"):
        return device, None
    if not torch.cuda.is_available():
        return "cpu", "CUDA is not available; using CPU."
    try:
        probe = torch.ones((8, 8), device=device)
        (probe @ probe).sum().item()
    except Exception as exc:  # RuntimeError for unsupported architecture or driver
        return "cpu", (
            f"CUDA device '{device}' failed a matrix-multiply check "
            f"(torch {torch.__version__}, CUDA build {torch.version.cuda}): {type(exc).__name__}. "
            "Using CPU. Install a PyTorch build that matches your driver; see README."
        )
    return device, None


class LUNGVerse:
    """Released cell-embedding model."""

    def __init__(self, weights_dir: str | Path, encoder: LUNGVerseEncoder, vocab: GeneVocab, device: str, batch_size: int = 32):
        self.weights_dir = Path(weights_dir)
        self.encoder = encoder
        self.vocab = vocab
        self.device = device
        self.batch_size = int(batch_size)

    @classmethod
    def from_pretrained(cls, weights_dir: str | Path, device: str | None = None, batch_size: int = 32) -> "LUNGVerse":
        weights_dir = Path(weights_dir)
        import torch

        if device is None:
            device = "cuda" if torch.cuda.is_available() else "cpu"
        device, message = _probe_device(device)
        if message:
            warnings.warn(message, LUNGVerseWarning)
        vocab = GeneVocab.from_dir(weights_dir / "vocab")
        encoder = LUNGVerseEncoder.from_pretrained(weights_dir, device=device)
        return cls(weights_dir, encoder, vocab, device, batch_size)

    def check(self, adata, gene_col: str | None = None, layer: str | None = None, convert_symbols="auto") -> InputReport:
        _token_ids, report = resolve_genes(
            adata, self.vocab, gene_col=gene_col, layer=layer, convert_symbols=convert_symbols
        )
        print(report)
        return report

    def embed(
        self,
        adata,
        gene_col: str | None = None,
        layer: str | None = None,
        convert_symbols="auto",
        batch_size: int | None = None,
        key_added: str = "X_lungverse",
        use_amp: bool = False,
        chunk_size: int | None = 200_000,
        num_workers: int = 4,
    ) -> np.ndarray:
        token_ids, report = resolve_genes(
            adata, self.vocab, gene_col=gene_col, layer=layer, convert_symbols=convert_symbols
        )
        print(report)
        requested = self.batch_size if batch_size is None else int(batch_size)
        embeddings = embed_matrix(
            adata,
            token_ids,
            self.encoder,
            self.vocab,
            layer=layer,
            batch_size=requested,
            chunk_size=chunk_size,
            num_workers=num_workers,
            use_amp=use_amp,
            device=self.device,
        )
        used = int(getattr(embed_matrix, "last_batch_size", requested))
        if not bool(getattr(adata, "isbacked", False)):
            adata.obsm[key_added] = embeddings
            adata.uns["lungverse"] = {
                "version": __version__,
                "weights": self.weights_dir.name,
                "n_genes_used": int(report.n_in_vocab),
                "mode": report.mode,
                "batch_size_used": used,
            }
        return embeddings

    def umap(self, adata, use_rep: str = "X_lungverse", color=None, n_neighbors: int = 15, random_state: int = 0, show: bool = True, save=None):
        from lungverse.plotting import neighbors_umap, plot_umap

        neighbors_umap(adata, use_rep=use_rep, n_neighbors=n_neighbors, random_state=random_state)
        return plot_umap(adata, color=color, show=show, save=save)

    def embed_genes(
        self,
        adata,
        out_dir,
        *,
        gene_col=None,
        layer=None,
        convert_symbols="auto",
        rows=None,
        batch_size=None,
        shard_cells=2000,
        storage_dtype="float16",
        num_workers=0,
    ):
        from lungverse.gene_embedding import embed_genes

        return embed_genes(
            self.encoder,
            self.vocab,
            adata,
            out_dir,
            gene_col=gene_col,
            layer=layer,
            convert_symbols=convert_symbols,
            rows=rows,
            batch_size=min(self.batch_size, 8) if batch_size is None else batch_size,
            shard_cells=shard_cells,
            storage_dtype=storage_dtype,
            device=self.device,
            num_workers=num_workers,
            config_path=self.weights_dir / "config.json",
        )
