"""Contextual gene embeddings from the final encoder layer, before the cell projection."""
from __future__ import annotations

import hashlib
import json
import os
import warnings
from pathlib import Path

import h5py
import numpy as np
import torch

from lungverse.inference import _norm_factors, _subset
from lungverse.preprocess import LUNGVerseWarning, resolve_genes
from lungverse.tokenizer import CellTokenDataset, InferenceCollator

LAYER = "last"


class IncompleteAssetError(RuntimeError):
    """Raised when an asset manifest is not marked complete."""


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


class GeneEmbeddingStore:
    """Reader for a gene-embedding asset (manifest.json + shards/part-XXXXXX.h5)."""

    def __init__(self, asset_dir: Path, manifest: dict, layer: str, verify: str):
        self.asset_dir = Path(asset_dir)
        self.manifest = manifest
        self.layer = layer
        self.verify = verify
        self._verified = False
        if verify == "full":
            self.verify_shards()

    @classmethod
    def open(
        cls,
        asset_dir: Path | str,
        *,
        require_complete: bool = True,
        allow_incomplete: bool = False,
        layer: str | None = None,
        verify: str = "full",
    ) -> "GeneEmbeddingStore":
        asset_dir = Path(asset_dir)
        manifest_path = asset_dir / "manifest.json"
        if not manifest_path.is_file():
            raise FileNotFoundError(manifest_path)
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        status = manifest.get("status")
        if require_complete and status != "complete" and not allow_incomplete:
            raise IncompleteAssetError(
                f"Asset status is {status}. Pass allow_incomplete=True to read it anyway."
            )
        names = [item["name"] for item in manifest["layers"]]
        chosen = layer or names[0]
        if chosen not in names:
            raise KeyError(f"Layer {chosen!r} is not in the asset. Available layers: {names}.")
        if verify not in {"full", "lazy", "none"}:
            raise ValueError("verify must be 'full', 'lazy', or 'none'.")
        return cls(asset_dir, manifest, chosen, verify)

    def verify_shards(self) -> None:
        for shard in self.manifest.get("shards", []):
            path = self.asset_dir / shard["path"]
            digest = _sha256_file(path)
            if digest != shard["sha256"]:
                raise RuntimeError(f"Shard SHA256 mismatch: {path}.")
        self._verified = True

    def _open_shard(self, shard: dict):
        if self.verify == "lazy" and not self._verified:
            path = self.asset_dir / shard["path"]
            digest = _sha256_file(path)
            if digest != shard["sha256"]:
                raise RuntimeError(f"Shard SHA256 mismatch: {path}.")
        return h5py.File(self.asset_dir / shard["path"], "r")

    def iter_shards(self, dtype: str = "float32"):
        for shard in self.manifest["shards"]:
            with self._open_shard(shard) as handle:
                values = np.asarray(handle["values"][self.layer][:])
                if dtype:
                    values = values.astype(dtype, copy=False)
                yield (
                    np.asarray(handle["cell_rows"][:], dtype=np.uint64),
                    np.asarray(handle["indptr"][:], dtype=np.uint64),
                    np.asarray(handle["gene_ids"][:], dtype=np.uint32),
                    np.asarray(handle["positions"][:], dtype=np.uint16),
                    values,
                )

    def get_cells(self, cell_rows, genes=None):
        wanted = [int(row) for row in np.asarray(cell_rows).tolist()]
        order = {row: index for index, row in enumerate(wanted)}
        found: dict[int, tuple] = {}
        gene_set = None if genes is None else {int(gene) for gene in genes}
        for shard in self.manifest["shards"]:
            if shard["cell_row_end"] <= min(order) or shard["cell_row_start"] > max(order):
                continue
            with self._open_shard(shard) as handle:
                rows = np.asarray(handle["cell_rows"][:])
                indptr = np.asarray(handle["indptr"][:])
                for local, row in enumerate(rows.tolist()):
                    row = int(row)
                    if row not in order:
                        continue
                    start, stop = int(indptr[local]), int(indptr[local + 1])
                    gene_ids = np.asarray(handle["gene_ids"][start:stop], dtype=np.uint32)
                    positions = np.asarray(handle["positions"][start:stop], dtype=np.uint16)
                    values = np.asarray(handle["values"][self.layer][start:stop], dtype=np.float32)
                    if gene_set is not None:
                        keep = np.isin(gene_ids, list(gene_set))
                        gene_ids, positions, values = gene_ids[keep], positions[keep], values[keep]
                    found[row] = (gene_ids, positions, values)
        missing = [row for row in wanted if row not in found]
        if missing:
            raise KeyError(f"Asset is missing cell_row values: {missing[:10]}.")
        return [found[row] for row in wanted]

    def dense(self, cell_rows, gene_ids, dup_policy: str = "error"):
        if dup_policy not in {"error", "first"}:
            raise ValueError("dup_policy must be 'error' or 'first'.")
        gene_ids = [int(gene) for gene in gene_ids]
        columns = {gene: index for index, gene in enumerate(gene_ids)}
        cells = self.get_cells(cell_rows, genes=gene_ids)
        hidden = int(self.manifest["hidden_size"])
        out = np.full((len(cells), len(gene_ids), hidden), np.nan, dtype=np.float32)
        mask = np.zeros((len(cells), len(gene_ids)), dtype=bool)
        for row_index, (tokens, _positions, values) in enumerate(cells):
            for token_index, gene in enumerate(tokens.tolist()):
                column = columns.get(int(gene))
                if column is None:
                    continue
                if mask[row_index, column]:
                    if dup_policy == "error":
                        raise RuntimeError(f"Cell {cell_rows[row_index]} repeats gene {gene}.")
                    continue
                out[row_index, column] = values[token_index]
                mask[row_index, column] = True
        return out, mask


def _extraction_id(config_path: Path | None, storage_dtype: str, rows: np.ndarray, encoder) -> str:
    if config_path is not None and Path(config_path).is_file():
        config_hash = _sha256_file(Path(config_path))
    else:
        names = ",".join(sorted(encoder.state_dict().keys()))
        config_hash = _sha256_bytes(names.encode())
    parts = config_hash + storage_dtype + _sha256_bytes(np.asarray(rows, dtype=np.int64).tobytes())
    return _sha256_bytes(parts.encode())


def _forward_hidden(encoder, input_ids: torch.Tensor, attention_mask: torch.Tensor) -> torch.Tensor:
    outputs = encoder.bert(input_ids=input_ids, attention_mask=attention_mask, return_dict=True)
    return outputs.last_hidden_state


def embed_genes(
    encoder,
    vocab,
    adata,
    out_dir,
    *,
    gene_col=None,
    layer=None,
    convert_symbols="auto",
    rows=None,
    batch_size=8,
    shard_cells=2000,
    storage_dtype="float16",
    device="cpu",
    num_workers=0,
    verbose=True,
    config_path=None,
) -> GeneEmbeddingStore:
    """Write contextual gene embeddings for ``rows`` (default: every cell).

    Tokens use the same rank-value encoding as cell embeddings. Values are the
    final encoder states of gene tokens, before the cell projection and without
    L2 normalization. ``out_dir`` must not already contain files.
    """
    if storage_dtype not in {"float16", "float32"}:
        raise ValueError("storage_dtype must be 'float16' or 'float32'.")
    out_dir = Path(out_dir)
    if out_dir.exists():
        if not out_dir.is_dir() or any(out_dir.iterdir()):
            raise FileExistsError(f"Output directory is not empty: {out_dir}.")
    else:
        out_dir.mkdir(parents=True)
    shard_dir = out_dir / "shards"
    shard_dir.mkdir()

    token_ids, _report = resolve_genes(
        adata, vocab, gene_col=gene_col, layer=layer, convert_symbols=convert_symbols
    )
    valid = np.asarray(token_ids) >= 0
    if rows is None:
        rows = np.arange(adata.n_obs, dtype=np.int64)
    else:
        rows = np.asarray(rows, dtype=np.int64)
        if len(np.unique(rows)) != len(rows):
            raise ValueError("Rows must be unique.")
    n_cells = int(len(rows))
    max_length = int(encoder.config.max_position_embeddings)
    cls_id = int(vocab.cls_id)
    hidden = int(encoder.config.hidden_size)
    forbidden = {0, 1, cls_id}

    torch.backends.cudnn.benchmark = False
    encoder.to(device)
    encoder.eval()
    gene_ids_valid = np.asarray(token_ids)[valid]
    norm_factors = _norm_factors(gene_ids_valid, vocab)

    shard_records = []
    requested_batch = int(batch_size)
    for shard_index, start in enumerate(range(0, n_cells, int(shard_cells))):
        stop = min(start + int(shard_cells), n_cells)
        chunk_rows = rows[start:stop]
        matrix = _subset(adata[chunk_rows], slice(0, len(chunk_rows)), valid, layer)
        dataset = CellTokenDataset(
            matrix, gene_ids_valid, norm_factors, cls_id, max_length=10**9
        )
        collator = InferenceCollator(pad_token_id=0, max_length=max_length, dynamic_padding=True)
        sequences = [dataset[i]["input_ids"] for i in range(len(dataset))]
        packed_genes = []
        packed_pos = []
        packed_vals = []
        bs = int(batch_size)
        cursor = 0
        while cursor < len(sequences):
            take = sequences[cursor : cursor + bs]
            model_features = [{"input_ids": ids[:max_length]} for ids in take]
            batch = collator(model_features)
            input_ids = batch["input_ids"].to(device)
            attention_mask = batch["attention_mask"].to(device)
            try:
                with torch.inference_mode():
                    hidden_state = _forward_hidden(encoder, input_ids, attention_mask).float().cpu()
            except torch.cuda.OutOfMemoryError:
                torch.cuda.empty_cache()
                if bs == 1:
                    raise
                bs = max(1, bs // 2)
                warnings.warn(
                    f"CUDA out of memory. Retrying this chunk with batch_size={bs}.",
                    LUNGVerseWarning,
                )
                continue
            mask_np = batch["attention_mask"].numpy()
            ids_np = batch["input_ids"].numpy()
            for local, full_ids in enumerate(take):
                if not full_ids or int(full_ids[0]) != cls_id:
                    raise RuntimeError(f"Cell {start + cursor + local} does not start with the CLS token.")
                length = int(mask_np[local].sum())
                if length <= 1:
                    genes = np.zeros(0, dtype=np.uint32)
                    positions = np.zeros(0, dtype=np.uint16)
                    values = np.zeros((0, hidden), dtype=np.float32)
                else:
                    genes = ids_np[local, 1:length].astype(np.uint32, copy=False)
                    positions = np.arange(1, genes.size + 1, dtype=np.uint16)
                    values = hidden_state[local, 1:length].numpy()
                if genes.size and np.isin(genes, list(forbidden)).any():
                    raise RuntimeError("A gene token is PAD, MASK, or CLS.")
                packed_genes.append(genes)
                packed_pos.append(positions)
                packed_vals.append(values)
            cursor += len(take)
            if verbose:
                print(f"Gene embedding shard {shard_index}: cells {cursor}/{len(sequences)}.", flush=True)

        cell_rows = np.arange(start, stop, dtype=np.uint64)
        indptr = np.zeros(len(cell_rows) + 1, dtype=np.uint64)
        for i, genes in enumerate(packed_genes):
            indptr[i + 1] = indptr[i] + genes.size
        gene_ids = np.concatenate(packed_genes) if packed_genes else np.zeros(0, dtype=np.uint32)
        positions = np.concatenate(packed_pos) if packed_pos else np.zeros(0, dtype=np.uint16)
        if packed_vals and int(indptr[-1]) > 0:
            values = np.concatenate(packed_vals).astype(np.float32, copy=False)
        else:
            values = np.zeros((0, hidden), dtype=np.float32)
        if storage_dtype == "float16":
            limit = float(np.finfo(np.float16).max)
            if values.size and float(np.max(np.abs(values))) > limit:
                raise OverflowError("Float16 overflow. Use storage_dtype='float32'.")
            stored = values.astype(np.float16)
        else:
            stored = values
        partial = shard_dir / f"part-{shard_index:06d}.h5.partial"
        final = shard_dir / f"part-{shard_index:06d}.h5"
        with h5py.File(partial, "w") as handle:
            handle.create_dataset("cell_rows", data=cell_rows)
            handle.create_dataset("indptr", data=indptr)
            handle.create_dataset("gene_ids", data=gene_ids)
            handle.create_dataset("positions", data=positions)
            group = handle.create_group("values")
            group.create_dataset(LAYER, data=stored)
        os.replace(partial, final)
        shard_records.append(
            {
                "path": f"shards/{final.name}",
                "file": final.name,
                "sha256": _sha256_file(final),
                "n_tokens": int(indptr[-1]),
                "cell_row_start": int(cell_rows[0]),
                "cell_row_end": int(cell_rows[-1]) + 1,
            }
        )
        batch_size = bs

    if int(batch_size) < requested_batch:
        warnings.warn(
            f"Finished with batch_size={int(batch_size)} (requested {requested_batch}) after CUDA out-of-memory retries.",
            LUNGVerseWarning,
        )

    import pandas as pd

    pd.DataFrame(
        {
            "cell_row": np.arange(n_cells, dtype=np.int64),
            "source_row_idx": rows.astype(np.int64),
            "obs_name": np.asarray(adata.obs_names[rows]).astype(str),
        }
    ).to_csv(out_dir / "cells_row_idx.csv", index=False)

    manifest = {
        "status": "complete",
        "hidden_size": hidden,
        "layers": [{"name": LAYER}],
        "n_cells": n_cells,
        "max_length": max_length,
        "storage_dtype": storage_dtype,
        "extraction_id": _extraction_id(config_path, storage_dtype, rows, encoder),
        "shards": shard_records,
    }
    tmp = out_dir / "manifest.json.tmp"
    tmp.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    os.replace(tmp, out_dir / "manifest.json")
    return GeneEmbeddingStore.open(out_dir, layer=LAYER, verify="lazy")
