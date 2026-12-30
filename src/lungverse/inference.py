"""Chunked cell embedding inference."""
from __future__ import annotations

import warnings
from contextlib import nullcontext

import numpy as np
import torch
from scipy import sparse
from torch.utils.data import DataLoader

from lungverse.modeling import LUNGVerseEncoder
from lungverse.preprocess import LUNGVerseWarning
from lungverse.tokenizer import CellTokenDataset, InferenceCollator
from lungverse.vocab import GeneVocab


def _subset(adata, row_slice: slice, col_mask: np.ndarray, layer: str | None):
    is_backed = bool(getattr(adata, "isbacked", False))
    is_view = bool(getattr(adata, "is_view", False))
    if is_backed and is_view:
        base = adata.to_memory()
        chunk = base[row_slice, col_mask].copy()
        del base
    elif is_backed:
        chunk = adata[row_slice, col_mask].to_memory()
    else:
        chunk = adata[row_slice, col_mask].copy()
    matrix = chunk.X if layer is None else chunk.layers[layer]
    if sparse.issparse(matrix):
        matrix = matrix.tocsr()
    else:
        matrix = np.asarray(matrix)
    return matrix


def _norm_factors(token_ids: np.ndarray, vocab: GeneVocab) -> np.ndarray:
    reverse = {int(idx): name for name, idx in vocab.token_dict.items()}
    factors = np.empty(len(token_ids), dtype=np.float64)
    for i, token_id in enumerate(token_ids):
        gene_id = reverse.get(int(token_id), "")
        factors[i] = float(vocab.median_dict.get(gene_id, 1.0))
    return factors


def _run_chunk(matrix, gene_ids, norm_factors, cls_id, model: LUNGVerseEncoder, batch_size: int, max_length: int, device: str, use_amp: bool, num_workers: int, desc: str):
    dataset = CellTokenDataset(matrix, gene_ids, norm_factors, cls_id, max_length=max_length)
    collator = InferenceCollator(pad_token_id=0, max_length=max_length, dynamic_padding=True)
    requested = int(batch_size)
    batch_size = requested
    while True:
        loader = DataLoader(
            dataset,
            batch_size=batch_size,
            collate_fn=collator,
            num_workers=num_workers,
            shuffle=False,
            drop_last=False,
            pin_memory=str(device).startswith("cuda"),
        )
        outputs = []
        try:
            amp = torch.amp.autocast("cuda", enabled=True) if use_amp and str(device).startswith("cuda") else nullcontext()
            with torch.inference_mode(), amp:
                try:
                    total = len(loader)
                except TypeError:
                    total = None
                step = max(1, total // 8) if total else 0
                for index, batch in enumerate(loader, start=1):
                    embeddings = model.encode(batch["input_ids"].to(device), batch["attention_mask"].to(device))
                    outputs.append(embeddings.cpu())
                    if total and (index == 1 or index == total or index % step == 0):
                        print(f"{desc}: {index}/{total}", flush=True)
            break
        except torch.cuda.OutOfMemoryError:
            del outputs
            torch.cuda.empty_cache()
            if batch_size == 1:
                raise
            batch_size = max(1, batch_size // 2)
            warnings.warn(
                f"CUDA out of memory. Retrying this chunk with batch_size={batch_size}.",
                LUNGVerseWarning,
            )
    if batch_size < requested:
        warnings.warn(
            f"Finished with batch_size={batch_size} (requested {requested}) after CUDA out-of-memory retries.",
            LUNGVerseWarning,
        )
    if not outputs:
        return torch.empty((0, model.hidden_size), dtype=torch.float32), batch_size
    return torch.cat(outputs, dim=0), batch_size


def embed_matrix(
    adata,
    token_ids: np.ndarray,
    model: LUNGVerseEncoder,
    vocab: GeneVocab,
    layer: str | None = None,
    batch_size: int = 32,
    max_length: int = 2048,
    chunk_size: int | None = 200_000,
    num_workers: int = 4,
    use_amp: bool = False,
    device: str = "cuda",
) -> np.ndarray:
    token_ids = np.asarray(token_ids)
    valid = token_ids >= 0
    if int(valid.sum()) == 0:
        raise ValueError("No genes found in vocabulary.")
    gene_ids = token_ids[valid]
    norm_factors = _norm_factors(gene_ids, vocab)
    n_obs = int(adata.n_obs)
    if chunk_size is None or chunk_size <= 0 or chunk_size >= n_obs:
        chunk_size = n_obs
    hidden = int(model.hidden_size)
    embeddings = np.empty((n_obs, hidden), dtype=np.float32)
    n_chunks = max(1, (n_obs + chunk_size - 1) // chunk_size)
    requested = int(batch_size)
    current = requested
    for chunk_idx, start in enumerate(range(0, n_obs, chunk_size)):
        stop = min(start + chunk_size, n_obs)
        matrix = _subset(adata, slice(start, stop), valid, layer)
        chunk, current = _run_chunk(
            matrix,
            gene_ids,
            norm_factors,
            vocab.cls_id,
            model,
            batch_size,
            max_length,
            device,
            use_amp,
            num_workers,
            desc=f"Chunk {chunk_idx + 1}/{n_chunks}",
        )
        batch_size = current
        if chunk.shape[0] != stop - start:
            raise RuntimeError(f"Chunk rows {chunk.shape[0]} != {stop - start}.")
        embeddings[start:stop] = chunk.numpy()
        del matrix, chunk
    if embeddings.shape != (n_obs, hidden):
        raise RuntimeError(f"Embedding shape {embeddings.shape} != {(n_obs, hidden)}.")
    embed_matrix.last_batch_size = int(current)
    return embeddings
