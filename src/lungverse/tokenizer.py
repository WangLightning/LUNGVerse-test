"""Rank-value encoding of one cell and dynamic padding."""
from __future__ import annotations

import numpy as np
import torch
from scipy import sparse
from torch.utils.data import Dataset

SCALING_RANGE = 10000


class CellTokenDataset(Dataset):
    """Turn each cell into a descending rank-value token sequence."""

    def __init__(self, matrix, gene_ids: np.ndarray, norm_factors: np.ndarray, cls_token_id: int, max_length: int = 2048):
        self.X = matrix.tocsr() if sparse.issparse(matrix) else np.asarray(matrix)
        self.is_sparse = sparse.issparse(self.X)
        self.gene_ids = np.asarray(gene_ids)
        self.norm_factors = np.asarray(norm_factors, dtype=np.float64)
        self.cls_token_id = int(cls_token_id)
        self.max_length = int(max_length)
        n_cols = self.X.shape[1]
        if len(self.gene_ids) != n_cols or len(self.norm_factors) != n_cols:
            raise ValueError("Gene ids and normalization factors must match the matrix columns.")

    def __len__(self) -> int:
        return int(self.X.shape[0])

    def __getitem__(self, idx: int) -> dict:
        if self.is_sparse:
            row = self.X.getrow(idx).toarray().flatten()
        else:
            row = np.asarray(self.X[idx]).reshape(-1)
        size_count = row.sum()
        if size_count == 0:
            size_count = 1.0
        size_factor = SCALING_RANGE / size_count
        expression_num = row * size_factor
        expression_rank = expression_num / self.norm_factors
        nonzero_mask = expression_num > 0
        if not nonzero_mask.any():
            return {"input_ids": [self.cls_token_id]}
        nonzero_indices = np.where(nonzero_mask)[0]
        nonzero_ranks = expression_rank[nonzero_indices]
        sorted_order = np.argsort(-nonzero_ranks)
        sorted_gene_indices = nonzero_indices[sorted_order]
        sorted_token_ids = self.gene_ids[sorted_gene_indices].tolist()
        input_ids = [self.cls_token_id] + sorted_token_ids
        if len(input_ids) > self.max_length:
            input_ids = input_ids[: self.max_length]
        return {"input_ids": input_ids}


class InferenceCollator:
    """Pad a batch to the longest sequence and build an attention mask."""

    def __init__(self, pad_token_id: int = 0, max_length: int | None = None, dynamic_padding: bool = True):
        self.pad_token_id = pad_token_id
        self.max_length = max_length
        self.dynamic_padding = dynamic_padding

    def __call__(self, features: list[dict]) -> dict:
        input_ids = [f["input_ids"] for f in features]
        if self.dynamic_padding:
            max_len = max(len(ids) for ids in input_ids)
            if self.max_length is not None:
                max_len = min(max_len, self.max_length)
        else:
            max_len = self.max_length if self.max_length else max(len(ids) for ids in input_ids)
        padded = []
        masks = []
        for ids in input_ids:
            if len(ids) > max_len:
                ids = ids[:max_len]
                mask = [1] * max_len
            else:
                pad = max_len - len(ids)
                mask = [1] * len(ids) + [0] * pad
                ids = ids + [self.pad_token_id] * pad
            padded.append(ids)
            masks.append(mask)
        return {
            "input_ids": torch.tensor(padded, dtype=torch.long),
            "attention_mask": torch.tensor(masks, dtype=torch.long),
        }
