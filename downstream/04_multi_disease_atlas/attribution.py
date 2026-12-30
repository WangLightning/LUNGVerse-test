# -*- coding: utf-8 -*-
"""Disease-versus-healthy similarity and integrated gradients.

Equation 9 is the mean Gaussian-kernel similarity to disease donors minus the
mean similarity to healthy donors. Integrated gradients attribute that score
to input gene tokens. Defaults used by the published run are steps=16,
40 cells per donor, and seed 42. sigma is an argument. The weight directory
is required and has no default path.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F


def l2(matrix: np.ndarray) -> np.ndarray:
    matrix = np.asarray(matrix, dtype=np.float32)
    norm = np.linalg.norm(matrix, axis=1, keepdims=True)
    np.maximum(norm, 1e-8, out=norm)
    return matrix / norm


def donor_mean_kernel(query: torch.Tensor, ref: torch.Tensor, donor: torch.Tensor, sigma: float, n_donors: int) -> torch.Tensor:
    """Mean kernel from each query row to each donor, then the mean over donors."""
    counts = torch.bincount(donor, minlength=n_donors).to(query.dtype).clamp(min=1)
    parts = []
    for start in range(0, query.shape[0], 4096):
        block = query[start : start + 4096]
        acc = torch.zeros(block.shape[0], n_donors, device=block.device, dtype=block.dtype)
        for ref_start in range(0, ref.shape[0], 32768):
            ref_stop = min(ref_start + 32768, ref.shape[0])
            gram = block @ ref[ref_start:ref_stop].T
            kernel = torch.exp((gram - 1.0) / (sigma * sigma))
            acc.index_add_(1, donor[ref_start:ref_stop], kernel)
        parts.append((acc / counts).mean(dim=1))
    return torch.cat(parts) if parts else query.new_zeros(0)


def disease_score(frame: pd.DataFrame, disease: str) -> float:
    """Equation 9 from one similarity per donor."""
    required = {"group", "similarity"}
    missing = required - set(frame.columns)
    if missing:
        raise KeyError(f"similarity table is missing {sorted(missing)}")
    disease_rows = frame.loc[frame["group"].astype(str).eq(disease), "similarity"]
    healthy_rows = frame.loc[frame["group"].astype(str).eq("Healthy"), "similarity"]
    if disease_rows.empty or healthy_rows.empty:
        raise ValueError(f"need both {disease} and Healthy donors")
    return float(disease_rows.mean() - healthy_rows.mean())


def load_model(weights_dir: str | Path, device: str = "cpu"):
    """Load the encoder. weights_dir is required."""
    from lungverse.modeling import LUNGVerseEncoder

    if weights_dir is None or str(weights_dir) == "":
        raise ValueError("weights_dir is required")
    model = LUNGVerseEncoder.from_pretrained(weights_dir, device=device)
    model.eval()
    for param in model.parameters():
        param.requires_grad_(False)
    return model


def encode_embeds(model, inputs_embeds, attention_mask):
    outputs = model.bert(inputs_embeds=inputs_embeds, attention_mask=attention_mask, output_attentions=False)
    hidden = model.cell_cls(outputs[0])[:, 0, :]
    tau = torch.tensor(model.tau, device=hidden.device, dtype=hidden.dtype)
    return F.normalize(hidden, p=2, dim=-1) / torch.sqrt(tau)


def witness_packed(embedding, disease_ref, disease_donor, n_disease, healthy_ref, healthy_donor, n_healthy, sigma: float):
    embedding = F.normalize(embedding, p=2, dim=-1)
    disease = donor_mean_kernel(embedding, disease_ref, disease_donor, sigma, n_disease)
    healthy = donor_mean_kernel(embedding, healthy_ref, healthy_donor, sigma, n_healthy)
    return disease - healthy


def integrated_gradients(model, input_ids, attention_mask, refs, sigma: float, steps: int = 16):
    """Attribute equation 9 to token embeddings. steps defaults to 16."""
    word = model.bert.embeddings.word_embeddings
    inputs = word(input_ids).detach()
    baseline_ids = torch.full_like(input_ids, int(model.config.pad_token_id))
    baseline_ids[:, 0] = input_ids[:, 0]
    baseline = word(baseline_ids).detach()
    total = torch.zeros_like(inputs)
    for step in range(1, steps + 1):
        alpha = float(step) / steps
        point = (baseline + alpha * (inputs - baseline)).detach().requires_grad_(True)
        hidden = encode_embeds(model, point, attention_mask)
        score = witness_packed(hidden, *refs, sigma).sum()
        grad, = torch.autograd.grad(score, point)
        total += grad.detach()
    attr = (inputs - baseline) * (total / steps)
    with torch.no_grad():
        f_x = witness_packed(encode_embeds(model, inputs, attention_mask), *refs, sigma)
        f_base = witness_packed(encode_embeds(model, baseline, attention_mask), *refs, sigma)
    return attr, f_x, f_base


def pad_batch(sequences: list[list[int]], pad_id: int):
    width = max(len(seq) for seq in sequences)
    ids = np.full((len(sequences), width), pad_id, dtype=np.int64)
    mask = np.zeros((len(sequences), width), dtype=np.int64)
    for i, seq in enumerate(sequences):
        ids[i, : len(seq)] = seq
        mask[i, : len(seq)] = 1
    return ids, mask


def pack_refs(embedding, frame: pd.DataFrame, group: str, device: str):
    rows = frame["cell"].to_numpy(dtype=np.int64)
    order = np.argsort(rows)
    gathered = np.asarray(embedding[rows[order]], dtype=np.float32)
    undo = np.empty(order.size, dtype=np.int64)
    undo[order] = np.arange(order.size)
    vec = l2(gathered[undo])
    disease = frame["disease"].to_numpy()
    donor = frame["donor"].to_numpy()

    def side(mask):
        names = pd.unique(donor[mask])
        code = {name: i for i, name in enumerate(names)}
        ref = torch.tensor(vec[mask], device=device)
        codes = torch.tensor([code[name] for name in donor[mask]], device=device, dtype=torch.long)
        return ref, codes, int(len(names))

    disease_mask = disease == group
    healthy_mask = disease == "Healthy"
    return (*side(disease_mask), *side(healthy_mask))
