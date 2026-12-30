"""Input checks for raw-count matrices and gene identifiers."""
from __future__ import annotations

import re
import warnings
from dataclasses import dataclass, field

import numpy as np
import pandas as pd
from scipy import sparse

from lungverse.vocab import GeneVocab

_ENSG = re.compile(r"^(ENSG\d{11})(\.\d+)?$")
_LOW_COVERAGE = 5000


class LUNGVerseWarning(UserWarning):
    """Non-fatal input or runtime warning."""


@dataclass
class InputReport:
    mode: str
    n_genes_input: int
    n_missing_id: int
    n_version_stripped: int
    n_converted: int
    n_unmatched: int
    n_ambiguous: int
    n_duplicates: int
    n_in_vocab: int
    vocab_size: int
    counts_ok: bool
    n_zero_cells_sampled: int
    warnings: list[str] = field(default_factory=list)
    examples: dict = field(default_factory=dict)

    def __str__(self) -> str:
        rows = [
            ("mode", self.mode),
            ("genes in input", self.n_genes_input),
            ("missing ids", self.n_missing_id),
            ("version suffixes stripped", self.n_version_stripped),
            ("symbols converted", self.n_converted),
            ("unmatched genes", self.n_unmatched),
            ("ambiguous symbols", self.n_ambiguous),
            ("duplicate ids ignored", self.n_duplicates),
            ("genes in vocabulary", self.n_in_vocab),
            ("vocabulary size", self.vocab_size),
            ("counts look raw", self.counts_ok),
            ("zero-count cells in sample", self.n_zero_cells_sampled),
        ]
        width = max(len(name) for name, _ in rows)
        lines = [f"{name:<{width}}  {value}" for name, value in rows]
        if self.warnings:
            lines.append("warnings:")
            lines.extend(f"  - {msg}" for msg in self.warnings)
        for key, values in self.examples.items():
            if values:
                lines.append(f"examples[{key}]: {list(values)}")
        return "\n".join(lines)


def _as_id_strings(values) -> tuple[list[str], np.ndarray]:
    if isinstance(values, pd.Series):
        if isinstance(values.dtype, pd.CategoricalDtype):
            values = values.astype(object)
        array = values.to_numpy(dtype=object)
    elif isinstance(values, pd.Index):
        array = values.to_numpy(dtype=object)
    else:
        array = np.asarray(values, dtype=object)
    texts: list[str] = []
    missing = np.zeros(len(array), dtype=bool)
    for i, value in enumerate(array):
        if value is None:
            missing[i] = True
            texts.append("")
            continue
        try:
            if pd.isna(value):
                missing[i] = True
                texts.append("")
                continue
        except (TypeError, ValueError):
            pass
        text = str(value).strip()
        if text == "" or text.lower() == "nan":
            missing[i] = True
            texts.append("")
        else:
            texts.append(text)
    return texts, missing


def _warn(report: InputReport, message: str) -> None:
    report.warnings.append(message)
    warnings.warn(message, LUNGVerseWarning, stacklevel=3)


def _matrix(adata, layer: str | None):
    if layer is None:
        return adata.X
    return adata.layers[layer]


def _check_counts(adata, layer: str | None, report: InputReport) -> None:
    n_obs = int(adata.n_obs)
    if bool(getattr(adata, "isbacked", False)):
        idx = np.arange(min(1000, n_obs))
        sample = adata[idx].to_memory()
    else:
        rng = np.random.default_rng(0)
        take = min(1000, n_obs)
        idx = np.sort(rng.choice(n_obs, size=take, replace=False))
        sample = adata[idx]
    matrix = _matrix(sample, layer)
    values = matrix.data if sparse.issparse(matrix) else np.asarray(matrix).ravel()
    values = np.asarray(values)
    has_negative = bool(values.size) and bool(np.any(values < 0))
    non_integer = bool(values.size) and bool(np.any(np.abs(values - np.round(values)) > 1e-6))
    totals = np.asarray(matrix.sum(axis=1)).ravel()
    report.n_zero_cells_sampled = int(np.sum(totals == 0))
    report.counts_ok = not has_negative and not non_integer
    if has_negative:
        _warn(report, "Expression matrix contains negative values.")
    if non_integer:
        _warn(
            report,
            "Matrix values are not raw counts; results may be unreliable. Pass layer= to use a counts layer.",
        )


def resolve_genes(
    adata,
    vocab: GeneVocab,
    gene_col: str | None = None,
    layer: str | None = None,
    convert_symbols="auto",
) -> tuple[np.ndarray, InputReport]:
    """Map genes to token ids. Raises only when inference cannot run."""
    if gene_col is not None and gene_col not in adata.var.columns:
        available = list(adata.var.columns)
        raise ValueError(f"Column {gene_col!r} not found in adata.var. Available columns: {available}.")
    if layer is not None and layer not in adata.layers:
        raise ValueError(f"Layer {layer!r} not found. Available layers: {list(adata.layers.keys())}.")

    source = adata.var_names if gene_col is None else adata.var[gene_col]
    texts, missing = _as_id_strings(source)
    n_genes = len(texts)
    stripped: list[str] = []
    n_version = 0
    ens_hit = np.zeros(n_genes, dtype=bool)
    version_examples: list[str] = []
    for i, (text, is_missing) in enumerate(zip(texts, missing)):
        if is_missing:
            stripped.append("")
            continue
        match = _ENSG.fullmatch(text)
        if match:
            if match.group(2):
                n_version += 1
                if len(version_examples) < 5:
                    version_examples.append(text)
            stripped.append(match.group(1))
        else:
            stripped.append(text)
        if stripped[-1] in vocab.token_dict:
            ens_hit[i] = True
    sym_hit = np.array([(not miss) and (text in vocab.symbol_to_ensembl) for text, miss in zip(texts, missing)])
    ens_hits = int(ens_hit.sum())
    sym_hits = int(sym_hit.sum())
    examples_raw = [t for t, miss in zip(texts, missing) if not miss][:5]
    if ens_hits == 0 and sym_hits == 0:
        raise ValueError(
            "No genes match the vocabulary. "
            f"Examples: {examples_raw}. Available var columns: {list(adata.var.columns)}"
        )

    mapped = [""] * n_genes
    n_converted = 0
    n_unmatched = 0
    n_ambiguous = 0
    unmatched_examples: list[str] = []
    ambiguous_examples: list[str] = []
    if ens_hits >= sym_hits:
        mode = "ensembl"
        for i, (gene_id, is_missing) in enumerate(zip(stripped, missing)):
            if is_missing:
                continue
            if gene_id in vocab.token_dict:
                mapped[i] = gene_id
            else:
                n_unmatched += 1
                if len(unmatched_examples) < 5:
                    unmatched_examples.append(texts[i])
    else:
        mode = "symbol"
        if convert_symbols is False:
            raise ValueError(
                "Gene symbols were detected. Set convert_symbols='auto' to convert them, "
                "or choose a column that contains Ensembl gene IDs."
            )
        for i, (text, is_missing) in enumerate(zip(texts, missing)):
            if is_missing:
                continue
            if text in vocab.symbol_to_ensembl:
                gene_id = vocab.symbol_to_ensembl[text]
                if gene_id in vocab.token_dict:
                    mapped[i] = gene_id
                    n_converted += 1
                    if text in vocab.ambiguous:
                        n_ambiguous += 1
                        if len(ambiguous_examples) < 5:
                            ambiguous_examples.append(text)
                    continue
            n_unmatched += 1
            if len(unmatched_examples) < 5:
                unmatched_examples.append(text)

    seen: set[str] = set()
    token_ids = np.full(n_genes, -1, dtype=np.int64)
    n_dup = 0
    dup_examples: list[str] = []
    for i, gene_id in enumerate(mapped):
        if not gene_id:
            continue
        if gene_id in seen:
            n_dup += 1
            if len(dup_examples) < 5:
                dup_examples.append(gene_id)
            continue
        seen.add(gene_id)
        token_ids[i] = int(vocab.token_dict[gene_id])

    report = InputReport(
        mode=mode,
        n_genes_input=n_genes,
        n_missing_id=int(missing.sum()),
        n_version_stripped=n_version,
        n_converted=n_converted,
        n_unmatched=n_unmatched,
        n_ambiguous=n_ambiguous,
        n_duplicates=n_dup,
        n_in_vocab=int((token_ids >= 0).sum()),
        vocab_size=len(vocab.median_dict),
        counts_ok=True,
        n_zero_cells_sampled=0,
        examples={
            "unmatched": unmatched_examples,
            "ambiguous": ambiguous_examples,
            "duplicates": dup_examples,
            "version": version_examples,
            "raw": examples_raw,
        },
    )
    if mode == "symbol":
        _warn(report, "Detected gene symbols and converted them to Ensembl IDs.")
    if n_version:
        _warn(report, f"Stripped Ensembl version suffixes from {n_version} gene IDs.")
    if n_dup:
        _warn(report, f"Duplicate gene IDs after mapping: kept the first column and ignored {n_dup} duplicates.")
    if report.n_in_vocab < _LOW_COVERAGE:
        _warn(report, f"Vocabulary coverage is {report.n_in_vocab} genes, below {_LOW_COVERAGE}.")
    _check_counts(adata, layer, report)
    if report.n_in_vocab == 0:
        raise ValueError(
            "No genes match the vocabulary. "
            f"Examples: {examples_raw}. Available var columns: {list(adata.var.columns)}"
        )
    return token_ids, report
