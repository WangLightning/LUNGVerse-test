"""Gene vocabulary: token ids, expression medians, and symbol lookup."""
from __future__ import annotations

import pickle
import re
from pathlib import Path


def _ensembl_sort_key(gene_id: str):
    match = re.match(r"^ENSG(\d+)", str(gene_id))
    if match is None:
        return (1, str(gene_id))
    return (0, int(match.group(1)))


class GeneVocab:
    """Token dictionary shipped with a released checkpoint."""

    def __init__(self, token_dict: dict, median_dict: dict, symbol_to_ensembl: dict, ambiguous: set[str]):
        self.token_dict = dict(token_dict)
        self.median_dict = dict(median_dict)
        self.symbol_to_ensembl = dict(symbol_to_ensembl)
        self.ambiguous = set(ambiguous)
        if "<cls>" not in self.token_dict:
            self.token_dict["<cls>"] = len(self.token_dict)
        self.cls_id = int(self.token_dict["<cls>"])

    @classmethod
    def from_dir(cls, path: str | Path) -> "GeneVocab":
        path = Path(path)
        with (path / "token_dictionary.pkl").open("rb") as handle:
            token_dict = pickle.load(handle)
        with (path / "gene_median_dictionary.pkl").open("rb") as handle:
            median_dict = pickle.load(handle)
        import pandas as pd

        table = pd.read_csv(path / "vocab_id2name.csv").drop_duplicates()
        grouped: dict[str, set[str]] = {}
        for gene_id, name in zip(table["id"].astype(str), table["name"].astype(str)):
            grouped.setdefault(name, set()).add(gene_id)
        symbol_to_ensembl = {}
        ambiguous = set()
        for name, gene_ids in grouped.items():
            if len(gene_ids) > 1:
                ambiguous.add(name)
            symbol_to_ensembl[name] = min(gene_ids, key=_ensembl_sort_key)
        return cls(token_dict, median_dict, symbol_to_ensembl, ambiguous)
