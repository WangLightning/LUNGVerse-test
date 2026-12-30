# -*- coding: utf-8 -*-
"""Consensus retrieval of triple-positive fetal epithelial cells.

Each query cell contributes its k cosine nearest neighbors in a target
epithelium. A target cell is retrieved when at least min_support query cells
select it. Hit indices are written under the data root, not under results/.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parent))

from compute_annotation import resolve, root_of  # noqa: E402
from retrieval import retrieve  # noqa: E402

HERE = Path(__file__).resolve().parent


def load_config(path: Path) -> dict:
    with path.open(encoding="utf-8") as handle:
        return yaml.safe_load(handle)


def main() -> None:
    parser = argparse.ArgumentParser(description="Retrieve triple-positive epithelial cells")
    parser.add_argument("--config", type=Path, default=HERE / "config.yaml")
    parser.add_argument("--root", type=Path, required=True, help="Absolute data root. Overrides config root.")
    args = parser.parse_args()
    cfg = load_config(args.config)
    root = root_of(cfg, args.root)
    spec = cfg["query"]
    query_cells = pd.read_csv(resolve(root, spec["query_cells"]))
    if "row" not in query_cells.columns:
        raise KeyError("query_cells needs a row column")
    query = np.load(resolve(root, spec["query_embedding"]))[query_cells["row"].to_numpy()]
    rows = []
    for target in spec["targets"]:
        epithelial = pd.read_csv(resolve(root, target["cells"]))
        if "row" not in epithelial.columns:
            raise KeyError(f"{target['id']} cells need a row column")
        embedding = np.load(resolve(root, target["embedding"]))[epithelial["row"].to_numpy()]
        hits = retrieve(query, embedding, int(spec["k"]), int(spec["min_support"]))
        destination = resolve(root, f"data/query/hits_{target['id']}.npy")
        destination.parent.mkdir(parents=True, exist_ok=True)
        np.save(destination, hits)
        rows.append({
            "method": "LUNGVerse",
            "dataset": target["id"],
            "dataset_label": target["label"],
            "n_retrieved": int(hits.size),
            "n_epithelial": int(embedding.shape[0]),
            "n_query": int(query.shape[0]),
        })
        print(target["id"], int(hits.size), flush=True)
    table = HERE / "results" / "tables" / "query_hits_lungverse.csv"
    table.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(table, index=False)
    print(f"wrote {table}")


if __name__ == "__main__":
    main()
