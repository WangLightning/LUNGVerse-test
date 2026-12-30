# -*- coding: utf-8 -*-
"""Nearest-neighbor retrieval for epithelial states.

Each query cell votes for its k cosine neighbors in the reference set. A
reference cell is retained when at least min_hits query cells select it.
This script does not rerun the published retrieval. Any hit table is written
under root, not under results/.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

HERE = Path(__file__).resolve().parent
RETRIEVAL = HERE.parent / "02_annotation_retrieval"


def load_config(path: Path) -> dict:
    with path.open(encoding="utf-8") as handle:
        return yaml.safe_load(handle)


def root_of(cfg: dict, override: Path | None) -> Path:
    """Require an absolute --root. config does not store a filesystem path."""
    del cfg
    if override is None:
        raise ValueError("--root is required")
    root = Path(override)
    if not root.is_absolute():
        raise ValueError(f"root must be absolute, got {root}")
    return root


def main() -> None:
    parser = argparse.ArgumentParser(description="Retrieve reference cells by cosine neighbors")
    parser.add_argument("--config", type=Path, default=HERE / "config.yaml")
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--query", required=True, help="npy under root, one query cell per row")
    parser.add_argument("--reference", required=True, help="npy under root, one reference cell per row")
    args = parser.parse_args()
    cfg = load_config(args.config)
    root = root_of(cfg, args.root)
    query = Path(args.query)
    reference = Path(args.reference)
    query = query if query.is_absolute() else root / query
    reference = reference if reference.is_absolute() else root / reference
    import importlib.util
    import sys
    sys.path.insert(0, str(RETRIEVAL))
    spec = importlib.util.spec_from_file_location(
        "epithelial_retrieval",
        RETRIEVAL / "retrieval.py",
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    hits = module.retrieve(np.load(query), np.load(reference), int(cfg["k"]), int(cfg["min_hits"]))
    destination = reference.with_name(f"{reference.stem}_hits.csv")
    if destination.resolve().is_relative_to(HERE):
        raise ValueError("hit indices stay under root, not next to the scripts")
    pd.DataFrame({"reference_row": hits}).to_csv(destination, index=False)
    print(f"wrote {destination} ({len(hits)} hits)")


if __name__ == "__main__":
    main()
