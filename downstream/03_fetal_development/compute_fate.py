# -*- coding: utf-8 -*-
"""Fate-bias score from the published definition.

For cell i, with absorption probabilities toward neuroendocrine, secretory,
ciliated, and distal terminal states:

    b_i = P_i(NE) + P_i(secretory) + P_i(ciliated) - P_i(distal)

Positive values are airway-biased and negative values are distal-biased.
The input table stays under root. This script does not run CellRank or limma.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd
import yaml

from fate import fate_table

HERE = Path(__file__).resolve().parent


def load_config(path: Path) -> dict:
    with path.open(encoding="utf-8") as handle:
        return yaml.safe_load(handle)


def resolve(root: Path, path: str) -> Path:
    candidate = Path(path)
    return candidate if candidate.is_absolute() else root / candidate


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
    parser = argparse.ArgumentParser(description="Compute the fate-bias score from four terminal probabilities")
    parser.add_argument("--config", type=Path, default=HERE / "config.yaml")
    parser.add_argument("--root", type=Path, required=True, help="Absolute data root. Overrides config root.")
    args = parser.parse_args()
    cfg = load_config(args.config)
    root = root_of(cfg, args.root)
    source = resolve(root, cfg["epithelium"]["probabilities"])
    frame = pd.read_csv(source)
    scored = fate_table(frame)[["bias"]]
    destination = source.with_name("fate_bias.csv")
    if destination.resolve().is_relative_to(HERE):
        raise ValueError("fate bias is written under root, not next to the scripts")
    scored.to_csv(destination, index=False)
    print(f"wrote {destination} ({len(scored)} rows)")


if __name__ == "__main__":
    main()
