# -*- coding: utf-8 -*-
"""Score equation 9 from a donor similarity table.

Integrated gradients live in attribution.py. This entry only reads a table
under root and writes the scalar score under root, not into results/.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd
import yaml

from attribution import disease_score

HERE = Path(__file__).resolve().parent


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
    parser = argparse.ArgumentParser(description="Score disease-versus-healthy kernel similarity")
    parser.add_argument("--config", type=Path, default=HERE / "config.yaml")
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--table", required=True, help="CSV under root with group and similarity")
    parser.add_argument("--disease", required=True)
    args = parser.parse_args()
    cfg = load_config(args.config)
    root = root_of(cfg, args.root)
    source = Path(args.table)
    source = source if source.is_absolute() else root / source
    score = disease_score(pd.read_csv(source), args.disease)
    destination = source.with_name(f"{source.stem}_score.txt")
    if destination.resolve().is_relative_to(HERE):
        raise ValueError("the score stays under root, not next to the scripts")
    destination.write_text(f"{score}\n", encoding="utf-8")
    print(f"f(z) {score:.6f}")
    print(f"wrote {destination}")


if __name__ == "__main__":
    main()
