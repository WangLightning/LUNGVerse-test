# -*- coding: utf-8 -*-
"""Read two cell matrices and write their unbiased MMD under root.

The distance is equation 7, implemented in mmd.py. Separation (equation 8)
is fusion_tree.separation. This script does not write a sample distance
matrix into results/.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import yaml

from mmd import estimate_sigma, l2_normalize, mmd_unbiased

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
    parser = argparse.ArgumentParser(description="Compute unbiased MMD between two cell sets")
    parser.add_argument("--config", type=Path, default=HERE / "config.yaml")
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--x", type=Path, required=True, help="npy matrix of the first cell set, under root")
    parser.add_argument("--y", type=Path, required=True, help="npy matrix of the second cell set, under root")
    args = parser.parse_args()
    cfg = load_config(args.config)
    root = root_of(cfg, args.root)
    x_path = args.x if args.x.is_absolute() else root / args.x
    y_path = args.y if args.y.is_absolute() else root / args.y
    first = l2_normalize(np.load(x_path))
    second = l2_normalize(np.load(y_path))
    stacked = np.vstack([first, second])
    units = np.repeat(np.array([0, 1]), [len(first), len(second)])
    sigma = estimate_sigma(stacked)
    distance = mmd_unbiased(stacked, units, sigma)
    destination = x_path.with_name(f"{x_path.stem}_mmd.txt")
    if destination.resolve().is_relative_to(HERE):
        raise ValueError("distances stay under root, not next to the scripts")
    destination.write_text(f"{distance[0, 1]}\n", encoding="utf-8")
    print(f"MMD2 {distance[0, 1]:.6f}")
    print(f"wrote {destination}")


if __name__ == "__main__":
    main()
