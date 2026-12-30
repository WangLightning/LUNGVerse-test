"""Command line: ``lungverse check``, ``lungverse embed``, and ``lungverse env``."""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import anndata as ad

from lungverse.model import LUNGVerse


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="lungverse")
    sub = parser.add_subparsers(dest="cmd", required=True)

    check = sub.add_parser("check", help="Check gene IDs and the count matrix")
    check.add_argument("--input", required=True)
    check.add_argument("--gene-col", default=None)
    check.add_argument("--layer", default=None)
    check.add_argument("--weights", required=True)

    embed = sub.add_parser("embed", help="Write cell embeddings into an h5ad file")
    embed.add_argument("--input", required=True)
    embed.add_argument("--weights", required=True)
    embed.add_argument("--output", required=True)
    embed.add_argument("--gene-col", default=None)
    embed.add_argument("--layer", default=None)
    embed.add_argument("--device", default=None)
    embed.add_argument("--batch-size", type=int, default=32)
    embed.add_argument("--overwrite", action="store_true")

    sub.add_parser("env", help="Print package, PyTorch, and GPU versions")
    return parser


def _print_env() -> None:
    import torch
    import transformers

    from lungverse._version import __version__

    print(f"lungverse: {__version__}")
    print(f"torch: {torch.__version__}")
    print(f"torch_cuda_build: {torch.version.cuda}")
    print(f"cuda_available: {torch.cuda.is_available()}")
    print(f"transformers: {transformers.__version__}")
    count = torch.cuda.device_count() if torch.cuda.is_available() else 0
    print(f"gpu_count: {count}")
    for index in range(count):
        props = torch.cuda.get_device_properties(index)
        gib = props.total_memory / (1024 ** 3)
        print(f"gpu_{index}: {props.name} {gib:.1f} GB")


def main(argv: list[str] | None = None) -> None:
    args = _build_parser().parse_args(argv)
    try:
        if args.cmd == "env":
            _print_env()
            raise SystemExit(0)
        if args.cmd == "embed":
            output = Path(args.output)
            if output.exists() and not args.overwrite:
                print(f"Output already exists: {output}. Use --overwrite to replace it.", file=sys.stderr)
                raise SystemExit(2)
        adata = ad.read_h5ad(args.input)
        if args.cmd == "check":
            model = LUNGVerse.from_pretrained(args.weights, device="cpu")
            model.check(adata, gene_col=args.gene_col, layer=args.layer)
            raise SystemExit(0)
        model = LUNGVerse.from_pretrained(args.weights, device=args.device, batch_size=args.batch_size)
        model.embed(adata, gene_col=args.gene_col, layer=args.layer, batch_size=args.batch_size)
        output = Path(args.output)
        output.parent.mkdir(parents=True, exist_ok=True)
        adata.write_h5ad(output)
        raise SystemExit(0)
    except SystemExit:
        raise
    except Exception as exc:
        print(f"Error: {exc}", file=sys.stderr)
        raise SystemExit(1)


if __name__ == "__main__":
    main()
