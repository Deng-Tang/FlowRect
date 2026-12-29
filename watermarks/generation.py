"""Shared options for the dataset generation commands."""
import argparse
from pathlib import Path

from .sd21 import (
    DEFAULT_SD21_MODEL,
    generate_dataset,
)

ROOT = Path(__file__).resolve().parents[1]


def parse_args(method="T2SMark", dataset="t2smark"):
    parser = argparse.ArgumentParser(description=f"Generate {method} images.")
    parser.add_argument(
        "--prompts", default=ROOT / "configs" / "prompts.jsonl",
        help="Prompt JSONL file (default: configs/prompts.jsonl).",
    )
    parser.add_argument(
        "--output", default=f"./evaluation/images/{dataset}",
        help="Output directory (default: %(default)s).",
    )
    parser.add_argument(
        "--model",
        default=DEFAULT_SD21_MODEL,
        help="Hugging Face model ID or local directory (default: %(default)s).",
    )
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--seed", type=int, default=404)
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument("--local_files_only", action="store_true")
    parser.add_argument("--overwrite", action="store_true")
    return parser.parse_args()


def generate(args, adapter_class):
    adapter = adapter_class(
        args.model,
        device=args.device,
        local_files_only=args.local_files_only,
    )
    generate_dataset(
        args.prompts,
        args.output,
        adapter,
        seed=args.seed,
        limit=args.limit,
        overwrite=args.overwrite,
    )
