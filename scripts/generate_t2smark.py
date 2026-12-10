#!/usr/bin/env python3
import argparse
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from flowrect.evaluation.t2smark import (
    DEFAULT_SD21_MODEL,
    T2SMarkAdapter,
    generate_dataset,
)


def parse_args():
    parser = argparse.ArgumentParser(description="Generate T2SMark images.")
    parser.add_argument(
        "--prompts", default=ROOT / "configs" / "prompts.jsonl",
        help="Prompt JSONL file (default: configs/prompts.jsonl).",
    )
    parser.add_argument(
        "--output", default="./data/t2smark",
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


def main():
    args = parse_args()
    adapter = T2SMarkAdapter(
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


if __name__ == "__main__":
    main()
