#!/usr/bin/env python3
import argparse
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from flowrect.evaluation.evaluator import run_evaluation
from flowrect.evaluation.t2smark import DEFAULT_SD21_MODEL, T2SMarkAdapter


def parse_args():
    parser = argparse.ArgumentParser(
        description="Evaluate T2SMark under all fixed-strength single attacks."
    )
    parser.add_argument(
        "--dataset", default="./data/t2smark",
        help="Generated dataset directory (default: %(default)s).",
    )
    parser.add_argument(
        "--output", default="./results/single", help="Output directory (default: %(default)s)."
    )
    parser.add_argument(
        "--methods",
        default="direct,flowrect",
        help="Comma-separated subset of direct,flowrect.",
    )
    parser.add_argument(
        "--checkpoint",
        help="FlowRect checkpoint (default: ./runs/flowrect/latest.pt).",
    )
    parser.add_argument(
        "--model",
        default=DEFAULT_SD21_MODEL,
        help="Hugging Face model ID or local directory (default: %(default)s).",
    )
    parser.add_argument("--attack_config", default=None)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--seed", type=int, default=404)
    parser.add_argument("--target_fpr", type=float, default=1e-6)
    parser.add_argument("--local_files_only", action="store_true")
    parser.add_argument("--overwrite", action="store_true")
    return parser.parse_args()


def main():
    args = parse_args()
    methods = tuple(
        value.strip() for value in args.methods.split(",") if value.strip()
    )
    unknown = set(methods).difference({"direct", "flowrect"})
    if unknown:
        raise ValueError(f"Unknown methods: {sorted(unknown)}")
    attack_config = (
        Path(args.attack_config)
        if args.attack_config
        else ROOT / "configs" / "single_attacks.yaml"
    )
    checkpoint = args.checkpoint
    if "flowrect" in methods and checkpoint is None:
        checkpoint = "./runs/flowrect/latest.pt"

    adapter = T2SMarkAdapter(
        args.model,
        device=args.device,
        local_files_only=args.local_files_only,
    )
    run_evaluation(
        args.dataset,
        args.output,
        adapter,
        attack_config,
        methods=methods,
        checkpoint_path=checkpoint,
        device=args.device,
        seed=args.seed,
        target_fpr=args.target_fpr,
        overwrite=args.overwrite,
    )


if __name__ == "__main__":
    main()
