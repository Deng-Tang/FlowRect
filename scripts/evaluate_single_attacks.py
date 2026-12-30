#!/usr/bin/env python3
import argparse
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from flowrect.evaluation.evaluator import run_evaluation
from watermarks.generation import original_dataset_dir, select_adapter


def parse_args():
    parser = argparse.ArgumentParser(
        description="Evaluate T2SMark or Gaussian Shading under all fixed-strength single attacks."
    )
    parser.add_argument(
        "--dataset", default=None,
        help="Override the generated dataset directory.",
    )
    parser.add_argument(
        "--output", help="Override the report directory."
    )
    parser.add_argument(
        "--image_output", help="Override the intermediate image directory."
    )
    parser.add_argument(
        "--methods",
        default="direct,flowrect",
        help="Comma-separated subset of direct,flowrect.",
    )
    parser.add_argument(
        "--checkpoint",
        help="FlowRect checkpoint (default: ./cpkt/latest.pt).",
    )
    parser.add_argument(
        "--model",
        help="Hugging Face model ID or local directory.",
    )
    parser.add_argument("--attack_config", default=None)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--seed", type=int, default=404)
    parser.add_argument("--target_fpr", type=float, default=1e-6)
    parser.add_argument("--local_files_only", action="store_true")
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--watermark", choices=["t2smark", "gs"], default="t2smark")
    parser.add_argument("--sd", choices=["sd21", "sd35"], default="sd21")
    args = parser.parse_args()
    if args.dataset is None:
        args.dataset = original_dataset_dir(args.sd, args.watermark)
    if args.output is None:
        args.output = "./evaluation/reports"
        if args.image_output is None:
            args.image_output = "./evaluation/images/attacked_and_corrected_images"
    return args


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
        else Path("configs") / "evaluation_attacks.yaml"
    )
    checkpoint = args.checkpoint
    if "flowrect" in methods and checkpoint is None:
        checkpoint = "./cpkt/latest.pt"

    adapter_class, default_model = select_adapter(args.sd, args.watermark)
    adapter = adapter_class(
        args.model or default_model,
        device=args.device,
        local_files_only=args.local_files_only,
    )
    run_evaluation(
        args.dataset,
        args.output,
        adapter,
        attack_config,
        methods=methods,
        image_root=args.image_output,
        checkpoint_path=checkpoint,
        device=args.device,
        seed=args.seed,
        target_fpr=args.target_fpr,
        overwrite=args.overwrite,
    )


if __name__ == "__main__":
    main()
