#!/usr/bin/env python3
import argparse
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from flowrect.evaluation.evaluator import run_evaluation
from watermarks.sd21 import DEFAULT_SD21_MODEL
from watermarks.t2smark import T2SMarkAdapter


def parse_args():
    parser = argparse.ArgumentParser(
        description="Evaluate T2SMark or Gaussian Shading under all fixed-strength single attacks."
    )
    parser.add_argument(
        "--dataset", default=None,
        help="Generated images and payloads (default: evaluation/images/t2smark or evaluation/images/gs).",
    )
    parser.add_argument(
        "--output", help="Report directory (default: evaluation/reports/single)."
    )
    parser.add_argument(
        "--image_output", help="Intermediate images (default: evaluation/images/single)."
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
        default=DEFAULT_SD21_MODEL,
        help="Hugging Face model ID or local directory (default: %(default)s).",
    )
    parser.add_argument("--attack_config", default=None)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--seed", type=int, default=404)
    parser.add_argument("--target_fpr", type=float, default=1e-6)
    parser.add_argument("--local_files_only", action="store_true")
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--watermark", choices=["t2smark", "gs"], default="t2smark")
    args = parser.parse_args()
    if args.dataset is None:
        args.dataset = f"./evaluation/images/{args.watermark}"
        for folder in ("evaluation_images", "data"):
            legacy = f"./{folder}/{args.watermark}"
            if (Path(args.dataset) / "payloads.jsonl").is_file():
                break
            if (Path(legacy) / "payloads.jsonl").is_file():
                args.dataset = legacy
    if args.output is None:
        args.output = "./evaluation/reports/single"
        if args.image_output is None:
            args.image_output = "./evaluation/images/single"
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
        else ROOT / "configs" / "evaluation_attacks.yaml"
    )
    checkpoint = args.checkpoint
    if "flowrect" in methods and checkpoint is None:
        checkpoint = "./cpkt/latest.pt"
        legacy = "./runs/flowrect/latest.pt"
        if not Path(checkpoint).exists() and Path(legacy).is_file():
            checkpoint = legacy
            print(f"Using legacy checkpoint {checkpoint}")

    adapter_class = T2SMarkAdapter
    if args.watermark == "gs":
        from watermarks.gaussian_shading import GaussianShadingAdapter

        adapter_class = GaussianShadingAdapter
    adapter = adapter_class(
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
        image_root=args.image_output,
        checkpoint_path=checkpoint,
        device=args.device,
        seed=args.seed,
        target_fpr=args.target_fpr,
        overwrite=args.overwrite,
    )


if __name__ == "__main__":
    main()
