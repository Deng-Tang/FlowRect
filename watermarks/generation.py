"""Shared options for the dataset generation commands."""
import argparse
from pathlib import Path

import torch
from tqdm import tqdm

from flowrect.evaluation.cache import (
    GENERATION_PENDING, adapter_settings, check_cache, dataset_digest, fingerprint, read_cache,
)
from flowrect.evaluation.io_utils import (
    dataset_name, read_jsonl, validated_sample_ids, write_json, write_jsonl,
)
from .sd21 import DEFAULT_SD21_MODEL


def select_adapter(sd, watermark):
    if sd == "sd35":
        from .sd35 import SD35T2SMark, SD35GaussianShading

        folder = Path("sd_models") / "sd35"
        model = (str(folder) if (folder / "model_index.json").is_file()
                 else "stabilityai/stable-diffusion-3.5-medium")
        return (SD35GaussianShading if watermark == "gs" else SD35T2SMark), model
    if watermark == "gs":
        from .gaussian_shading import GaussianShadingAdapter

        return GaussianShadingAdapter, DEFAULT_SD21_MODEL
    from .t2smark import T2SMarkAdapter

    return T2SMarkAdapter, DEFAULT_SD21_MODEL


def original_dataset_dir(sd, watermark):
    return f"./evaluation/images/original_images/{dataset_name(sd, watermark)}"


def parse_args(method="T2SMark", dataset="t2smark"):
    parser = argparse.ArgumentParser(description=f"Generate {method} images.")
    parser.add_argument(
        "--prompts", default=Path("configs") / "prompts.jsonl",
        help="Prompt JSONL file (default: configs/prompts.jsonl).",
    )
    parser.add_argument("--sd", choices=["sd21", "sd35"], default="sd21")
    parser.add_argument("--output", help="Override the generated dataset directory.")
    parser.add_argument("--model", help="Hugging Face model ID or local directory.")
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--seed", type=int, default=404)
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument("--local_files_only", action="store_true")
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()
    args.watermark = dataset
    if args.output is None:
        args.output = original_dataset_dir(args.sd, dataset)
    return args


def generate(args):
    adapter_class, default_model = select_adapter(args.sd, args.watermark)
    adapter = adapter_class(
        args.model or default_model,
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


def _random_payload(base_seed, sample_index):
    generator = torch.Generator(device="cpu")
    generator.manual_seed(int(base_seed) + int(sample_index))
    values = torch.randint(0, 2, (64,), generator=generator)
    return "".join(str(int(value)) for value in values.tolist())


def generate_dataset(
    prompts_path,
    output_root,
    adapter,
    seed=404,
    limit=0,
    overwrite=False,
):
    output_root = Path(output_root)
    image_root = output_root / "watermarked"
    payload_path = output_root / "payloads.jsonl"
    manifest = output_root / "generation_manifest.json"
    prompts = read_jsonl(prompts_path)
    if limit > 0:
        prompts = prompts[:limit]
    sample_ids = validated_sample_ids(prompts)
    pending = output_root / GENERATION_PENDING
    if pending.exists() and not overwrite:
        raise ValueError("Incomplete dataset. Rerun generation with --overwrite.")
    inputs = fingerprint([adapter_settings(adapter), seed, limit, prompts])
    if not overwrite and (payload_path.exists() or manifest.exists() or any(image_root.glob("*.png"))):
        outputs = dataset_digest(output_root) if payload_path.is_file() and image_root.is_dir() else None
        check_cache("generation", read_cache(manifest).get("cache"), inputs, outputs)
        return read_jsonl(payload_path)
    image_root.mkdir(parents=True, exist_ok=True)
    # Leave this marker in place on interruption, even if old payloads still exist.
    pending.touch()
    if overwrite:
        # Invalidate before writing any images, including on an interrupted rebuild.
        manifest.unlink(missing_ok=True)
        if payload_path.is_file():
            previous = {str(row["sample_id"]) for row in read_jsonl(payload_path)}
            obsolete = previous - set(sample_ids)
            for path in image_root.glob("*.png"):
                if path.stem in obsolete:
                    path.unlink()
    records = []
    for position, record in enumerate(tqdm(prompts, desc=f"{adapter.method} generate")):
        sample_index = int(record.get("sample_index", position))
        sample_id = sample_ids[position]
        payload_bits = str(
            record.get("payload", _random_payload(seed, sample_index))
        )
        image, payload = adapter.generate(
            str(record["prompt"]),
            int(seed) + sample_index,
            payload_bits,
        )
        relative_image_path = Path("watermarked") / f"{sample_id}.png"
        image.save(output_root / relative_image_path)
        records.append(
            {
                "sample_id": sample_id,
                "sample_index": sample_index,
                "prompt": str(record["prompt"]),
                "watermarked_path": relative_image_path.as_posix(),
                **payload,
            }
        )
    staged = payload_path.with_suffix(".jsonl.tmp")
    write_jsonl(staged, records)
    staged.replace(payload_path)
    write_json(
        manifest,
        {
            "cache": {"inputs": inputs, "outputs": dataset_digest(output_root)},
            "method": adapter.method,
            "backbone": adapter.backbone,
            "payload_bits": 64,
            **adapter.generation_settings(),
            "seed": int(seed),
            "num_samples": len(records),
            "paths_are_relative": True,
        },
    )
    pending.unlink()
    return records
