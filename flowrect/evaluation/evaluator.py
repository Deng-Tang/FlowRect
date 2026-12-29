import json
import shutil
from pathlib import Path

from PIL import Image
from tqdm import tqdm

from .flowrect_runtime import (
    FlowRectRuntime,
    anchor_directory,
    correct_attack_tree,
)
from .io_utils import (
    attack_image_path,
    read_jsonl,
    write_csv,
    write_json,
    write_jsonl,
)
from .metrics import summarize_gs, summarize_t2smark
from .single_attacks import run_single_attacks


def decode_attack_tree(
    attacked_root,
    output_root,
    payload_records,
    adapter,
    target_fpr=1e-6,
    overwrite=False,
):
    attacked_root, output_root = Path(attacked_root), Path(output_root)
    summary_path = output_root / "decode_summary.csv"
    if summary_path.is_file() and not overwrite:
        return summary_path
    if overwrite and output_root.exists():
        shutil.rmtree(output_root)
    output_root.mkdir(parents=True, exist_ok=True)
    attack_log = json.loads(
        (attacked_root / "attack_log.json").read_text(encoding="utf-8")
    )
    attack_names = list(attack_log["job_labels"])
    rows = []
    for attack_name in tqdm(attack_names, desc=f"{adapter.method} decode"):
        for payload in payload_records:
            sample_id = str(payload["sample_id"])
            image_path = attack_image_path(
                attacked_root, attack_name, sample_id
            )
            if image_path is None:
                continue
            try:
                decoded = adapter.decode(
                    Image.open(image_path).convert("RGB"), payload
                )
                error = ""
            except Exception as exception:
                decoded = {
                    "prediction": "",
                    "bit_accuracy": 0.0,
                    "key_accuracy": "",
                    "norm1_no_w": "",
                    "norm1_w": "",
                }
                error = str(exception)
            rows.append(
                {
                    "method": adapter.method,
                    "attack": attack_name,
                    "sample_id": sample_id,
                    "payload_bits": 64,
                    "bit_accuracy": decoded["bit_accuracy"],
                    "correct_bits": int(
                        round(float(decoded["bit_accuracy"]) * 64)
                    ),
                    "target_payload": payload["payload"],
                    "pred_payload": decoded["prediction"],
                    "key_accuracy": decoded.get("key_accuracy", ""),
                    "norm1_no_w": decoded.get("norm1_no_w", ""),
                    "norm1_w": decoded.get("norm1_w", ""),
                    "image_path": (
                        image_path.relative_to(attacked_root).as_posix()
                    ),
                    "error": error,
                }
            )
    summarize = summarize_gs if adapter.method == "GS" else summarize_t2smark
    summaries = summarize(rows, target_fpr=target_fpr)
    write_csv(output_root / "decode_results.csv", rows)
    write_jsonl(output_root / "decode_results.jsonl", rows)
    write_csv(summary_path, summaries)
    write_json(
        output_root / "decode_summary.json",
        {
            "method": adapter.method,
            "detection_protocol": (
                "binomial tail on matching bits" if adapter.method == "GS" else
                "first-stage projection L1 ROC; last point with "
                "empirical FPR strictly below target"
            ),
            "target_fpr": float(target_fpr),
            "summary": summaries,
        },
    )
    return summary_path


def run_evaluation(
    dataset_root,
    output_root,
    adapter,
    attack_config,
    methods=("direct", "flowrect"),
    checkpoint_path=None,
    device="cuda",
    seed=404,
    target_fpr=1e-6,
    overwrite=False,
    image_root=None,
):
    dataset_root, output_root = Path(dataset_root), Path(output_root)
    image_root = Path(image_root) if image_root is not None else output_root
    payload_records = read_jsonl(dataset_root / "payloads.jsonl")
    required = "gs_key" if adapter.method == "GS" else "master_key"
    if not payload_records or any(required not in row for row in payload_records):
        raise ValueError(f"Expected a {adapter.method} dataset at {dataset_root}")
    watermarked_root = dataset_root / "watermarked"
    if not watermarked_root.is_dir():
        raise FileNotFoundError(watermarked_root)
    selected = tuple(method.strip() for method in methods)

    if "direct" in selected:
        root = output_root / adapter.method
        attacks = image_root / root.name / "attacks"
        run_single_attacks(
            watermarked_root,
            attacks,
            attack_config,
            device=device,
            seed=seed,
            overwrite=overwrite,
        )
        decode_attack_tree(
            attacks,
            root / "decode",
            payload_records,
            adapter,
            target_fpr,
            overwrite,
        )

    if "flowrect" in selected:
        if checkpoint_path is None:
            raise ValueError(
                "--checkpoint is required when evaluating flowrect"
            )
        root = output_root / f"{adapter.method}_plus_FlowRect"
        runtime = FlowRectRuntime(checkpoint_path, device=device)
        anchored = anchor_directory(
            watermarked_root,
            image_root / root.name / "anchored",
            runtime,
            report_root=root,
            overwrite=overwrite,
        )
        attacks = image_root / root.name / "attacks"
        run_single_attacks(
            anchored,
            attacks,
            attack_config,
            device=device,
            seed=seed,
            overwrite=overwrite,
        )
        corrected = correct_attack_tree(
            attacks,
            image_root / root.name / "corrected_attacks",
            runtime,
            overwrite=overwrite,
        )
        decode_attack_tree(
            corrected,
            root / "decode_after_correction",
            payload_records,
            adapter,
            target_fpr,
            overwrite,
        )

    write_json(
        output_root / ("gs_evaluation_manifest.json" if adapter.method == "GS" else "evaluation_manifest.json"),
        {
            "methods": list(selected),
            "num_samples": len(payload_records),
            "seed": int(seed),
            "target_fpr": float(target_fpr),
            "attack_config": Path(attack_config).name,
            "checkpoint": (
                Path(checkpoint_path).name if checkpoint_path else None
            ),
            "paths_are_relative_or_basenames": True,
        },
    )
    return output_root
