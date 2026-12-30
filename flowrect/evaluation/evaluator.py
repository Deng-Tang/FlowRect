import csv
import json
import shutil
from pathlib import Path

from PIL import Image
from tqdm import tqdm

from .cache import (
    GENERATION_PENDING, adapter_settings, check_cache, dataset_digest, evaluation_outputs,
    file_digest, fingerprint, read_cache,
)
from .flowrect_runtime import (
    GEOMETRIC_ATTACKS,
    FlowRectRuntime,
    anchor_directory,
    correct_attack_tree,
)
from .io_utils import (
    attack_image_path,
    dataset_name,
    read_jsonl,
    report_error,
    validated_sample_ids,
    write_csv,
    write_json,
    write_jsonl,
)
from .metrics import summarize_gs, summarize_t2smark
from .single_attacks import run_single_attacks


def _check_cached_decode(folder):
    # Verify that all cached samples were decoded successfully.
    with (folder / "decode_results.csv").open(encoding="utf-8-sig", newline="") as handle:
        if any(row.get("error") for row in csv.DictReader(handle)):
            raise ValueError("Cached evaluation contains failed decodes. Rerun with --overwrite.")


def decode_attack_tree(
    attacked_root,
    output_root,
    payload_records,
    adapter,
    target_fpr=1e-6,
    overwrite=False,
    corrected_root=None,
):
    attacked_root, output_root = Path(attacked_root), Path(output_root)
    summary_path = output_root / "decode_summary.csv"
    if summary_path.is_file() and not overwrite:
        _check_cached_decode(output_root)
        return summary_path
    if overwrite and output_root.exists():
        shutil.rmtree(output_root)
    output_root.mkdir(parents=True, exist_ok=True)
    attack_log = json.loads(
        (attacked_root / "attack_log.json").read_text(encoding="utf-8")
    )
    if attack_log.get("failed"):
        raise RuntimeError("Attack generation failed. Check attack_log.json and rerun with --overwrite.")
    attack_names = list(attack_log["job_labels"])
    rows = []
    for attack_name in tqdm(attack_names, desc=f"{adapter.method} decode"):
        source_root = (
            Path(corrected_root)
            if corrected_root is not None and attack_name in GEOMETRIC_ATTACKS
            else attacked_root
        )
        for payload in payload_records:
            sample_id = str(payload["sample_id"])
            image_path = attack_image_path(
                source_root, attack_name, sample_id
            )
            if image_path is None:
                raise FileNotFoundError(f"Missing {source_root.name}/{attack_name}/{sample_id}")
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
                error = report_error(exception)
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
                        image_path.relative_to(attacked_root.parent).as_posix()
                    ),
                    "error": error,
                }
            )
    write_csv(output_root / "decode_results.csv", rows)
    write_jsonl(output_root / "decode_results.jsonl", rows)
    failures = sum(bool(row["error"]) for row in rows)
    if failures:
        raise RuntimeError(
            f"{failures} of {len(rows)} decodes failed. Check decode_results.csv "
            "and rerun evaluation with --overwrite."
        )
    summarize = summarize_gs if adapter.method == "GS" else summarize_t2smark
    summaries = summarize(rows, target_fpr=target_fpr)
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
    manifest = dataset_root / "generation_manifest.json"
    if (dataset_root / GENERATION_PENDING).exists():
        raise ValueError("Incomplete dataset. Rerun generation with --overwrite before evaluation.")
    metadata = {}
    if manifest.is_file():
        metadata = json.loads(manifest.read_text(encoding="utf-8"))
        if metadata.get("backbone", "sd21") != adapter.backbone:
            raise ValueError(f"Dataset {dataset_root} does not match --sd {adapter.backbone}")
    payload_records = read_jsonl(dataset_root / "payloads.jsonl")
    validated_sample_ids(payload_records)
    required = "gs_key" if adapter.method == "GS" else "master_key"
    if not payload_records or any(required not in row for row in payload_records):
        raise ValueError(f"Expected a {adapter.method} dataset at {dataset_root}")
    watermarked_root = dataset_root / "watermarked"
    if not watermarked_root.is_dir():
        raise FileNotFoundError(watermarked_root)
    digest = dataset_digest(dataset_root)
    if (metadata.get("method", adapter.method) != adapter.method
            or metadata.get("num_samples", len(payload_records)) != len(payload_records)
            or ("cache" in metadata and metadata["cache"].get("outputs") != digest)
            or (dataset_root / GENERATION_PENDING).exists()):
        raise ValueError("Dataset differs from its manifest. Rerun generation with --overwrite.")
    name = dataset_name(adapter.backbone, adapter.method)
    selected = tuple(method.strip() for method in methods)
    if "flowrect" in selected and checkpoint_path is None:
        raise ValueError("--checkpoint is required when evaluating flowrect")

    # Check both report and image directories before any stage can reuse files.
    run_manifest = output_root / f"{name}_evaluation_manifest.json"
    cache = read_cache(run_manifest).get("cache", {})
    if not isinstance(cache, dict):
        cache = {}
    common = [
        adapter_settings(adapter), digest,
        file_digest(attack_config), seed, target_fpr,
    ]
    pending = {}
    for method in selected:
        flowrect = method == "flowrect"
        folder = name if flowrect else f"{name}_direct"
        images, reports = image_root / folder, output_root / folder
        weights = file_digest(checkpoint_path) if flowrect else None
        inputs = fingerprint([common, method, weights])
        outputs = evaluation_outputs(images, reports, flowrect) if not overwrite else None
        if outputs is not None:
            check_cache(method, cache.get(method), inputs, outputs)
            _check_cached_decode(reports / ("decode_after_correction" if flowrect else "decode"))
        else:
            pending[method] = (images, reports, inputs)

    if "direct" in pending:
        root = output_root / f"{name}_direct"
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

    if "flowrect" in pending:
        root = output_root / name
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
            attacks,
            root / "decode_after_correction",
            payload_records,
            adapter,
            target_fpr,
            overwrite,
            corrected_root=corrected,
        )

    for method, (images, reports, inputs) in pending.items():
        cache[method] = {
            "inputs": inputs,
            "outputs": evaluation_outputs(images, reports, method == "flowrect"),
        }
    write_json(
        run_manifest,
        {
            "cache": cache,
            "methods": list(selected),
            "backbone": adapter.backbone,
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
