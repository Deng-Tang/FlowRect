import csv
import json
import os
import traceback
from pathlib import Path

import numpy as np
import torch
from PIL import Image, ImageOps


def report_error(exception):
    """Print full diagnostics to stderr and keep only the error type in reports."""
    traceback.print_exception(type(exception), exception, exception.__traceback__)
    return type(exception).__name__


def dataset_name(backbone, watermark):
    return f"{backbone.upper()}_{watermark.lower()}"


def validated_sample_ids(records):
    """Resolve prompt defaults before writing any files or counting samples."""
    ids, seen = [], set()
    for position, row in enumerate(records):
        index = int(row.get("sample_index", position))
        sample_id = str(row.get("sample_id", f"{index:05d}"))
        if not sample_id or Path(sample_id).name != sample_id or sample_id == "..":
            raise ValueError(f"Invalid sample_id at row {position + 1}")
        key = os.path.normcase(sample_id)
        if key in seen:
            raise ValueError(f"Duplicate sample_id {sample_id!r} at row {position + 1}")
        seen.add(key)
        ids.append(sample_id)
    return ids


def read_jsonl(path):
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(path)
    with path.open("r", encoding="utf-8") as handle:
        return [json.loads(line) for line in handle if line.strip()]


def write_jsonl(path, rows):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(
                json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n"
            )


def write_json(path, payload):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2, sort_keys=True)
        + "\n",
        encoding="utf-8",
    )


def write_csv(path, rows):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        path.write_text("", encoding="utf-8")
        return
    fields = []
    for row in rows:
        for key in row:
            if key not in fields:
                fields.append(key)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(
            handle, fieldnames=fields, extrasaction="ignore"
        )
        writer.writeheader()
        writer.writerows(rows)


def image_to_tensor(path, device):
    image = ImageOps.exif_transpose(Image.open(path)).convert("RGB")
    array = np.asarray(image, dtype=np.float32) / 255.0
    return (
        torch.from_numpy(array)
        .permute(2, 0, 1)
        .unsqueeze(0)
        .to(device)
    )


def tensor_to_image(tensor):
    tensor = tensor.detach().float().clamp(0.0, 1.0).squeeze(0).cpu()
    array = (
        tensor.permute(1, 2, 0).numpy() * 255.0 + 0.5
    ).astype(np.uint8)
    return Image.fromarray(array, mode="RGB")


def attack_image_path(root, attack, sample_id):
    folder = Path(root) / attack
    if attack == "Identity":
        direct = folder / f"{sample_id}.png"
        return direct if direct.is_file() else None
    candidates = sorted(folder.glob(f"{sample_id}_{attack}.*"))
    return candidates[0] if candidates else None
