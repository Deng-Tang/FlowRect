import csv
import json
from pathlib import Path

import numpy as np
import torch
from PIL import Image, ImageOps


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
