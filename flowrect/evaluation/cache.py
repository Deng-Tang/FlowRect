"""Validate cached generation and evaluation runs before reusing their outputs."""
import hashlib
import json
from pathlib import Path


GENERATION_PENDING = ".generation_in_progress"


def file_digest(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def fingerprint(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True).encode()).hexdigest()


def adapter_settings(adapter):
    # Compute a fingerprint for the model and its configuration.
    model = str(getattr(adapter, "model_id", ""))
    files = []
    if model and Path(model).is_dir():
        for path in sorted(Path(model).rglob("*")):
            relative = path.relative_to(model)
            if relative.parts[0] not in ("cache", ".cache") and path.is_file():
                stat = path.stat()
                files.append((relative.as_posix(), stat.st_size, stat.st_mtime_ns))
    keys = ("backbone", "method", "generation_steps", "inversion_steps",
            "guidance_scale", "image_size", "tau", "key_bits", "payload_bits")
    return {
        "model": fingerprint([model, files]),
        **{key: getattr(adapter, key, None) for key in keys},
    }


def dataset_digest(root):
    images = root / "watermarked"
    return fingerprint([
        file_digest(root / "payloads.jsonl"),
        [(p.name, file_digest(p)) for p in sorted(images.iterdir()) if p.is_file()],
    ])


def evaluation_outputs(images, reports, flowrect):
    # Check intermediate inventories without rereading gigabytes of PNGs.
    folders = [images / "attacks", reports / ("decode_after_correction" if flowrect else "decode")]
    if flowrect:
        folders.extend([images / "anchored", images / "corrected_attacks"])
    entries = []
    for folder in folders:
        for path in sorted(folder.rglob("*")):
            if path.is_file():
                stat = path.stat()
                entries.append((folder.name, path.relative_to(folder).as_posix(),
                                stat.st_size, stat.st_mtime_ns))
    if flowrect:
        for name in ("anchor_quality.csv", "anchor_quality_summary.json"):
            if (reports / name).is_file():
                entries.append((name, file_digest(reports / name)))
    return fingerprint(entries) if entries else None


def read_cache(manifest):
    try:
        data = json.loads(manifest.read_text(encoding="utf-8"))
    except (FileNotFoundError, ValueError):
        return {}
    return data if isinstance(data, dict) else {}


def check_cache(stage, previous, inputs, outputs):
    if not isinstance(previous, dict) or previous.get("inputs") != inputs:
        reason = "inputs changed or the previous run has no matching cache record"
    elif outputs is None or previous.get("outputs") != outputs:
        reason = "cached outputs are missing or have changed"
    else:
        return
    raise ValueError(
        f"Cannot reuse {stage} results: {reason}. "
        "Use --overwrite to rebuild them or choose a new output directory."
    )
