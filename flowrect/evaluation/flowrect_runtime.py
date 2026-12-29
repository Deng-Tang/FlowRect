import shutil
import math
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from skimage.metrics import structural_similarity
from tqdm import tqdm

from flowrect import (
    CoarseToFineFlowDecoder,
    ContentAdaptiveEncoder,
    warp_with_flow,
)

from .io_utils import (
    image_to_tensor,
    tensor_to_image,
    write_csv,
    write_json,
    write_jsonl,
)

GEOMETRIC_ATTACKS = {
    "rotation",
    "translation",
    "scale_pad",
    "scale_crop",
    "shear",
    "wave",
    "crop_resize",
    "radial",
    "elastic",
}


def _rgb_uint8(path):
    return np.asarray(Image.open(path).convert("RGB"), dtype=np.uint8)


def _psnr(reference, target):
    difference = reference.astype(np.float32) - target.astype(np.float32)
    mse = float(np.mean(difference * difference))
    return float("inf") if mse <= 0 else 20.0 * math.log10(
        255.0 / math.sqrt(mse)
    )


def _ssim(reference, target):
    return float(
        structural_similarity(
            reference,
            target,
            data_range=255,
            channel_axis=-1,
            gaussian_weights=True,
            sigma=1.5,
            use_sample_covariance=False,
        )
    )


class FlowRectRuntime:
    def __init__(self, checkpoint_path, device="cuda"):
        self.device = torch.device(device)
        checkpoint = torch.load(checkpoint_path, map_location=self.device)
        arguments = checkpoint.get("args", {})
        self.encoder = ContentAdaptiveEncoder(
            alpha=float(arguments.get("alpha", 0.018)),
            base=int(arguments.get("base", 32)),
        ).to(self.device)
        self.decoder = CoarseToFineFlowDecoder(
            base=int(arguments.get("base", 32)),
            max_flow=float(arguments.get("max_flow", 1.0)),
        ).to(self.device)
        self.encoder.load_state_dict(checkpoint["encoder"], strict=True)
        self.decoder.load_state_dict(checkpoint["decoder"], strict=True)
        self.encoder.eval()
        self.decoder.eval()

    @torch.inference_mode()
    def anchor(self, image):
        return self.encoder(image)[0]

    @torch.inference_mode()
    def correct(self, image):
        flow, _ = self.decoder(image)
        return warp_with_flow(image, flow)


def anchor_directory(
    source_root, output_root, runtime, overwrite=False, report_root=None
):
    source_root, output_root = Path(source_root), Path(output_root)
    if overwrite and output_root.exists():
        shutil.rmtree(output_root)
    output_root.mkdir(parents=True, exist_ok=True)
    images = sorted(source_root.glob("*.png"))
    quality_rows = []
    for source in tqdm(images, desc="FlowRect anchor"):
        output = output_root / source.name
        if not output.is_file() or overwrite:
            tensor = image_to_tensor(source, runtime.device)
            tensor_to_image(runtime.anchor(tensor)).save(output)
        reference = _rgb_uint8(source)
        anchored = _rgb_uint8(output)
        quality_rows.append(
            {
                "sample_id": source.stem,
                "input_path": source.name,
                "anchored_path": (
                    Path("anchored") / output.name
                ).as_posix(),
                "psnr": _psnr(reference, anchored),
                "ssim": _ssim(reference, anchored),
            }
        )
    report_root = Path(report_root) if report_root is not None else output_root.parent
    write_csv(report_root / "anchor_quality.csv", quality_rows)
    write_json(
        report_root / "anchor_quality_summary.json",
        {
            "num_images": len(quality_rows),
            "mean_psnr_db": (
                float(np.mean([row["psnr"] for row in quality_rows]))
                if quality_rows
                else 0.0
            ),
            "mean_ssim": (
                float(np.mean([row["ssim"] for row in quality_rows]))
                if quality_rows
                else 0.0
            ),
        },
    )
    return output_root


def correct_attack_tree(
    attack_root, output_root, runtime, overwrite=False
):
    attack_root, output_root = Path(attack_root), Path(output_root)
    record_path = output_root / "correction_records.jsonl"
    if record_path.is_file() and not overwrite:
        return output_root
    if overwrite and output_root.exists():
        shutil.rmtree(output_root)
    output_root.mkdir(parents=True, exist_ok=True)
    records = []
    for attack_directory in sorted(
        path for path in attack_root.iterdir() if path.is_dir()
    ):
        should_correct = attack_directory.name in GEOMETRIC_ATTACKS
        destination = output_root / attack_directory.name
        destination.mkdir(parents=True, exist_ok=True)
        for source in tqdm(
            sorted(attack_directory.glob("*.png")),
            desc=f"FlowRect correct/{attack_directory.name}",
            leave=False,
        ):
            output = destination / source.name
            if output.is_file() and not overwrite:
                continue
            if should_correct:
                tensor = image_to_tensor(source, runtime.device)
                tensor_to_image(runtime.correct(tensor)).save(output)
                policy = "correct"
            else:
                shutil.copy2(source, output)
                policy = "passthrough"
            records.append(
                {
                    "attack": attack_directory.name,
                    "attack_is_geometric": int(should_correct),
                    "correction_policy": policy,
                    "input_path": (
                        Path(attack_directory.name) / source.name
                    ).as_posix(),
                    "corrected_path": (
                        Path(attack_directory.name) / output.name
                    ).as_posix(),
                }
            )
    shutil.copy2(
        attack_root / "attack_log.json", output_root / "attack_log.json"
    )
    write_jsonl(record_path, records)
    return output_root
