import hashlib
import io
import json
import math
import shutil
from pathlib import Path

import kornia.geometry.transform as KGT
import numpy as np
import torch
import torch.nn.functional as F
import yaml
from PIL import Image, ImageFilter, ImageOps
from tqdm import tqdm

from .io_utils import report_error, tensor_to_image, write_json

IMAGE_EXTENSIONS = {".png", ".jpg", ".jpeg", ".bmp", ".webp"}


def stable_seed(base_seed, *parts):
    digest = hashlib.sha256()
    digest.update(str(base_seed).encode("utf-8"))
    for part in parts:
        digest.update(b"|")
        digest.update(str(part).encode("utf-8"))
    return int.from_bytes(digest.digest()[:8], "little") % (2**63 - 1)


def make_generator(device, seed):
    generator = torch.Generator(device=device)
    generator.manual_seed(seed)
    return generator


def image_to_tensor(path, device):
    image = ImageOps.exif_transpose(Image.open(path)).convert("RGB")
    array = np.asarray(image, dtype=np.float32) / 255.0
    return (
        torch.from_numpy(array)
        .permute(2, 0, 1)
        .unsqueeze(0)
        .to(device)
    )


def random_affine(image, degrees, scale, shear):
    batch, _, height, width = image.shape
    device, dtype = image.device, image.dtype
    center = torch.tensor(
        [(width - 1.0) / 2.0, (height - 1.0) / 2.0],
        device=device,
        dtype=dtype,
    ).view(1, 2).expand(batch, -1)
    translations = torch.zeros((batch, 2), device=device, dtype=dtype)
    scales = torch.full(
        (batch, 2), float(scale), device=device, dtype=dtype
    )
    angles = torch.full(
        (batch,), float(degrees), device=device, dtype=dtype
    )
    shear_x = torch.full(
        (batch,),
        float(shear) * math.pi / 180.0,
        device=device,
        dtype=dtype,
    )
    shear_y = torch.zeros((batch,), device=device, dtype=dtype)
    matrix = KGT.get_affine_matrix2d(
        translations, center, scales, angles, shear_x, shear_y
    )
    return KGT.warp_affine(
        image,
        matrix[:, :2],
        (height, width),
        mode="bilinear",
        padding_mode="zeros",
        align_corners=False,
    ).clamp(0.0, 1.0)


def fill_tensor(image, fill, generator):
    fill = str(fill).lower()
    if fill in {"black", "zero", "zeros"}:
        return torch.zeros_like(image)
    if fill == "white":
        return torch.ones_like(image)
    if fill == "gray":
        return torch.full_like(image, 0.5)
    if fill == "mean":
        return image.mean(dim=(2, 3), keepdim=True).expand_as(image)
    if fill == "random":
        return torch.rand(
            image.shape,
            device=image.device,
            dtype=image.dtype,
            generator=generator,
        )
    raise ValueError(f"Unsupported fill mode: {fill}")


def normalized_grid(image):
    batch, _, height, width = image.shape
    y = torch.linspace(
        -1.0, 1.0, height, device=image.device, dtype=image.dtype
    )
    x = torch.linspace(
        -1.0, 1.0, width, device=image.device, dtype=image.dtype
    )
    yy, xx = torch.meshgrid(y, x, indexing="ij")
    return (
        torch.stack((xx, yy), dim=-1)
        .unsqueeze(0)
        .expand(batch, -1, -1, -1)
        .clone()
    )


def grid_sample(image, grid):
    return F.grid_sample(
        image,
        grid,
        mode="bilinear",
        padding_mode="zeros",
        align_corners=True,
    ).clamp(0.0, 1.0)


def rotation(image, config, _generator):
    return random_affine(
        image, float(config["degrees"]), scale=1.0, shear=0.0
    )


def translation(image, config, _generator):
    x_pixels = float(config["x_pixels"])
    y_pixels = float(config["y_pixels"])
    sign = (
        -1.0
        if str(config.get("black_border", "right_bottom"))
        == "right_bottom"
        else 1.0
    )
    offset = torch.tensor(
        [[sign * x_pixels, sign * y_pixels]],
        device=image.device,
        dtype=image.dtype,
    )
    return KGT.translate(
        image,
        offset,
        mode="bilinear",
        padding_mode="zeros",
        align_corners=False,
    ).clamp(0.0, 1.0)


def scale_pad(image, config, _generator):
    return random_affine(
        image, 0.0, float(config["scale"]), shear=0.0
    )


def scale_crop(image, config, _generator):
    return random_affine(
        image, 0.0, float(config["scale"]), shear=0.0
    )


def shear(image, config, _generator):
    return random_affine(
        image, 0.0, 1.0, float(config["shear_degree"])
    )


def jpeg(image, config, _generator):
    quality = max(1, min(100, int(config["quality"])))
    buffer = io.BytesIO()
    tensor_to_image(image).save(buffer, format="JPEG", quality=quality)
    buffer.seek(0)
    array = np.asarray(Image.open(buffer).convert("RGB"), dtype=np.float32)
    return (
        torch.from_numpy(array / 255.0)
        .permute(2, 0, 1)
        .unsqueeze(0)
        .to(device=image.device, dtype=image.dtype)
    )


def gaussian_noise(image, config, generator):
    noise = torch.randn(
        image.shape,
        device=image.device,
        dtype=image.dtype,
        generator=generator,
    ) * float(config["sigma"])
    return (image + noise).clamp(0.0, 1.0)


def median_filter(image, config, _generator):
    kernel = int(config["kernel_size"])
    kernel += int(kernel % 2 == 0)
    filtered = tensor_to_image(image).filter(
        ImageFilter.MedianFilter(size=kernel)
    )
    array = np.asarray(filtered, dtype=np.float32) / 255.0
    return (
        torch.from_numpy(array)
        .permute(2, 0, 1)
        .unsqueeze(0)
        .to(device=image.device, dtype=image.dtype)
    )


def dropout(image, config, generator):
    ratio = float(config["ratio"])
    mask = (
        torch.rand(
            (
                image.shape[0],
                1,
                image.shape[2],
                image.shape[3],
            ),
            device=image.device,
            dtype=image.dtype,
            generator=generator,
        )
        >= ratio
    ).to(image.dtype)
    return (
        mask * image
        + (1.0 - mask) * fill_tensor(image, config["fill"], generator)
    ).clamp(0.0, 1.0)


def cropout(image, config, generator):
    _, _, height, width = image.shape
    keep_area = height * width * float(config["keep_ratio"])
    aspect = float(config.get("aspect_ratio", 1.0))
    keep_height = max(
        1, min(height, int(round(math.sqrt(keep_area / aspect))))
    )
    keep_width = max(
        1, min(width, int(round(keep_height * aspect)))
    )
    if str(config["position"]) == "center":
        top, left = (
            (height - keep_height) // 2,
            (width - keep_width) // 2,
        )
    else:
        top = int(
            torch.randint(
                0,
                height - keep_height + 1,
                (1,),
                generator=generator,
                device=image.device,
            ).item()
        )
        left = int(
            torch.randint(
                0,
                width - keep_width + 1,
                (1,),
                generator=generator,
                device=image.device,
            ).item()
        )
    mask = torch.zeros(
        (image.shape[0], 1, height, width),
        device=image.device,
        dtype=image.dtype,
    )
    mask[
        :, :, top : top + keep_height, left : left + keep_width
    ] = 1.0
    return (
        mask * image
        + (1.0 - mask) * fill_tensor(image, config["fill"], generator)
    ).clamp(0.0, 1.0)


def brightness(image, config, _generator):
    return (image * float(config["factor"])).clamp(0.0, 1.0)


def wave(image, config, generator):
    strength = float(config["strength"])
    amplitude_x = float(config["max_amp_x"]) * strength
    amplitude_y = float(config["max_amp_y"]) * strength
    frequency = float(config["max_frequency"]) * strength
    phase_limit = float(config["phase_abs_rad"])
    grid = normalized_grid(image)
    original_x, original_y = grid[..., 0].clone(), grid[..., 1].clone()
    phase_x = (
        torch.rand(
            (image.shape[0], 1, 1),
            device=image.device,
            dtype=image.dtype,
            generator=generator,
        )
        * 2.0
        - 1.0
    ) * phase_limit
    phase_y = (
        torch.rand(
            (image.shape[0], 1, 1),
            device=image.device,
            dtype=image.dtype,
            generator=generator,
        )
        * 2.0
        - 1.0
    ) * phase_limit
    grid[..., 0] = original_x + amplitude_x * torch.sin(
        original_y * math.pi * frequency + phase_x
    )
    grid[..., 1] = original_y + amplitude_y * torch.cos(
        original_x * math.pi * frequency + phase_y
    )
    return grid_sample(image, grid)


def crop_resize(image, config, generator):
    _, _, height, width = image.shape
    crop_ratio = (
        float(config["max_crop_ratio"]) * float(config["strength"])
    )
    keep_ratio = max(0.05, min(1.0, 1.0 - crop_ratio))
    crop_height = max(1, min(height, int(round(height * keep_ratio))))
    crop_width = max(1, min(width, int(round(width * keep_ratio))))
    if str(config["position"]) == "center":
        top, left = (
            (height - crop_height) // 2,
            (width - crop_width) // 2,
        )
    else:
        top = int(
            torch.randint(
                0,
                height - crop_height + 1,
                (1,),
                generator=generator,
                device=image.device,
            ).item()
        )
        left = int(
            torch.randint(
                0,
                width - crop_width + 1,
                (1,),
                generator=generator,
                device=image.device,
            ).item()
        )
    crop = image[
        :, :, top : top + crop_height, left : left + crop_width
    ]
    return F.interpolate(
        crop,
        size=(height, width),
        mode="bilinear",
        align_corners=False,
    ).clamp(0.0, 1.0)


def radial(image, config, generator):
    coefficient = (
        float(config["max_radial_strength"]) * float(config["strength"])
    )
    if bool(config.get("signed", True)):
        draw = torch.rand(
            (), device=image.device, dtype=image.dtype, generator=generator
        )
        coefficient *= 1.0 if float(draw.item()) >= 0.5 else -1.0
    grid = normalized_grid(image)
    radius_squared = grid[..., 0] ** 2 + grid[..., 1] ** 2
    grid[..., 0] *= 1.0 + coefficient * radius_squared
    grid[..., 1] *= 1.0 + coefficient * radius_squared
    return grid_sample(image, grid)


def elastic(image, config, generator):
    amplitude = float(config["amplitude"]) * float(config["strength"])
    coarse_size = max(2, int(config["coarse_size"]))
    displacement = torch.randn(
        (image.shape[0], 2, coarse_size, coarse_size),
        device=image.device,
        dtype=image.dtype,
        generator=generator,
    )
    displacement = F.interpolate(
        displacement,
        size=image.shape[-2:],
        mode="bicubic",
        align_corners=True,
    )
    displacement = displacement / displacement.abs().amax(
        dim=(2, 3), keepdim=True
    ).clamp_min(1e-6)
    grid = normalized_grid(image) + (
        displacement * amplitude
    ).permute(0, 2, 3, 1)
    return grid_sample(image, grid)


ATTACKS = {
    "rotation": rotation,
    "translation": translation,
    "scale_pad": scale_pad,
    "scale_crop": scale_crop,
    "shear": shear,
    "jpeg": jpeg,
    "gaussian_noise": gaussian_noise,
    "median_filter": median_filter,
    "dropout": dropout,
    "cropout": cropout,
    "brightness": brightness,
    "wave": wave,
    "crop_resize": crop_resize,
    "radial": radial,
    "elastic": elastic,
}


def load_config(path):
    payload = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
    if not isinstance(payload, dict):
        raise ValueError("Attack configuration must be a YAML mapping.")
    return payload


def run_single_attacks(
    input_root,
    output_root,
    config_path,
    device="cuda",
    seed=404,
    overwrite=False,
):
    input_root, output_root = Path(input_root), Path(output_root)
    log_path = output_root / "attack_log.json"
    if log_path.is_file() and not overwrite:
        return json.loads(log_path.read_text(encoding="utf-8"))
    if overwrite and output_root.exists():
        shutil.rmtree(output_root)
    output_root.mkdir(parents=True, exist_ok=True)
    config = load_config(config_path)
    images = sorted(
        path
        for path in input_root.iterdir()
        if path.is_file() and path.suffix.lower() in IMAGE_EXTENSIONS
    )
    names = list(config["all_single"]["attacks"])
    jobs = ["Identity"] + names
    torch_device = torch.device(device)
    failures = []
    for attack_name in tqdm(jobs, desc="single attacks"):
        attack_root = output_root / attack_name
        attack_root.mkdir(parents=True, exist_ok=True)
        for source in tqdm(images, desc=attack_name, leave=False):
            try:
                if attack_name == "Identity":
                    shutil.copy2(source, attack_root / f"{source.stem}.png")
                    continue
                local_seed = stable_seed(seed, source.name, attack_name)
                generator = make_generator(torch_device, local_seed)
                image = image_to_tensor(source, torch_device)
                attacked = ATTACKS[attack_name](
                    image,
                    config["attacks"][attack_name],
                    generator,
                )
                tensor_to_image(attacked).save(
                    attack_root
                    / f"{source.stem}_{attack_name}.png"
                )
            except Exception as error:
                failures.append(
                    {
                        "file": source.name,
                        "attack": attack_name,
                        "error": report_error(error),
                    }
                )
    manifest = {
        "attack_type": "fixed_strength_single_attacks",
        "job_labels": jobs,
        "num_source_images": len(images),
        "seed": int(seed),
        "failed": failures,
        "config": config,
    }
    write_json(log_path, manifest)
    return manifest
