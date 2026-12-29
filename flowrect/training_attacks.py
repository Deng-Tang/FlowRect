"""Differentiable attacks and the unchanged two-stage training curriculum."""

import math
import random
from typing import Callable, Dict, Optional, Tuple

import torch
import torch.nn.functional as F

TensorAttack = Callable[[torch.Tensor, float], torch.Tensor]


def make_base_grid(batch, channels, height, width, device):
    theta = torch.eye(2, 3, device=device).unsqueeze(0).repeat(batch, 1, 1)
    return F.affine_grid(
        theta, size=(batch, channels, height, width), align_corners=True
    )


def random_affine_attack(
    image,
    max_rotate=12.0,
    max_translate=0.10,
    min_scale=0.88,
    max_scale=1.12,
):
    batch = image.shape[0]
    device = image.device
    angles = (
        (torch.rand(batch, device=device) * 2 - 1)
        * max_rotate
        * math.pi
        / 180.0
    )
    scales = min_scale + torch.rand(batch, device=device) * (
        max_scale - min_scale
    )
    tx = (torch.rand(batch, device=device) * 2 - 1) * max_translate
    ty = (torch.rand(batch, device=device) * 2 - 1) * max_translate
    theta = torch.zeros(batch, 2, 3, device=device)
    theta[:, 0, 0] = torch.cos(angles) * scales
    theta[:, 0, 1] = -torch.sin(angles) * scales
    theta[:, 1, 0] = torch.sin(angles) * scales
    theta[:, 1, 1] = torch.cos(angles) * scales
    theta[:, 0, 2] = tx
    theta[:, 1, 2] = ty
    grid = F.affine_grid(theta, size=image.shape, align_corners=True)
    return F.grid_sample(
        image,
        grid,
        mode="bilinear",
        padding_mode="border",
        align_corners=True,
    )


def sinusoidal_distortion_attack(image, amp_x=0.09, amp_y=0.06):
    batch, channels, height, width = image.shape
    device = image.device
    base_grid = make_base_grid(batch, channels, height, width, device)
    ax = amp_x * (0.4 + torch.rand(batch, 1, 1, 1, device=device) * 1.1)
    ay = amp_y * (0.4 + torch.rand(batch, 1, 1, 1, device=device) * 1.1)
    fx = 1.5 + torch.rand(batch, 1, 1, 1, device=device) * 3.0
    fy = 1.5 + torch.rand(batch, 1, 1, 1, device=device) * 3.0
    grid = base_grid.clone()
    grid[..., 0:1] += ax * torch.sin(base_grid[..., 1:2] * math.pi * fx)
    grid[..., 1:2] += ay * torch.cos(base_grid[..., 0:1] * math.pi * fy)
    return F.grid_sample(
        image,
        grid,
        mode="bilinear",
        padding_mode="border",
        align_corners=True,
    )


def photometric_attack(image, noise_std=0.008):
    output = image
    if random.random() < 0.5:
        output = torch.clamp(
            output + torch.randn_like(output) * noise_std, 0.0, 1.0
        )
    if random.random() < 0.5:
        scale = (
            0.92
            + torch.rand(
                output.shape[0], 1, 1, 1, device=output.device
            )
            * 0.16
        )
        bias = (
            torch.rand(output.shape[0], 1, 1, 1, device=output.device) - 0.5
        ) * 0.04
        output = torch.clamp(output * scale + bias, 0.0, 1.0)
    if random.random() < 0.35:
        height, width = output.shape[-2:]
        ratio = random.choice([0.5, 0.625, 0.75])
        downsampled = F.interpolate(
            output,
            size=(max(8, int(height * ratio)), max(8, int(width * ratio))),
            mode="bilinear",
            align_corners=False,
        )
        output = F.interpolate(
            downsampled,
            size=(height, width),
            mode="bilinear",
            align_corners=False,
        )
    return output


def apply_stage1_attack(image, p_affine=0.45, p_sine=0.45):
    draw = random.random()
    if draw < p_affine:
        output, name = random_affine_attack(image), "stage1_affine"
    elif draw < p_affine + p_sine:
        output, name = sinusoidal_distortion_attack(image), "stage1_wave"
    else:
        output = random_affine_attack(
            sinusoidal_distortion_attack(image),
            max_rotate=6.0,
            max_translate=0.05,
        )
        name = "stage1_wave+light_affine"
    return photometric_attack(output), name


def lerp(start: float, end: float, strength: float) -> float:
    return start + (end - start) * strength


def sample_uniform(batch, low, high, device, dtype, shape=()):
    return low + torch.rand(
        (batch, *shape), device=device, dtype=dtype
    ) * (high - low)


def sample_symmetric(batch, limit, device, dtype, shape=()):
    return sample_uniform(batch, -limit, limit, device, dtype, shape)


def border_sample(image, grid):
    return F.grid_sample(
        image,
        grid,
        mode="bilinear",
        padding_mode="border",
        align_corners=True,
    )


def stage2_affine_attack(image, strength=1.0):
    batch, device, dtype = image.shape[0], image.device, image.dtype
    angles = sample_symmetric(
        batch, math.radians(lerp(12.0, 40.0, strength)), device, dtype
    )
    scales = sample_uniform(
        batch,
        lerp(0.88, 0.78, strength),
        lerp(1.12, 1.25, strength),
        device,
        dtype,
    )
    tx = sample_symmetric(
        batch, lerp(0.10, 0.16, strength), device, dtype
    )
    ty = sample_symmetric(
        batch, lerp(0.10, 0.16, strength), device, dtype
    )
    theta = torch.zeros(batch, 2, 3, device=device, dtype=dtype)
    theta[:, 0, 0] = torch.cos(angles) * scales
    theta[:, 0, 1] = -torch.sin(angles) * scales
    theta[:, 1, 0] = torch.sin(angles) * scales
    theta[:, 1, 1] = torch.cos(angles) * scales
    theta[:, 0, 2], theta[:, 1, 2] = tx, ty
    return border_sample(
        image, F.affine_grid(theta, size=image.shape, align_corners=True)
    )


def stage2_wave_attack(image, strength=1.0):
    batch, channels, height, width = image.shape
    device, dtype = image.device, image.dtype
    grid = make_base_grid(batch, channels, height, width, device).to(dtype)
    original = grid.clone()
    amp_x = sample_uniform(
        batch, 0.03, lerp(0.135, 0.18, strength), device, dtype, (1, 1, 1)
    )
    amp_y = sample_uniform(
        batch, 0.02, lerp(0.09, 0.13, strength), device, dtype, (1, 1, 1)
    )
    freq_x = sample_uniform(
        batch, 1.0, lerp(4.5, 6.0, strength), device, dtype, (1, 1, 1)
    )
    freq_y = sample_uniform(
        batch, 1.0, lerp(4.5, 6.0, strength), device, dtype, (1, 1, 1)
    )
    phase_x = sample_symmetric(
        batch, math.pi, device, dtype, (1, 1, 1)
    )
    phase_y = sample_symmetric(
        batch, math.pi, device, dtype, (1, 1, 1)
    )
    grid[..., 0:1] += amp_x * torch.sin(
        original[..., 1:2] * math.pi * freq_x + phase_x
    )
    grid[..., 1:2] += amp_y * torch.cos(
        original[..., 0:1] * math.pi * freq_y + phase_y
    )
    return border_sample(image, grid)


def stage2_shear_attack(image, strength=1.0):
    batch, device, dtype = image.shape[0], image.device, image.dtype
    theta = torch.zeros(batch, 2, 3, device=device, dtype=dtype)
    theta[:, 0, 0], theta[:, 1, 1] = 1.0, 1.0
    theta[:, 0, 1] = sample_symmetric(
        batch, 0.25 * strength, device, dtype
    )
    theta[:, 1, 0] = sample_symmetric(
        batch, 0.25 * strength, device, dtype
    )
    return border_sample(
        image, F.affine_grid(theta, size=image.shape, align_corners=True)
    )


def stage2_projective_attack(image, strength=1.0):
    batch, channels, height, width = image.shape
    device, dtype = image.device, image.dtype
    grid = make_base_grid(batch, channels, height, width, device).to(dtype)
    x_coord, y_coord = grid[..., 0], grid[..., 1]
    perspective_x = sample_symmetric(
        batch, 0.16 * strength, device, dtype, (1, 1)
    )
    perspective_y = sample_symmetric(
        batch, 0.16 * strength, device, dtype, (1, 1)
    )
    denominator = torch.clamp(
        1.0 + perspective_x * x_coord + perspective_y * y_coord,
        0.55,
        1.80,
    )
    return border_sample(
        image,
        torch.stack(
            (x_coord / denominator, y_coord / denominator), dim=-1
        ),
    )


def stage2_anisotropic_scale_attack(image, strength=1.0):
    batch, device, dtype = image.shape[0], image.device, image.dtype
    low, high = lerp(0.88, 0.78, strength), lerp(1.12, 1.25, strength)
    theta = torch.zeros(batch, 2, 3, device=device, dtype=dtype)
    theta[:, 0, 0] = sample_uniform(batch, low, high, device, dtype)
    theta[:, 1, 1] = sample_uniform(batch, low, high, device, dtype)
    return border_sample(
        image, F.affine_grid(theta, size=image.shape, align_corners=True)
    )


def stage2_radial_attack(image, strength=1.0):
    batch, channels, height, width = image.shape
    device, dtype = image.device, image.dtype
    coefficient = sample_symmetric(
        batch, 0.20 * strength, device, dtype, (1, 1, 1)
    )
    grid = make_base_grid(batch, channels, height, width, device).to(dtype)
    radius_sq = grid[..., 0:1].square() + grid[..., 1:2].square()
    return border_sample(image, grid * (1.0 + coefficient * radius_sq))


def stage2_elastic_attack(image, strength=1.0):
    batch, channels, height, width = image.shape
    device, dtype = image.device, image.dtype
    coarse_size = random.choice((8, 12, 16))
    displacement = torch.randn(
        batch, 2, coarse_size, coarse_size, device=device, dtype=dtype
    )
    displacement = F.interpolate(
        displacement,
        size=(height, width),
        mode="bicubic",
        align_corners=True,
    )
    normalizer = (
        displacement.abs()
        .flatten(2)
        .amax(dim=2, keepdim=True)
        .view(batch, 2, 1, 1)
    )
    displacement = displacement / (normalizer + 1e-6) * 0.12 * strength
    grid = make_base_grid(batch, channels, height, width, device).to(dtype)
    return border_sample(image, grid + displacement.permute(0, 2, 3, 1))


def stage2_crop_resize_attack(image, strength=1.0):
    batch, _, height, width = image.shape
    ratios = sample_uniform(
        batch,
        lerp(0.92, 0.82, strength),
        0.97,
        image.device,
        image.dtype,
    )
    output = []
    for index in range(batch):
        ratio = float(ratios[index].item())
        crop_h, crop_w = max(8, int(height * ratio)), max(
            8, int(width * ratio)
        )
        top = random.randint(0, height - crop_h)
        left = random.randint(0, width - crop_w)
        crop = image[
            index : index + 1,
            :,
            top : top + crop_h,
            left : left + crop_w,
        ]
        output.append(
            F.interpolate(
                crop,
                size=(height, width),
                mode="bilinear",
                align_corners=False,
            )
        )
    return torch.cat(output, dim=0)


STAGE2_GEOMETRIC_ATTACKS: Dict[str, Tuple[float, TensorAttack]] = {
    "affine": (0.25, stage2_affine_attack),
    "wave": (0.20, stage2_wave_attack),
    "shear": (0.12, stage2_shear_attack),
    "projective": (0.10, stage2_projective_attack),
    "anisotropic": (0.10, stage2_anisotropic_scale_attack),
    "radial": (0.09, stage2_radial_attack),
    "elastic": (0.08, stage2_elastic_attack),
    "crop_resize": (0.06, stage2_crop_resize_attack),
}


def stage2_photometric_attack(image):
    output, applied = image, []
    if random.random() < 0.5:
        output = torch.clamp(
            output + torch.randn_like(output) * 0.008, 0.0, 1.0
        )
        applied.append("noise")
    if random.random() < 0.5:
        scale = (
            0.92
            + torch.rand(
                output.shape[0],
                1,
                1,
                1,
                device=output.device,
                dtype=output.dtype,
            )
            * 0.16
        )
        bias = (
            torch.rand(
                output.shape[0],
                1,
                1,
                1,
                device=output.device,
                dtype=output.dtype,
            )
            - 0.5
        ) * 0.04
        output = torch.clamp(output * scale + bias, 0.0, 1.0)
        applied.append("tone")
    return output, "+".join(applied or ["none"])


def choose_weighted_attack(attacks, exclude: Optional[str] = None):
    names = [name for name in attacks if name != exclude]
    name = random.choices(
        names, weights=[attacks[name][0] for name in names], k=1
    )[0]
    return name, attacks[name][1]


def apply_stage2_attack(
    image,
    strength,
    compound_prob,
    secondary_strength_min,
    secondary_strength_scale,
):
    primary_name, primary_attack = choose_weighted_attack(
        STAGE2_GEOMETRIC_ATTACKS
    )
    output, name = primary_attack(image, strength), primary_name
    if random.random() < compound_prob:
        secondary_name, secondary_attack = choose_weighted_attack(
            STAGE2_GEOMETRIC_ATTACKS, exclude=primary_name
        )
        secondary_strength = max(
            secondary_strength_min, strength * secondary_strength_scale
        )
        output = secondary_attack(output, secondary_strength)
        name = f"{name}+{secondary_name}"
    output, photo_name = stage2_photometric_attack(output)
    return output, f"{name}|{photo_name}"


def stage_for_epoch(epoch, args):
    if epoch <= args.stage1_epochs:
        return "stage1_base", 0.0, 0.0
    stage2_index = epoch - args.stage1_epochs
    if args.stage2_curriculum_epochs <= 1:
        strength = 1.0
    elif stage2_index <= args.stage2_curriculum_epochs:
        progress = (stage2_index - 1) / (args.stage2_curriculum_epochs - 1)
        strength = lerp(args.stage2_start_strength, 1.0, progress)
    else:
        strength = 1.0
    return "stage2_strong", strength, args.stage2_compound_prob


def apply_training_attack(image, epoch, args):
    stage_name, strength, compound_prob = stage_for_epoch(epoch, args)
    if stage_name == "stage1_base":
        attacked, attack_name = apply_stage1_attack(image)
    else:
        attacked, attack_name = apply_stage2_attack(
            image,
            strength,
            compound_prob,
            args.secondary_strength_min,
            args.secondary_strength_scale,
        )
    return (
        attacked,
        attack_name,
        stage_name,
        strength,
        compound_prob,
    )
