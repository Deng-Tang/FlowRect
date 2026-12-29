from typing import Optional

import torch
import torch.nn.functional as F


def calc_psnr_from_mse(mse: torch.Tensor, eps: float = 1e-12):
    return 10.0 * torch.log10(1.0 / (mse + eps))


def ssim_loss(
    first: torch.Tensor,
    second: torch.Tensor,
    window_size: int = 11,
):
    c1, c2 = 0.01**2, 0.03**2
    padding = window_size // 2
    mu_first = F.avg_pool2d(first, window_size, stride=1, padding=padding)
    mu_second = F.avg_pool2d(second, window_size, stride=1, padding=padding)
    sigma_first = (
        F.avg_pool2d(first * first, window_size, stride=1, padding=padding)
        - mu_first * mu_first
    )
    sigma_second = (
        F.avg_pool2d(second * second, window_size, stride=1, padding=padding)
        - mu_second * mu_second
    )
    sigma_cross = (
        F.avg_pool2d(first * second, window_size, stride=1, padding=padding)
        - mu_first * mu_second
    )
    score = (
        (2 * mu_first * mu_second + c1) * (2 * sigma_cross + c2)
    ) / (
        (mu_first**2 + mu_second**2 + c1)
        * (sigma_first + sigma_second + c2)
        + 1e-8
    )
    return torch.clamp((1.0 - score.mean()) / 2.0, 0.0, 1.0)


def flow_smoothness(
    flow_bhw2: torch.Tensor, image: Optional[torch.Tensor] = None
):
    dx = flow_bhw2[:, :, 1:, :] - flow_bhw2[:, :, :-1, :]
    dy = flow_bhw2[:, 1:, :, :] - flow_bhw2[:, :-1, :, :]
    if image is None:
        return dx.abs().mean() + dy.abs().mean()
    image_dx = (
        (image[:, :, :, 1:] - image[:, :, :, :-1])
        .abs()
        .mean(1, keepdim=True)
        .permute(0, 2, 3, 1)
    )
    image_dy = (
        (image[:, :, 1:, :] - image[:, :, :-1, :])
        .abs()
        .mean(1, keepdim=True)
        .permute(0, 2, 3, 1)
    )
    return (dx.abs() * torch.exp(-10.0 * image_dx)).mean() + (
        dy.abs() * torch.exp(-10.0 * image_dy)
    ).mean()
