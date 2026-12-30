from typing import Dict, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F


class ConvBlock(nn.Module):
    def __init__(self, in_channels: int, out_channels: int, groups: int = 8):
        super().__init__()
        group_count = min(groups, out_channels)
        while out_channels % group_count != 0 and group_count > 1:
            group_count -= 1
        self.net = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, 3, padding=1),
            nn.GroupNorm(group_count, out_channels),
            nn.SiLU(inplace=True),
            nn.Conv2d(out_channels, out_channels, 3, padding=1),
            nn.GroupNorm(group_count, out_channels),
            nn.SiLU(inplace=True),
        )

    def forward(self, tensor):
        return self.net(tensor)


class Down(nn.Module):
    def __init__(self, in_channels: int, out_channels: int):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, 4, stride=2, padding=1),
            nn.GroupNorm(8 if out_channels % 8 == 0 else 4, out_channels),
            nn.SiLU(inplace=True),
            ConvBlock(out_channels, out_channels),
        )

    def forward(self, tensor):
        return self.net(tensor)


class Up(nn.Module):
    def __init__(self, in_channels: int, skip_channels: int, out_channels: int):
        super().__init__()
        self.conv = ConvBlock(in_channels + skip_channels, out_channels)

    def forward(self, tensor, skip):
        tensor = F.interpolate(
            tensor, size=skip.shape[-2:], mode="bilinear", align_corners=False
        )
        return self.conv(torch.cat([tensor, skip], dim=1))


class ContentAdaptiveEncoder(nn.Module):
    """Four-stage residual encoder for geometric anchor injection."""

    def __init__(self, alpha: float = 0.018, base: int = 32):
        super().__init__()
        self.alpha = alpha
        self.in_block = ConvBlock(3, base)
        self.d1 = Down(base, base * 2)
        self.d2 = Down(base * 2, base * 4)
        self.d3 = Down(base * 4, base * 8)
        self.d4 = Down(base * 8, base * 8)
        self.mid = ConvBlock(base * 8, base * 8)
        self.u3 = Up(base * 8, base * 8, base * 4)
        self.u2 = Up(base * 4, base * 4, base * 4)
        self.u1 = Up(base * 4, base * 2, base * 2)
        self.u0 = Up(base * 2, base, base)
        self.res_head = nn.Conv2d(base, 3, 3, padding=1)
        self.gate_head = nn.Sequential(
            nn.Conv2d(base, 1, 3, padding=1), nn.Sigmoid()
        )
        nn.init.zeros_(self.res_head.weight)
        nn.init.zeros_(self.res_head.bias)

    def forward(self, image: torch.Tensor) -> Tuple[torch.Tensor, ...]:
        e0 = self.in_block(image)
        e1 = self.d1(e0)
        e2 = self.d2(e1)
        e3 = self.d3(e2)
        e4 = self.d4(e3)
        middle = self.mid(e4)
        decoded = self.u3(middle, e3)
        decoded = self.u2(decoded, e2)
        decoded = self.u1(decoded, e1)
        decoded = self.u0(decoded, e0)
        raw = torch.tanh(self.res_head(decoded))
        gate = self.gate_head(decoded)
        residual = self.alpha * raw
        watermarked = torch.clamp(image + residual, 0.0, 1.0)
        return watermarked, residual, gate


class CoarseToFineFlowDecoder(nn.Module):
    """Multi-scale dense displacement decoder with five prediction heads."""

    def __init__(self, base: int = 32, max_flow: float = 0.20):
        super().__init__()
        self.max_flow = max_flow
        self.in_block = ConvBlock(3, base)
        self.d1 = Down(base, base * 2)
        self.d2 = Down(base * 2, base * 4)
        self.d3 = Down(base * 4, base * 8)
        self.d4 = Down(base * 8, base * 16)
        self.mid = ConvBlock(base * 16, base * 16)
        self.u3 = Up(base * 16, base * 8, base * 8)
        self.u2 = Up(base * 8, base * 4, base * 4)
        self.u1 = Up(base * 4, base * 2, base * 2)
        self.u0 = Up(base * 2, base, base)
        self.flow_mid = nn.Conv2d(base * 16, 2, 3, padding=1)
        self.flow_3 = nn.Conv2d(base * 8, 2, 3, padding=1)
        self.flow_2 = nn.Conv2d(base * 4, 2, 3, padding=1)
        self.flow_1 = nn.Conv2d(base * 2, 2, 3, padding=1)
        self.flow_0 = nn.Conv2d(base, 2, 3, padding=1)
        for head in (
            self.flow_mid,
            self.flow_3,
            self.flow_2,
            self.flow_1,
            self.flow_0,
        ):
            nn.init.zeros_(head.weight)
            nn.init.zeros_(head.bias)

    def forward(self, image: torch.Tensor) -> Tuple[torch.Tensor, Dict]:
        e0 = self.in_block(image)
        e1 = self.d1(e0)
        e2 = self.d2(e1)
        e3 = self.d3(e2)
        e4 = self.d4(e3)
        middle = self.mid(e4)
        d3 = self.u3(middle, e3)
        d2 = self.u2(d3, e2)
        d1 = self.u1(d2, e1)
        d0 = self.u0(d1, e0)
        height, width = image.shape[-2:]
        fmid = F.interpolate(
            self.flow_mid(middle),
            size=(height, width),
            mode="bilinear",
            align_corners=False,
        )
        f3 = F.interpolate(
            self.flow_3(d3),
            size=(height, width),
            mode="bilinear",
            align_corners=False,
        )
        f2 = F.interpolate(
            self.flow_2(d2),
            size=(height, width),
            mode="bilinear",
            align_corners=False,
        )
        f1 = F.interpolate(
            self.flow_1(d1),
            size=(height, width),
            mode="bilinear",
            align_corners=False,
        )
        f0 = self.flow_0(d0)
        flow_chw = (
            torch.tanh(f0 + 0.5 * f1 + 0.25 * f2 + 0.125 * f3 + 0.0625 * fmid)
            * self.max_flow
        )
        flow = flow_chw.permute(0, 2, 3, 1).contiguous()
        return flow, {"f0": f0, "f1": f1, "f2": f2, "f3": f3, "fmid": fmid}


def make_base_grid(
    batch: int,
    channels: int,
    height: int,
    width: int,
    device: torch.device,
):
    theta = torch.eye(2, 3, device=device).unsqueeze(0).repeat(batch, 1, 1)
    return F.affine_grid(
        theta,
        size=(batch, channels, height, width),
        align_corners=True,
    )


def warp_with_flow(image: torch.Tensor, flow_bhw2: torch.Tensor):
    batch, channels, height, width = image.shape
    base_grid = make_base_grid(batch, channels, height, width, image.device)
    grid = torch.clamp(base_grid + flow_bhw2, -1.2, 1.2)
    return F.grid_sample(
        image,
        grid,
        mode="bilinear",
        padding_mode="border",
        align_corners=True,
    )
