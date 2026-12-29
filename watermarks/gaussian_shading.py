"""Gaussian Shading with the 64-bit adaptive layout used for SD 2.1."""

import base64

import numpy as np
import torch
from diffusers import DPMSolverMultistepScheduler
from torchvision.transforms import CenterCrop, Resize, ToTensor

from flowrect.evaluation.metrics import bit_accuracy
from .sd21 import SD21Adapter


def encode_latents(seed, payload=None):
    rng = torch.Generator(device="cpu").manual_seed(seed)
    # Draw in the original order even when a custom payload is supplied.
    bits = torch.randint(2, (1, 4, 4, 4), generator=rng, dtype=torch.uint8)
    if payload is not None:
        if len(payload) != 64 or set(payload) - set("01"):
            raise ValueError("Expected 64 binary digits")
        bits = torch.tensor(list(map(int, payload)), dtype=torch.uint8).reshape_as(bits)
    key = torch.randint(2, (1, 4, 64, 64), generator=rng, dtype=torch.uint8)
    tile = bits.repeat_interleave(4, dim=2).repeat_interleave(4, dim=3)
    signs = tile.repeat(1, 1, 4, 4) ^ key
    magnitude = torch.randn(key.numel(), generator=rng, dtype=torch.float32).abs()
    latents = torch.where(signs.flatten().bool(), magnitude, -magnitude)
    return latents.reshape_as(key).half(), key


def decode_bits(latents, key):
    signs = (latents.detach().cpu() > 0).to(torch.uint8) ^ key
    # Each axis spans four tiles, four bit cells and four pixels per cell.
    cells = signs.reshape(4, 4, 4, 4, 4, 4, 4)
    tiles = cells.sum(dim=(3, 6)) >= 8
    bits = tiles.sum(dim=(1, 3)) >= 8
    return "".join(map(str, bits.to(torch.uint8).flatten().tolist()))


class GaussianShadingAdapter(SD21Adapter):
    method = "GS"

    def __init__(self, model_id, device="cuda", local_files_only=False):
        super().__init__(model_id, device=device, generation_steps=50,
                         inversion_steps=50, guidance_scale=7.5,
                         local_files_only=local_files_only)
        self.pipe.scheduler = DPMSolverMultistepScheduler.from_pretrained(
            model_id, subfolder="scheduler", local_files_only=local_files_only
        )

    def generation_settings(self):
        return {"layout": "fwfh4", "steps": 50, "guidance_scale": 7.5}

    @staticmethod
    def pil_tensor(image, device):
        image = CenterCrop(512)(Resize(512)(image.convert("RGB")))
        return (2 * ToTensor()(image) - 1).unsqueeze(0).to(device, torch.float16)

    @torch.inference_mode()
    def generate(self, prompt, seed, payload_bits):
        latents, key = encode_latents(seed, payload_bits)
        result = self.pipe(
            prompt, height=512, width=512, latents=latents.to(self.device),
            num_inference_steps=self.generation_steps, guidance_scale=self.guidance_scale,
        )
        packed = base64.b64encode(np.packbits(key.numpy()).tobytes()).decode("ascii")
        return result.images[0].convert("RGB"), {
            "payload": payload_bits, "sample_seed": seed, "gs_key": packed,
        }

    @torch.inference_mode()
    def decode(self, image, payload):
        packed = np.frombuffer(base64.b64decode(payload["gs_key"]), dtype=np.uint8)
        key = torch.from_numpy(np.unpackbits(packed)).reshape(1, 4, 64, 64)
        prediction = decode_bits(self.invert(image), key)
        return {"prediction": prediction,
                "bit_accuracy": bit_accuracy(prediction, payload["payload"])}
