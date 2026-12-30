"""Adapted T2SMark implementation.

Changes from the released Apache-2.0 implementation include explicit device
selection, a self-contained SD 2.1 adapter, relative result paths, and the
64-bit evaluation interface used by FlowRect.
"""

from functools import reduce

import torch
from scipy.stats import norm

from flowrect.evaluation.metrics import bit_accuracy
from .sd21 import SD21Adapter


class T2SCode:
    """Keyed truncated-Gaussian code used by T2SMark."""

    def __init__(self, message_bits, tau, latent_shape, device):
        self.latent_shape = tuple(latent_shape)
        self.n = reduce(lambda first, second: first * second, latent_shape, 1)
        self.m = int(message_bits)
        self.r = int(2 * norm.cdf(-tau) * self.n / self.m)
        self.k = self.m * self.r
        self.noise_size = self.n - self.k
        self.device = torch.device(device)
        self.prng = torch.Generator(device="cpu")

    @staticmethod
    def bitlist_to_int(bits):
        result = reduce(lambda value, bit: value * 2 + bit, bits)
        return result.item() if isinstance(bits, torch.Tensor) else result

    def encode(self, bits, key):
        # CPU draws intentionally preserve the released implementation's RNG.
        noise = torch.randn(self.latent_shape).to(self.device).flatten()
        self.prng.manual_seed(self.bitlist_to_int(key))
        signs = (
            torch.randint(0, 2, (self.k,), generator=self.prng)
            .to(self.device)
            .float()
            * 2
            - 1
        )
        support = torch.randperm(self.n, generator=self.prng)[: self.k]
        repeated = (1 - 2 * bits).repeat(self.r).to(self.device).float()
        codeword = repeated * signs
        mask = torch.zeros(self.n, dtype=torch.bool)
        mask[support] = True
        mask = mask.to(self.device)
        tail = torch.topk(
            noise.abs(), k=self.k, largest=True, sorted=False
        )
        center = torch.topk(
            noise.abs(), k=self.noise_size, largest=False, sorted=False
        )
        encoded = torch.zeros(self.n, device=self.device)
        encoded[mask] = tail.values * codeword
        random_signs = (
            torch.randint(0, 2, (self.noise_size,)).float() * 2 - 1
        ).to(self.device)
        encoded[~mask] = center.values * random_signs
        return encoded.reshape(self.latent_shape)

    def decode(self, reversed_noise, key, detection=False):
        self.prng.manual_seed(self.bitlist_to_int(key))
        signs = (
            torch.randint(0, 2, (self.k,), generator=self.prng)
            .to(self.device)
            .float()
            * 2
            - 1
        )
        support = torch.randperm(self.n, generator=self.prng)[: self.k]
        mask = torch.zeros(self.n, dtype=torch.bool)
        mask[support] = True
        mask = mask.to(self.device)
        projected = reversed_noise.flatten()[mask] * signs
        projection = projected.reshape(self.r, self.m).sum(dim=0)
        decoded = (projection < 0).int()
        if detection:
            return decoded, torch.norm(projection.flatten(), p=1).item()
        return decoded


class T2SCodec:
    latent_channels = 4
    key_channels = [0]
    message_channels = [1, 2, 3]

    def seed(self, seed):
        torch.manual_seed(seed)
        torch.cuda.manual_seed(seed + 1)
        torch.cuda.manual_seed_all(seed + 2)

    def _key_code(self):
        return T2SCode(
            self.key_bits, self.tau, (len(self.key_channels), 64, 64), self.device
        )

    def _message_code(self):
        return T2SCode(
            self.payload_bits, self.tau, (len(self.message_channels), 64, 64), self.device
        )

    @torch.inference_mode()
    def generate(self, prompt, seed, payload_bits):
        if len(payload_bits) != self.payload_bits or set(
            payload_bits
        ).difference("01"):
            raise ValueError("payload must contain exactly 64 binary digits")
        self.seed(int(seed))
        master_key = torch.randint(
            0, 2, (self.key_bits,), device=self.device
        )
        session_key = torch.randint(
            0, 2, (self.key_bits,), device=self.device
        )
        message = torch.tensor(
            [int(value) for value in payload_bits], device=self.device
        )
        initial_latents = torch.zeros(
            1, self.latent_channels, 64, 64, device=self.device
        )
        initial_latents[:, self.key_channels] = self._key_code().encode(
            session_key, master_key
        )
        initial_latents[:, self.message_channels] = (
            self._message_code().encode(message, session_key)
        )
        result = self.pipe(
            prompt,
            guidance_scale=self.guidance_scale,
            num_inference_steps=self.generation_steps,
            height=self.image_size,
            width=self.image_size,
            latents=initial_latents.half(),
        )
        payload = {
            "master_key": "".join(
                str(int(value))
                for value in master_key.detach().cpu().tolist()
            ),
            "session_key": "".join(
                str(int(value))
                for value in session_key.detach().cpu().tolist()
            ),
            "payload": payload_bits,
        }
        return result.images[0].convert("RGB"), payload

    @torch.inference_mode()
    def decode(self, image, payload):
        master_key = torch.tensor(
            [int(value) for value in payload["master_key"]],
            device=self.device,
        )
        session_key = torch.tensor(
            [int(value) for value in payload["session_key"]],
            device=self.device,
        )
        reversed_latents = self.invert(image)
        reversed_key_channel = reversed_latents[0, self.key_channels]
        reversed_message_channel = reversed_latents[
            0, self.message_channels
        ]
        _, norm1_no_w = self._key_code().decode(
            reversed_key_channel, 1 - master_key, detection=True
        )
        decoded_key, norm1_w = self._key_code().decode(
            reversed_key_channel, master_key, detection=True
        )
        decoded_message = self._message_code().decode(
            reversed_message_channel, decoded_key
        )
        prediction = "".join(
            str(int(value))
            for value in decoded_message.detach().cpu().tolist()
        )
        return {
            "prediction": prediction,
            "bit_accuracy": bit_accuracy(
                prediction, payload["payload"]
            ),
            "key_accuracy": float(
                (decoded_key == session_key).float().mean().item()
            ),
            "norm1_no_w": float(norm1_no_w),
            "norm1_w": float(norm1_w),
        }


class T2SMarkAdapter(T2SCodec, SD21Adapter):
    method = "T2SMark"

    def __init__(
        self,
        model_id,
        device="cuda",
        image_size=512,
        generation_steps=40,
        inversion_steps=40,
        guidance_scale=4.0,
        key_bits=16,
        tau=0.674,
        local_files_only=False,
    ):
        super().__init__(model_id, device, image_size, generation_steps,
                         inversion_steps, guidance_scale, local_files_only)
        self.key_bits = int(key_bits)
        self.tau = float(tau)

    def generation_settings(self):
        return {"key_bits": self.key_bits, "tau": self.tau}
