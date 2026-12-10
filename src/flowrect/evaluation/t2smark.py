"""Adapted T2SMark implementation.

Changes from the released Apache-2.0 implementation include explicit device
selection, a self-contained SD 2.1 adapter, relative result paths, and the
64-bit evaluation interface used by FlowRect.
"""

import inspect
from functools import reduce
from pathlib import Path

import numpy as np
import torch
from diffusers import StableDiffusionPipeline
from PIL import Image
from scipy.stats import norm
from tqdm import tqdm

from .io_utils import read_jsonl, write_json, write_jsonl
from .metrics import bit_accuracy


DEFAULT_SD21_MODEL = "Manojb/stable-diffusion-2-1-base"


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


def backward_ddim(current, alpha_current, alpha_next, predicted_noise):
    return (
        alpha_next**0.5
        * (
            (alpha_current**-0.5 - alpha_next**-0.5) * current
            + (
                (1 / alpha_next - 1) ** 0.5
                - (1 / alpha_current - 1) ** 0.5
            )
            * predicted_noise
        )
        + current
    )


class T2SMarkAdapter:
    payload_bits = 64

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
        self.device = torch.device(device)
        if self.device.type != "cuda":
            raise RuntimeError("The released SD2.1 evaluation requires CUDA.")
        self.image_size = int(image_size)
        self.generation_steps = int(generation_steps)
        self.inversion_steps = int(inversion_steps)
        self.guidance_scale = float(guidance_scale)
        self.key_bits = int(key_bits)
        self.tau = float(tau)
        self.key_channel = 0
        self.message_channels = [1, 2, 3]
        base_pipe = StableDiffusionPipeline.from_pretrained(
            model_id,
            torch_dtype=torch.float16,
            safety_checker=None,
            requires_safety_checker=False,
            local_files_only=local_files_only,
        )
        pipe_arguments = {
            "vae": base_pipe.vae,
            "text_encoder": base_pipe.text_encoder,
            "tokenizer": base_pipe.tokenizer,
            "unet": base_pipe.unet,
            "scheduler": base_pipe.scheduler,
            "safety_checker": None,
            "feature_extractor": getattr(
                base_pipe, "feature_extractor", None
            ),
            "requires_safety_checker": False,
        }
        if (
            "image_encoder"
            in inspect.signature(
                StableDiffusionPipeline.__init__
            ).parameters
        ):
            pipe_arguments["image_encoder"] = getattr(
                base_pipe, "image_encoder", None
            )
        self.pipe = StableDiffusionPipeline(**pipe_arguments).to(self.device)
        self.pipe.set_progress_bar_config(disable=True)
        self.null_text_embeddings = self.pipe.encode_prompt(
            "", self.device, 1, False, None
        )[0]

    def seed(self, seed):
        torch.manual_seed(seed)
        torch.cuda.manual_seed(seed + 1)
        torch.cuda.manual_seed_all(seed + 2)

    def _key_code(self):
        return T2SCode(
            self.key_bits, self.tau, (1, 64, 64), self.device
        )

    def _message_code(self):
        return T2SCode(
            self.payload_bits, self.tau, (3, 64, 64), self.device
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
            1, 4, 64, 64, device=self.device
        )
        initial_latents[:, self.key_channel] = self._key_code().encode(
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

    @staticmethod
    def pil_tensor(image, device):
        array = (
            np.asarray(image.convert("RGB"), dtype=np.float32) / 127.5 - 1.0
        )
        return (
            torch.from_numpy(array)
            .permute(2, 0, 1)
            .unsqueeze(0)
            .to(device=device, dtype=torch.float16)
        )

    @torch.inference_mode()
    def invert(self, image):
        tensor = self.pil_tensor(image, self.device)
        latents = self.pipe.vae.encode(tensor).latent_dist.mode() * 0.18215
        self.pipe.scheduler.set_timesteps(self.inversion_steps)
        timesteps = self.pipe.scheduler.timesteps.to(self.device)
        latents = latents * self.pipe.scheduler.init_noise_sigma
        for timestep in reversed(timesteps):
            model_input = self.pipe.scheduler.scale_model_input(
                latents, timestep
            )
            predicted_noise = self.pipe.unet(
                model_input,
                timestep,
                encoder_hidden_states=self.null_text_embeddings.half(),
            ).sample
            previous_timestep = (
                timestep
                - self.pipe.scheduler.config.num_train_timesteps
                // self.pipe.scheduler.num_inference_steps
            )
            alpha_current = (
                self.pipe.scheduler.alphas_cumprod[previous_timestep]
                if previous_timestep >= 0
                else self.pipe.scheduler.final_alpha_cumprod
            )
            alpha_next = self.pipe.scheduler.alphas_cumprod[timestep]
            latents = backward_ddim(
                latents, alpha_current, alpha_next, predicted_noise
            )
        return latents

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
        reversed_key_channel = reversed_latents[0, self.key_channel]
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


def _random_payload(base_seed, sample_index):
    generator = torch.Generator(device="cpu")
    generator.manual_seed(int(base_seed) + int(sample_index))
    values = torch.randint(0, 2, (64,), generator=generator)
    return "".join(str(int(value)) for value in values.tolist())


def generate_dataset(
    prompts_path,
    output_root,
    adapter,
    seed=404,
    limit=0,
    overwrite=False,
):
    output_root = Path(output_root)
    image_root = output_root / "watermarked"
    payload_path = output_root / "payloads.jsonl"
    if payload_path.is_file() and not overwrite:
        return read_jsonl(payload_path)
    image_root.mkdir(parents=True, exist_ok=True)
    prompts = read_jsonl(prompts_path)
    if limit > 0:
        prompts = prompts[:limit]
    records = []
    for position, record in enumerate(tqdm(prompts, desc="T2SMark generate")):
        sample_index = int(record.get("sample_index", position))
        sample_id = str(record.get("sample_id", f"{sample_index:05d}"))
        payload_bits = str(
            record.get("payload", _random_payload(seed, sample_index))
        )
        image, payload = adapter.generate(
            str(record["prompt"]),
            int(seed) + sample_index,
            payload_bits,
        )
        relative_image_path = Path("watermarked") / f"{sample_id}.png"
        image.save(output_root / relative_image_path)
        records.append(
            {
                "sample_id": sample_id,
                "sample_index": sample_index,
                "prompt": str(record["prompt"]),
                "watermarked_path": relative_image_path.as_posix(),
                **payload,
            }
        )
    write_jsonl(payload_path, records)
    write_json(
        output_root / "generation_manifest.json",
        {
            "method": "T2SMark",
            "payload_bits": 64,
            "key_bits": adapter.key_bits,
            "tau": adapter.tau,
            "seed": int(seed),
            "num_samples": len(records),
            "paths_are_relative": True,
        },
    )
    return records
