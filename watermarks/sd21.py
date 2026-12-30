"""Shared SD 2.1 generation and inversion utilities."""

import inspect
from pathlib import Path

import numpy as np
import torch
from diffusers import StableDiffusionPipeline


LOCAL_SD21 = Path("sd_models") / "sd21"
DEFAULT_SD21_MODEL = (
    str(LOCAL_SD21) if (LOCAL_SD21 / "model_index.json").is_file()
    else "Manojb/stable-diffusion-2-1-base"
)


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


class SD21Adapter:
    backbone = "sd21"
    payload_bits = 64

    def __init__(
        self,
        model_id,
        device="cuda",
        image_size=512,
        generation_steps=40,
        inversion_steps=40,
        guidance_scale=4.0,
        local_files_only=False,
    ):
        self.model_id = model_id
        self.device = torch.device(device)
        if self.device.type != "cuda":
            raise RuntimeError("The released SD2.1 evaluation requires CUDA.")
        self.image_size = int(image_size)
        self.generation_steps = int(generation_steps)
        self.inversion_steps = int(inversion_steps)
        self.guidance_scale = float(guidance_scale)
        base_pipe = StableDiffusionPipeline.from_pretrained(
            model_id,
            cache_dir="./sd_models/sd21/cache",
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
