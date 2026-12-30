"""SD 3.5 Medium with empty-prompt flow inversion adapted from T2SMark."""

import torch

from .gaussian_shading import GSCodec
from .sd21 import SD21Adapter
from .t2smark import T2SCodec


class SD35Adapter:
    backbone = "sd35"
    payload_bits = 64
    latent_channels = 16
    image_size = 512
    generation_steps = inversion_steps = 40
    guidance_scale = 4.0

    def __init__(self, model_id, device="cuda", local_files_only=False):
        from diffusers import StableDiffusion3Pipeline

        self.model_id = model_id
        self.device = torch.device(device)
        if self.device.type != "cuda":
            raise RuntimeError("SD 3.5 requires CUDA.")
        self.pipe = StableDiffusion3Pipeline.from_pretrained(
            model_id,
            cache_dir="./sd_models/sd35/cache",
            torch_dtype=torch.float16,
            local_files_only=local_files_only,
        ).to(self.device)
        self.pipe.set_progress_bar_config(disable=True)
        self._empty_condition = None

    def generation_settings(self):
        return {"steps": self.generation_steps, "guidance_scale": self.guidance_scale,
                "latent_channels": self.latent_channels}

    @torch.inference_mode()
    def invert(self, image):
        pipe = self.pipe
        tensor = SD21Adapter.pil_tensor(image, self.device)
        # The reference inversion scales the VAE mode without subtracting shift_factor.
        z = pipe.vae.encode(tensor).latent_dist.mode() * pipe.vae.config.scaling_factor
        pipe.scheduler.set_timesteps(self.inversion_steps, device=self.device)
        if self._empty_condition is None:
            embeddings, _, pooled, _ = pipe.encode_prompt(
                prompt="", prompt_2=None, prompt_3=None, device=self.device,
                do_classifier_free_guidance=False,
            )
            self._empty_condition = embeddings, pooled
        embeddings, pooled = self._empty_condition
        sigmas = pipe.scheduler.sigmas
        for i in reversed(range(self.inversion_steps)):
            velocity = pipe.transformer(
                z, timestep=pipe.scheduler.timesteps[i].expand(z.shape[0]),
                encoder_hidden_states=embeddings, pooled_projections=pooled,
                return_dict=False,
            )[0]
            z = z - (sigmas[i + 1] - sigmas[i]) * velocity
        return z


class SD35T2SMark(SD35Adapter, T2SCodec):
    method = "T2SMark"
    key_bits = 16
    tau = 0.674
    key_channels = list(range(4))
    message_channels = list(range(4, 16))


class SD35GaussianShading(SD35Adapter, GSCodec):
    method = "GS"
