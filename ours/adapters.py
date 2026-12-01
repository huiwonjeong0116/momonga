"""An additional registered encoder; imported by the official graph builder."""

import importlib

import torch

from marigoldv2.core.registry import get, register
from .sampling import sample_posterior

_official = importlib.import_module(
    "marigoldv2.experiments.20260316_qwen_depth.network_graph"
)


@register("network_graph")
class PosteriorEncode(_official.QwenImageEncode):
    def __init__(self, kwargs=None):
        super().__init__(kwargs)
        kwargs = kwargs or {}
        self.mode = kwargs.get("mode", "sample")
        self.temperature = float(kwargs.get("temperature", 1.0))
        self.capture = bool(kwargs.get("capture", False))
        self.last = None

    @torch.no_grad()
    def __call__(self, batch):
        vae = get("network_components", self.vae_component)
        batch[self.input_key] = batch[self.input_key].to(
            device=vae.device, dtype=vae.dtype
        )
        posterior = vae.encode(batch[self.input_key].unsqueeze(2)).latent_dist
        latent = sample_posterior(posterior, self.mode, self.temperature)
        offset, inv_std = _official._latent_stats(vae, latent)
        batch["out"][self.output_key] = (latent - offset) * inv_std
        if self.capture:
            self.last = {
                "posterior_mean": posterior.mean.detach().float().cpu(),
                "posterior_variance": posterior.var.detach().float().cpu(),
                "normalized_posterior_mean": ((posterior.mean - offset) * inv_std)
                .detach()
                .float()
                .cpu(),
                "normalized_posterior_variance": (
                    posterior.var.float() * inv_std.float().square()
                )
                .detach()
                .cpu(),
            }
