"""Real official encoder node + real diffusers posterior; synthetic VAE only."""

import importlib
from types import SimpleNamespace
import unittest

import torch
from diffusers.models.autoencoders.vae import DiagonalGaussianDistribution
from marigoldv2.core.registry import REGISTRY

from methods.adapters import PosteriorEncode
from methods.sampling import seeded


class SyntheticVAE:
    device = torch.device("cpu")
    dtype = torch.bfloat16
    config = SimpleNamespace(z_dim=2, latents_mean=[0.25, -0.5], latents_std=[0.5, 2.0])

    def encode(self, x):
        mean = x[:, :2, :, ::8, ::8].contiguous()
        params = torch.cat([mean, torch.full_like(mean, -2)], dim=1)
        return SimpleNamespace(latent_dist=DiagonalGaussianDistribution(params))


class EncoderTests(unittest.TestCase):
    def test_sample_t1_matches_original_encoder_bitwise(self):
        official = importlib.import_module(
            "marigoldv2.experiments.20260316_qwen_depth.network_graph"
        )
        old = REGISTRY["network_components"].get("VAE")
        REGISTRY["network_components"]["VAE"] = SyntheticVAE()
        try:
            image = torch.linspace(-1, 1, 3 * 32 * 48).reshape(1, 3, 32, 48)
            expected = {"rgb_norm": image.clone(), "out": {}}
            actual = {"rgb_norm": image.clone(), "out": {}}
            with seeded(2025):
                official.QwenImageEncode()(expected)
            encoder = PosteriorEncode({"capture": True})
            with seeded(2025):
                encoder(actual)
            self.assertTrue(
                torch.equal(
                    expected["out"]["lat_encoding"], actual["out"]["lat_encoding"]
                )
            )
            self.assertEqual(encoder.last["posterior_variance"].shape, (1, 2, 1, 4, 6))
            self.assertTrue(torch.all(encoder.last["posterior_variance"] > 0))
            encoder.mode = "mean"
            mean_results = []
            for seed in (2025, 2026):
                batch = {"rgb_norm": image.clone(), "out": {}}
                with seeded(seed):
                    encoder(batch)
                mean_results.append(batch["out"]["lat_encoding"])
            self.assertTrue(torch.equal(*mean_results))
        finally:
            if old is None:
                REGISTRY["network_components"].pop("VAE", None)
            else:
                REGISTRY["network_components"]["VAE"] = old


if __name__ == "__main__":
    unittest.main()
