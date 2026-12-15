import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch

from methods.common import SPLITS, select_indices, split_rows
from methods.experiments import spatial_statistics
from methods.runtime import read_official_metrics
from methods.sampling import sample_posterior, seeded


class Posterior:
    def __init__(self):
        self.mean = torch.zeros(4096)
        self.std = torch.ones(4096) * 0.25

    def sample(self):
        return self.mean + self.std * torch.randn(self.mean.shape)


class CoreTests(unittest.TestCase):
    def test_committed_splits_and_selection(self):
        for ds, (_, count) in SPLITS.items():
            self.assertEqual(len(split_rows(ds)), count)
            ids = select_indices(ds)
            self.assertEqual(len(ids), 50)
            self.assertEqual(len(set(ids)), 50)
            self.assertEqual(ids, select_indices(ds))

    def test_sampling_official_equivalence_and_rng_restoration(self):
        p = Posterior()
        before = torch.random.get_rng_state().clone()
        with seeded(2025):
            expected = p.sample()
        with seeded(2025):
            actual = sample_posterior(p, "sample", 1)
        self.assertTrue(torch.equal(actual, expected))
        self.assertTrue(torch.equal(before, torch.random.get_rng_state()))
        with seeded(2026):
            different = sample_posterior(p, "sample", 1)
        self.assertFalse(torch.equal(actual, different))

    def test_mean_and_temperature(self):
        p = Posterior()
        for seed in (2025, 2026):
            with seeded(seed):
                self.assertTrue(torch.equal(sample_posterior(p, "mean", 4), p.mean))
                self.assertTrue(torch.equal(sample_posterior(p, "sample", 0), p.mean))
        with seeded(2025):
            one = sample_posterior(p, "sample", 1)
        with seeded(2025):
            two = sample_posterior(p, "sample", 2)
        self.assertTrue(torch.equal(two, 2 * one))
        for temp in (-1, float("nan"), float("inf")):
            with self.assertRaises(ValueError):
                sample_posterior(p, "sample", temp)

    def test_masked_variability_statistics(self):
        # Valid pixels have population std 1 and 2; invalid pixel would dominate.
        stats = spatial_statistics(
            [np.array([[0.0, 0.0, 0.0]]), np.array([[2.0, 4.0, 2000.0]])],
            [[True, True, False]],
        )
        self.assertEqual(stats["pixel_std_mean_m"], 1.5)
        self.assertEqual(stats["pixel_std_top5_mean_m"], 2)
        self.assertAlmostEqual(stats["pixel_std_p95_m"], 1.95)

    def test_partial_baseline_is_rejected(self):
        with tempfile.TemporaryDirectory() as folder:
            dest = Path(folder) / "metrics/nyuv2"
            dest.mkdir(parents=True)
            (dest / "per_sample_metrics.csv").write_text(
                "filename,abs_relative_difference,delta1_acc\npred_fake.npy,0.1,0.9\n"
            )
            with self.assertRaisesRegex(RuntimeError, "Incomplete"):
                read_official_metrics(folder, ["nyuv2"])


if __name__ == "__main__":
    unittest.main()
