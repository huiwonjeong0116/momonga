"""CPU integration: score synthetic files with the official CLI and our API."""

import csv
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np
from PIL import Image

from methods.common import UPSTREAM
from methods.evaluation import evaluate_ppd


class OfficialEvaluationTests(unittest.TestCase):
    def test_nyuv2_and_diode_match_official_cli(self):
        from evaluation.src.dataset import DatasetMode, get_dataset
        from omegaconf import OmegaConf

        for ds in ("nyuv2", "diode"):
            with self.subTest(dataset=ds), tempfile.TemporaryDirectory() as temp:
                root = Path(temp)
                dataset_dir, pred_dir = root / ds, root / "pred"
                dataset_dir.mkdir()
                pred_dir.mkdir()
                h, w = (480, 640) if ds == "nyuv2" else (80, 96)
                y, x = np.mgrid[:h, :w]
                gt = (1.5 + x / w * 2 + y / h).astype(np.float32)
                rgb = "rgb_00001.png" if ds == "nyuv2" else "frame.png"
                Image.new("RGB", (w, h)).save(dataset_dir / rgb)
                if ds == "nyuv2":
                    Image.fromarray((gt * 1000).astype(np.uint16)).save(
                        dataset_dir / "depth.png"
                    )
                    row = f"{rgb} depth.png depth.png\n"
                    cfg = {"name": "nyu_depth", "eigen_valid_mask": True}
                    pred_name = "pred_00001.npy"
                else:
                    valid = np.ones((h, w), dtype=bool)
                    valid[:5] = False
                    np.save(dataset_dir / "depth.npy", gt)
                    np.save(dataset_dir / "mask.npy", valid)
                    row = f"{rgb} depth.npy mask.npy\n"
                    cfg = {"name": "diode_depth"}
                    pred_name = "pred_frame.npy"
                split = root / "split.txt"
                split.write_text(row)
                cfg.update(disp_name=ds, dir=ds, filenames=str(split))
                config = OmegaConf.create(cfg)
                OmegaConf.save(config, str(root / "config.yaml"))
                sample = get_dataset(config, str(root), DatasetMode.EVAL)[0]
                gt_loaded = sample["depth_raw_linear"].squeeze().numpy()
                mask_loaded = sample["valid_mask_raw"].squeeze().numpy()
                # Smooth bias plus sparse outliers exercises RANSAC and delta thresholds.
                pred = ((np.log(gt + 1e-6) - 0.3) / 1.8 + np.sin(x / 19) * 0.04).astype(
                    np.float32
                )
                pred[20:25, 40:60] += 0.8
                np.save(pred_dir / pred_name, pred)
                ours = evaluate_ppd(pred, gt_loaded, mask_loaded, ds)
                cmd = [
                    sys.executable,
                    "-m",
                    "evaluation.depth.eval",
                    "--prediction_dir",
                    str(pred_dir),
                    "--dataset_config",
                    str(root / "config.yaml"),
                    "--base_data_dir",
                    str(root),
                    "--output_dir",
                    str(root / "metrics"),
                    "--alignment",
                    "ppd_ransac_log",
                    "--ppd_eval_protocol",
                    "--no_cuda",
                ]
                subprocess.run(
                    cmd, cwd=UPSTREAM, check=True, capture_output=True, text=True
                )
                with (root / "metrics/per_sample_metrics.csv").open() as f:
                    official = next(csv.DictReader(f))
                for key, value in ours.metrics.items():
                    self.assertAlmostEqual(value, float(official[key]), places=7)

    def test_eth3d_resolution_and_empty_mask(self):
        gt = np.linspace(1, 5, 64 * 96, dtype=np.float32).reshape(64, 96)
        pred = np.log(gt + 1e-6)
        out = evaluate_ppd(pred, gt, np.ones_like(gt, dtype=bool), "eth3d")
        self.assertEqual(out.aligned_depth.shape, (1360, 2048))
        self.assertLess(out.metrics["abs_relative_difference"], 1e-5)
        with self.assertRaisesRegex(ValueError, "No valid pixels"):
            evaluate_ppd(pred, gt, np.zeros_like(gt, dtype=bool), "eth3d")


if __name__ == "__main__":
    unittest.main()
