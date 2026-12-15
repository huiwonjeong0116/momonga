"""Single-process, inference-only API backed by official Marigold components."""

from __future__ import annotations

import json
import os
import time
from pathlib import Path
from contextlib import contextmanager

import numpy as np
import torch

from .common import (
    UPSTREAM,
    SPLITS,
    assets_dir,
    assert_upstream,
    data_dir,
    provenance,
    write_json,
)
from .evaluation import evaluate_ppd
from .sampling import seeded


def prepare_image(image, dataset):
    """RGB file path -> exactly the benchmark's RGB transforms (no GT input)."""
    from marigoldv2.dataset.dataloading.transform import (
        ReadRGBImage,
        KittiBMCrop,
        Reshape,
    )

    if dataset not in SPLITS:
        raise ValueError(f"Unknown dataset: {dataset}")
    sample = {"annotation": {"rgb_path": str(Path(image).resolve())}}
    sample = ReadRGBImage(
        key="rgb_path",
        name="rgb",
        use_rel_dir=False,
        set_as_orig_res=True,
        save_orig=True,
    )(sample)
    if dataset == "kitti":
        if sample["rgb_norm"].shape[-2] < 352 or sample["rgb_norm"].shape[-1] < 1216:
            raise ValueError("KITTI image smaller than benchmark crop")
        sample = KittiBMCrop(height=352, width=1216, exclude_keys=[])(sample)
    elif dataset == "eth3d":
        sample = Reshape(height=672, width=1008, exclude_keys=[], use_lanczos=True)(
            sample
        )
    tensor = sample["rgb_norm"].unsqueeze(0)
    if any(d % 16 for d in tensor.shape[-2:]):
        raise ValueError(
            "Benchmark shape is not divisible by 16; stop instead of changing resolution"
        )
    return tensor


class DepthExperiment:
    """Bind dataset protocol and telemetry destination; only one model per process."""

    def __init__(self, dataset, run_dir):
        if dataset not in SPLITS:
            raise ValueError(dataset)
        self.dataset = dataset
        self.run_dir = Path(run_dir)
        self.run_dir.mkdir(parents=True, exist_ok=True)
        if not (self.run_dir / "run.json").exists():
            write_json(
                self.run_dir / "run.json",
                provenance({"dataset": dataset, "interface": "DepthExperiment"}),
            )
        self.loaded = False
        self.total = {"vae_encode": 0, "dit": 0, "vae_decode": 0}
        self._depth = 0
        self.last_encoding = None

    def _sync(self):
        if self.loaded:
            torch.cuda.synchronize()

    @contextmanager
    def _measure(self, operation, **settings):
        self._sync()
        start, before = time.perf_counter(), dict(self.total)
        self._depth += 1
        status = "failed"
        try:
            yield
            status = "complete"
        finally:
            self._sync()
            elapsed = time.perf_counter() - start
            counts = {k: self.total[k] - before[k] for k in self.total}
            record = {
                "operation": operation,
                "dataset": self.dataset,
                "seconds": elapsed,
                "counts": counts,
                "nfe": counts["dit"],
                "nesting": self._depth,
                "status": status,
                **settings,
            }
            with (self.run_dir / "calls.jsonl").open("a") as f:
                f.write(json.dumps(record, allow_nan=False) + "\n")
            self._depth -= 1

    def _load(self):
        if self.loaded:
            return
        assert_upstream()
        from .runtime import validate_environment, require_assets_index

        validate_environment()
        require_assets_index()
        if not torch.cuda.is_available():
            raise RuntimeError("CUDA GPU is required for official quantized inference")
        # Must be set before CUDA context creation; the CLI sets it before imports.
        if os.environ.get("CUBLAS_WORKSPACE_CONFIG") != ":4096:8":
            raise RuntimeError(
                "Set CUBLAS_WORKSPACE_CONFIG=:4096:8 before starting Python"
            )
        from accelerate import Accelerator
        from omegaconf import OmegaConf
        from marigoldv2.core.registry import REGISTRY
        from marigoldv2.core.builder import (
            build_transforms,
            register_experiment_modules,
        )
        from marigoldv2.util.config_resolvers import recursive_load_config
        from marigoldv2.script.train.util import make_load_trainables_hook
        from marigoldv2.network.change_network_mode import set_to_eval
        from evaluation.depth.evaluate_pipeline import (
            _checkpoint_has_vae_trainables,
            _freeze_network_components,
        )
        from evaluation.depth.evaluate_relative_testsets import build_eval_config

        if any(
            isinstance(v, torch.nn.Module)
            for v in REGISTRY["network_components"].values()
        ):
            raise RuntimeError(
                "An upstream model already exists in this process; reuse the API instance"
            )
        ckpt = assets_dir() / "checkpoints/Marigold-V2/depth/Log-stage2"
        if not (ckpt / "trainables.safetensors").is_file():
            raise FileNotFoundError(ckpt / "trainables.safetensors")
        os.environ["DEPTH_ASSETS_DIR"] = str(assets_dir())
        base = UPSTREAM / "evaluation/config/inference_depth.yaml"
        generated = build_eval_config(
            str(self.run_dir),
            str(data_dir()),
            {self.dataset: "unused_api_manifest.csv"},
            4,
            None,
            datasets=[self.dataset],
            eval_config_path=str(base),
            embed_dir=str(
                assets_dir() / "checkpoints/Marigold-V2/qwen_text_embeddings"
            ),
        )
        generated["paths"]["runtime"]["ckpt_qwen_image_edit"] = str(
            assets_dir() / "checkpoints/Qwen-Image-Edit-2509"
        )
        cfg = OmegaConf.merge(
            recursive_load_config(str(base)), OmegaConf.create(generated)
        )
        cfg.paths = cfg.paths.runtime
        cfg.network_graph.QwenImageEncode["_target_"] = "PosteriorEncode"
        cfg.network_graph.QwenImageEncode.kwargs["capture"] = True
        accelerator = Accelerator(mixed_precision="bf16")
        REGISTRY["accelerator"], REGISTRY["cfg"] = accelerator, cfg
        register_experiment_modules(cfg)
        # Register our additional graph node without changing the official node.
        from . import adapters  # noqa: F401

        with self._measure("load_model"):
            build_transforms(cfg.network_components, "network_components")({})
            self.graph = build_transforms(cfg.network_graph, "network_graph")
            REGISTRY["built_network_graphs"] = {"train": self.graph}
            has_vae = _checkpoint_has_vae_trainables(
                str(ckpt / "trainables.safetensors")
            )
            make_load_trainables_hook(
                REGISTRY,
                accelerator,
                filename="trainables.safetensors",
                exclude_components=[] if has_vae else ["VAE"],
            )([], str(ckpt))
            _freeze_network_components()
            set_to_eval()
            self.encoder = self.graph.steps["QwenImageEncode"]
            self.loaded = True
            torch.backends.cudnn.deterministic = True
            torch.backends.cudnn.benchmark = False
            OmegaConf.save(cfg, str(self.run_dir / "api_model_config.yaml"))
            if any(
                p.requires_grad
                for m in REGISTRY["network_components"].values()
                if isinstance(m, torch.nn.Module)
                for p in m.parameters()
            ):
                raise RuntimeError("Model must be frozen")

    def _tensor(self, image):
        if isinstance(image, (str, Path)):
            return prepare_image(image, self.dataset)
        if (
            not isinstance(image, torch.Tensor)
            or image.ndim != 4
            or image.shape[:2] != (1, 3)
        ):
            raise ValueError(
                "image must be an RGB path or official preprocessed [1,3,H,W] tensor"
            )
        if not torch.isfinite(image).all():
            raise ValueError("Nonfinite image")
        return image

    def encode(self, image, mode="sample", temperature=1.0, seed=2025):
        self._load()
        with self._measure("encode", seed=seed, mode=mode, temperature=temperature):
            tensor = self._tensor(image)
            self.encoder.mode, self.encoder.temperature = mode, temperature
            batch = {"rgb_norm": tensor, "out": {}}
            with (
                seeded(seed),
                torch.no_grad(),
                torch.amp.autocast("cuda", dtype=torch.bfloat16),
            ):
                self.total["vae_encode"] += 1
                self.encoder(batch)
            self.last_encoding = dict(self.encoder.last)
            return {"latent": batch["out"]["lat_encoding"], **self.last_encoding}

    def predict(
        self, image, n_samples=1, seeds=None, encode_mode="sample", temperature=1.0
    ):
        if n_samples < 1 or seeds is None or len(seeds) != n_samples:
            raise ValueError(
                "Supply exactly n_samples explicit seeds (None entries only for stream replay)"
            )
        self._load()
        predictions = []
        with self._measure(
            "predict", seeds=list(seeds), mode=encode_mode, temperature=temperature
        ):
            tensor = self._tensor(image)
            for seed in seeds:
                with (
                    seeded(seed),
                    torch.no_grad(),
                    torch.amp.autocast("cuda", dtype=torch.bfloat16),
                ):
                    encoded = self.encode(tensor, encode_mode, temperature, seed=None)
                    batch = {
                        "rgb_norm": tensor,
                        "out": {"lat_encoding": encoded["latent"]},
                    }
                    for name, step in self.graph.steps.items():
                        if name == "QwenImageEncode":
                            continue
                        if name == "QwenImageEdit2509Step":
                            self.total["dit"] += 1
                        elif name == "QwenImageDecode":
                            self.total["vae_decode"] += 1
                        step(batch)
                    pred = (
                        batch["out"]["depth_rel_pred_m11"]
                        .detach()
                        .float()
                        .cpu()
                        .numpy()
                        .squeeze()
                    )
                    if pred.ndim != 2 or not np.isfinite(pred).all():
                        raise ValueError("Invalid prediction")
                    predictions.append(pred)
        return predictions

    def evaluate(self, pred, gt, mask):
        with self._measure("evaluate", alignment="ppd_ransac_log", alignment_seed=42):
            return evaluate_ppd(pred, gt, mask, self.dataset)
