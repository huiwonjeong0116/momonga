"""Screen inference-time changes of Marigold V2 on NYUv2 (frozen model, no training).

One process = one DiT quantization level (the model is built once per process).
Conditions (all at the benchmark input 640x480 unless named):
  official_s2025   official default: VAE posterior sample, seed 2025
  mean             posterior mean (deterministic reference for all others); channels
                   averaged in the decoder dtype (bf16) exactly as the official SelectChannel
  ch_mean_fp32/ch_median/ch0-2  same forward as `mean`, other use of the 3 decoded channels
  res512/768/1024  posterior mean, input resized (long side) and output resized back
  flip_tta         mean of raw log outputs of `mean` and the horizontally flipped input
  enc_fp32/dec_fp32/vae_fp32   VAE encoder / decoder / both in float32

Input resize: official Lanczos helper. Output resize: bilinear, as the official
resize_to_orig_res. Scoring: official PPD log RANSAC (methods.evaluation.evaluate_ppd).
"""

from __future__ import annotations

import argparse
import contextlib
import csv
import hashlib
import json
import os
import time
from pathlib import Path

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
os.environ.setdefault("MARIGOLD_RUN_OWNER", "mskim")

def resolution(long_side):
    """NYU is 4:3 landscape; `resL` = input L x 3L/4, both multiples of 16."""
    hw = (long_side * 3 // 4, long_side)
    if long_side * 3 % 4 or any(d % 16 for d in hw):
        raise ValueError(f"res{long_side}: {hw} is not a 4:3 shape divisible by 16")
    return hw
FULL = ["official_s2025", "mean", "res512", "res768", "res1024", "flip_tta",
        "enc_fp32", "dec_fp32", "vae_fp32"]
SHORT = ["official_s2025", "mean"]


def patch_quantization(level):
    """Set optimization.quantization.level in the generated eval config."""
    import evaluation.depth.evaluate_relative_testsets as ert

    original = ert.build_eval_config

    def patched(*args, **kwargs):
        generated = original(*args, **kwargs)
        generated.setdefault("optimization", {})["quantization"] = {"level": level}
        return generated

    ert.build_eval_config = patched


DATASET = "nyuv2"  # set from --dataset in main()


def split_file(split):
    from methods.common import data_dir, split_path

    if split == "test":
        return split_path(DATASET)
    if DATASET != "nyuv2":
        raise ValueError("Only NYUv2 has a local train split")
    return data_dir() / "nyuv2/filename_list_train.txt"


def select(split, n, salt="mskim-screen-v1"):
    rows = [r.split() for r in Path(split_file(split)).read_text().splitlines() if r.strip()]
    tag = split if DATASET == "nyuv2" else f"{DATASET}:{split}"
    key = lambda i: hashlib.sha256(f"{salt}:{tag}:{i}:{rows[i][0]}".encode()).hexdigest()
    return rows, sorted(range(len(rows)), key=key)[:n]


def gt_dataset(split):
    if DATASET != "nyuv2":
        from methods.experiments import load_gt_dataset

        return load_gt_dataset(DATASET)  # official test split and loader settings
    from omegaconf import OmegaConf
    from evaluation.src.dataset import DatasetMode, get_dataset
    from methods.common import data_dir

    cfg = {"name": "nyu_depth", "disp_name": "nyuv2", "dir": "nyuv2",
           "filenames": str(split_file(split)), "eigen_valid_mask": True}
    return get_dataset(OmegaConf.create(cfg), str(data_dir()), DatasetMode.EVAL)


class Runner:
    def __init__(self, api):
        import torch
        from marigoldv2.core.registry import get

        self.torch = torch
        self.api = api
        api._load()
        self.steps = api.graph.steps
        self.vae = get("network_components", "VAE")
        diffuser = get("network_components", "Diffuser")
        # Without bitsandbytes quantization the official loader leaves the DiT on CPU.
        if any(p.device.type == "cpu" for p in diffuser.parameters()):
            diffuser.to("cuda")

    def _sync_time(self):
        self.torch.cuda.synchronize()
        return time.perf_counter()

    def forward(self, x, mode="mean", seed=None, enc_fp32=False, dec_fp32=False):
        """Return decoded channels [3,H,W] float32 (CPU) and stage timings."""
        torch = self.torch
        from methods.sampling import seeded

        bf16, fp32 = torch.bfloat16, torch.float32
        enc = self.steps["QwenImageEncode"]
        enc.mode, enc.temperature = mode, 1.0
        batch = {"rgb_norm": x.clone(), "out": {}}
        ctx = seeded(seed) if seed is not None else contextlib.nullcontext()
        times = {}
        with ctx, torch.no_grad():
            self.vae.to(fp32 if enc_fp32 else bf16)
            t0 = self._sync_time()
            with torch.amp.autocast("cuda", dtype=bf16, enabled=not enc_fp32):
                enc(batch)
            t1 = self._sync_time()
            # Full-fp32 VAE keeps the residual (input - velocity) in fp32 as well.
            self.vae.to(fp32 if (enc_fp32 and dec_fp32) else bf16)
            t2 = self._sync_time()
            with torch.amp.autocast("cuda", dtype=bf16):
                self.steps["QwenImageEdit2509Step"](batch)
            t3 = self._sync_time()
            self.vae.to(fp32 if dec_fp32 else bf16)
            if dec_fp32:
                batch["out"]["lat_encoding"] = batch["out"]["lat_encoding"].float()
            t4 = self._sync_time()
            with torch.amp.autocast("cuda", dtype=bf16, enabled=not dec_fp32):
                self.steps["QwenImageDecode"](batch)
            t5 = self._sync_time()
            self.vae.to(bf16)
        times = {"t_enc": t1 - t0, "t_dit": t3 - t2, "t_dec": t5 - t4}
        raw = batch["out"]["pixel_pred"].detach()
        # Official SelectChannel averages the channels in the decoder dtype (bf16 by default).
        official_mean = raw.mean(dim=1).float().cpu()[0]
        pixels = raw.float().cpu()[0]
        if pixels.ndim != 3 or pixels.shape[0] != 3 or not torch.isfinite(pixels).all():
            raise ValueError("Invalid decoder output")
        return torch.cat([official_mean[None], pixels]), times


def resize_input(x, hw):
    from marigoldv2.dataset.dataloading.util import _lanczos_resize_chw

    return _lanczos_resize_chw(x[0], hw).unsqueeze(0)


def resize_output(pixels, hw):
    import torch.nn.functional as F

    if tuple(pixels.shape[-2:]) == tuple(hw):
        return pixels
    return F.interpolate(pixels[None], size=hw, mode="bilinear", align_corners=False)[0]


def score(pred, gt, mask):
    import numpy as np
    from methods.evaluation import evaluate_ppd

    r = evaluate_ppd(pred, gt, mask, DATASET)
    d, g, m = r.aligned_depth, r.gt, r.mask
    rmse = float(np.sqrt(np.mean((d[m] - g[m]) ** 2)))
    return {"absrel": r.metrics["abs_relative_difference"], "delta1": r.metrics["delta1_acc"],
            "delta2": r.metrics["delta2_acc"], "delta3": r.metrics["delta3_acc"], "rmse": rmse}


def setup_condition(name, x):
    """(input tensor, forward kwargs, uninstall-or-None) for a condition name.

    Token merging: resL_tomeP_SPAN, P = % of image tokens merged, SPAN = all | mid | bA-B.
    """
    kwargs, xin, uninstall = {}, x, None
    if name == "official_s2025":
        kwargs = {"mode": "sample", "seed": 2025}
    elif "_tome" in name:
        from marigoldv2.core.registry import get
        from methods.inference.acceleration import tome

        base, merge, span = name.split("_")
        in_hw = resolution(int(base[3:]))
        xin = resize_input(x, in_hw) if in_hw != tuple(x.shape[-2:]) else x
        diffuser = get("network_components", "Diffuser")
        n_blocks = len(diffuser.transformer_blocks)
        if span == "all":
            blocks = range(n_blocks)
        elif span == "mid":
            blocks = range(n_blocks // 6, n_blocks - n_blocks // 6)
        else:  # "bA-B": blocks A..B inclusive
            lo, hi = map(int, span[1:].split("-"))
            blocks = range(lo, hi + 1)
        uninstall = tome.install(diffuser, in_hw[0] // 16, in_hw[1] // 16, int(merge[4:]) / 100, blocks)
    elif name.startswith("res"):
        in_hw = resolution(int(name[3:]))
        xin = resize_input(x, in_hw) if in_hw != tuple(x.shape[-2:]) else x
    elif name == "enc_fp32":
        kwargs = {"enc_fp32": True}
    elif name == "dec_fp32":
        kwargs = {"dec_fp32": True}
    elif name == "vae_fp32":
        kwargs = {"enc_fp32": True, "dec_fp32": True}
    return xin, kwargs, uninstall


def run_image(runner, x, hw):
    """All raw predictions for one image: {condition: (pred[H,W] np.float32, times)}."""
    import numpy as np
    import torch

    out = {}
    for name in runner.conditions:
        if name == "flip_tta" or name.startswith("ch"):
            continue
        xin, kwargs, uninstall = setup_condition(name, x)
        try:
            pixels, times = runner.forward(xin, **kwargs)
        finally:
            if uninstall is not None:
                uninstall()
        pixels = resize_output(pixels, hw)  # [official mean, ch0, ch1, ch2]
        out[name] = (pixels[0].numpy(), times)
        if name == "mean":
            channels = pixels[1:]
            out["ch_mean_fp32"] = (channels.mean(0).numpy(), {})
            out["ch_median"] = (channels.median(0).values.numpy(), {})
            for c in range(3):
                out[f"ch{c}"] = (channels[c].numpy(), {})
            out["_channels"] = channels.numpy()
    if "flip_tta" in runner.conditions:
        pixels, times = runner.forward(torch.flip(x, dims=[-1]))
        flipped = torch.flip(pixels, dims=[-1])[0].numpy()
        base, tb = out["mean"]
        pred = (base.astype(np.float64) + flipped) / 2
        out["flip_tta"] = (pred.astype(np.float32),
                           {k: tb[k] + times[k] for k in times})
    return out


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--quant", choices=["4bit", "8bit", "none", "predeq", "predeqc"], required=True,
                   help="predeq: NF4 pre-dequantized once (bit-identical to 4bit); predeqc: + torch.compile")
    p.add_argument("--split", choices=["train", "test"], default="train")
    p.add_argument("--dataset", choices=["nyuv2", "diode"], default="nyuv2")
    p.add_argument("--n", type=int, default=100)
    p.add_argument("--conditions", default="full", help="full | short | comma list")
    p.add_argument("--check-api", action="store_true",
                   help="assert our forward == methods.api predict (sample, seed 2025) on image 1")
    args = p.parse_args()
    conditions = {"full": FULL, "short": SHORT}.get(args.conditions, args.conditions.split(","))

    patch_quantization("4bit" if args.quant.startswith("predeq") else args.quant)
    import numpy as np
    from methods.api import DepthExperiment, prepare_image
    from methods.common import data_dir, new_run, write_json

    global DATASET
    DATASET = args.dataset
    rows, indices = select(args.split, args.n)
    settings = {"script": "methods/inference/screen.py", "dataset": DATASET, "quant": args.quant, "split": args.split,
                "n": args.n, "conditions": conditions, "indices": indices}
    prefix = "" if DATASET == "nyuv2" else f"{DATASET}_"
    run = new_run(f"screen_{prefix}{args.quant}_{args.split}", settings)
    print(f"RUN_DIR={run}", flush=True)
    api = DepthExperiment(DATASET, run)
    runner = Runner(api)
    runner.conditions = conditions
    if args.quant.startswith("predeq"):
        import torch
        from marigoldv2.core.registry import get
        from methods.inference.acceleration import predequant

        diffuser = get("network_components", "Diffuser")
        x_probe = prepare_image(data_dir() / DATASET / rows[indices[0]][0], DATASET)
        keep = predequant.probe_single_token(diffuser, lambda: runner.forward(x_probe))
        stats = predequant.convert(diffuser, keep)
        if args.quant == "predeqc":
            diffuser.forward = torch.compile(diffuser.forward, dynamic=False)
        write_json(run / "predequant.json", {k: v for k, v in stats.items() if k != "kept_nf4"})
    ds = gt_dataset(args.split)
    cache = run / "predictions"
    cache.mkdir()

    if args.check_api:
        image = data_dir() / DATASET / rows[indices[0]][0]
        ref = api.predict(image, 1, [2025], "sample", 1)[0]
        mine = runner.forward(prepare_image(image, DATASET), mode="sample", seed=2025)[0][0].numpy()
        same = bool(np.array_equal(ref, mine))
        write_json(run / "api_check.json", {"bitwise_equal": same,
                                            "max_abs_diff": float(np.abs(ref - mine).max())})
        print(f"API_CHECK bitwise_equal={same}", flush=True)
        if not same:
            raise RuntimeError("Own forward differs from methods.api predict; stop")

    # Warm-up on the first image so kernel set-up is not timed.
    x0 = prepare_image(data_dir() / DATASET / rows[indices[0]][0], DATASET)
    run_image(runner, x0, tuple(x0.shape[-2:]))

    fields = ["split", "index", "rgb", "quant", "condition", "absrel", "delta1", "delta2",
              "delta3", "rmse", "t_enc", "t_dit", "t_dec", "t_total"]
    out_csv = run / "metrics.csv"
    start = time.perf_counter()
    with out_csv.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        for k, index in enumerate(indices):
            rgb = rows[index][0]
            x = prepare_image(data_dir() / DATASET / rgb, DATASET)
            item = ds[index]
            gt = item["depth_raw_linear"].squeeze().numpy()
            mask = item["valid_mask_raw"].squeeze().numpy().astype(bool)
            if not str(item.get("rgb_relative_path", rgb)).endswith(rgb):
                raise RuntimeError("GT/RGB order mismatch")
            preds = run_image(runner, x, tuple(x.shape[-2:]))
            channels = preds.pop("_channels")
            save = {}
            for name, (pred, times) in preds.items():
                metrics = score(pred, gt, mask)
                total = sum(times.values()) if times else None
                writer.writerow({"split": args.split, "index": index, "rgb": rgb,
                                 "quant": args.quant, "condition": name, **metrics,
                                 **{t: times.get(t) for t in ("t_enc", "t_dit", "t_dec")},
                                 "t_total": total})
                save[name] = pred.astype(np.float16)
            np.savez_compressed(cache / f"{index:04d}.npz", channels=channels.astype(np.float16), **save)
            f.flush()
            print(f"[{k + 1}/{len(indices)}] index={index} {time.perf_counter() - start:.0f}s", flush=True)
    write_json(run / "status.json", {"status": "complete", "n": len(indices),
                                     "wall_seconds": time.perf_counter() - start})
    print(run, flush=True)


if __name__ == "__main__":
    main()
