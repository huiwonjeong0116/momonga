"""(explore.py with the `_txt` / `_tT` parsing fixed; explore.py crashed before writing results.)
Second round of inference-time ideas (frozen Marigold V2, NF4 DiT, posterior mean).

Conditions (raw predictions saved at the original resolution, float16):
  resL               input resized to L x 3L/4 (as screen.py)
  resL_flip          horizontally flipped input, output flipped back (no averaging here)
  resL_tT            DiT timestep T/1000 instead of the trained 499/1000
  resL_ctxK          prompt context K (0..7) of the official realimg512 embeddings; inference
                     uses context 0 (batch 1), training also used context 0 (batch size 1)
  resL_txt           text-only prompt embeddings (qwen_depth, 1 context)
  tileS_GYxGX        input upscaled to S x 3S/4, GY x GX overlapping 768x576 tiles, each tile
                     affinely aligned (least squares) to the res768 whole-image prediction,
                     blended with linear edge ramps; saved: mosaic resized to the original size
Selection data: NYU train (select('train', n)) and DIODE dev = first `n` of the hashed val
order; final test = NYU test / DIODE val minus dev (`--split rest`).

Usage: python -m methods.inference.augmentation.explore2 --dataset nyuv2 --split train --n 100 --conditions res768,res768_t400
"""

from __future__ import annotations

import argparse
import contextlib
import csv
import os
import time

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
os.environ.setdefault("MARIGOLD_RUN_OWNER", "mskim")

TILE_HW = (576, 768)


class Step:
    """QwenImageEdit2509Step.__call__ with a free timestep and prompt embeddings."""

    def __init__(self, official, embeds=None, mask=None, t_int=499):
        self.official, self.t_int = official, t_int
        self.embeds = official.prompt_embeds_cpu[:1] if embeds is None else embeds
        self.mask = official.prompt_mask_cpu[:1] if mask is None else mask

    def __call__(self, batch):
        import torch
        from diffusers import QwenImageEditPipeline
        from marigoldv2.core.registry import get

        diffuser, vae = get("network_components", "Diffuser"), get("network_components", "VAE")
        model_input = batch["out"]["lat_encoding"]
        x4 = model_input[:, :, 0]
        B, C, H, W = x4.shape
        device, bf16 = next(diffuser.parameters()).device, torch.bfloat16
        embeds = self.embeds.to(device=device, dtype=bf16)
        mask = self.mask.to(device=device, dtype=torch.bool)
        packed = QwenImageEditPipeline._pack_latents(x4, batch_size=B, num_channels_latents=C,
                                                     height=H, width=W).to(bf16)
        timestep = torch.full((B,), float(self.t_int), device=device, dtype=bf16) / 1000.0
        kwargs = dict(hidden_states=packed, timestep=timestep, encoder_hidden_states=embeds,
                      encoder_hidden_states_mask=mask, img_shapes=[[(1, H // 2, W // 2)]] * B,
                      txt_seq_lens=mask.sum(dim=1).tolist(), guidance=None,
                      attention_kwargs=getattr(diffuser, "attention_kwargs", None) or {})
        ctx = diffuser.cache_context("cond") if hasattr(diffuser, "cache_context") else contextlib.nullcontext()
        with ctx:
            pred = diffuser(**kwargs, return_dict=False)[0]
        td = vae.config.get("temperal_downsample", None)
        f = 2 ** len(td) if td is not None else 8
        pred = QwenImageEditPipeline._unpack_latents(pred, height=H * f, width=W * f, vae_scale_factor=f)
        batch["out"]["lat_encoding"] = model_input.to(vae.dtype) - pred.to(vae.dtype)


def load_embeds(prefix, k=0):
    import torch
    from marigoldv2.core.registry import REGISTRY

    d = REGISTRY["cfg"].paths.embed_dir
    e = torch.load(os.path.join(d, f"{prefix}_prompt_embeds.pt"), map_location="cpu", weights_only=False)
    m = torch.load(os.path.join(d, f"{prefix}_prompt_mask.pt"), map_location="cpu", weights_only=False)
    m = m > 0 if m.dtype != torch.bool else m
    n = int(m[k].sum())
    return e[k:k + 1, :n].contiguous(), m[k:k + 1, :n].contiguous()


def ramp(h, w):
    import torch

    y = torch.minimum(torch.arange(h) + 1, h - torch.arange(h)).float()
    x = torch.minimum(torch.arange(w) + 1, w - torch.arange(w)).float()
    return torch.minimum(y[:, None] / (h / 2), x[None, :] / (w / 2)).clamp(max=1.0)


def positions(total, size, n):
    if n == 1:
        return [(total - size) // 2]
    return [round(i * (total - size) / (n - 1)) for i in range(n)]


class Explorer:
    def __init__(self, runner):
        self.runner = runner
        self.official = runner.steps["QwenImageEdit2509Step"]
        self.embeds = {}

    def forward(self, x, step=None):
        """Decoded official-mean channel [H,W] float32 CPU and timings."""
        if step is None:
            pixels, times = self.runner.forward(x)
        else:
            self.runner.steps["QwenImageEdit2509Step"] = step
            try:
                pixels, times = self.runner.forward(x)
            finally:
                self.runner.steps["QwenImageEdit2509Step"] = self.official
        return pixels[0], times

    def condition(self, name, x, cache):
        """Prediction at the input size of `name` (torch [h,w]) and timings."""
        import torch
        from methods.inference.screen import resize_input, resolution, resize_output

        if name.startswith("tile"):
            return self.tiles(name, x, cache)
        base, _, mod = name.partition("_")
        hw = resolution(int(base[3:]))
        xin = resize_input(x, hw) if hw != tuple(x.shape[-2:]) else x
        step = None
        if mod == "flip":
            p, t = self.forward(torch.flip(xin, dims=[-1]))
            return torch.flip(p, dims=[-1]), t
        if mod.startswith("t") and mod[1:].isdigit():
            step = Step(self.official, t_int=int(mod[1:]))
        elif mod.startswith("ctx"):
            k = int(mod[3:])
            e, m = self.official.prompt_embeds_cpu[k:k + 1], self.official.prompt_mask_cpu[k:k + 1]
            step = Step(self.official, e.contiguous(), m.contiguous())
        elif mod == "txt":
            if "txt" not in self.embeds:
                self.embeds["txt"] = load_embeds("qwen_edit_2509_qwen_depth")
            step = Step(self.official, *self.embeds["txt"])
        elif mod:
            raise ValueError(name)
        return self.forward(xin, step)

    def tiles(self, name, x, cache):
        import torch
        import torch.nn.functional as F
        from methods.inference.screen import resize_input, resolution

        s, grid = name[4:].split("_")
        gy, gx = map(int, grid.split("x"))
        H, W = resolution(int(s))
        if "res768" not in cache:
            cache["res768"] = self.condition("res768", x, cache)
        anchor = F.interpolate(cache["res768"][0][None, None], size=(H, W), mode="bilinear",
                               align_corners=False)[0, 0]
        xin = resize_input(x, (H, W)) if (H, W) != tuple(x.shape[-2:]) else x
        th, tw = TILE_HW
        acc, wsum = torch.zeros(H, W), torch.zeros(H, W)
        w = ramp(th, tw)
        times = {"t_enc": 0.0, "t_dit": 0.0, "t_dec": 0.0}
        for y0 in positions(H, th, gy):
            for x0 in positions(W, tw, gx):
                p, t = self.forward(xin[..., y0:y0 + th, x0:x0 + tw].contiguous())
                for k in times:
                    times[k] += t[k]
                g = anchor[y0:y0 + th, x0:x0 + tw]
                A = torch.stack([p.flatten().double(), torch.ones(p.numel(), dtype=torch.float64)], 1)
                a, b = torch.linalg.lstsq(A, g.flatten().double()[:, None]).solution.flatten().tolist()
                acc[y0:y0 + th, x0:x0 + tw] += w * (a * p + b)
                wsum[y0:y0 + th, x0:x0 + tw] += w
        return acc / wsum, times


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--dataset", choices=["nyuv2", "diode"], default="nyuv2")
    p.add_argument("--split", choices=["train", "test", "dev", "rest"], default="train")
    p.add_argument("--n", type=int, default=100, help="train/test/dev: first n of the hashed order")
    p.add_argument("--dev-n", type=int, default=100, help="size of the DIODE dev subset")
    p.add_argument("--conditions", required=True)
    p.add_argument("--check-official", action="store_true",
                   help="assert Step(t=499, ctx 0) == official step on the first image")
    a = p.parse_args()
    conditions = a.conditions.split(",")

    from methods.inference import screen
    screen.patch_quantization("4bit")
    screen.DATASET = a.dataset
    import numpy as np
    import torch
    from methods.api import DepthExperiment, prepare_image
    from methods.common import data_dir, new_run, write_json

    base_split = "train" if a.split == "train" else "test"
    rows, order = screen.select(base_split, 10 ** 9)
    if a.split in ("train", "test"):
        indices = order[:a.n]
    elif a.split == "dev":
        indices = order[:a.dev_n]
    else:  # rest = held-out test: everything except the dev subset
        indices = order[a.dev_n:] if a.dataset == "diode" else order
    indices = sorted(indices) if a.split == "rest" else indices
    tag = a.dataset if a.dataset == "nyuv2" else a.dataset
    run = new_run(f"explore_{tag}_{a.split}", {"script": "methods/inference/augmentation/explore2.py", "dataset": a.dataset,
                                                 "split": a.split, "conditions": conditions,
                                                 "indices": indices})
    print(f"RUN_DIR={run}", flush=True)
    runner = screen.Runner(DepthExperiment(a.dataset, run))
    ex = Explorer(runner)
    ds = screen.gt_dataset(base_split)
    (run / "predictions").mkdir()

    x0 = prepare_image(data_dir() / a.dataset / rows[indices[0]][0], a.dataset)
    if a.check_official:
        ref = ex.forward(x0)[0]
        mine = ex.forward(x0, Step(ex.official))[0]
        same = bool(torch.equal(ref, mine))
        write_json(run / "official_check.json", {"bitwise_equal": same})
        print(f"OFFICIAL_CHECK bitwise_equal={same}", flush=True)
        if not same:
            raise RuntimeError("Own step differs from the official step")
    for name in dict.fromkeys(["res768"] + conditions):  # warm-up every shape
        ex.condition(name, x0, {})

    fields = ["split", "index", "rgb", "condition", "absrel", "delta1", "delta2", "delta3", "rmse",
              "t_enc", "t_dit", "t_dec", "t_total"]
    start = time.perf_counter()
    with (run / "metrics.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        for k, index in enumerate(indices):
            rgb = rows[index][0]
            x = prepare_image(data_dir() / a.dataset / rgb, a.dataset)
            item = ds[index]
            if not str(item.get("rgb_relative_path", rgb)).endswith(rgb):
                raise RuntimeError("GT/RGB order mismatch")
            gt = item["depth_raw_linear"].squeeze().numpy()
            mask = item["valid_mask_raw"].squeeze().numpy().astype(bool)
            hw = tuple(x.shape[-2:])
            cache, save = {}, {}
            for name in conditions:
                if name not in cache:
                    cache[name] = ex.condition(name, x, cache)
                pred, times = cache[name]
                pred = screen.resize_output(pred[None], hw)[0].numpy()
                m = screen.score(pred, gt, mask)
                writer.writerow({"split": a.split, "index": index, "rgb": rgb, "condition": name, **m,
                                 **times, "t_total": sum(times.values())})
                save[name] = pred.astype(np.float16)
            np.savez_compressed(run / "predictions" / f"{index:04d}.npz", **save)
            f.flush()
            print(f"[{k + 1}/{len(indices)}] index={index} {time.perf_counter() - start:.0f}s", flush=True)
    write_json(run / "status.json", {"status": "complete", "n": len(indices),
                                     "wall_seconds": time.perf_counter() - start})
    print(run, flush=True)


if __name__ == "__main__":
    main()
