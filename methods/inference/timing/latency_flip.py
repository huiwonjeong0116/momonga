"""Interleaved latency A/B for flip test-time augmentation (2 views) on a shared GPU.

Conditions (all posterior mean, timed: input resize + VAE encode + DiT + VAE decode + flip back
+ aligned mean + output resize, CUDA synced; rotated order per image and repeat):
  official   NF4, 640 input, posterior sample seed 2025 (the official default)
  single     768 input, one view
  seq        768 input + flipped view, two sequential forwards
  batch      768 input + flipped view in one batch of 2 (prompt context 0 for both views)
--weights nf4 | predeqc (pre-dequantized NF4, bit-identical, + torch.compile of the DiT forward).
Also records max |batch - seq| of the final prediction (batching may round differently).

Usage: python -m methods.inference.timing.latency_flip [--n 50] [--repeats 3] [--weights predeqc]
"""

from __future__ import annotations

import argparse
import csv
import os
import time

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
os.environ.setdefault("MARIGOLD_RUN_OWNER", "mskim")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--n", type=int, default=50)
    p.add_argument("--repeats", type=int, default=3)
    p.add_argument("--weights", choices=["nf4", "predeqc"], default="nf4")
    a = p.parse_args()

    from methods.inference import screen
    screen.patch_quantization("4bit")
    import numpy as np
    import torch
    from marigoldv2.core.registry import get
    from methods.api import DepthExperiment, prepare_image
    from methods.common import data_dir, new_run, write_json
    from methods.inference.acceleration import predequant
    from methods.inference.ensemble import align
    from methods.inference.augmentation.explore2 import Step

    rows, order = screen.select("test", 10 ** 9)
    indices = order[:a.n]
    run = new_run(f"latency_flip_{a.weights}", {"script": "methods/inference/timing/latency_flip.py", "indices": indices,
                                                "repeats": a.repeats, "weights": a.weights})
    print(f"RUN_DIR={run}", flush=True)
    runner = screen.Runner(DepthExperiment("nyuv2", run))
    official_step = runner.steps["QwenImageEdit2509Step"]
    diffuser, vae = get("network_components", "Diffuser"), get("network_components", "VAE")
    x0 = prepare_image(data_dir() / "nyuv2" / rows[indices[0]][0], "nyuv2")
    if a.weights == "predeqc":
        keep = predequant.probe_single_token(diffuser, lambda: runner.forward(x0))
        predequant.convert(diffuser, keep)
        diffuser.forward = torch.compile(diffuser.forward, dynamic=False)
    e0, m0 = official_step.prompt_embeds_cpu[:1], official_step.prompt_mask_cpu[:1]
    step2 = Step(official_step, e0.expand(2, -1, -1).contiguous(), m0.expand(2, -1).contiguous())
    hw768 = screen.resolution(768)

    def forward_batch(xb):
        """Official-mean channel for a batch [B,3,H,W] -> [B,H,W] (GPU)."""
        enc = runner.steps["QwenImageEncode"]
        enc.mode, enc.temperature = "mean", 1.0
        batch = {"rgb_norm": xb.clone(), "out": {}}
        with torch.no_grad():
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                enc(batch)
                step2(batch)
                runner.steps["QwenImageDecode"](batch)
        return batch["out"]["pixel_pred"].mean(dim=1).float()

    def infer(x, cond):
        hw = tuple(x.shape[-2:])
        torch.cuda.synchronize()
        t = time.perf_counter()
        if cond == "official":
            out = runner.forward(x, mode="sample", seed=2025)[0][0]
        else:
            xin = screen.resize_input(x, hw768)
            if cond == "single":
                out = runner.forward(xin)[0][0]
            elif cond == "seq":
                p0 = runner.forward(xin)[0][0].numpy()
                p1 = torch.flip(runner.forward(torch.flip(xin, dims=[-1]))[0][0], dims=[-1]).numpy()
                out = torch.from_numpy((p0 + align(p1, p0)) / 2)
            else:
                pb = forward_batch(torch.cat([xin, torch.flip(xin, dims=[-1])])).cpu()
                p0, p1 = pb[0].numpy(), torch.flip(pb[1], dims=[-1]).numpy()
                out = torch.from_numpy((p0 + align(p1, p0)) / 2)
            out = screen.resize_output(out[None], hw)[0]
        torch.cuda.synchronize()
        return time.perf_counter() - t, out

    conds = ["official", "single", "seq", "batch"]
    t0 = time.perf_counter()
    for c in conds:
        infer(x0, c)
    warm = time.perf_counter() - t0
    rows_out, diffs = [], []
    for k, index in enumerate(indices):
        x = prepare_image(data_dir() / "nyuv2" / rows[index][0], "nyuv2")
        outs = {}
        for r in range(a.repeats):
            s = (k + r) % len(conds)
            for c in conds[s:] + conds[:s]:
                sec, out = infer(x, c)
                outs.setdefault(c, out)
                rows_out.append({"index": index, "repeat": r, "condition": c, "seconds": sec})
        diffs.append(float((outs["batch"] - outs["seq"]).abs().max()))
        print(f"[{k + 1}/{len(indices)}] index={index}", flush=True)
    with (run / "latency.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows_out[0]))
        w.writeheader()
        w.writerows(rows_out)
    med = {c: np.array([np.median([r["seconds"] for r in rows_out if r["index"] == i and r["condition"] == c])
                        for i in indices]) for c in conds}
    rng = np.random.default_rng(0)
    boot = rng.integers(0, len(indices), (5000, len(indices)))
    summary = {"weights": a.weights, "warmup_seconds": warm, "max_abs_batch_minus_seq": max(diffs),
               "reference": "official"}
    for c in conds:
        b = med[c][boot].mean(1) / med["official"][boot].mean(1)
        summary[c] = {"mean_seconds": float(med[c].mean()), "ratio_to_official": float(med[c].mean() / med["official"].mean()),
                      "ci95": [float(np.percentile(b, 2.5)), float(np.percentile(b, 97.5))]}
        print(c, summary[c], flush=True)
    write_json(run / "status.json", {"status": "complete", **summary})


if __name__ == "__main__":
    main()
