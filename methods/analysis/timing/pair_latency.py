"""Interleaved latency of the two-pass pair on a shared GPU (plain NF4 implementation, LoRA not merged).

Conditions, timed end to end with CUDA synced (input resize + VAE encode + DiT + VAE decode + output resize; the
pair adds the in-place swap to the Stage-1 tensors and back, the flip, the least-squares alignment and the mean):
  official   the official default forward (posterior sample, seed 2025)
  single     --first, one pass (methods/inference/variants/explore9.py condition)
  pair       --first plus --second, merged as  first + 0.5 (align(second, first) - first)
Order rotated per image and repeat. Ratios use the per-image median over repeats; bootstrap over images (5000).
This is the plain implementation: methods/inference folder 17 (pre-dequantised weights, compile, merged LoRA) is faster
for every condition, so only the ratios pair / single and second / single carry over, as estimates.

Usage: python -m methods.analysis.timing.pair_latency --dataset nyuv2 --first res768 --second res512_c.rp150.s1.f [--n 30] [--repeats 3]
"""

from __future__ import annotations

import argparse
import csv
import os
import time

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
os.environ.setdefault("MARIGOLD_RUN_OWNER", "hwjeong")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--dataset", choices=["nyuv2", "diode"], required=True)
    p.add_argument("--first", required=True)
    p.add_argument("--second", required=True)
    p.add_argument("--n", type=int, default=30)
    p.add_argument("--repeats", type=int, default=3)
    a = p.parse_args()

    from methods.inference import screen
    screen.patch_quantization("4bit")
    screen.DATASET = a.dataset
    import numpy as np
    import torch
    from methods.api import DepthExperiment, prepare_image
    from methods.common import data_dir, new_run, write_json
    from methods.inference.ensemble import align
    from methods.inference.variants.explore9 import Explorer9

    rows, order = screen.select("test", 10 ** 9)
    indices = order[:a.n]
    run = new_run(f"pair_latency_{a.dataset}", {
        "script": "methods/analysis/timing/pair_latency.py", "dataset": a.dataset, "first": a.first, "second": a.second,
        "indices": indices, "repeats": a.repeats, "implementation": "NF4 DiT, LoRA not merged, no compile",
        "official": "runner.forward(x, mode='sample', seed=2025)"})
    print(f"RUN_DIR={run}", flush=True)
    runner = screen.Runner(DepthExperiment(a.dataset, run))
    ex = Explorer9(runner)

    def infer(x, cond):
        hw = tuple(x.shape[-2:])
        torch.cuda.synchronize()
        t = time.perf_counter()
        if cond == "official":
            out = runner.forward(x, mode="sample", seed=2025)[0][0]
        else:
            out = screen.resize_output(ex.condition(a.first, x, {})[0][None], hw)[0]
            if cond == "pair":
                p0 = out.numpy()
                p1 = screen.resize_output(ex.condition(a.second, x, {})[0][None], hw)[0].numpy()
                out = torch.from_numpy(p0 + 0.5 * (align(p1, p0) - p0))
        torch.cuda.synchronize()
        return time.perf_counter() - t

    conds = ["official", "single", "pair"]
    x0 = prepare_image(data_dir() / a.dataset / rows[indices[0]][0], a.dataset)
    for c in conds:
        infer(x0, c)
    out = []
    for k, index in enumerate(indices):
        x = prepare_image(data_dir() / a.dataset / rows[index][0], a.dataset)
        for r in range(a.repeats):
            s = (k + r) % len(conds)
            for c in conds[s:] + conds[:s]:
                out.append({"index": index, "repeat": r, "condition": c, "seconds": infer(x, c)})
        print(f"[{k + 1}/{len(indices)}] index={index}", flush=True)
    with (run / "latency.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(out[0]))
        w.writeheader()
        w.writerows(out)
    med = {c: np.array([np.median([r["seconds"] for r in out if r["index"] == i and r["condition"] == c])
                        for i in indices]) for c in conds}
    boot = np.random.default_rng(0).integers(0, len(indices), (5000, len(indices)))
    summary = {"mean_seconds": {c: float(med[c].mean()) for c in conds}}
    for name, num, den in (("single/official", "single", "official"), ("pair/official", "pair", "official"),
                           ("pair/single", "pair", "single")):
        b = med[num][boot].mean(1) / med[den][boot].mean(1)
        summary[name] = {"ratio": float(med[num].mean() / med[den].mean()),
                         "ci95": [float(np.percentile(b, 2.5)), float(np.percentile(b, 97.5))]}
        print(name, summary[name], flush=True)
    write_json(run / "status.json", {"status": "complete", **summary})


if __name__ == "__main__":
    main()
