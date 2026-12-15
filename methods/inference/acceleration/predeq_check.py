"""Check that pre-dequantized NF4 reproduces NF4: per-block outputs, DiT output, depth map,
LoRA/bias/compute-dtype signature, latency, peak VRAM, conversion time.

Usage: python -m methods.inference.acceleration.predeq_check [--n 3] [--res 640,768]
"""

from __future__ import annotations

import argparse
import json
import os
import time

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
os.environ.setdefault("MARIGOLD_RUN_OWNER", "mskim")


def capture(diffuser, store):
    hooks = []

    def save(name):
        def hook(_m, _i, out):
            tensors = out if isinstance(out, (tuple, list)) else (out,)
            store[name] = [t.detach().clone() for t in tensors if hasattr(t, "detach")]
        return hook

    for i, block in enumerate(diffuser.transformer_blocks):
        hooks.append(block.register_forward_hook(save(f"block{i:02d}")))
    hooks.append(diffuser.register_forward_hook(save("dit_out")))
    return hooks


def diff(a, b):
    import torch

    d = (a.float() - b.float()).abs()
    scale = b.float().abs().mean().clamp_min(1e-12)
    return {"bitwise_equal": bool(torch.equal(a, b)), "max_abs": float(d.max()),
            "mean_abs": float(d.mean()), "mean_abs_rel_to_mean_mag": float(d.mean() / scale)}


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--n", type=int, default=3)
    p.add_argument("--res", default="640,768")
    p.add_argument("--repeats", type=int, default=3)
    a = p.parse_args()

    from methods.inference.screen import (patch_quantization, select, Runner, resize_input,
                                   resolution, resize_output, gt_dataset, score)
    patch_quantization("4bit")
    import numpy as np
    import torch
    from marigoldv2.core.registry import get
    from methods.api import DepthExperiment, prepare_image
    from methods.common import data_dir, new_run, write_json
    from methods.inference.acceleration import predequant

    rows, indices = select("train", a.n)
    res_list = [int(r) for r in a.res.split(",")]
    run = new_run("predeq_check", {"script": "methods/inference/acceleration/predeq_check.py", "indices": indices,
                                   "res": res_list, "repeats": a.repeats})
    print(f"RUN_DIR={run}", flush=True)
    torch.cuda.reset_peak_memory_stats()
    t0 = time.perf_counter()
    api = DepthExperiment("nyuv2", run)
    runner = Runner(api)
    load_seconds = time.perf_counter() - t0
    diffuser = get("network_components", "Diffuser")
    ds = gt_dataset("train")

    inputs = {}
    for index in indices:
        x = prepare_image(data_dir() / "nyuv2" / rows[index][0], "nyuv2")
        for r in res_list:
            inputs[(index, r)] = x if r == 640 else resize_input(x, resolution(r))

    def run_all(tag):
        records, outputs = {}, {}
        for (index, r), x in inputs.items():
            runner.forward(x)  # warm-up for this shape (also sets bnb compute dtypes)
            store = {}
            hooks = capture(diffuser, store)
            pixels, _ = runner.forward(x)
            for h in hooks:
                h.remove()
            times = []
            torch.cuda.reset_peak_memory_stats()
            for _ in range(a.repeats):
                times.append(runner.forward(x)[1])
            peak = torch.cuda.max_memory_allocated() / 2**30
            hw = tuple(inputs[(index, 640)].shape[-2:]) if (index, 640) in inputs else (480, 640)
            depth = resize_output(pixels, hw)[0].numpy()
            item = ds[index]
            metrics = score(depth, item["depth_raw_linear"].squeeze().numpy(),
                            item["valid_mask_raw"].squeeze().numpy().astype(bool))
            outputs[(index, r)] = {"store": {k: [t.cpu() for t in v] for k, v in store.items()},
                                   "depth": depth}
            records[f"{index}@{r}"] = {
                "absrel": metrics["absrel"], "rmse": metrics["rmse"],
                "t_dit_median": float(np.median([t["t_dit"] for t in times])),
                "t_total_median": float(np.median([sum(t.values()) for t in times])),
                "peak_gb_during_forward": peak}
            print(tag, index, r, records[f"{index}@{r}"], flush=True)
        return records, outputs

    sig_before = predequant.lora_signature(diffuser)
    mem_nf4 = torch.cuda.memory_allocated() / 2**30
    rec_nf4, out_nf4 = run_all("nf4")
    first = next(iter(inputs.values()))
    keep = predequant.probe_single_token(diffuser, lambda: runner.forward(first))
    stats = predequant.convert(diffuser, keep)
    mem_pre = torch.cuda.memory_allocated() / 2**30
    sig_after = predequant.lora_signature(diffuser)
    rec_pre, out_pre = run_all("predeq")

    sig_diff = [n for n in sig_before
                if {k: v for k, v in sig_before[n].items() if k != "base_type"}
                != {k: v for k, v in sig_after[n].items() if k != "base_type"}]
    comparison = {}
    for key in out_nf4:
        a_, b_ = out_nf4[key], out_pre[key]
        blocks = {}
        for name in a_["store"]:
            blocks[name] = [diff(x, y) for x, y in zip(b_["store"][name], a_["store"][name])]
        dep = diff(torch.from_numpy(b_["depth"]), torch.from_numpy(a_["depth"]))
        comparison[f"{key[0]}@{key[1]}"] = {
            "depth": dep,
            "dit_out": blocks.pop("dit_out"),
            "all_blocks_bitwise_equal": all(d["bitwise_equal"] for v in blocks.values() for d in v),
            "max_block_abs": max(d["max_abs"] for v in blocks.values() for d in v),
            "first_nonequal_block": next((n for n, v in sorted(blocks.items())
                                          if not all(d["bitwise_equal"] for d in v)), None),
        }
    result = {
        "bitsandbytes": __import__("bitsandbytes").__version__,
        "peft": __import__("peft").__version__,
        "load_seconds_nf4": load_seconds,
        "conversion": stats,
        "allocated_gb_after_load_nf4": mem_nf4,
        "allocated_gb_after_conversion": mem_pre,
        "lora_layers": len(sig_before),
        "lora_signature_changed_layers": sig_diff,
        "base_types_after": sorted({v["base_type"] for v in sig_after.values()}),
        "metrics_nf4": rec_nf4, "metrics_predeq": rec_pre, "comparison": comparison,
    }
    write_json(run / "predeq_check.json", result)
    print(json.dumps({k: v for k, v in result.items() if k not in ("comparison",)}, indent=1), flush=True)
    print(json.dumps({k: {kk: vv for kk, vv in v.items() if kk != "dit_out"} for k, v in comparison.items()},
                     indent=1), flush=True)


if __name__ == "__main__":
    main()
