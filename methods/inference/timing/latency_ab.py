"""Interleaved latency A/B on a shared GPU: NF4 vs pre-dequantized, 640 vs 768.

Both weight versions stay in memory; a flag switches every Linear4bit between the
original bitsandbytes layer and its dense copy, and the conditions are timed in a
rotating order per image, so load from other users hits all conditions alike.
Timed span = input resize + VAE encode + DiT + VAE decode + output resize (CUDA synced).

Usage: python -m methods.inference.timing.latency_ab [--split test] [--n 50] [--repeats 3]
       [--conds nf4:mean,nf4:res768,predeq:mean,predeq:res768_tome50_b10-49]
Each condition = weights (nf4 | predeq | predeqc) : screen.py condition name; the first is the reference.
predeqc = pre-dequantized weights + torch.compile of the DiT forward (dense path only).
"""

from __future__ import annotations

import argparse
import csv
import os
import time

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
os.environ.setdefault("MARIGOLD_RUN_OWNER", "mskim")

MODE = {"dense": False, "compiled": False}


def make_switchable(model, keep):
    import bitsandbytes as bnb
    import torch.nn as nn
    from methods.inference.acceleration.predequant import PreDequantLinear4bit

    class Switch(nn.Module):
        def __init__(self, orig):
            super().__init__()
            self.orig, self.dense = orig, PreDequantLinear4bit(orig)

        def forward(self, x):
            return self.dense(x) if MODE["dense"] else self.orig(x)

    n = 0
    for name, m in list(model.named_modules()):
        if isinstance(m, bnb.nn.Linear4bit) and name not in keep:
            parent_name, _, attr = name.rpartition(".")
            setattr(model.get_submodule(parent_name) if parent_name else model, attr, Switch(m))
            n += 1
    return n


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--split", default="test")
    p.add_argument("--n", type=int, default=50)
    p.add_argument("--repeats", type=int, default=3)
    p.add_argument("--conds", default="nf4:mean,nf4:res768,predeq:mean,predeq:res768")
    a = p.parse_args()

    from methods.inference.screen import patch_quantization, select, Runner, resize_output, setup_condition
    patch_quantization("4bit")
    import numpy as np
    import torch
    from marigoldv2.core.registry import get
    from methods.api import DepthExperiment, prepare_image
    from methods.common import data_dir, new_run, write_json
    from methods.inference.acceleration import predequant

    rows, indices = select(a.split, a.n)
    run = new_run("latency_ab", {"script": "methods/inference/timing/latency_ab.py", "split": a.split,
                                 "indices": indices, "repeats": a.repeats})
    print(f"RUN_DIR={run}", flush=True)
    runner = Runner(DepthExperiment("nyuv2", run))
    diffuser = get("network_components", "Diffuser")
    x0 = prepare_image(data_dir() / "nyuv2" / rows[indices[0]][0], "nyuv2")
    keep = predequant.probe_single_token(diffuser, lambda: runner.forward(x0))
    modes = {m for m, _ in [tuple(c.split(":", 1)) for c in a.conds.split(",")]}
    if "nf4" in modes:  # keep both weight versions (about 13 GB more) to interleave NF4
        converted = make_switchable(diffuser, keep)
    else:  # dense only: frees the NF4 copies
        converted = predequant.convert(diffuser, keep)["modules"]
    compile_seconds = None
    if any(m == "predeqc" for m, _ in [tuple(c.split(":", 1)) for c in a.conds.split(",")]):
        eager = diffuser.forward
        compiled = torch.compile(eager, dynamic=False)

        def dispatch(*args, **kwargs):
            return compiled(*args, **kwargs) if MODE["compiled"] else eager(*args, **kwargs)

        diffuser.forward = dispatch

    def infer(x, cond):
        hw = tuple(x.shape[-2:])
        torch.cuda.synchronize()
        t = time.perf_counter()
        xin, kwargs, uninstall = setup_condition(cond, x)
        try:
            pixels, _ = runner.forward(xin, **kwargs)
        finally:
            if uninstall is not None:
                uninstall()
        out = resize_output(pixels, hw)[0]
        torch.cuda.synchronize()
        return time.perf_counter() - t, out

    conds = [tuple(c.split(":", 1)) for c in a.conds.split(",")]
    def set_mode(mode):
        MODE["dense"] = mode in ("predeq", "predeqc")
        MODE["compiled"] = mode == "predeqc"

    t_warm = time.perf_counter()
    for mode, res in conds:  # warm-up every kernel shape (and compile)
        set_mode(mode)
        infer(x0, res)
    compile_seconds = time.perf_counter() - t_warm
    rows_out, compile_diffs = [], []
    for k, index in enumerate(indices):
        x = prepare_image(data_dir() / "nyuv2" / rows[index][0], "nyuv2")
        outs = {}
        for r in range(a.repeats):
            shift = (k + r) % len(conds)
            order = conds[shift:] + conds[:shift]
            for mode, res in order:
                set_mode(mode)
                sec, out = infer(x, res)
                outs.setdefault((mode, res), out)
                rows_out.append({"index": index, "repeat": r, "weights": mode, "res": res, "seconds": sec})
        for mode, res in conds:  # same condition with nf4 and predeq weights must agree bit for bit
            twin = ("nf4" if mode == "predeq" else "predeq", res)
            if mode in ("nf4", "predeq") and twin in outs and not torch.equal(outs[(mode, res)], outs[twin]):
                raise RuntimeError(f"Outputs differ at index {index}, {res}")
            if mode == "predeqc":  # compiled kernels may round differently: record, do not fail
                ref = outs.get(("predeq", res), outs.get(("nf4", res)))
                if ref is not None:
                    compile_diffs.append(float((outs[(mode, res)] - ref).abs().max()))
        print(f"[{k + 1}/{len(indices)}] index={index}", flush=True)
    with (run / "latency.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows_out[0]))
        w.writeheader()
        w.writerows(rows_out)
    med = {}
    for mode, res in conds:
        per_image = [np.median([r["seconds"] for r in rows_out
                                if r["index"] == i and r["weights"] == mode and r["res"] == res])
                     for i in indices]
        med[f"{mode}@{res}"] = per_image
    base = np.array(med[f"{conds[0][0]}@{conds[0][1]}"])
    summary = {"converted_layers": converted, "kept_nf4": len(keep), "warmup_and_compile_seconds": compile_seconds,
               "predeqc_max_abs_diff_raw_logdepth": max(compile_diffs) if compile_diffs else None,
               "nf4_predeq_twins_bitwise_equal": True, "reference": f"{conds[0][0]}@{conds[0][1]}"}
    rng = np.random.default_rng(0)
    for key, vals in med.items():
        ratio = np.array(vals) / base
        boot = [np.mean(np.array(vals)[s]) / np.mean(base[s])
                for s in rng.integers(0, len(base), (5000, len(base)))]
        summary[key] = {"mean_seconds": float(np.mean(vals)), "ratio_of_means": float(np.mean(vals) / base.mean()),
                        "ci95": [float(np.percentile(boot, 2.5)), float(np.percentile(boot, 97.5))],
                        "median_per_image_ratio": float(np.median(ratio))}
        print(key, summary[key], flush=True)
    write_json(run / "status.json", {"status": "complete", **summary})


if __name__ == "__main__":
    main()
