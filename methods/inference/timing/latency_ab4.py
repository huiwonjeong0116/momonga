"""(latency_ab3.py that skips LoRA layers whose base weight is still packed NF4; latency_ab3 crashed on such a layer
before timing anything. latency_ab3 = latency_ab2 with the modulation cache filled from the real forward.)
Interleaved latency A/B of exact speed-ups on top of the fast implementation (predeqc), NYU test images.

  vae2d   Qwen-Image VAE causal 3D convolutions on a single frame: the time axis is zero-padded on the past side
          only, so a kernel of time size 3 sees [0, 0, x] and only its last time slice touches the image. Such
          calls run as Conv2d with weight[:, :, -1] (exact in real arithmetic; cuDNN 2D and 3D kernels may round
          differently). Calls with a feature cache, time stride or more than one frame use the original code.
  modc    timestep modulation: every block's img_mod / txt_mod (SiLU + Linear 3072 -> 18432, left in NF4 by the
          fast implementation because their input is a single token) only depends on the timestep embedding,
          which is constant here (t = 0.499 for every image). Their outputs are computed once and reused
          (bit-identical; checked against a fresh computation on the warm-up image).

  merge   LoRA merged into the pre-dequantized weights: W' = bf16(W + s B A), computed in fp32 and rounded once.
          The PEFT layer (base output, clone, A and B matmuls, add) becomes one F.linear. Not bit-identical
          (one extra bf16 rounding). The merged copies are kept beside the unmerged ones (about 27 GB more).

Modes (weights / switches), each paired with an input condition of screen.py:
  nf4      official NF4 weights, no compile (reference for the official default `nf4:official_s2025`)
  predeqc  pre-dequantized NF4 + torch.compile of the DiT forward (the fast implementation of latency_ab.py)
  pvae     predeqc + vae2d       pmod  predeqc + modc       pboth  predeqc + vae2d + modc
  pall     predeqc + vae2d + modc + merge

Per image and repeat the conditions run in a rotated order, so load from other users hits all alike. The script
also scores every output against the NYU ground truth (AbsRel) and records max |output - predeqc output|.

Usage: python -m methods.inference.timing.latency_ab4 [--n 50] [--repeats 3]
       [--conds nf4:official_s2025,predeqc:res768,pvae:res768,pmod:res768,pboth:res768,pall:res768]
"""

from __future__ import annotations

import argparse
import csv
import time

SW = {"vae2d": False, "modc": False, "merge": False}


def install_merge(diffuser):
    """Wrap every PEFT LoRA layer: SW["merge"] -> one F.linear with the merged dense weight."""
    import torch
    import torch.nn as nn
    import torch.nn.functional as F
    from peft.tuners.lora import LoraLayer

    class Merged(nn.Module):
        def __init__(self, lora, weight, bias, compute_dtype):
            super().__init__()
            self.lora, self.compute_dtype = lora, compute_dtype
            self.weight = nn.Parameter(weight, requires_grad=False)
            self.bias = bias

        def forward(self, x, *args, **kwargs):
            if not SW["merge"]:
                return self.lora(x, *args, **kwargs)
            inp = x.dtype
            if self.compute_dtype is not None:
                x = x.to(self.compute_dtype)
            b = None if self.bias is None else self.bias.to(x.dtype)
            return F.linear(x, self.weight.to(x.dtype), b).to(inp)

    n, skipped = 0, []
    for name, m in list(diffuser.named_modules()):
        if not isinstance(m, LoraLayer) or not hasattr(m, "base_layer"):
            continue
        base = m.base_layer
        dense = getattr(base, "dense", base)  # latency_ab.Switch keeps the dense copy in .dense
        A0, B0 = m.lora_A["default"].weight, m.lora_B["default"].weight
        if (not hasattr(dense, "weight") or tuple(dense.weight.shape) != (B0.shape[0], A0.shape[1])
                or list(m.active_adapters) != ["default"]):
            skipped.append(name)
            continue
        A, B, s = m.lora_A["default"].weight, m.lora_B["default"].weight, m.scaling["default"]
        with torch.no_grad():
            w = (dense.weight.float() + s * (B.float() @ A.float())).to(dense.weight.dtype)
        parent_name, _, attr = name.rpartition(".")
        parent = diffuser.get_submodule(parent_name) if parent_name else diffuser
        setattr(parent, attr, Merged(m, w, getattr(dense, "bias", None), getattr(dense, "compute_dtype", None)))
        n += 1
    torch.cuda.empty_cache()
    return n, skipped


def install_vae2d():
    import torch.nn.functional as F
    from diffusers.models.autoencoders.autoencoder_kl_qwenimage import QwenImageCausalConv3d

    original = QwenImageCausalConv3d.forward
    count = {"2d": 0, "3d": 0}

    def forward(self, x, cache_x=None):
        p = self._padding  # (w, w, h, h, 2 * pt, 0)
        if (SW["vae2d"] and cache_x is None and x.shape[2] == 1 and self.stride[0] == 1 and self.dilation[0] == 1
                and p[4] == self.kernel_size[0] - 1 and p[5] == 0 and p[0] == p[1] and p[2] == p[3]):
            w2 = self.__dict__.get("_w2d")
            if w2 is None or w2.device != self.weight.device or w2.dtype != self.weight.dtype:
                w2 = self.weight[:, :, -1].contiguous()
                self.__dict__["_w2d"] = w2
            count["2d"] += 1
            y = F.conv2d(x[:, :, 0], w2, self.bias, stride=self.stride[1:], padding=(p[2], p[0]),
                         dilation=self.dilation[1:], groups=self.groups)
            return y.unsqueeze(2)
        count["3d"] += 1
        return original(self, x, cache_x)

    QwenImageCausalConv3d.forward = forward
    return count


def install_modc(diffuser, warm):
    """Wrap every block's img_mod / txt_mod; `warm()` runs one forward to fill and check the cache."""
    import torch
    import torch.nn as nn

    class Cached(nn.Module):
        def __init__(self, orig):
            super().__init__()
            self.orig, self.value, self.key = orig, None, None

        def forward(self, x):
            if SW["modc"]:
                if self.value is None:
                    raise RuntimeError("modulation cache is empty")
                if (tuple(x.shape), x.dtype) != self.key:
                    raise RuntimeError("modulation input shape changed")
                return self.value
            return self.orig(x)

    wrapped = []
    for blk in diffuser.transformer_blocks:
        for attr in ("img_mod", "txt_mod"):
            c = Cached(getattr(blk, attr))
            setattr(blk, attr, c)
            wrapped.append(c)
    seen = {}

    def hook(module, args, output):
        seen.setdefault(id(module), []).append((args[0].detach().clone(), output.detach().clone()))

    hooks = [c.register_forward_hook(hook) for c in wrapped]
    SW["modc"] = False
    warm()
    warm()  # a second, independent forward must give the same input and output (constant timestep)
    for h in hooks:
        h.remove()
    for c in wrapped:
        (x1, y1), (x2, y2) = seen[id(c)]
        if not (torch.equal(x1, x2) and torch.equal(y1, y2)):
            raise RuntimeError("modulation input or output is not constant")
        c.value, c.key = y1, (tuple(x1.shape), x1.dtype)
    return len(wrapped)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--split", default="test")
    p.add_argument("--n", type=int, default=50)
    p.add_argument("--repeats", type=int, default=3)
    p.add_argument("--conds",
                   default="nf4:official_s2025,predeqc:res768,pvae:res768,pmod:res768,pboth:res768,pall:res768")
    a = p.parse_args()

    from methods.inference.screen import patch_quantization, select, Runner, resize_output, setup_condition
    patch_quantization("4bit")
    import numpy as np
    import torch
    from marigoldv2.core.registry import get
    from methods.api import DepthExperiment, prepare_image
    from methods.common import data_dir, new_run, write_json
    from methods.inference.timing import latency_ab
    from methods.inference.acceleration import predequant
    from methods.inference import screen

    rows, indices = select(a.split, a.n)
    conds = [tuple(c.split(":", 1)) for c in a.conds.split(",")]
    run = new_run("latency_ab4", {"script": "methods/inference/timing/latency_ab4.py", "split": a.split, "indices": indices,
                                  "repeats": a.repeats, "conds": a.conds})
    print(f"RUN_DIR={run}", flush=True)
    runner = Runner(DepthExperiment("nyuv2", run))
    diffuser = get("network_components", "Diffuser")
    x0 = prepare_image(data_dir() / "nyuv2" / rows[indices[0]][0], "nyuv2")
    keep = predequant.probe_single_token(diffuser, lambda: runner.forward(x0))
    converted = latency_ab.make_switchable(diffuser, keep)  # nf4 and dense copies, MODE["dense"] switches
    vae_count = install_vae2d()
    n_mod = install_modc(diffuser, lambda: runner.forward(x0))
    n_merged, merge_skipped = install_merge(diffuser)
    print(f"merged LoRA layers: {n_merged}, skipped: {merge_skipped[:5]} ({len(merge_skipped)})", flush=True)
    eager = diffuser.forward
    compiled = torch.compile(eager, dynamic=False)

    def dispatch(*args, **kwargs):
        return compiled(*args, **kwargs) if latency_ab.MODE["compiled"] else eager(*args, **kwargs)

    diffuser.forward = dispatch

    def set_mode(mode):
        latency_ab.MODE["dense"] = mode != "nf4"
        latency_ab.MODE["compiled"] = mode != "nf4"
        SW["vae2d"] = mode in ("pvae", "pboth", "pall")
        SW["modc"] = mode in ("pmod", "pboth", "pall")
        SW["merge"] = mode == "pall"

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

    t_warm = time.perf_counter()
    for mode, res in conds:  # warm-up every kernel shape and compile every mode
        set_mode(mode)
        infer(x0, res)
        infer(x0, res)
    compile_seconds = time.perf_counter() - t_warm
    vae_count.update({"2d": 0, "3d": 0})
    set_mode("pvae")
    infer(x0, "res768")
    vae_calls = dict(vae_count)

    ds = screen.gt_dataset(a.split)
    rows_out, acc = [], []
    for k, index in enumerate(indices):
        x = prepare_image(data_dir() / "nyuv2" / rows[index][0], "nyuv2")
        outs = {}
        for r in range(a.repeats):
            shift = (k + r) % len(conds)
            for mode, res in conds[shift:] + conds[:shift]:
                set_mode(mode)
                sec, out = infer(x, res)
                outs.setdefault((mode, res), out)
                rows_out.append({"index": index, "repeat": r, "weights": mode, "res": res, "seconds": sec})
        it = ds[index]
        gt = it["depth_raw_linear"].squeeze().numpy()
        mask = it["valid_mask_raw"].squeeze().numpy().astype(bool)
        ref = outs.get(("predeqc", "res768"))
        for (mode, res), out in outs.items():
            s = screen.score(out.float().numpy(), gt, mask)
            acc.append({"index": index, "weights": mode, "res": res, "absrel": s["absrel"], "delta1": s["delta1"],
                        "maxdiff_vs_predeqc": "" if ref is None else float((out.float() - ref.float()).abs().max())})
        print(f"[{k + 1}/{len(indices)}] index={index}", flush=True)

    for name, data in (("latency.csv", rows_out), ("accuracy.csv", acc)):
        with (run / name).open("w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(data[0]))
            w.writeheader()
            w.writerows(data)
    per = {}
    for mode, res in conds:
        per[f"{mode}@{res}"] = np.array([np.median([r["seconds"] for r in rows_out if r["index"] == i
                                                    and r["weights"] == mode and r["res"] == res]) for i in indices])
    base_key = f"{conds[0][0]}@{conds[0][1]}"
    rng = np.random.default_rng(0)
    boot = rng.integers(0, len(indices), (5000, len(indices)))
    summary = {"converted": converted, "modulation_layers_cached": n_mod, "vae_calls_one_image": vae_calls,
               "merged_lora_layers": n_merged, "merge_skipped": merge_skipped,
               "compile_seconds": compile_seconds, "conds": {}}
    for key, v in per.items():
        b = per[base_key]
        ratios = v[boot].mean(1) / b[boot].mean(1)
        mode, res = key.split("@")
        sel = [r for r in acc if r["weights"] == mode and r["res"] == res]
        diffs = [r["maxdiff_vs_predeqc"] for r in sel if r["maxdiff_vs_predeqc"] != ""]
        summary["conds"][key] = {"mean_seconds": float(v.mean()), "ratio_to_first": float(v.mean() / b.mean()),
                                 "ci95": [float(np.percentile(ratios, 2.5)), float(np.percentile(ratios, 97.5))],
                                 "absrel": float(np.mean([r["absrel"] for r in sel])),
                                 "max_abs_diff_vs_predeqc": max(diffs) if diffs else None}
        print(key, summary["conds"][key], flush=True)
    print("vae calls for one image:", vae_calls, "modulation layers cached:", n_mod, flush=True)
    write_json(run / "summary.json", summary)


if __name__ == "__main__":
    main()
