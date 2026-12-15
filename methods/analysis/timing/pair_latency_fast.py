"""Interleaved latency of the two-pass pair with the faster implementation of methods/inference folder 17.

pair_latency.py timed the pair with the plain NF4 implementation; here the same pair runs on mskim's faster
implementation (latency_ab.py pre-dequantised weights + torch.compile, latency_ab4.py 2D VAE convolutions + cached
timestep modulation, and with --merge the LoRA merged into the dense weights), so the time relative to the official
default is measured instead of estimated.

Conditions, timed end to end with CUDA synced, rotated per image and repeat:
  official   official default forward (NF4, eager, posterior sample, seed 2025)
  single     --first, one pass, faster implementation
  pair       --first plus --second, merged as  first + w (align(second, first) - first), faster implementation

What the second (Stage-1) pass needs on top of folder 17:
  stage switch   the 1446 LoRA tensors and 108 VAE decoder tensors change by pointer (param.data = stored copy), no
                 copy per image; the stored Stage-1 copy is explore8's v1.to(dtype), checked bit for bit on one image.
  vae2d          latency_ab4 caches weight[:, :, -1] per convolution; the cache is kept per stage.
  modc           no LoRA tensor sits on img_mod / txt_mod / the timestep embedding, so one cache serves both stages.
  merge          two merged copies per LoRA layer (Stage 1 and Stage 2); the unmerged dense copies of those layers
                 are freed, so --merge and no --merge run as separate processes.
  RoPE scale     one persistent function with cached tables (as fast_eval.py), so the compiled graph is reused.

Parity (not timed): per image the pair is also computed with the plain NF4 path; summary.json reports the mean
absolute difference of each member and of the pair, the Stage-1 vs Stage-2 difference of the second member as a
yardstick, and AbsRel of the fast and the plain pair on the timed images.

--eval-all (folder 32): the same timing loop over every evaluation image (NYUv2 test 654, DIODE rest 671) instead of
the first --n; the two members of the fast pair are saved as predictions/<index>.npz (float16, like explore9) for
offline scoring (fast_full_score.py), and the plain NF4 parity pass is skipped.
--cf: the second member is aligned with the closed-form least-squares line instead of np.linalg.lstsq (same line).

Usage: python -m methods.analysis.timing.pair_latency_fast --dataset nyuv2 --first res768 --second res512_c.rp150.s1.f --w 0.3
       [--merge] [--n 30] [--repeats 3] [--eval-all] [--cf]
"""

from __future__ import annotations

import argparse
import csv
import os
import time

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
os.environ.setdefault("MARIGOLD_RUN_OWNER", "hwjeong")

STATE = {"stage": 100}


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--dataset", choices=["nyuv2", "diode"], required=True)
    p.add_argument("--first", required=True)
    p.add_argument("--second", required=True)
    p.add_argument("--w", type=float, required=True)
    p.add_argument("--merge", action="store_true")
    p.add_argument("--n", type=int, default=30)
    p.add_argument("--repeats", type=int, default=3)
    p.add_argument("--eval-all", action="store_true")
    p.add_argument("--cf", action="store_true")
    a = p.parse_args()

    from methods.inference import screen
    screen.patch_quantization("4bit")
    screen.DATASET = a.dataset
    import numpy as np
    import torch
    import torch.nn as nn
    import torch.nn.functional as F
    from diffusers.models.autoencoders.autoencoder_kl_qwenimage import QwenImageCausalConv3d
    from marigoldv2.core.registry import get
    from peft.tuners.lora import LoraLayer
    from methods.api import DepthExperiment, prepare_image
    from methods.common import data_dir, new_run, write_json
    from methods.analysis.ensemble.ensemble_gain import ls_fit
    from methods.inference.timing import latency_ab, latency_ab4
    from methods.inference.acceleration import predequant
    from methods.inference.ensemble import align
    from methods.inference.variants.explore7 import rope_freqs
    from methods.inference.variants.explore9 import Explorer9, parse

    SW, MODE = latency_ab4.SW, latency_ab.MODE
    free, total = torch.cuda.mem_get_info()
    torch.cuda.set_per_process_memory_fraction((free - 4 * 2 ** 30) / total)  # leave room for the other jobs

    rows, order = screen.select("test", 10 ** 9)
    indices = order[:a.n]
    if a.eval_all:
        from pathlib import Path
        indices = (sorted(order) if a.dataset == "nyuv2" else sorted(
            int(v) for v in (Path(__file__).parents[3] / "data/test/diode_rest671.txt").read_text().split()))
    run = new_run(f"pair_latency_fast_{a.dataset}", {
        "script": "methods/analysis/timing/pair_latency_fast.py", "dataset": a.dataset, "first": a.first, "second": a.second,
        "w": a.w, "merge": a.merge, "indices": indices, "repeats": a.repeats, "eval_all": a.eval_all,
        "pair_alignment": "closed-form least squares" if a.cf else "np.linalg.lstsq (methods.inference.ensemble.align)",
        "implementation": "pre-dequantised NF4 + torch.compile + vae2d + modc" + (" + merged LoRA" if a.merge else ""),
        "official": "runner.forward(x, mode='sample', seed=2025), NF4, eager",
        "gpu_free_bytes_at_start": free})
    print(f"RUN_DIR={run}", flush=True)
    runner = screen.Runner(DepthExperiment(a.dataset, run))
    ex = Explorer9(runner)
    diffuser, vae, pe = get("network_components", "Diffuser"), get("network_components", "VAE"), ex.pe
    x0 = prepare_image(data_dir() / a.dataset / rows[indices[0]][0], a.dataset)
    mem = lambda tag: print(f"[mem] {tag}: {torch.cuda.memory_allocated() / 2 ** 30:.1f} GiB", flush=True)

    # --- stage switch by pointer ---
    swap = [(t, t.data, v1.to(t.dtype)) for t, v1, _ in ex.slots]
    ids = {id(t) for t, _, _ in swap}
    convs = [m for m in vae.modules() if isinstance(m, QwenImageCausalConv3d) and id(m.weight) in ids]
    w2d = {0: {}, 100: {}}

    def set_stage(T):
        cur = STATE["stage"]
        if T == cur:
            return
        for t, d2, d1 in swap:
            t.data = d1 if T == 0 else d2
        for m in convs:  # latency_ab4.install_vae2d keeps a copy of the weight slice
            if "_w2d" in m.__dict__:
                w2d[cur][m] = m.__dict__.pop("_w2d")
            if m in w2d[T]:
                m.__dict__["_w2d"] = w2d[T][m]
        STATE["stage"] = T

    rope_cache = {}

    def make_rope(scale):
        def forward(video_fhw, txt_seq_lens=None, device=None, max_txt_seq_len=None):
            if max_txt_seq_len is None:
                max_txt_seq_len = max(txt_seq_lens) if isinstance(txt_seq_lens, list) else txt_seq_lens
            key = (scale, str(video_fhw), int(max_txt_seq_len), str(device))
            if key not in rope_cache:
                v, t = rope_freqs(pe, video_fhw, max_txt_seq_len, scale)
                rope_cache[key] = (v.to(device), t.to(device))
            return rope_cache[key]
        return forward

    ropes = {}

    def one_pass(name, x):
        """explore9 condition `name` at its input size, with the pointer stage switch and the cached RoPE."""
        base, _, mod = name.partition("_")
        spec = parse(mod)
        if spec["txt_offset"] is not None or spec["T"] not in (0, 100):
            raise ValueError(name)
        hw = screen.resolution(int(base[3:]))
        xin = screen.resize_input(x, hw) if hw != tuple(x.shape[-2:]) else x
        if spec["flip"]:
            xin = torch.flip(xin, dims=[-1])
        set_stage(spec["T"])
        if spec["scale"] != 1.0:
            pe.forward = ropes.setdefault(spec["scale"], make_rope(spec["scale"]))
        try:
            out = runner.forward(xin)[0][0]
        finally:
            if spec["scale"] != 1.0:
                del pe.forward
            set_stage(100)
        return torch.flip(out, dims=[-1]) if spec["flip"] else out

    # the pointer switch must reproduce explore9's in-place copy bit for bit, and switching back must restore
    # Stage 2 bit for bit (plain NF4 path, nothing installed yet)
    before = one_pass(a.first, x0)
    ref = ex.condition(a.second, x0, {})[0]
    diff = {"second_vs_explore9": float((ref - one_pass(a.second, x0)).abs().max()),
            "first_after_switch_back": float((before - one_pass(a.first, x0)).abs().max())}
    print(f"stage switch check, max abs difference: {diff}", flush=True)
    if max(diff.values()) != 0.0:
        raise RuntimeError("pointer stage switch is not exact")
    del before
    ex.slots = []  # frees the fp32 copies (about 7 GB)
    del ref
    torch.cuda.empty_cache()
    mem("official model")

    # --- faster implementation (methods/inference folder 17) ---
    keep = predequant.probe_single_token(diffuser, lambda: runner.forward(x0))
    converted = latency_ab.make_switchable(diffuser, keep)
    mem("nf4 + dense")
    vae_count = latency_ab4.install_vae2d()
    n_mod = latency_ab4.install_modc(diffuser, lambda: runner.forward(x0))
    n_merged, skipped = 0, []
    if a.merge:
        class Merged(nn.Module):
            def __init__(self, lora, bias, compute_dtype):
                super().__init__()
                self.lora, self.bias, self.compute_dtype = lora, bias, compute_dtype
                self.w1 = self.w2 = None

            def forward(self, x, *args, **kwargs):
                if not SW["merge"]:
                    return self.lora(x, *args, **kwargs)
                inp = x.dtype
                if self.compute_dtype is not None:
                    x = x.to(self.compute_dtype)
                b = None if self.bias is None else self.bias.to(x.dtype)
                w = self.w1 if STATE["stage"] == 0 else self.w2
                return F.linear(x, w.to(x.dtype), b).to(inp)

        def merged_weight(m):  # latency_ab4.install_merge: W' = bf16(W + s B A), computed in fp32
            dense = m.base_layer.dense
            A, B, s = m.lora_A["default"].weight, m.lora_B["default"].weight, m.scaling["default"]
            with torch.no_grad():
                return (dense.weight.float() + s * (B.float() @ A.float())).to(dense.weight.dtype)

        wrapped = []
        for name, m in list(diffuser.named_modules()):
            if not isinstance(m, LoraLayer) or not hasattr(m, "base_layer"):
                continue
            dense = getattr(m.base_layer, "dense", None)
            A0, B0 = m.lora_A["default"].weight, m.lora_B["default"].weight
            if (dense is None or tuple(dense.weight.shape) != (B0.shape[0], A0.shape[1])
                    or list(m.active_adapters) != ["default"]):
                skipped.append(name)
                continue
            g = Merged(m, dense.bias, dense.compute_dtype)
            g.w2 = nn.Parameter(merged_weight(m), requires_grad=False)
            parent_name, _, attr = name.rpartition(".")
            setattr(diffuser.get_submodule(parent_name) if parent_name else diffuser, attr, g)
            wrapped.append(g)
        mem("nf4 + dense + merged stage 2")
        set_stage(0)
        for g in wrapped:
            g.w1 = nn.Parameter(merged_weight(g.lora), requires_grad=False)
            g.lora.base_layer.dense = None  # unmerged dense copy is not used in this process
        set_stage(100)
        torch.cuda.empty_cache()
        n_merged = len(wrapped)
        print(f"merged LoRA layers: {n_merged}, skipped: {skipped}", flush=True)
        mem("nf4 + dense (no-LoRA layers) + merged stage 1 and 2")
    eager = diffuser.forward
    compiled = torch.compile(eager, dynamic=False)
    diffuser.forward = lambda *ar, **kw: compiled(*ar, **kw) if MODE["compiled"] else eager(*ar, **kw)

    def align_cf(p, ref):  # the least-squares line of ensemble.align from the normal equations (float64)
        x, y = p.ravel().astype(np.float64), ref.ravel().astype(np.float64)
        xm, ym = x.mean(), y.mean()
        x -= xm
        s = float(x @ (y - ym) / (x @ x))
        return (s * p + (ym - s * xm)).astype(np.float32)

    merge_align = align_cf if a.cf else align

    def set_mode(fast, compiled_too=True):
        MODE["dense"], MODE["compiled"] = fast, fast and compiled_too
        SW["vae2d"] = SW["modc"] = fast
        SW["merge"] = fast and a.merge

    def out_size(pred, hw):
        return screen.resize_output(pred[None], hw)[0]

    def infer(x, cond):
        hw = tuple(x.shape[-2:])
        set_mode(cond != "official")
        parts = {}
        torch.cuda.synchronize()
        t = time.perf_counter()
        if cond == "official":
            out = runner.forward(x, mode="sample", seed=2025)[0][0]
        else:
            out = out_size(one_pass(a.first, x), hw)
            if cond == "pair":
                torch.cuda.synchronize()
                t1 = time.perf_counter()
                second = out_size(one_pass(a.second, x), hw)
                torch.cuda.synchronize()
                t2 = time.perf_counter()
                p0, p1 = out.numpy(), second.numpy()
                out = torch.from_numpy(p0 + a.w * (merge_align(p1, p0) - p0))
                parts = {"first": t1 - t, "second": t2 - t1, "merge": time.perf_counter() - t2,
                         "members": (torch.from_numpy(p0), second)}
        torch.cuda.synchronize()
        return time.perf_counter() - t, out, parts

    def plain(x):
        """Plain NF4 members and pair (the path the accuracy was measured with), and the Stage-2 second member."""
        hw = tuple(x.shape[-2:])
        set_mode(False)
        p0 = out_size(ex.condition(a.first, x, {})[0], hw).numpy()  # explore4 base path, as in the evaluation
        p1 = out_size(one_pass(a.second, x), hw).numpy()  # bit-identical to ex.condition (checked above)
        s2 = out_size(one_pass(a.second.replace(".s1", ""), x), hw).numpy()
        return p0, p1, p0 + a.w * (align(p1, p0) - p0), s2

    conds = ["official", "single", "pair"]
    t_warm = time.perf_counter()
    set_mode(True, compiled_too=False)  # fills the RoPE tables and the per-stage vae2d slices before compiling
    one_pass(a.first, x0), one_pass(a.second, x0)
    for c in conds * 2:
        infer(x0, c)
    warm_seconds = time.perf_counter() - t_warm
    vae_count.update({"2d": 0, "3d": 0})
    infer(x0, "pair")
    vae_calls = dict(vae_count)
    mem("after warm-up")
    print(f"warm-up {warm_seconds:.0f} s, vae calls for one pair: {vae_calls}", flush=True)

    ds = screen.gt_dataset("test")
    lat, par = [], []
    for k, index in enumerate(indices):
        x = prepare_image(data_dir() / a.dataset / rows[index][0], a.dataset)
        fast = {}
        for r in range(a.repeats):
            s = (k + r) % len(conds)
            for c in conds[s:] + conds[:s]:
                sec, out, parts = infer(x, c)
                fast.setdefault(c, (out, parts))
                lat.append({"index": index, "repeat": r, "condition": c, "seconds": sec,
                            **{f"t_{n}": parts.get(n, "") for n in ("first", "second", "merge")}})
        f0, f1 = (m.numpy() for m in fast["pair"][1]["members"])
        if a.eval_all:
            (run / "predictions").mkdir(exist_ok=True)
            np.savez_compressed(run / "predictions" / f"{index:04d}.npz",
                                **{a.first: f0.astype(np.float16), a.second: f1.astype(np.float16)})
            par.append({"index": index, "rgb": rows[index][0]})
            if (k + 1) % 25 == 0:
                print(f"[{k + 1}/{len(indices)}] index={index}", flush=True)
            continue
        p0, p1, pp, s2 = plain(x)
        fp = fast["pair"][0].numpy()
        it = ds[index]
        gt = it["depth_raw_linear"].squeeze().numpy()
        mask = it["valid_mask_raw"].squeeze().numpy().astype(bool)
        par.append({"index": index, "first_mad": float(np.abs(f0 - p0).mean()),
                    "second_mad": float(np.abs(f1 - p1).mean()), "pair_mad": float(np.abs(fp - pp).mean()),
                    "second_stage1_vs_stage2_mad": float(np.abs(p1 - s2).mean()),
                    "ls_absrel_fast_pair": ls_fit(fp, gt, mask, a.dataset)[0],
                    "ls_absrel_plain_pair": ls_fit(pp, gt, mask, a.dataset)[0],
                    "absrel_fast_pair": screen.score(fp, gt, mask)["absrel"],
                    "absrel_plain_pair": screen.score(pp, gt, mask)["absrel"],
                    "absrel_fast_single": screen.score(fast["single"][0].numpy(), gt, mask)["absrel"],
                    "absrel_plain_single": screen.score(p0, gt, mask)["absrel"]})
        print(f"[{k + 1}/{len(indices)}] index={index}", flush=True)

    for name, data in (("latency.csv", lat), ("images.csv" if a.eval_all else "parity.csv", par)):
        with (run / name).open("w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(data[0]))
            w.writeheader()
            w.writerows(data)
    med = {c: np.array([np.median([r["seconds"] for r in lat if r["index"] == i and r["condition"] == c])
                        for i in indices]) for c in conds}
    boot = np.random.default_rng(0).integers(0, len(indices), (5000, len(indices)))
    summary = {"converted": converted, "modulation_layers_cached": n_mod, "merged_lora_layers": n_merged,
               "merge_skipped": skipped, "vae_calls_one_pair": vae_calls, "warm_seconds": warm_seconds,
               "peak_gpu_gib": torch.cuda.max_memory_allocated() / 2 ** 30,
               "mean_seconds": {c: float(med[c].mean()) for c in conds},
               "pair_parts_mean_seconds": {n: float(np.mean([r[f"t_{n}"] for r in lat if r["condition"] == "pair"]))
                                           for n in ("first", "second", "merge")},
               "parity_mean": {k: float(np.mean([r[k] for r in par])) for k in par[0] if k not in ("index", "rgb")},
               "parity_max": {k: float(np.max([r[k] for r in par])) for k in par[0] if k.endswith("_mad")}}
    sec = {c: np.array([[r["seconds"] for r in lat if r["index"] == i and r["condition"] == c] for i in indices])
           for c in conds}  # [image, repeat]
    summary["seconds_p10_min_max"] = {c: [float(np.percentile(sec[c], 10)), float(sec[c].min()), float(sec[c].max())]
                                      for c in conds}
    for name, num, den in (("single/official", "single", "official"), ("pair/official", "pair", "official"),
                           ("pair/single", "pair", "single")):
        b = med[num][boot].mean(1) / med[den][boot].mean(1)
        q = np.array([np.percentile(sec[num][k], 10) / np.percentile(sec[den][k], 10) for k in boot[:1000]])
        summary[name] = {"ratio": float(med[num].mean() / med[den].mean()),
                         "ci95": [float(np.percentile(b, 2.5)), float(np.percentile(b, 97.5))],
                         # shared GPU: other jobs slow the conditions in bursts and not equally, so also report the
                         # ratio of the pooled 10th percentiles (the quiet moments)
                         "ratio_p10": float(np.percentile(sec[num], 10) / np.percentile(sec[den], 10)),
                         "ratio_p10_ci95": [float(np.percentile(q, 2.5)), float(np.percentile(q, 97.5))]}
        print(name, summary[name], flush=True)
    print("parity", summary["parity_mean"], flush=True)
    write_json(run / "status.json", {"status": "complete", **summary})


if __name__ == "__main__":
    main()
