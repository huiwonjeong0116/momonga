"""fast_eval.py for either dataset: the faster implementation ("pall" of latency_ab4.py: pre-dequantized NF4 +
torch.compile + 2D VAE convs + cached timestep modulation + merged LoRA) against the official default.

Part 1 (latency, rotated order per image and repeat): nf4:official_s2025, pall:<cond> for every --conds entry.
  Conditions: native (dataset input size, posterior mean), res768, flipTTA (native + flipped native, LS aligned,
  mean; both passes and the fusion are timed), rpS (native input, RoPE positions x S/100, explore7.py).
Part 2 (accuracy): every pall condition once on the held-out images (NYU test 654; DIODE val minus dev, 671),
  AbsRel / delta1 per image in metrics.csv.

Usage: python -m methods.inference.acceleration.fast_eval2 --dataset diode [--n 50] [--repeats 3] [--conds native,flipTTA,rp87]
"""

from __future__ import annotations

from methods.common import ROOT as PROJECT_ROOT
import argparse
import csv
import os
import time


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--dataset", choices=["nyuv2", "diode"], default="diode")
    p.add_argument("--n", type=int, default=50)
    p.add_argument("--repeats", type=int, default=3)
    p.add_argument("--dev-n", type=int, default=100)
    p.add_argument("--conds", default="native,flipTTA")
    a = p.parse_args()

    from methods.inference import screen
    screen.patch_quantization("4bit")
    screen.DATASET = a.dataset
    if a.dataset == "diode":
        os.environ["MARIGOLD_DEPTH_EVAL_DATASET_ROOT"] = f"{PROJECT_ROOT}/cache/mskim/data"
    import numpy as np
    import torch
    from marigoldv2.core.registry import get
    from methods.api import DepthExperiment, prepare_image
    from methods.common import data_dir, new_run, write_json
    from methods.inference.timing import latency_ab, latency_ab4
    from methods.inference.acceleration import predequant
    from methods.inference.ensemble import align
    from methods.inference.variants.explore7 import rope_freqs

    SW, MODE = latency_ab4.SW, latency_ab.MODE
    rows, order = screen.select("test", 10 ** 9)
    held = sorted(order[a.dev_n:]) if a.dataset == "diode" else sorted(order)
    timed = [i for i in order if i in set(held)][:a.n]
    conds = a.conds.split(",")
    run = new_run(f"fast_eval2_{a.dataset}", {"script": "methods/inference/acceleration/fast_eval2.py", "dataset": a.dataset,
                                               "timed_indices": timed, "repeats": a.repeats, "conds": conds})
    print(f"RUN_DIR={run}", flush=True)
    runner = screen.Runner(DepthExperiment(a.dataset, run))
    diffuser = get("network_components", "Diffuser")
    pe = diffuser.pos_embed
    load = lambda i: prepare_image(data_dir() / a.dataset / rows[i][0], a.dataset)
    x0 = load(timed[0])
    keep = predequant.probe_single_token(diffuser, lambda: runner.forward(x0))
    latency_ab.make_switchable(diffuser, keep)
    latency_ab4.install_vae2d()
    latency_ab4.install_modc(diffuser, lambda: runner.forward(x0))
    n_merged, skipped = latency_ab4.install_merge(diffuser)
    print(f"merged {n_merged}, skipped {skipped}", flush=True)
    eager = diffuser.forward
    compiled = torch.compile(eager, dynamic=False)
    diffuser.forward = lambda *ar, **kw: compiled(*ar, **kw) if MODE["compiled"] else eager(*ar, **kw)
    rope_cache = {}

    def rope(scale):
        def fwd(video_fhw, txt_seq_lens=None, device=None, max_txt_seq_len=None):
            key = (str(video_fhw), int(max_txt_seq_len), str(device), scale)
            if key not in rope_cache:
                v, t = rope_freqs(pe, video_fhw, max_txt_seq_len, scale)
                rope_cache[key] = (v.to(device), t.to(device))
            return rope_cache[key]
        return fwd

    def set_mode(mode):
        fast = mode == "pall"
        MODE["dense"] = MODE["compiled"] = fast
        SW["vae2d"] = SW["modc"] = SW["merge"] = fast

    def one(x, cond, flip=False):
        xin, kwargs, uninstall = screen.setup_condition("res768" if cond == "res768" else
                                                        ("official_s2025" if cond == "official_s2025" else "mean"), x)
        if flip:
            xin = torch.flip(xin, dims=[-1])
        if cond.startswith("rp"):
            pe.forward = rope(int(cond[2:]) / 100)
        try:
            pixels, _ = runner.forward(xin, **kwargs)
        finally:
            if cond.startswith("rp"):
                del pe.forward
            if uninstall is not None:
                uninstall()
        out = screen.resize_output(pixels, tuple(x.shape[-2:]))[0]
        return torch.flip(out, dims=[-1]) if flip else out

    def infer(x, mode, cond):
        set_mode(mode)
        torch.cuda.synchronize()
        t = time.perf_counter()
        if cond == "flipTTA":
            o1, o2 = one(x, "native"), one(x, "native", flip=True)
            out = torch.from_numpy((o1.float().numpy() + align(o2.float().numpy(), o1.float().numpy())) / 2)
        else:
            out = one(x, cond)
        torch.cuda.synchronize()
        return time.perf_counter() - t, out

    plan = [("nf4", "official_s2025")] + [("pall", c) for c in conds]
    for mode, cond in plan:
        infer(x0, mode, cond)
        infer(x0, mode, cond)
    lat = []
    for k, index in enumerate(timed):
        x = load(index)
        for r in range(a.repeats):
            shift = (k + r) % len(plan)
            for mode, cond in plan[shift:] + plan[:shift]:
                sec, _ = infer(x, mode, cond)
                lat.append({"index": index, "repeat": r, "weights": mode, "res": cond, "seconds": sec})
        print(f"[latency {k + 1}/{len(timed)}] index={index}", flush=True)
    with (run / "latency.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(lat[0]))
        w.writeheader()
        w.writerows(lat)
    per = {f"{m}@{c}": np.array([np.median([r["seconds"] for r in lat if r["index"] == i and r["weights"] == m
                                            and r["res"] == c]) for i in timed]) for m, c in plan}
    base = per["nf4@official_s2025"]
    rng = np.random.default_rng(0)
    boot = rng.integers(0, len(timed), (5000, len(timed)))
    summary = {"merged": n_merged, "skipped": skipped, "latency": {}}
    for key, v in per.items():
        ratios = v[boot].mean(1) / base[boot].mean(1)
        summary["latency"][key] = {"mean_seconds": float(v.mean()), "ratio_to_official": float(v.mean() / base.mean()),
                                   "ci95": [float(np.percentile(ratios, 2.5)), float(np.percentile(ratios, 97.5))]}
        print(key, summary["latency"][key], flush=True)

    ds = screen.gt_dataset("test")
    acc = []
    for k, index in enumerate(held):
        x = load(index)
        it = ds[index]
        gt = it["depth_raw_linear"].squeeze().numpy()
        mask = it["valid_mask_raw"].squeeze().numpy().astype(bool)
        for cond in conds:
            _, out = infer(x, "pall", cond)
            s = screen.score(out.float().numpy(), gt, mask)
            acc.append({"index": index, "rgb": rows[index][0], "condition": f"pall_{cond}",
                        "absrel": s["absrel"], "delta1": s["delta1"]})
        if (k + 1) % 50 == 0:
            print(f"[accuracy {k + 1}/{len(held)}]", flush=True)
    with (run / "metrics.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(acc[0]))
        w.writeheader()
        w.writerows(acc)
    for cond in conds:
        sel = [r for r in acc if r["condition"] == f"pall_{cond}"]
        summary[f"pall_{cond}"] = {"n": len(sel), "absrel": float(np.mean([r["absrel"] for r in sel])),
                                   "delta1": float(np.mean([r["delta1"] for r in sel]))}
        print(f"pall_{cond}", summary[f"pall_{cond}"], flush=True)
    write_json(run / "summary.json", summary)


if __name__ == "__main__":
    main()
