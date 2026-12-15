"""The fastest exact-ish setting of latency_ab4.py ("pall": pre-dequantized NF4 + torch.compile + 2D VAE convs +
cached timestep modulation + merged LoRA) on the whole NYU test split, and its latency with the 640 input and the
640 input with positions x1.3 (explore7.py res640_rp130), against the official default.

Part 1 (latency): conditions nf4:official_s2025, pall:res768, pall:mean (640 input), pall:res640_rp130, rotated per
image and repeat on --n test images (as latency_ab4.py).
Part 2 (accuracy): pall:res768 and pall:res640_rp130 once on all 654 NYU test images, AbsRel / delta1 per image
(metrics.csv), to compare with the slow-path runs of the same settings.

Usage: python -m methods.inference.acceleration.fast_eval [--n 50] [--repeats 3]
"""

from __future__ import annotations

import argparse
import csv
import time


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--n", type=int, default=50)
    p.add_argument("--repeats", type=int, default=3)
    a = p.parse_args()

    from methods.inference.screen import patch_quantization, select, Runner, resize_output, setup_condition
    patch_quantization("4bit")
    import numpy as np
    import torch
    from marigoldv2.core.registry import get
    from methods.api import DepthExperiment, prepare_image
    from methods.common import data_dir, new_run, write_json
    from methods.inference.timing import latency_ab, latency_ab4
    from methods.inference.acceleration import predequant
    from methods.inference import screen
    from methods.inference.variants.explore7 import rope_freqs

    SW, MODE = latency_ab4.SW, latency_ab.MODE
    rows, order = select("test", 10 ** 9)
    timed = order[:a.n]
    run = new_run("fast_eval", {"script": "methods/inference/acceleration/fast_eval.py", "timed_indices": timed, "repeats": a.repeats})
    print(f"RUN_DIR={run}", flush=True)
    runner = Runner(DepthExperiment("nyuv2", run))
    diffuser = get("network_components", "Diffuser")
    pe = diffuser.pos_embed
    x0 = prepare_image(data_dir() / "nyuv2" / rows[timed[0]][0], "nyuv2")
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

    def rope130(video_fhw, txt_seq_lens=None, device=None, max_txt_seq_len=None):
        key = (str(video_fhw), int(max_txt_seq_len), str(device))
        if key not in rope_cache:
            v, t = rope_freqs(pe, video_fhw, max_txt_seq_len, 1.3)
            rope_cache[key] = (v.to(device), t.to(device))
        return rope_cache[key]

    def set_mode(mode):
        fast = mode == "pall"
        MODE["dense"] = MODE["compiled"] = fast
        SW["vae2d"] = SW["modc"] = SW["merge"] = fast

    def infer(x, mode, cond):
        set_mode(mode)
        hw = tuple(x.shape[-2:])
        torch.cuda.synchronize()
        t = time.perf_counter()
        rp = cond == "res640_rp130"
        xin, kwargs, uninstall = setup_condition("mean" if rp else cond, x)
        if rp:
            pe.forward = rope130
        try:
            pixels, _ = runner.forward(xin, **kwargs)
        finally:
            if rp:
                del pe.forward
            if uninstall is not None:
                uninstall()
        out = resize_output(pixels, hw)[0]
        torch.cuda.synchronize()
        return time.perf_counter() - t, out

    conds = [("nf4", "official_s2025"), ("pall", "res768"), ("pall", "mean"), ("pall", "res640_rp130")]
    for mode, cond in conds:
        infer(x0, mode, cond)
        infer(x0, mode, cond)
    lat = []
    for k, index in enumerate(timed):
        x = prepare_image(data_dir() / "nyuv2" / rows[index][0], "nyuv2")
        for r in range(a.repeats):
            shift = (k + r) % len(conds)
            for mode, cond in conds[shift:] + conds[:shift]:
                sec, _ = infer(x, mode, cond)
                lat.append({"index": index, "repeat": r, "weights": mode, "res": cond, "seconds": sec})
        print(f"[latency {k + 1}/{len(timed)}] index={index}", flush=True)
    with (run / "latency.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(lat[0]))
        w.writeheader()
        w.writerows(lat)
    per = {f"{m}@{c}": np.array([np.median([r["seconds"] for r in lat if r["index"] == i and r["weights"] == m
                                            and r["res"] == c]) for i in timed]) for m, c in conds}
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
    for k, index in enumerate(sorted(order)):
        x = prepare_image(data_dir() / "nyuv2" / rows[index][0], "nyuv2")
        it = ds[index]
        gt = it["depth_raw_linear"].squeeze().numpy()
        mask = it["valid_mask_raw"].squeeze().numpy().astype(bool)
        for cond in ("res768", "res640_rp130"):
            _, out = infer(x, "pall", cond)
            s = screen.score(out.float().numpy(), gt, mask)
            acc.append({"index": index, "rgb": rows[index][0], "condition": f"pall_{cond}",
                        "absrel": s["absrel"], "delta1": s["delta1"]})
        if (k + 1) % 50 == 0:
            print(f"[accuracy {k + 1}/{len(order)}]", flush=True)
    with (run / "metrics.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(acc[0]))
        w.writeheader()
        w.writerows(acc)
    for cond in ("pall_res768", "pall_res640_rp130"):
        sel = [r for r in acc if r["condition"] == cond]
        summary[cond] = {"n": len(sel), "absrel": float(np.mean([r["absrel"] for r in sel])),
                         "delta1": float(np.mean([r["delta1"] for r in sel]))}
        print(cond, summary[cond], flush=True)
    write_json(run / "summary.json", summary)


if __name__ == "__main__":
    main()
