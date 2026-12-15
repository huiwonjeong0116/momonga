"""Accuracy of the batched flip TTA (768 view + flipped view in one batch of 2) vs the same two
views run one by one, on NYU train (dev) images. Reports AbsRel/RMSE of both and the size of
the difference (mean / max |batch - seq|, and per view before averaging).

Usage: python -m methods.inference.timing.batch_check [--n 30]
"""

from __future__ import annotations

import argparse
import os

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
os.environ.setdefault("MARIGOLD_RUN_OWNER", "mskim")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--n", type=int, default=30)
    a = p.parse_args()

    from methods.inference import screen
    screen.patch_quantization("4bit")
    import numpy as np
    import torch
    from methods.api import DepthExperiment, prepare_image
    from methods.common import data_dir, new_run, write_json
    from methods.inference.ensemble import align
    from methods.inference.augmentation.explore2 import Step

    rows, order = screen.select("train", a.n)
    run = new_run("batch_check", {"script": "methods/inference/timing/batch_check.py", "indices": order})
    runner = screen.Runner(DepthExperiment("nyuv2", run))
    off = runner.steps["QwenImageEdit2509Step"]
    e0, m0 = off.prompt_embeds_cpu[:1], off.prompt_mask_cpu[:1]
    step2 = Step(off, e0.expand(2, -1, -1).contiguous(), m0.expand(2, -1).contiguous())
    ds = screen.gt_dataset("train")
    hw768 = screen.resolution(768)

    def batch_views(xb, mode):
        enc = runner.steps["QwenImageEncode"]
        enc.mode, enc.temperature = mode, 1.0
        batch = {"rgb_norm": xb.clone(), "out": {}}
        with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.bfloat16):
            enc(batch)
            lat_in = batch["out"]["lat_encoding"].clone()
            step2(batch)
            lat_out = batch["out"]["lat_encoding"].clone()
            runner.steps["QwenImageDecode"](batch)
        return batch["out"]["pixel_pred"].mean(dim=1).float().cpu(), lat_in, lat_out

    recs = []
    for index in order:
        x = prepare_image(data_dir() / "nyuv2" / rows[index][0], "nyuv2")
        hw = tuple(x.shape[-2:])
        xin = screen.resize_input(x, hw768)
        xf = torch.flip(xin, dims=[-1])
        s0 = runner.forward(xin)[0][0]
        s1 = torch.flip(runner.forward(xf)[0][0], dims=[-1])
        pb, _, _ = batch_views(torch.cat([xin, xf]), "mean")
        b0, b1 = pb[0], torch.flip(pb[1], dims=[-1])
        # batch of the same view twice: is the difference from batching itself?
        pd, _, _ = batch_views(torch.cat([xin, xin]), "mean")
        item = ds[index]
        gt = item["depth_raw_linear"].squeeze().numpy()
        mask = item["valid_mask_raw"].squeeze().numpy().astype(bool)

        def fuse(p0, p1):
            p0, p1 = p0.numpy(), p1.numpy()
            return screen.resize_output(torch.from_numpy((p0 + align(p1, p0)) / 2)[None], hw)[0].numpy()

        seq, bat = fuse(s0, s1), fuse(b0, b1)
        recs.append({"index": index, "seq": screen.score(seq, gt, mask), "batch": screen.score(bat, gt, mask),
                     "max_abs_fused": float(np.abs(seq - bat).max()), "mean_abs_fused": float(np.abs(seq - bat).mean()),
                     "max_abs_view0": float((s0 - b0).abs().max()), "mean_abs_view0": float((s0 - b0).abs().mean()),
                     "max_abs_view1": float((s1 - b1).abs().max()),
                     "same_view_pair_equal": bool(torch.equal(pd[0], pd[1])),
                     "max_abs_same_view_vs_single": float((pd[0] - s0).abs().max())})
        print(index, {k: v for k, v in recs[-1].items() if k not in ("seq", "batch")}, flush=True)
    summ = {}
    for k in ("seq", "batch"):
        summ[k] = {m: float(np.mean([r[k][m] for r in recs])) for m in ("absrel", "rmse", "delta1")}
    for k in ("max_abs_fused", "mean_abs_fused", "max_abs_view0", "mean_abs_view0", "max_abs_view1",
              "max_abs_same_view_vs_single"):
        summ[k] = float(np.max([r[k] for r in recs])) if k.startswith("max") else float(np.mean([r[k] for r in recs]))
    summ["batch_minus_seq_absrel_pct"] = (summ["batch"]["absrel"] / summ["seq"]["absrel"] - 1) * 100
    write_json(run / "batch_check.json", {"summary": summ, "per_image": recs})
    print(summ, flush=True)


if __name__ == "__main__":
    main()
