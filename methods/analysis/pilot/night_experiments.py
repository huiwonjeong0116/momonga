"""Frozen-model exploratory experiments; never replace the official baseline."""

import argparse
import csv
import json
import os
from pathlib import Path
import time
import traceback

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "0")
os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
os.environ.setdefault("MARIGOLD_RUN_OWNER", "hwjeong")

import numpy as np
import torch
import torch.nn.functional as F
from scipy.stats import spearmanr

from methods.api import DepthExperiment, prepare_image
from methods.common import (
    ROOT,
    data_dir,
    new_run,
    select_indices,
    split_rows,
    write_csv,
    write_json,
    sha256,
    require_data,
)
from methods.evaluation import evaluate_ppd
from methods.experiments import load_gt_dataset

REFERENCE = ROOT / "results/runs/hwjeong/variability_20261201T141720.001761Z"
REFERENCE_CACHE = ROOT / "cache" / REFERENCE.name / "nyuv2"
SEEDS = list(range(2025, 2035))


def read_csv(path):
    with Path(path).open() as handle:
        return list(csv.DictReader(handle))


def resize(a, shape):
    return F.interpolate(
        torch.as_tensor(a).float()[None, None],
        size=shape,
        mode="bilinear",
        align_corners=False,
    )[0, 0].numpy()


def normalize(a):
    """GT-free affine normalization for uncertainty rankings."""
    q25, q75 = np.percentile(a, [25, 75])
    return (a - np.median(a)) / max(float(q75 - q25), 1e-6)


def match_reference(a, reference):
    """Fit raw affine-log predictions to another prediction; never to GT."""
    x, y = a.astype(np.float64), reference.astype(np.float64)
    xc = x - x.mean()
    scale = float(np.mean(xc * (y - y.mean())) / max(np.mean(xc * xc), 1e-12))
    if not np.isfinite(scale) or scale <= 0:
        raise ValueError("Degenerate/negative prediction-to-prediction alignment")
    return (scale * x + y.mean() - scale * x.mean()).astype(np.float32)


def check_reference():
    status = json.loads((REFERENCE / "status.json").read_text())
    if status["status"] != "complete":
        raise RuntimeError("Cached reference experiment is incomplete")
    recorded = json.loads((REFERENCE / "run.json").read_text())
    # Additive new experiment code is allowed; changing any old source is not.
    for name, digest in recorded["source_sha256"].items():
        if sha256(ROOT / name) != digest:
            raise RuntimeError(f"Reference source changed: {name}")
    if sha256(ROOT / "manifests/assets.json") != recorded["assets_manifest_sha256"]:
        raise RuntimeError("Reference model manifest changed")


def bootstrap_delta(baseline, candidate):
    delta = np.asarray(baseline) - np.asarray(candidate)
    rng = np.random.default_rng(2025)
    draw = rng.integers(0, len(delta), (10000, len(delta)))
    lo, hi = np.quantile(delta[draw].mean(1), [0.025, 0.975])
    return {
        "absrel_reduction": float(delta.mean()),
        "ci95_low": float(lo),
        "ci95_high": float(hi),
        "bootstrap_seed": 2025,
    }


def risk_statistics(score, error, mask):
    """AUSE over retained fractions 0.1..1, using per-pixel AbsRel risk."""
    s, e = score[mask].astype(np.float64), error[mask].astype(np.float64)
    if not np.isfinite(s).all() or not np.isfinite(e).all():
        raise ValueError("Nonfinite risk input")
    keep = np.linspace(0.1, 1, 19)
    # Stable ties use raster order, recorded as a limitation in the plan.
    ordered = e[np.argsort(s, kind="stable")]
    oracle = np.sort(e)
    counts = np.maximum(1, np.floor(keep * len(e)).astype(int))
    risks = np.cumsum(ordered)[counts - 1] / counts
    optimal = np.cumsum(oracle)[counts - 1] / counts
    corr = float(spearmanr(s, e).statistic) if np.ptp(s) else float("nan")
    return {
        "spearman": corr if np.isfinite(corr) else None,
        "ause_absrel": float(np.trapz(risks - optimal, keep) / 0.9),
        "aurg_absrel": float(np.trapz(e.mean() - risks, keep) / 0.9),
        "risk_keep50": float(risks[8]),
        "risk_keep80": float(risks[14]),
        "risk_all": float(e.mean()),
    }


def cache_analysis(run, limit=50):
    check_reference()
    require_data(["nyuv2"])
    gt_dataset = load_gt_dataset("nyuv2")
    rows, uncertainty, cache_hashes = [], [], {}
    cache = ROOT / "cache/hwjeong" / run.name
    cache.mkdir(parents=True)

    def evaluate_cached(pred, gt, mask):
        start = time.perf_counter()
        result = evaluate_ppd(pred, gt, mask, "nyuv2")
        with (run / "calls.jsonl").open("a") as handle:
            handle.write(
                json.dumps(
                    {
                        "operation": "evaluate_cached",
                        "seconds": time.perf_counter() - start,
                        "nfe": 0,
                        "alignment_seed": 42,
                    }
                )
                + "\n"
            )
        return result

    indices = select_indices("nyuv2")[:limit]
    for index in indices:
        source = REFERENCE_CACHE / f"{index:06d}"
        for path in [
            source / "posterior.npz",
            source / "posterior_mean_prediction.npz",
            *[source / "temperature_1" / f"seed_{s}.npz" for s in SEEDS],
        ]:
            cache_hashes[str(path)] = sha256(path)
        write_json(run / "cache_inputs_sha256.json", cache_hashes)
        preds = [
            np.load(source / "temperature_1" / f"seed_{s}.npz")["prediction_log"]
            for s in SEEDS
        ]
        item = gt_dataset[index]
        gt, mask = [
            item[k].squeeze().numpy() for k in ("depth_raw_linear", "valid_mask_raw")
        ]
        base = evaluate_cached(preds[0], gt, mask)
        mean_pred = np.load(source / "posterior_mean_prediction.npz")["prediction_log"]
        methods = {"single": preds[0], "posterior_mean": mean_pred}
        for k in (2, 4, 10):
            stack = np.stack(preds[:k]).astype(np.float64)
            methods[f"average_{k}"] = stack.mean(0).astype(np.float32)
            methods[f"median_{k}"] = np.median(stack, axis=0).astype(np.float32)
        for name, pred in methods.items():
            result = base if name == "single" else evaluate_cached(pred, gt, mask)
            rows.append({"index": index, "method": name, **result.metrics})
        error = np.abs(base.aligned_depth - base.gt) / np.maximum(base.gt, 1e-6)
        normalized = np.stack([normalize(p) for p in preds])
        posterior = np.load(source / "posterior.npz")["posterior_variance"].squeeze()
        posterior_std = np.sqrt(posterior).mean(0)
        image_path = data_dir() / "nyuv2" / split_rows("nyuv2")[index][0]
        rgb = prepare_image(image_path, "nyuv2")[0].numpy().mean(0)

        def gradient(x):
            return np.hypot(*np.gradient(x))

        scores = {f"sample_std_{k}": normalized[:k].std(0) for k in (2, 4, 10)}
        scores.update(
            posterior_std=resize(posterior_std, error.shape),
            rgb_gradient=gradient(rgb),
            prediction_gradient=gradient(normalize(preds[0])),
        )
        np.savez_compressed(cache / f"{index:06d}_uncertainty.npz", **scores)
        for name, score in scores.items():
            uncertainty.append(
                {
                    "index": index,
                    "score": name,
                    **risk_statistics(score, error, base.mask),
                }
            )
        write_csv(run / "cache_methods.csv", rows)
        write_csv(run / "uncertainty.csv", uncertainty)
        print(f"cache analysis {index}", flush=True)
    aggregate = []
    baseline = [r["abs_relative_difference"] for r in rows if r["method"] == "single"]
    for name in methods:
        subset = [r for r in rows if r["method"] == name]
        values = [r["abs_relative_difference"] for r in subset]
        aggregate.append(
            {
                "method": name,
                "n": len(subset),
                "absrel": float(np.mean(values)),
                "delta1": float(np.mean([r["delta1_acc"] for r in subset])),
                **bootstrap_delta(baseline, values),
            }
        )
    write_csv(run / "method_summary.csv", aggregate)
    seed_rows = [
        r
        for r in read_csv(REFERENCE / "seed_metrics.csv")
        if float(r["temperature"]) == 1
    ]
    oracle = [
        min(
            float(r["abs_relative_difference"])
            for r in seed_rows
            if int(r["index"]) == i
        )
        for i in indices
    ]
    write_json(
        run / "oracle_diagnostic.json",
        {
            "label": "GT-selected best of ten per image; not a deployable method or a bound on fusion",
            "absrel": float(np.mean(oracle)),
            **bootstrap_delta(baseline, oracle),
        },
    )
    summary = []
    for name in scores:
        subset = [r for r in uncertainty if r["score"] == name]
        record = {"score": name, "n": len(subset)}
        for key in (
            "spearman",
            "ause_absrel",
            "aurg_absrel",
            "risk_keep50",
            "risk_keep80",
            "risk_all",
        ):
            vals = [r[key] for r in subset if r[key] is not None]
            record[key] = float(np.mean(vals)) if vals else None
        summary.append(record)
    write_csv(run / "uncertainty_summary.csv", summary)


def resolution_experiments(run, limit):
    check_reference()
    require_data(["nyuv2"])
    api = DepthExperiment("nyuv2", run)
    api._load()
    gt_dataset = load_gt_dataset("nyuv2")
    cache = ROOT / "cache/hwjeong" / run.name
    cache.mkdir(parents=True)
    results, gates = [], []

    def infer(tensor, tag, folder):
        torch.cuda.synchronize()
        start = time.perf_counter()
        prediction = api.predict(tensor, 1, [2025], "mean", 0)[0]
        torch.cuda.synchronize()
        seconds = time.perf_counter() - start
        np.savez_compressed(
            folder / f"forward_{tag}.npz",
            prediction_log=prediction,
            **{k: v.numpy() for k, v in api.last_encoding.items()},
        )
        return prediction, seconds

    for rank, index in enumerate(select_indices("nyuv2")[:limit]):
        image_path = data_dir() / "nyuv2" / split_rows("nyuv2")[index][0]
        image = prepare_image(image_path, "nyuv2")
        h, w = image.shape[-2:]
        item = gt_dataset[index]
        gt, mask = [
            item[k].squeeze().numpy() for k in ("depth_raw_linear", "valid_mask_raw")
        ]
        folder = cache / f"{index:06d}"
        folder.mkdir()
        write_json(
            folder / "input.json", {"index": index, "rgb_sha256": sha256(image_path)}
        )
        native, native_seconds = infer(image, "native", folder)
        reference_path = (
            REFERENCE_CACHE / f"{index:06d}" / "posterior_mean_prediction.npz"
        )
        reference = np.load(reference_path)["prediction_log"]
        if not np.array_equal(native, reference):
            raise RuntimeError(
                f"Native mean differs from verified reference at index {index}"
            )
        methods = {"mean_scale_1": (native, native_seconds, 1)}
        start = time.perf_counter()
        posterior_std = float(
            np.sqrt(api.last_encoding["posterior_variance"].numpy()).mean()
        )
        posterior_gate_seconds = time.perf_counter() - start
        for scale in (0.5, 0.75, 1.5, 2.0):
            shape = tuple(max(16, int(round(v * scale / 16)) * 16) for v in (h, w))
            start = time.perf_counter()
            tensor = F.interpolate(
                image, size=shape, mode="bilinear", align_corners=False, antialias=True
            )
            prep_seconds = time.perf_counter() - start
            prediction, seconds = infer(tensor, f"scale_{scale:g}", folder)
            seconds += prep_seconds
            start = time.perf_counter()
            prediction = resize(prediction, (h, w))
            seconds += time.perf_counter() - start
            methods[f"mean_scale_{scale:g}"] = (prediction, seconds, 1)
        flip, seconds = infer(torch.flip(image, [-1]), "flip", folder)
        start = time.perf_counter()
        flip = match_reference(np.flip(flip, -1).copy(), native)
        fused = (native + flip) / 2
        methods["mean_flip_fusion"] = (
            fused,
            native_seconds + seconds + time.perf_counter() - start,
            2,
        )
        if rank < 20:
            # Four overlapping 75% crops, each expanded to native resolution.
            ch, cw = (int(v * 0.75) for v in (h, w))
            total, weights = native.astype(np.float64).copy(), np.ones((h, w))
            crop_seconds = native_seconds
            for top, left in ((0, 0), (0, w - cw), (h - ch, 0), (h - ch, w - cw)):
                start = time.perf_counter()
                crop = image[:, :, top : top + ch, left : left + cw]
                crop = F.interpolate(
                    crop,
                    size=(h, w),
                    mode="bilinear",
                    align_corners=False,
                    antialias=True,
                )
                prep_seconds = time.perf_counter() - start
                prediction, seconds = infer(crop, f"crop_{top}_{left}", folder)
                seconds += prep_seconds
                start = time.perf_counter()
                prediction = match_reference(
                    resize(prediction, (ch, cw)),
                    native[top : top + ch, left : left + cw],
                )
                window = np.outer(np.hanning(ch), np.hanning(cw))
                total[top : top + ch, left : left + cw] += prediction * window
                weights[top : top + ch, left : left + cw] += window
                crop_seconds += seconds + time.perf_counter() - start
            methods["mean_crop4_fusion"] = (
                (total / weights).astype(np.float32),
                crop_seconds,
                5,
            )
        for name, (prediction, seconds, nfe) in methods.items():
            result = api.evaluate(prediction, gt, mask)
            np.savez_compressed(
                folder / f"{name}.npz",
                prediction_log=prediction,
                aligned_depth_m=result.aligned_depth,
            )
            results.append(
                {
                    "index": index,
                    "method": name,
                    "seconds": seconds,
                    "nfe": nfe,
                    **result.metrics,
                }
            )
        start = time.perf_counter()
        disagreement = float(
            np.mean(
                np.abs(match_reference(methods["mean_scale_0.5"][0], native) - native)
            )
        )
        gates.append(
            {
                "index": index,
                "low_native_disagreement": disagreement,
                "native_posterior_std": posterior_std,
                "posterior_gate_seconds": posterior_gate_seconds,
                "gate_seconds": time.perf_counter() - start,
            }
        )
        write_csv(run / "resolution.csv", results)
        write_csv(run / "gates.csv", gates)
        print(f"resolution {rank + 1}/{limit}, index={index}", flush=True)
    # Method summaries use matching images, including the 20-image crop subset.
    summaries = []
    for name in dict.fromkeys(r["method"] for r in results):
        subset = [r for r in results if r["method"] == name]
        ids = [r["index"] for r in subset]
        base = [
            r["abs_relative_difference"]
            for r in results
            if r["method"] == "mean_scale_1" and r["index"] in ids
        ]
        summaries.append(
            {
                "method": name,
                "n": len(subset),
                "absrel": float(
                    np.mean([r["abs_relative_difference"] for r in subset])
                ),
                "delta1": float(np.mean([r["delta1_acc"] for r in subset])),
                "seconds": float(np.mean([r["seconds"] for r in subset])),
                "nfe": subset[0]["nfe"],
                **bootstrap_delta(base, [r["abs_relative_difference"] for r in subset]),
            }
        )
    write_csv(run / "resolution_summary.csv", summaries)
    adaptive_analysis(run, results, gates)


def adaptive_analysis(run, results, gates):
    """Fixed batch budgets; GT never enters the two deployable gate scores."""
    lookup = {(r["index"], r["method"]): r for r in results}
    ids = [r["index"] for r in gates]
    rows = []
    for score_name in ("low_native_disagreement", "native_posterior_std"):
        scores = np.array([r[score_name] for r in gates])
        ranked = np.argsort(-scores, kind="stable")
        for fraction in (0.1, 0.25, 0.5):
            k = int(np.ceil(len(ids) * fraction))
            selected = set(ranked[:k])
            absrel, delta1, costs = [], [], []
            for pos, i in enumerate(ids):
                native = lookup[i, "mean_scale_1"]
                high = lookup[i, "mean_scale_2"]
                chosen = high if pos in selected else native
                # Disagreement needs low+native; posterior uses native only.
                cost = native["seconds"]
                if score_name == "low_native_disagreement":
                    cost += (
                        lookup[i, "mean_scale_0.5"]["seconds"]
                        + gates[pos]["gate_seconds"]
                    )
                else:
                    cost += gates[pos]["posterior_gate_seconds"]
                if pos in selected:
                    cost += high["seconds"]
                absrel.append(chosen["abs_relative_difference"])
                delta1.append(chosen["delta1_acc"])
                costs.append(cost)
            rows.append(
                {
                    "gate": score_name,
                    "budget_fraction": fraction,
                    "selected": k,
                    "n": len(ids),
                    "absrel": float(np.mean(absrel)),
                    "delta1": float(np.mean(delta1)),
                    "seconds": float(np.mean(costs)),
                    "mean_nfe": (2 if score_name == "low_native_disagreement" else 1)
                    + k / len(ids),
                    "selected_indices": json.dumps([ids[j] for j in sorted(selected)]),
                }
            )
    write_csv(run / "adaptive.csv", rows)
    # Expected uniform-random allocation is exact by linearity; no GT-based ranking.
    random_rows = []
    for fraction in (0.1, 0.25, 0.5):
        p = np.ceil(len(ids) * fraction) / len(ids)
        low = [lookup[i, "mean_scale_1"] for i in ids]
        high = [lookup[i, "mean_scale_2"] for i in ids]
        random_rows.append(
            {
                "budget_fraction": fraction,
                "actual_fraction": p,
                "absrel_expected": float(
                    np.mean(
                        [
                            (1 - p) * a["abs_relative_difference"]
                            + p * b["abs_relative_difference"]
                            for a, b in zip(low, high)
                        ]
                    )
                ),
                "delta1_expected": float(
                    np.mean(
                        [
                            (1 - p) * a["delta1_acc"] + p * b["delta1_acc"]
                            for a, b in zip(low, high)
                        ]
                    )
                ),
                "seconds_expected": float(
                    np.mean(
                        [a["seconds"] + p * b["seconds"] for a, b in zip(low, high)]
                    )
                ),
                "mean_nfe": 1 + p,
            }
        )
    write_csv(run / "random_budget_reference.csv", random_rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=["cache", "resolution"])
    parser.add_argument("--limit", type=int, default=50)
    args = parser.parse_args()
    if not 1 <= args.limit <= 50:
        parser.error("limit must be 1..50")
    run = new_run(
        f"night_{args.stage}",
        {
            "reference": str(REFERENCE),
            "stage": args.stage,
            "limit": args.limit,
            "seeds": SEEDS,
            "bootstrap_seed": 2025,
            "exploratory_not_official_baseline": True,
            "input_scales": [0.5, 0.75, 1, 1.5, 2],
            "input_resize": "bilinear_antialias_align_corners_false",
            "output_resize": "bilinear_align_corners_false_raw_log",
            "posterior_mode": "mean",
            "temperature": 0,
            "crop_fraction": 0.75,
            "crop_first_n": 20,
            "crop_anchor": "native prediction",
            "gate_budgets": [0.1, 0.25, 0.5],
            "uncertainty_normalization": "per_prediction_median_IQR_no_GT",
            "risk_retained_fractions": np.linspace(0.1, 1, 19).tolist(),
        },
    )
    print(f"RUN_DIR={run}", flush=True)
    start = time.perf_counter()
    try:
        if args.stage == "cache":
            cache_analysis(run, args.limit)
        else:
            resolution_experiments(run, args.limit)
        write_json(
            run / "status.json",
            {"status": "complete", "seconds": time.perf_counter() - start},
        )
        print(run, flush=True)
    except BaseException as exc:
        write_json(run / "status.json", {"status": "failed", "error": repr(exc)})
        (run / "exception.txt").write_text(traceback.format_exc())
        raise


if __name__ == "__main__":
    main()
