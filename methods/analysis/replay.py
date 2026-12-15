"""Re-aggregate the final experiment from image-level scores and timing records."""

from contextlib import redirect_stdout
import csv
import json
import math
import platform
import sys

import numpy as np

from .summary import METHODS, summarize
from ..common import ROOT, read_config, sha256

DATA = ROOT / "data"
REFERENCE = ROOT / "results/reference"
CONDITIONS = ("official", "single", "pair")
DEFAULT_CONFIG = ROOT / "configs/evaluation.json"


def records(path):
    with path.open(newline="", encoding="utf-8") as f:
        yield from csv.DictReader(f)


def check(condition, message):
    if not condition:
        raise ValueError(message)


def images(path, count):
    rows = list(records(path))
    by_id = {int(r["index"]): r["rgb"] for r in rows}
    check(
        len(rows) == len(by_id) == len(set(by_id.values())) == count,
        f"Invalid images in {path}",
    )
    return by_id


def splits():
    nyu_train = images(DATA / "dev/nyuv2.csv", 100)
    nyu = images(DATA / "test/nyuv2.csv", 654)
    check(set(nyu) == set(range(654)), "Invalid NYUv2 test indices")
    for split, mapping in (("train", nyu_train), ("test", nyu)):
        check(
            all(p.startswith(split + "/") for p in mapping.values()),
            f"Wrong NYUv2 {split} split",
        )
    dev = list(map(int, (DATA / "dev/diode_dev100.txt").read_text().split()))
    rest = list(map(int, (DATA / "test/diode_rest671.txt").read_text().split()))
    check(
        len(dev) == 100 and len(rest) == 671 and sorted(dev + rest) == list(range(771)),
        "DIODE must partition all 771 validation images exactly once",
    )
    diode = images(DATA / "test/diode.csv", 671)
    check(set(diode) == set(rest), "DIODE test membership changed")
    return {"nyuv2": nyu, "diode": diode}


def load_scores(path, ids):
    rows = []
    expected = {(d, i, m) for d in ids for i in ids[d] for m in METHODS}
    for row in records(path):
        d = row["dataset"]
        check(d in ("nyuv2", "diode"), f"Unknown dataset {d}")
        if d not in ids:
            continue
        i = row["index"] = int(row["index"])
        key = d, i, row["method"]
        check(key in expected, f"Unexpected or repeated score {key}")
        expected.remove(key)
        rgb = ids[d][i].split("/")
        domain = (
            d
            if d == "nyuv2"
            else ("diode_indoor" if rgb[0] == "indoors" else "diode_outdoor")
        )
        group = rgb[1] if d == "nyuv2" else "/".join(rgb[:3])
        check(
            (row["domain"], row["group"]) == (domain, group), f"Wrong group for {key}"
        )
        for name in ("absrel", "delta1", "ls", "first_mad", "second_mad"):
            value = row[name] = float(row[name])
            check(math.isfinite(value) and value >= 0, f"Invalid {name} for {key}")
        check(row["delta1"] <= 1, f"Expected fractional delta1 for {key}")
        rows.append(row)
    check(not expected, f"Missing {len(expected)} scores")
    return rows


def latency(dataset, ids, config):
    # Same ordering, medians and paired image resampling as pair_latency_fast.main.
    repeats = config["repeats"]
    times = {}
    for row in records(DATA / f"test/{dataset}_latency.csv"):
        key = int(row["index"]), row["condition"], int(row["repeat"])
        t = float(row["seconds"])
        check(key not in times and math.isfinite(t) and t > 0, f"Invalid timing {key}")
        times[key] = t
    expected = {(i, c, r) for i in ids for c in CONDITIONS for r in range(repeats)}
    check(times.keys() == expected, f"Unexpected or missing timing rows for {dataset}")
    med = {
        c: np.array([np.median([times[i, c, r] for r in range(repeats)]) for i in ids])
        for c in CONDITIONS
    }
    boot = np.random.default_rng(config["latency_bootstrap_seed"]).integers(
        0, len(ids), (config["latency_bootstrap_draws"], len(ids))
    )
    result = {"mean_seconds": {c: float(med[c].mean()) for c in CONDITIONS}}
    for num, den in (("single", "official"), ("pair", "official"), ("pair", "single")):
        b = med[num][boot].mean(1) / med[den][boot].mean(1)
        result[f"{num}/{den}"] = {
            "ratio": float(med[num].mean() / med[den].mean()),
            "ci95": np.percentile(b, [2.5, 97.5]).tolist(),
        }
    return result


def evaluate(config_path, out):
    out = out.resolve()
    check(
        not out.exists() or (out.is_dir() and not any(out.iterdir())),
        f"Use a new or empty output folder: {out}",
    )
    for protected in (REFERENCE, ROOT / "results/studies"):
        check(
            not out.is_relative_to(protected.resolve()),
            "Use results/runs for new measurements",
        )
    config = json.loads(config_path.read_text())
    datasets = config["datasets"]
    available = splits()
    check(
        datasets
        and len(set(datasets)) == len(datasets)
        and set(datasets) <= available.keys(),
        "Choose nyuv2, diode or both",
    )
    ids = {d: available[d] for d in datasets}
    scores = ROOT / config["per_image"]
    rows = load_scores(scores, ids)
    timing = {d: latency(d, ids[d], config) for d in datasets}
    out.mkdir(parents=True, exist_ok=True)
    with (out / "details.log").open("w") as log, redirect_stdout(log):
        summarize(rows, out / "summary.csv")
    metrics = {}
    for d in datasets:
        metrics[d] = {}
        for method in METHODS:
            selected = [r for r in rows if r["dataset"] == d and r["method"] == method]
            metrics[d][method] = {
                k + "_pct": float(100 * np.mean([r[k] for r in selected]))
                for k in ("absrel", "delta1")
            }
    result = {
        "mode": "saved_metrics",
        "images": {d: len(ids[d]) for d in datasets},
        "score_rows": len(rows),
        "accuracy": metrics,
        "latency": timing,
    }
    if set(datasets) == set(available):
        expected = json.loads((REFERENCE / "eval_results.json").read_text())
        result["reference_match"] = (
            result == expected
            and (out / "summary.csv").read_bytes()
            == (REFERENCE / "summary.csv").read_bytes()
        )
    (out / "eval_results.json").write_text(json.dumps(result, indent=2) + "\n")
    inputs = [
        scores,
        *DATA.glob("dev/*"),
        *DATA.glob("test/*"),
        ROOT / "configs/experiment.json",
        ROOT / "manifests/source_map.json",
        ROOT / "manifests/model_sources.json",
        REFERENCE / "eval_results.json",
        REFERENCE / "summary.csv",
        *REFERENCE.glob("*/assets.json"),
        *REFERENCE.rglob("run.json"),
    ]
    run = {
        "command": ["python", "main.py", "evaluate", *sys.argv[1:]],
        "settings": config,
        "config_sha256": sha256(config_path),
        "original_repository_head": json.loads(
            (ROOT / "manifests/source_map.json").read_text()
        )["repository_head"],
        "upstream_commit": read_config()["upstream_commit"],
        "original_baseline_seed": 2025,
        "original_alignment_seed": 42,
        "accuracy_bootstrap": {"seed": 2025, "draws": 5000, "unit": "scene or scan"},
        "python": platform.python_version(),
        "numpy": np.__version__,
        "platform": platform.platform(),
        "input_sha256": {
            str(p.relative_to(ROOT) if p.is_relative_to(ROOT) else p): sha256(p)
            for p in inputs
            if p.is_file()
        },
        "source_sha256": {
            "main.py": sha256(ROOT / "main.py"),
            **{
                str(p.relative_to(ROOT)): sha256(p)
                for folder in ("methods", "scripts")
                for p in sorted((ROOT / folder).rglob("*.py"))
            },
        },
    }
    (out / "run.json").write_text(json.dumps(run, indent=2) + "\n")
    return result
