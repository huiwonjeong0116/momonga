"""Offline (CPU) per-image official + LS AbsRel on DIODE rest671 for saved predictions; writes a CSV. No inference.

Usage: python -m methods.analysis.outdoor.outdoor_rescore OUT.csv RUN [RUN ...]   (runs holding official_s2025, res1024*, res1024_w*0)
"""
from methods.common import ROOT as PROJECT_ROOT
import csv, os, sys, glob
os.environ.setdefault("MARIGOLD_RUN_OWNER", "mskim")
BASE = str(PROJECT_ROOT)
os.environ["MARIGOLD_DEPTH_EVAL_DATASET_ROOT"] = f"{BASE}/cache/mskim/data"
import numpy as np
from pathlib import Path
from methods.inference import screen
from methods.inference.ensemble import align
from methods.inference.fusion.ls_check import ls_score
screen.DATASET = "diode"
runs = sys.argv[2:]
sets = {"base": ["official_s2025"], "r1024": ["res1024"], "flipview": ["res1024_flip"], "flip": ["res1024", "res1024_flip"],
        "s1": ["res1024_wi0"], "s2s1": ["res1024", "res1024_wi0"],
        "four": ["res1024", "res1024_flip", "res1024_wi0", "res1024_wf0"]}
need = {m for ms in sets.values() for m in ms}
keep = {int(x) for x in Path(f"{BASE}/data/test/diode_rest671.txt").read_text().split()}
preds, rgb = {}, {}
for r_ in runs:
    for r in csv.DictReader(open(f"{r_}/metrics.csv")):
        rgb[int(r["index"])] = r["rgb"]
    for f in sorted(Path(r_, "predictions").glob("*.npz")):
        i = int(f.stem)
        if i in keep:
            z = np.load(f)
            preds.setdefault(i, {}).update({k: z[k] for k in z.files if k in need and k not in preds.get(i, {})})
idx = sorted(i for i in preds if need <= set(preds[i]))
print("images", len(idx), flush=True)
ds = screen.gt_dataset("test")
w = csv.writer(open(sys.argv[1], "w")); w.writerow(["index", "rgb", "set", "official", "ls"])
for n, i in enumerate(idx):
    it = ds[i]
    gt = it["depth_raw_linear"].squeeze().numpy(); mask = it["valid_mask_raw"].squeeze().numpy().astype(bool)
    for label, ms in sets.items():
        first = preds[i][ms[0]].astype(np.float32)
        p = np.mean([first] + [align(preds[i][m].astype(np.float32), first) for m in ms[1:]], 0)
        w.writerow([i, rgb[i], label, screen.score(p, gt, mask)["absrel"], ls_score(p, gt, mask)[0]])
    if (n + 1) % 100 == 0: print(n + 1, flush=True)
