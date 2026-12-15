"""Compose the exact default PPD helpers and metrics from official eval.py."""

from dataclasses import dataclass
import numpy as np
import torch


@dataclass
class EvaluationResult:
    metrics: dict
    aligned_depth: np.ndarray
    gt: np.ndarray
    mask: np.ndarray
    scale: float
    shift: float


def evaluate_ppd(pred, gt, mask, dataset):
    from evaluation.depth import eval as official
    from evaluation.src.util.alignment import depth2log_space, log_space2depth
    from evaluation.src.util import metric
    from .common import SPLITS

    if dataset not in SPLITS:
        raise ValueError(f"Unknown dataset: {dataset}")
    pred = np.asarray(pred, dtype=np.float32)
    gt = np.asarray(gt, dtype=np.float32)
    mask = np.asarray(mask, dtype=bool)
    if pred.ndim != 2 or gt.ndim != 2 or mask.shape != gt.shape:
        raise ValueError("Expected 2D prediction and matching 2D GT/mask")
    if not np.isfinite(pred).all() or not np.isfinite(gt[mask]).all():
        raise ValueError("Nonfinite input; do not silently remove pixels")
    if dataset != "eth3d" and pred.shape != gt.shape:
        raise ValueError("Prediction/GT shape mismatch; check official preprocessing")
    gt, mask, pred = official._resize_for_ppd_protocol(gt, mask, pred, dataset)
    mask = official._apply_ppd_mask(gt, mask, dataset)
    mask = official._apply_diode_gradient_filter(gt, mask, dataset)
    if not mask.any():
        raise ValueError("No valid pixels after official masking")
    gt_log, positive = depth2log_space(gt, return_mask=True)
    aligned_log, scale, shift = official.align_log_space_ransac_ppd(
        pred, gt_log, mask & positive
    )
    depth = log_space2depth(aligned_log)
    depth = official._clip_depth_like_ppd(depth, gt, mask)
    depth = np.clip(depth, a_min=1e-6, a_max=None)
    ts = [torch.from_numpy(x) for x in (depth, gt, mask)]
    values = {
        name: float(getattr(metric, name)(*ts).item()) for name in official.eval_metrics
    }
    if not all(np.isfinite(x) for x in values.values()):
        raise ValueError("Nonfinite metric")
    return EvaluationResult(values, depth, gt, mask, float(scale), float(shift))
