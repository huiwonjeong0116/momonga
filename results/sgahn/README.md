# sgahn: uncertainty-guided adaptive sampling — offline check (2026-12-15)

Question: can ground-truth-free statistics of the first 2 views predict, per image, the AbsRel gain
of running more views? Frozen model, no GPU: saved predictions from mskim's runs (read only).

## Setup

- View ladder (each new view aligned to view 1, mean ensemble):
  - NYU test 654: res768, +flip | +res896, +res896 flip | +Stage-1 res896, +flip
  - DIODE 671 (val minus dev): res1024, +flip | +res896, +flip | +Stage-1 rp87, +flip
- Decision after 2 views: add views 3-4 (or 3-6) or stop. Gain = AbsRel(2 views) − AbsRel(4 or 6 views).
- Features (no GT): disagreement of the 2 views (mean, quantiles, fraction above threshold, correlation,
  center ratio) and statistics of the ensemble prediction (spread, skew, gradients, asymmetry). 16 features.
- Predictors: ridge, MLP (16 hidden), gradient boosting. 5-fold CV ×5 within a set, and trained on the
  other dataset. Compared with random selection at the same budget and the oracle (true gain).
- Code: `ours/sgahn/collect.py` (per-image table), `ours/sgahn/analyze.py`. Full output: `analysis_v1.txt`.

## Results

| Set | Step | Fixed ensemble | Oracle selection (upper bound) | Best learned / u rule vs random | ρ(any feature, gain) |
|---|---|---|---|---|---|
| NYU test | 2→4 views | −1.50% | +1.53% better than random (avg over budgets) | within ±0.3%, CI includes 0 | ≤ 0.04 |
| NYU test | 2→6 views | −4.14% | +2.46% | within ±0.2%, CI includes 0 | ≤ 0.06 |
| DIODE | 2→4 views | −0.74% | +2.66% | within ±0.5%, CI includes 0 | ≤ 0.14 |
| DIODE | 2→6 views | −2.51% | +3.87% | within ±0.5%, CI includes 0 | ≤ 0.10 |

- Disagreement predicts error (ρ 0.2–0.5) but not gain (|ρ| ≤ 0.1). Same as mskim's folder 07, now with
  16 features, a learned MLP, two datasets and cross-dataset training.
- Headroom exists: an oracle that knew the gain would save 1.5–3.9% AbsRel at the same cost.
- Why it fails: a per-image gain is not a stable property of the image. The gain of one extra step does
  not predict the gain of the next (Spearman g(1→2) vs g(2→4) −0.01; g(2→4) vs g(4→6) 0.04 NYU, −0.02
  DIODE). Even the true error of the 2-view ensemble (needs GT) only reaches ρ 0.06–0.20 with gain.
- Sequential rule (decide again after 4 views with 4-view disagreement): |ρ| ≤ 0.07 with the 4→6 gain.
- Gains are concentrated: on NYU the top 10% of images carry 84% of the total 2→4 gain.

## Larger training set (NYU train 795, generated 2026-12-15 on GPU 0, `analysis_v2_train795.txt`)

Same 6-view ladder on all 795 NYU train images (`ours/sgahn/explore9.py` = copy of mskim's explore9,
run `results/runs/sgahn/explore9_nyuv2_train_20261215T053116.285407Z`, 4074 s). Predictors trained on
100 / 200 / 400 / 795 train images, tested on NYU test 654 and DIODE 671.

| Train n | NYU test 2→4: best avg gain vs random | NYU test 2→6 | ρ(pred, gain) |
|---|---|---|---|
| 100 | +0.07% (ridge) | +0.18% (ridge) | ≤ 0.04 |
| 200 | +0.02% | +0.14% | ≤ 0.04 |
| 400 | −0.01% | +0.20% (CI@0.3 [−0.88, −0.05]) | ≤ 0.02 |
| 795 | −0.05% | +0.20% (CI@0.3 [−0.78, −0.00]) | ≤ 0.03 |
| oracle | +1.53% | +2.46% | 1 |

- No learning curve: 8x more training data does not move any predictor off random. The ridge 2→6 CI
  at n=400/795 just excludes 0 at one budget, but the gain is 0.2% (vs 2.5% oracle), ρ 0.02, and the
  same model on DIODE is significantly worse than random (−0.59%, CI [+0.02, +1.72]). Not a result.
- Trained on 795 NYU train, applied to DIODE: all within ±0.6% of random.
- 5-fold CV within the 795 train images: ρ ≤ 0.06, ≤ +0.21% vs random (CIs include 0).
- Conclusion holds: the gain from more views is not predictable from GT-free statistics, and this is
  not a training-set-size problem.

## Status

Not run: GPU latency measurement (no rule worth timing).
