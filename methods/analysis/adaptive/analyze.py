"""Can ground-truth-free statistics of the first 2 views predict the gain of more views?

Reads tables from collect.py. Decision after 2 views (base ensemble): stop, or run views 3-4
(or 3-6). Compares image selection by: oracle (true gain, upper bound), random, disagreement
u (mskim's rule), single features, and learned predictors (ridge, small MLP, gradient boosting)
evaluated by K-fold CV within a dataset and by training on another dataset.

Usage: python methods/analysis/adaptive/analyze.py results/studies/adaptive/table_nyu_test.csv [--train other.csv ...]
"""

from __future__ import annotations

import argparse
import ast
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

FEATS_2 = ["d2_u", "d2_u_norm", "d2_q50", "d2_q90", "d2_q99", "d2_frac05", "d2_frac20", "d2_corr",
           "d2_center_ratio", "p_cv", "p_skew", "p_range", "p_grad", "p_grad_q99", "p_lr_asym", "p_tb"]
FRACS = [0.0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0]


def load(path):
    df = pd.read_csv(path)
    meta = dict(l.split("=", 1) for l in Path(path).with_suffix(".meta.txt").read_text().splitlines() if "=" in l)
    cost = ast.literal_eval(meta["cost"].replace("nan", "None"))
    views = ast.literal_eval(meta["views"])
    c = np.cumsum([cost[v] for v in views])
    return df, c, meta


def models():
    from sklearn.ensemble import GradientBoostingRegressor
    from sklearn.linear_model import RidgeCV
    from sklearn.neural_network import MLPRegressor
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler

    return {
        "ridge": lambda: make_pipeline(StandardScaler(), RidgeCV(alphas=np.logspace(-3, 3, 13))),
        "mlp": lambda: make_pipeline(StandardScaler(), MLPRegressor(hidden_layer_sizes=(16,), alpha=1e-2, max_iter=3000,
                                                                     early_stopping=False, random_state=0)),
        "gbr": lambda: GradientBoostingRegressor(n_estimators=150, max_depth=2, learning_rate=0.05,
                                                 subsample=0.8, random_state=0),
    }


def cv_predict(X, y, make, k=5, reps=5):
    from sklearn.model_selection import KFold

    out = np.zeros(len(y))
    for r in range(reps):
        for tr, te in KFold(k, shuffle=True, random_state=r).split(X):
            m = make().fit(X[tr], y[tr])
            out[te] += m.predict(X[te]) / reps
    return out


def curve(score, base, full):
    """mean AbsRel when the top-f images by score get the extra views."""
    order = np.argsort(-score, kind="stable")
    res = []
    for f in FRACS:
        use = np.zeros(len(base), bool)
        use[order[: int(round(f * len(base)))]] = True
        res.append(np.where(use, full, base).mean())
    return np.array(res)


def auc_gain(cur, rnd):
    """mean over budgets 0<f<1 of (random - method) AbsRel reduction, as % of the f=0 AbsRel."""
    return float(np.mean((rnd[1:-1] - cur[1:-1]) / rnd[0] * 100))


def boot_vs_random(score, base, full, f, n=2000, seed=0):
    """paired bootstrap of (method - random) mean AbsRel at budget f, in % of base mean."""
    rng = np.random.default_rng(seed)
    N = len(base)
    k = int(round(f * N))
    diffs = []
    for _ in range(n):
        b = rng.integers(0, N, N)
        s, bb, ff = score[b], base[b], full[b]
        o = np.argsort(-s, kind="stable")
        use = np.zeros(N, bool)
        use[o[:k]] = True
        meth = np.where(use, ff, bb).mean()
        rnd = bb.mean() * (1 - f) + ff.mean() * f
        diffs.append((meth - rnd) / bb.mean() * 100)
    return np.percentile(diffs, [2.5, 97.5])


def report(name, df, c, target_k, train=None, file=sys.stdout):
    base = df["absrel_2"].to_numpy()
    full = df[f"absrel_{target_k}"].to_numpy()
    gain = base - full
    p = lambda *a: print(*a, file=file)
    p(f"\n## {name}: views 1-2 -> 1-{target_k}  (n={len(df)})")
    p(f"cost (s/img): 2 views {c[1]:.2f}, {target_k} views {c[target_k - 1]:.2f}")
    p(f"fixed: AbsRel 1 view {df['absrel_1'].mean():.5f} | 2 views {base.mean():.5f} | "
      f"{target_k} views {full.mean():.5f}  ({(full.mean() / base.mean() - 1) * 100:+.2f}%)")
    p(f"gain per image: mean {gain.mean():+.5f}, std {gain.std():.5f}, "
      f"positive {np.mean(gain > 0) * 100:.0f}%")
    X = df[FEATS_2].to_numpy(float)
    rho_err = {f: spearmanr(df[f], base).correlation for f in FEATS_2}
    rho_gain = {f: spearmanr(df[f], gain).correlation for f in FEATS_2}
    p("\nSpearman with base error / with gain (single features):")
    for f in FEATS_2:
        p(f"  {f:16s} err {rho_err[f]:+.2f}   gain {rho_gain[f]:+.2f}")
    p(f"  {'base AbsRel(GT!)':16s} err  1.00   gain {spearmanr(base, gain).correlation:+.2f}  (not usable: needs GT)")

    rnd = base.mean() * (1 - np.array(FRACS)) + full.mean() * np.array(FRACS)
    scores = {"oracle (true gain)": gain, "u (mskim rule)": df["d2_u"].to_numpy()}
    for nm, mk in models().items():
        if train is None:
            scores[f"{nm} (5-fold CV)"] = cv_predict(X, gain, mk)
        else:
            tdf = train
            tg = tdf["absrel_2"].to_numpy() - tdf[f"absrel_{target_k}"].to_numpy()
            scores[f"{nm} (trained on other set)"] = mk().fit(tdf[FEATS_2].to_numpy(float), tg).predict(X)
    p("\nselection by score; mean AbsRel at budget f (fraction of images given the extra views):")
    p(f"  {'method':28s} rho(gain) " + " ".join(f"{f:>7.1f}" for f in FRACS) + "  avg gain vs random [%]  CI@0.3")
    p(f"  {'random (expected)':28s} {'':9s} " + " ".join(f"{v:7.5f}" for v in rnd))
    for nm, s in scores.items():
        cur = curve(s, base, full)
        ci = boot_vs_random(s, base, full, 0.3)
        rho = spearmanr(s, gain).correlation
        p(f"  {nm:28s} {rho:+9.2f} " + " ".join(f"{v:7.5f}" for v in cur)
          + f"  {auc_gain(cur, rnd):+6.2f}   [{ci[0]:+.2f},{ci[1]:+.2f}]")
    p("  (avg gain vs random > 0 = better than random; CI@0.3 = method-random in % of AbsRel, <0 is better)")
    return scores


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("table")
    ap.add_argument("--train", default=None, help="table to train predictors on (else 5-fold CV)")
    ap.add_argument("--k", type=int, nargs="+", default=[4, 6])
    ap.add_argument("--train-n", type=int, default=0, help="random subset of the training table (seed 0)")
    a = ap.parse_args()
    df, c, meta = load(a.table)
    train = load(a.train)[0] if a.train else None
    if train is not None and a.train_n:
        train = train.sample(n=min(a.train_n, len(train)), random_state=0)
        a.train = f"{a.train}[n={len(train)}]"
    for k in a.k:
        report(f"{meta['ladder']}" + (f" (train: {Path(a.train).stem})" if a.train else ""), df, c, k, train)


if __name__ == "__main__":
    main()
