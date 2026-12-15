"""Offline (CPU, saved tables only): does a two-number law predict the gain of every 2-pass pair tried so far?

  ratio = sqrt((1 - w)^2 + w^2 q^2 + 2 w (1 - w) rho q)      pair error / first-member error
  q   = mean AbsRel(second) / mean AbsRel(first), least-squares alignment, one number per domain
  rho = median over images of the per-pixel log-error correlation (folder 06 definition), one number per domain
Part A (selection sets): law vs the measured pair gain (w = 0.5) of every saved variant.
Part B (selection -> evaluation): (rho, q) from the selection set vs the pair gain measured on the evaluation set.
No predictions are read; every input is a per_image.csv / summary.csv of an earlier run.

Usage: python -m methods.analysis.correlation.two_number_law [--fig-dir DIR]
"""

from __future__ import annotations

import argparse
import json
import os

os.environ.setdefault("MARIGOLD_RUN_OWNER", "hwjeong")

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from scipy.stats import spearmanr  # noqa: E402

from methods.common import ROOT, new_run, write_json  # noqa: E402

R = f"{ROOT}/results/runs/hwjeong"
SEL = ["variant_diversity_20261214T144626.264527Z", "variant_diversity_20261214T162336.463124Z",
       "variant_diversity_20261214T163336.933363Z", "variant_diversity_20261214T171313.682975Z",
       "variant_diversity_20261214T172133.290620Z"]
CKPT = "other_ckpt_20261214T162156.249250Z"
EVAL06 = {"nyuv2": "ensemble_gain_nyuv2_20261214T140953.469078Z", "diode": "ensemble_gain_diode_20261214T140953.464984Z"}
ASYM = ["asym_eval_20261214T173955.682833Z", "asym_eval_20261214T182123.695714Z", "asym_eval_20261214T182313.618079Z",
        "asym_eval_20261214T185835.906234Z", "asym_eval_20261214T190957.642308Z", "asym_eval_20261215T022010.059122Z"]
FUSION = "asym_fusion_20261214T190912.554539Z"
DOMAINS = ["nyuv2", "diode_indoor", "diode_outdoor"]
BASE = {"nyuv2": "res768", "diode_indoor": "res1024", "diode_outdoor": "res1024"}
CATS = ["input / setting", "prompt", "resolution / position", "flip", "stage-1 family", "stage-1 + flip",
        "other-format checkpoint"]
COLORS = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2"]
MARKERS = ["o", "s", "^", "D", "v", "P", "X"]


def law(q, rho, w=0.5):
    return (np.sqrt((1 - w) ** 2 + w**2 * q**2 + 2 * w * (1 - w) * rho * q) - 1) * 100


def category(v):
    if v.startswith("ck:"):
        return CATS[6]
    tok = v.split("_", 1)[1] if "_" in v else ""
    parts = tok.split(".")
    s1 = "s1" in parts or tok in ("wi0", "wf0")
    flip = "f" in parts or tok in ("flip", "wf0")
    if tok.startswith(("ctx", "txt")):
        return CATS[1]
    if s1 and flip:
        return CATS[5]
    if s1 or tok.startswith("wi"):
        return CATS[4]
    if flip:
        return CATS[3]
    if tok == "" or v.startswith("tile") or tok.startswith(("rp", "rl", "c.rp")):
        return CATS[2]
    return CATS[0]


def selection():
    per = pd.concat([pd.read_csv(f"{R}/{r}/per_image.csv") for r in SEL])
    summ = pd.concat([pd.read_csv(f"{R}/{r}/summary.csv") for r in SEL]).drop_duplicates(["domain", "variant"])
    summ = summ[~summ.variant.str.contains(r"_lflip$|_vflip$|\.ck")]
    per = per.merge(summ[["domain", "variant", "run"]], on=["domain", "variant", "run"])
    rows = []
    for (dom, v), g in per.groupby(["domain", "variant"], sort=False):
        qi = g.ls_variant / g.ls_base
        rows.append({"domain": dom, "variant": v, "q": g.ls_variant.mean() / g.ls_base.mean(), "rho": g.rho.median(),
                     "law_img": ((g.ls_base * np.sqrt(0.25 + 0.25 * qi**2 + 0.5 * g.rho * qi)).sum() / g.ls_base.sum() - 1) * 100})
    t = pd.DataFrame(rows).merge(summ[["domain", "variant", "run", "n", "pair_pred", "pair_ls", "pair_ls_lo", "pair_ls_hi"]],
                                 on=["domain", "variant"])
    t = t.rename(columns={"pair_pred": "cov", "pair_ls": "measured", "pair_ls_lo": "lo", "pair_ls_hi": "hi"})
    c = pd.read_csv(f"{R}/{CKPT}/summary.csv").set_index(["domain", "set"])
    ck = [{"domain": dom, "variant": f"ck:{m}", "q": 1 + c.loc[(dom, f"solo {m}"), "ls"] / 100,
           "rho": c.loc[(dom, f"solo {m}"), "rho_median"], "law_img": np.nan, "run": CKPT, "n": c.loc[(dom, f"S2+{m}"), "n"],
           "cov": np.nan, "measured": c.loc[(dom, f"S2+{m}"), "ls"], "lo": c.loc[(dom, f"S2+{m}"), "ls_lo"],
           "hi": c.loc[(dom, f"S2+{m}"), "ls_hi"]} for dom in DOMAINS for m in ("D", "Df", "U", "Uf")]
    t = pd.concat([t, pd.DataFrame(ck)], ignore_index=True)
    t["law"] = law(t.q, t.rho)
    t["category"] = t.variant.map(category)
    return t


def fit_stats(pred, meas, lo, hi):
    ok = pred.notna()
    pred, meas, lo, hi = pred[ok], meas[ok], lo[ok], hi[ok]
    sig = (hi < 0) | (lo > 0)
    return {"n": int(len(pred)), "spearman": float(spearmanr(pred, meas)[0]), "median_abs_diff": float((pred - meas).abs().median()),
            "n_sig": int(sig.sum()), "sign_ok": int((np.sign(pred[sig]) == np.sign(meas[sig])).sum())}


def group_gain(df, method, rng):
    a = df[df.method == method].set_index("index").ls
    b = df[df.method == "single"].set_index("index")
    a, s = a.loc[b.index].to_numpy(), b.ls.to_numpy()
    groups = [np.flatnonzero(b.group.to_numpy() == g) for g in sorted(b.group.unique())]
    boot = [np.concatenate([groups[j] for j in rng.integers(0, len(groups), len(groups))]) for _ in range(5000)]
    lo, hi = np.percentile([(a[j].mean() / s[j].mean() - 1) * 100 for j in boot], [2.5, 97.5])
    return (a.mean() / s.mean() - 1) * 100, lo, hi


def transfer(sel):
    look = sel.set_index(["domain", "variant"])
    fusion = pd.read_csv(f"{R}/{FUSION}/summary.csv").set_index(["domain", "variant", "cell"]).ls
    points = []
    for ds, run in EVAL06.items():
        s = pd.read_csv(f"{R}/{run}/summary.csv")
        for _, r in s[s.k == 2].iterrows():
            b = BASE[r.domain]
            v = {"flip": f"{b}_flip", "pad16": f"{b}_pad16", "ar112": f"{b}_ar112", "res896": "res896", "stage1": f"{b}_wi0",
                 "rope": "res768_c.rp110" if ds == "nyuv2" else "res1024_rp87"}[r.set]
            points.append({"domain": r.domain, "variant": v, "w": 0.5, "eval": r.ls_measured, "eval_lo": r.ls_lo,
                           "eval_hi": r.ls_hi, "eval_ci": "image", "source": run})
    rng = np.random.default_rng(2025)
    for run in ASYM:
        cmd = json.load(open(f"{R}/{run}/run.json"))["command"]
        arg = lambda k, d=None: cmd[cmd.index(k) + 1] if k in cmd else d  # noqa: E731
        df = pd.read_csv(f"{R}/{run}/per_image.csv", usecols=["domain", "group", "index", "method", "ls"])
        for dom in DOMAINS:
            d, ds = df[df.domain == dom], "nyu" if dom == "nyuv2" else "diode"
            for method, v, w in (("s1flip", f"{BASE[dom]}_wf0", 0.5), ("asym", arg(f"--{ds}-cond"), float(arg(f"--{ds}-w", 0.5)))):
                if any(p["domain"] == dom and p["variant"] == v and p["w"] == w for p in points):
                    continue
                g, lo, hi = group_gain(d, method, rng)
                points.append({"domain": dom, "variant": v, "w": w, "eval": g, "eval_lo": lo, "eval_hi": hi,
                               "eval_ci": "group", "source": run})
    t = pd.DataFrame(points)
    t["q"] = [look.loc[(d, v), "q"] for d, v in zip(t.domain, t.variant)]
    t["rho"] = [look.loc[(d, v), "rho"] for d, v in zip(t.domain, t.variant)]
    t["law"] = law(t.q, t.rho, t.w)
    t["selection_measured"] = [look.loc[(d, v), "measured"] if w == 0.5 else fusion.get((d, v, f"w{w:g}_s0"), np.nan)
                               for d, v, w in zip(t.domain, t.variant, t.w)]
    t["category"] = t.variant.map(category)
    return t


def figures(sel, tr, out_dirs):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.rcParams.update({"font.size": 10, "axes.edgecolor": "#c2c2c2", "axes.labelcolor": "#666666", "xtick.color": "#666666",
                         "ytick.color": "#666666", "text.color": "#191919", "axes.spines.top": False, "axes.spines.right": False,
                         "grid.color": "#e7e7e7", "grid.linewidth": 0.6, "axes.grid": True, "axes.axisbelow": True})
    title = {"nyuv2": "NYUv2 (100)", "diode_indoor": "DIODE indoor (44)", "diode_outdoor": "DIODE outdoor (56)"}

    def scatter(ax, t, x, y, sig):
        for k, cat in enumerate(CATS):
            for filled in (False, True):
                g = t[(t.category == cat) & (sig == filled)]
                ax.scatter(g[x], g[y], s=42, marker=MARKERS[k], linewidths=1.4 if not filled else 0.8, zorder=3,
                           facecolors=COLORS[k] if filled else "white", edgecolors="white" if filled else COLORS[k])

    def legend(fig, extra):
        h = [plt.Line2D([], [], ls="", marker=MARKERS[k], color=COLORS[k], ms=7, label=c) for k, c in enumerate(CATS)]
        blank = [plt.Line2D([], [], ls="", label=" ")]
        fig.legend(handles=h + blank + extra, loc="lower center", ncol=5, frameon=False, fontsize=9)

    fill = [plt.Line2D([], [], ls="", marker="o", color="#666666", ms=7, label="filled: measured gain, CI below 0"),
            plt.Line2D([], [], ls="", marker="o", mfc="white", color="#666666", ms=7, label="hollow: no significant gain")]

    fig, axes = plt.subplots(1, 3, figsize=(15, 5.4), sharey=True)
    r = np.linspace(0.6, 1.0, 200)
    for ax, dom in zip(axes, DOMAINS):
        t = sel[sel.domain == dom]
        ax.plot(r, -r + np.sqrt(r**2 + 3), color="#191919", lw=1.2, zorder=2)
        ax.fill_between(r, 0.8, -r + np.sqrt(r**2 + 3), color="#191919", alpha=0.05, zorder=1)
        scatter(ax, t.assign(qc=t.q.clip(upper=1.38), rc=t.rho.clip(lower=0.61)), "rc", "qc", t.hi < 0)
        ax.set(xlim=(0.6, 1.0), ylim=(0.9, 1.4), xlabel="error correlation with the first member (rho)", title=title[dom])
    axes[0].set_ylabel("solo error of the second member / first member (q)")
    axes[0].text(0.615, 0.915, "law: uniform mean helps below the line", fontsize=9, color="#666666")
    legend(fig, fill)
    fig.suptitle("Second-member candidates on the rho-q map (selection sets; points beyond the axes are clipped to the edge)", x=0.01, ha="left")
    fig.tight_layout(rect=(0, 0.1, 1, 0.96))
    for d in out_dirs:
        fig.savefig(f"{d}/fig1_rho_q_map.png", dpi=130)
    plt.close(fig)

    fig, axes = plt.subplots(1, 3, figsize=(15, 5.6))
    for ax, dom in zip(axes, DOMAINS):
        t = sel[(sel.domain == dom) & (sel.measured.abs() < 10)]
        ax.plot([-8, 10], [-8, 10], color="#c2c2c2", lw=1, zorder=2)
        scatter(ax, t, "law", "measured", t.hi < 0)
        ax.set(xlim=(-8, 10), ylim=(-8, 10), xlabel="two-number law: predicted change of pair error (%)", title=title[dom])
    axes[0].set_ylabel("measured change of pair error (%), least squares")
    legend(fig, fill)
    fig.suptitle("Two-number law vs measured pair gain (selection sets, uniform mean; negative = better)", x=0.01, ha="left")
    fig.tight_layout(rect=(0, 0.1, 1, 0.96))
    for d in out_dirs:
        fig.savefig(f"{d}/fig2_law_vs_measured.png", dpi=130)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(7.2, 6.6))
    ax.plot([-11, 13], [-11, 13], color="#c2c2c2", lw=1, zorder=2)
    for k, dom in enumerate(DOMAINS):
        g = tr[tr.domain == dom]
        ax.errorbar(g.law, g["eval"], yerr=[g["eval"] - g.eval_lo, g.eval_hi - g["eval"]], fmt="none", ecolor="#c2c2c2", lw=0.8, zorder=2)
        ax.scatter(g.law, g["eval"], s=46, marker=MARKERS[k], color=COLORS[k], edgecolors="white", linewidths=0.8, zorder=3,
                   label=title[dom].split(" (")[0])
    ax.set(xlim=(-7, 13), ylim=(-11, 13), xlabel="law from selection-set rho, q (%)", ylabel="measured on the evaluation set (%), 95% CI")
    ax.legend(frameon=False, loc="upper left")
    ax.set_title("Selection-set law vs evaluation-set pair gain (negative = better)", loc="left", fontsize=10)
    fig.tight_layout()
    for d in out_dirs:
        fig.savefig(f"{d}/fig3_transfer.png", dpi=130)
    plt.close(fig)


def main():
    pa = argparse.ArgumentParser()
    pa.add_argument("--fig-dir", default=None)
    a = pa.parse_args()
    run_dir = new_run("two_number_law", {
        "script": "methods/analysis/correlation/two_number_law.py", "inference": "none (saved tables)", "selection_runs": SEL,
        "other_checkpoint_run": CKPT, "evaluation_runs": {**EVAL06, "asym_eval": ASYM}, "fusion_run": FUSION,
        "law": "sqrt((1-w)^2 + w^2 q^2 + 2 w (1-w) rho q); q = AbsRel ratio (least squares), rho = median per-image error correlation",
        "excluded": "lflip, vflip (2-pass means), unconverted ck* variants of the folder 08 run",
        "bootstrap": "paired, groups (scan / scene), 5000, seed 2025 (asym_eval points); folder 06 points keep their image-level CI"})
    print(f"RUN_DIR={run_dir}", flush=True)
    sel, stats = selection(), {}
    sel.to_csv(run_dir / "selection.csv", index=False)

    print("\nA. selection sets, uniform mean: predictor vs measured pair gain (|measured| < 10%)")
    for dom in DOMAINS + ["all"]:
        t = sel if dom == "all" else sel[sel.domain == dom]
        for scope, u in (("lt10", t[t.measured.abs() < 10]), ("full", t)):
            for p in ("law", "law_img", "cov"):
                stats[f"A/{dom}/{scope}/{p}"] = s = fit_stats(u[p], u.measured, u.lo, u.hi)
                if scope == "lt10":
                    print(f"  {dom:13s} {p:7s} n={s['n']:3d} Spearman {s['spearman']:.3f} median|diff| {s['median_abs_diff']:.2f}%p "
                          f"sign {s['sign_ok']}/{s['n_sig']}")
    u = sel[sel.law <= -1]
    stats["A/undershoot"] = us = {"n": int(len(u)), "measured_better": int((u.measured < u.law).sum()),
                                  "slope": float((u.measured * u.law).sum() / (u.law**2).sum())}
    print(f"  undershoot (law <= -1%): measured better than law in {us['measured_better']}/{us['n']}, slope {us['slope']:.2f}")
    sig = sel[(sel.hi < 0) | (sel.lo > 0)]
    miss = sig[np.sign(sig.law) != np.sign(sig.measured)]
    print("  sign misses:")
    for _, r in miss.iterrows():
        print(f"    {r.domain:13s} {r.variant:24s} q {r.q:.3f} rho {r.rho:.3f} law {r.law:+.2f} measured {r.measured:+.2f} [{r.lo:+.2f},{r.hi:+.2f}]")

    print("\n   category | domain | n | rho range | q range | significant gain / loss")
    cat_rows = []
    for cat in CATS:
        for dom in DOMAINS:
            g = sel[(sel.category == cat) & (sel.domain == dom)]
            if len(g):
                cat_rows.append({"category": cat, "domain": dom, "n": len(g), "rho_min": g.rho.min(), "rho_max": g.rho.max(),
                                 "q_min": g.q.min(), "q_max": g.q.max(), "gain": int((g.hi < 0).sum()), "loss": int((g.lo > 0).sum()),
                                 "best": g.measured.min(), "best_variant": g.loc[g.measured.idxmin(), "variant"]})
                c = cat_rows[-1]
                print(f"   {cat:24s} {dom:13s} {c['n']:3d} | {c['rho_min']:.3f}-{c['rho_max']:.3f} | {c['q_min']:.3f}-{c['q_max']:.3f} | "
                      f"{c['gain']} / {c['loss']} | best {c['best']:+.2f}% {c['best_variant']}")
    pd.DataFrame(cat_rows).to_csv(run_dir / "categories.csv", index=False)

    tr = transfer(sel)
    tr.to_csv(run_dir / "transfer.csv", index=False)
    print("\nB. selection -> evaluation")
    for _, r in tr.iterrows():
        print(f"  {r.domain:13s} {r.variant:22s} w{r.w:g} q {r.q:.3f} rho {r.rho:.3f} | law {r.law:+6.2f} | selection {r.selection_measured:+6.2f} | "
              f"eval {r['eval']:+6.2f} [{r.eval_lo:+6.2f},{r.eval_hi:+6.2f}]")
    for dom in DOMAINS + ["all"]:
        t = tr if dom == "all" else tr[tr.domain == dom]
        for p in ("law", "selection_measured"):
            stats[f"B/{dom}/{p}"] = s = fit_stats(t[p], t["eval"], t.eval_lo, t.eval_hi)
            print(f"  {dom:13s} {p:18s} n={s['n']:2d} Spearman {s['spearman']:.3f} median|diff| {s['median_abs_diff']:.2f}%p "
                  f"sign {s['sign_ok']}/{s['n_sig']}")

    print("\nC. controls added after seeing A and B (not pre-registered): q alone (rho = 1) and rho alone (q = 1)")
    sel["q_only"], sel["rho_only"] = (sel.q - 1) / 2 * 100, law(1.0, sel.rho)
    for name, sub in (("lt10", sel[sel.measured.abs() < 10]), ("kept", sel[(sel.q <= 1.10) & (sel.rho <= 0.95)])):
        for dom in DOMAINS + ["all"]:
            u = sub if dom == "all" else sub[sub.domain == dom]
            for p in ("law", "q_only", "rho_only"):
                stats[f"C/{name}/{dom}/{p}"] = c = fit_stats(u[p], u.measured, u.lo, u.hi)
                print(f"  {name:4s} {dom:13s} {p:8s} n={c['n']:3d} Spearman {c['spearman']:.3f} median|diff| {c['median_abs_diff']:.2f}%p "
                      f"sign {c['sign_ok']}/{c['n_sig']}")
    g = sel[sel.hi < 0]
    stats["C/gains"] = {"significant_gain": int(len(g)), "second_not_better_alone": int((g.q >= 1).sum()),
                        "law_predicts_gain": int((g.law < 0).sum()), "q_only_predicts_gain": int((g.q < 1).sum())}
    hit = tr[tr.law <= -1]
    stats["C/transfer"] = {"law_le_-1": int(len(hit)), "of_these_eval_gain_significant": int((hit.eval_hi < 0).sum()),
                           "of_these_eval_point_negative": int((hit["eval"] < 0).sum()), "law_gt_-1": int((tr.law > -1).sum()),
                           "of_those_eval_gain_significant": int((tr[tr.law > -1].eval_hi < 0).sum()),
                           "eval_loss_significant": int((tr.eval_lo > 0).sum())}
    print(" ", stats["C/gains"], "\n ", stats["C/transfer"])
    u = sel[sel.measured.abs() < 10].assign(d=lambda x: x.law - x.measured)
    print("  largest |law - measured| on the selection sets:")
    for _, r in u.reindex(u.d.abs().sort_values(ascending=False).index).head(12).iterrows():
        print(f"    {r.domain:13s} {r.variant:24s} q {r.q:.3f} rho {r.rho:.3f} law {r.law:+.2f} measured {r.measured:+.2f} [{r.lo:+.2f},{r.hi:+.2f}]")

    A = lambda dom, p="law": stats[f"A/{dom}/lt10/{p}"]  # noqa: E731
    sign = stats["A/all/full/law"]
    verdict = {
        "P1": A("nyuv2")["spearman"] >= 0.85 and A("diode_outdoor")["spearman"] >= 0.85 and A("diode_indoor")["spearman"] >= 0.65,
        "P2": A("nyuv2")["median_abs_diff"] <= 1.0 and A("diode_outdoor")["median_abs_diff"] <= 1.0 and A("diode_indoor")["median_abs_diff"] <= 2.0,
        "P3": all(A(d)["spearman"] >= A(d, "cov")["spearman"] - 0.07 for d in DOMAINS),
        "P4": sign["sign_ok"] >= 0.9 * sign["n_sig"],
        "P5": us["measured_better"] >= 0.75 * us["n"] and 1.2 <= us["slope"] <= 1.6,
        "P6": (stats["B/all/law"]["spearman"] >= 0.8 and stats["B/all/law"]["median_abs_diff"] <= 1.5
               and stats["B/all/law"]["sign_ok"] >= 0.9 * stats["B/all/law"]["n_sig"]),
    }
    print("\nverdicts:", {k: "pass" if v else "FAIL" for k, v in verdict.items()})
    write_json(run_dir / "stats.json", {"stats": stats, "verdict": verdict})
    figures(sel, tr, [str(run_dir)] + ([a.fig_dir] if a.fig_dir else []))
    write_json(run_dir / "status.json", {"status": "complete", "selection_rows": len(sel), "transfer_rows": len(tr)})


if __name__ == "__main__":
    main()
