"""Offline (CPU, no inference): does the two-number law of folder 25 hold inside the evaluation sets, and how many
images does it take to estimate its two numbers?

Per evaluation image and per saved second member (first member: res768 on NYU, res1024 on DIODE, Stage-2):
  ls_base, ls_variant  AbsRel after least-squares log alignment          -> q = mean ratio per domain
  rho                  correlation of the two per-pixel log errors       -> median per domain
  ls_pair, ls_pair_w03 AbsRel of first + w (align(second, first) - first), w = 0.5 and 0.3 (measured)
Then: law vs measured inside each domain (Q1, Q2), selection-set q / rho against random evaluation subsets of the same
size (Q3), and the law from random subsets of n images against the full-domain measurement (Q4).
GT is used for diagnosis only.

Usage: python -m methods.analysis.correlation.eval_law [--workers 24] [--limit N] [--from-run RUN_DIR] [--fig-dir DIR]
"""

from __future__ import annotations

import argparse
import csv
import glob
import os

os.environ.setdefault("MARIGOLD_RUN_OWNER", "hwjeong")
os.environ.setdefault("OMP_NUM_THREADS", "1")

import methods.analysis.ensemble.ensemble_gain as eg  # noqa: E402

MINE = f"{eg.BASE}/results/runs/hwjeong"
RUNS = {"nyuv2": eg.RUNS["nyuv2"] + [f"{eg.R}/explore7_nyuv2_test_20261211T124445.943530Z"]
        + sorted(glob.glob(f"{MINE}/explore9_nyuv2_test_*")),
        "diode": eg.RUNS["diode"] + sorted(glob.glob(f"{MINE}/explore9_diode_rest_*"))}
FIRST = {"nyuv2": "res768", "diode": "res1024"}
SELECTION = f"{MINE}/two_number_law_20261215T034315.461187Z"
FIELDS = ["dataset", "domain", "group", "index", "rgb", "variant", "ls_base", "ls_variant", "ls_pair", "ls_pair_w03", "rho"]
DOMAINS = ["nyuv2", "diode_indoor", "diode_outdoor"]
N_SEL = {"nyuv2": 100, "diode_indoor": 44, "diode_outdoor": 56}


def work(job):
    import numpy as np
    from methods.inference.ensemble import align

    i, rgb = job
    dataset = eg.G["dataset"]
    preds = {}
    for run in RUNS[dataset]:
        f = f"{run}/predictions/{i:04d}.npz"
        if os.path.exists(f):
            z = np.load(f)
            preds.update({k: z[k].astype(np.float32) for k in z.files if k not in preds})
    it = eg.G["ds"][i]
    gt = it["depth_raw_linear"].squeeze().numpy()
    mask = it["valid_mask_raw"].squeeze().numpy().astype(bool)
    b = preds[FIRST[dataset]]
    ls_b, e_b = eg.ls_fit(b, gt, mask, dataset)
    parts = rgb.split("/")
    head = {"dataset": dataset, "index": i, "rgb": rgb, "ls_base": ls_b,
            "domain": dataset if dataset == "nyuv2" else f"diode_{'indoor' if 'indoors' in rgb else 'outdoor'}",
            "group": "/".join(parts[:3]) if dataset == "diode" else parts[1]}
    rows = []
    for v, p in preds.items():
        if v == FIRST[dataset] or v.endswith(("_lflip", "_vflip")) or ".ck" in v:
            continue
        ls_v, e_v = eg.ls_fit(p, gt, mask, dataset)
        a = align(p, b)
        rows.append({**head, "variant": v, "ls_variant": ls_v, "ls_pair": eg.ls_fit((b + a) / 2, gt, mask, dataset)[0],
                     "ls_pair_w03": eg.ls_fit(b + 0.3 * (a - b), gt, mask, dataset)[0],
                     "rho": float(np.mean(e_b * e_v) / np.sqrt(np.mean(e_b**2) * np.mean(e_v**2)))})
    return rows


def compute(a, run_dir):
    from multiprocessing import Pool
    from pathlib import Path

    rows = []
    for d in RUNS:
        rgb = {int(r["index"]): r["rgb"] for r in csv.DictReader(open(f"{RUNS[d][0]}/metrics.csv"))}
        idx = sorted(rgb)
        if d == "diode":
            keep = {int(x) for x in Path(f"{eg.BASE}/data/test/diode_rest671.txt").read_text().split()}
            idx = [i for i in idx if i in keep]
        if a.limit:
            idx = idx[:: max(1, len(idx) // a.limit)][: a.limit]
        with Pool(a.workers, eg.init, (d,)) as pool:
            for n, out in enumerate(pool.imap(work, [(i, rgb[i]) for i in idx], chunksize=2)):
                rows += out
                if (n + 1) % 100 == 0:
                    print(f"{d} [{n + 1}/{len(idx)}]", flush=True)
    with open(run_dir / "per_image.csv", "w", newline="") as f:
        w = csv.DictWriter(f, FIELDS)
        w.writeheader()
        w.writerows(rows)


def analyze(run_dir, fig_dirs):
    import numpy as np
    import pandas as pd
    from scipy.stats import spearmanr

    from methods.common import write_json
    from methods.analysis.correlation.two_number_law import category, fit_stats, law

    per = pd.read_csv(run_dir / "per_image.csv")
    rng = np.random.default_rng(2025)
    stats, summary, sub_rows, sel_rows, mats = {}, [], [], [], {}
    for dom in DOMAINS:
        d = per[per.domain == dom]
        variants = list(dict.fromkeys(d.variant))
        piv = {k: d.pivot(index="index", columns="variant", values=k)[variants].to_numpy().T for k in FIELDS[7:]}
        first = d.drop_duplicates("index").set_index("index").loc[d.pivot(index="index", columns="variant", values="rho").index]
        base, groups = first.ls_base.to_numpy(), first.group.to_numpy()
        members = [np.flatnonzero(groups == g) for g in sorted(set(groups))]
        boot = [np.concatenate([members[j] for j in rng.integers(0, len(members), len(members))]) for _ in range(5000)]
        gain = lambda x, j=slice(None): (x[:, j].mean(1) / base[j].mean() - 1) * 100  # noqa: E731
        ci = {k: np.percentile([gain(piv[k], j) for j in boot], [2.5, 97.5], axis=0) for k in ("ls_pair", "ls_pair_w03")}
        q, rho = piv["ls_variant"].mean(1) / base.mean(), np.median(piv["rho"], 1)
        for n, v in enumerate(variants):
            summary.append({"domain": dom, "variant": v, "category": category(v), "n": len(base), "groups": len(members),
                            "q": q[n], "rho": rho[n], "law": law(q[n], rho[n]), "measured": gain(piv["ls_pair"])[n],
                            "lo": ci["ls_pair"][0, n], "hi": ci["ls_pair"][1, n], "law_w03": law(q[n], rho[n], 0.3),
                            "measured_w03": gain(piv["ls_pair_w03"])[n], "lo_w03": ci["ls_pair_w03"][0, n],
                            "hi_w03": ci["ls_pair_w03"][1, n]})
        mats[dom] = (variants, piv, base)
    s = pd.DataFrame(summary)
    s.to_csv(run_dir / "summary.csv", index=False)

    print("\nper variant: q | rho | law | measured uniform pair [group CI] || law w0.3 | measured w0.3")
    for dom in DOMAINS:
        for _, r in s[s.domain == dom].sort_values("measured").iterrows():
            print(f"  {dom:13s} {r.variant:22s} {r.q:.3f} | {r.rho:.3f} | {r.law:+6.2f} | {r.measured:+6.2f} [{r.lo:+6.2f},{r.hi:+6.2f}] || "
                  f"{r.law_w03:+6.2f} | {r.measured_w03:+6.2f} [{r.lo_w03:+6.2f},{r.hi_w03:+6.2f}]")

    tr = pd.read_csv(f"{SELECTION}/transfer.csv")
    tr = tr[tr.w == 0.5].merge(s[["domain", "variant", "measured"]], on=["domain", "variant"])
    anchor = float((tr["eval"] - tr.measured).abs().max())
    stats["anchor"] = {"points": int(len(tr)), "max_abs_diff": anchor}
    print(f"\nanchor: {len(tr)} uniform pairs of folder 25's evaluation column reproduced, max |diff| {anchor:.3f}%p")

    print("\nQ1. law vs measured inside the evaluation set (uniform mean); w 0.3 for reference")
    for dom in DOMAINS + ["all"]:
        t = s if dom == "all" else s[s.domain == dom]
        stats[f"Q1/{dom}"] = c = fit_stats(t.law, t.measured, t.lo, t.hi)
        stats[f"Q1w03/{dom}"] = c3 = fit_stats(t.law_w03, t.measured_w03, t.lo_w03, t.hi_w03)
        print(f"  {dom:13s} n={c['n']:2d} Spearman {c['spearman']:.3f} median|diff| {c['median_abs_diff']:.2f}%p sign {c['sign_ok']}/{c['n_sig']}"
              f" || w0.3: Spearman {c3['spearman']:.3f} median|diff| {c3['median_abs_diff']:.2f}%p sign {c3['sign_ok']}/{c3['n_sig']}")
    u = s[s.law <= -1]
    stats["Q2"] = q2 = {"n": int(len(u)), "measured_better": int((u.measured < u.law).sum()),
                        "slope": float((u.measured * u.law).sum() / (u.law**2).sum())}
    print(f"Q2. law <= -1%: measured better than law in {q2['measured_better']}/{q2['n']}, slope {q2['slope']:.2f}")

    sel = pd.read_csv(f"{SELECTION}/selection.csv").set_index(["domain", "variant"])
    print("\nQ3. selection-set value inside the central 95% of 2000 random evaluation subsets of the same size")
    for dom in DOMAINS:
        variants, piv, base = mats[dom]
        idx = np.stack([rng.choice(len(base), N_SEL[dom], replace=False) for _ in range(2000)])
        qs = piv["ls_variant"][:, idx].mean(2) / base[idx].mean(1)
        rs = np.median(piv["rho"][:, idx], 2)
        gs = (piv["ls_pair"][:, idx].mean(2) / base[idx].mean(1) - 1) * 100
        for n, v in enumerate(variants):
            if (dom, v) not in sel.index:
                continue
            row = {"domain": dom, "variant": v}
            for name, dist, val, full in (("q", qs[n], sel.loc[(dom, v), "q"], s[(s.domain == dom) & (s.variant == v)].q.iloc[0]),
                                          ("rho", rs[n], sel.loc[(dom, v), "rho"], s[(s.domain == dom) & (s.variant == v)].rho.iloc[0]),
                                          ("measured", gs[n], sel.loc[(dom, v), "measured"],
                                           s[(s.domain == dom) & (s.variant == v)].measured.iloc[0])):
                lo, hi = np.percentile(dist, [2.5, 97.5])
                row.update({f"{name}_selection": val, f"{name}_eval": full, f"{name}_lo": lo, f"{name}_hi": hi,
                            f"{name}_inside": bool(lo <= val <= hi)})
            sel_rows.append(row)
        t = pd.DataFrame([r for r in sel_rows if r["domain"] == dom])
        stats[f"Q3/{dom}"] = c = {"n": int(len(t)), **{f"{k}_inside": int(t[f"{k}_inside"].sum()) for k in ("q", "rho", "measured")}}
        print(f"  {dom:13s} n={c['n']:2d} | q inside {c['q_inside']} | rho inside {c['rho_inside']} | measured pair gain inside {c['measured_inside']}")
    pd.DataFrame(sel_rows).to_csv(run_dir / "selection_vs_eval.csv", index=False)

    print("\nQ4. law (and direct pair measurement) from a random subset of n images vs the full-domain measurement, 500 draws")
    for dom in DOMAINS:
        variants, piv, base = mats[dom]
        full = s[s.domain == dom].set_index("variant").loc[variants]
        sig = ((full.hi < 0) | (full.lo > 0)).to_numpy()
        for n in [k for k in (50, 100, 200, 400) if k < len(base)] + [len(base) // 2, len(base)]:
            half = n == len(base) // 2
            sp_law, sp_dir, dl, sign = [], [], [], []
            for _ in range(500 if n < len(base) else 1):
                perm = rng.permutation(len(base))
                j, rest = perm[:n], perm[n:]
                qn = piv["ls_variant"][:, j].mean(1) / base[j].mean()
                ln = law(qn, np.median(piv["rho"][:, j], 1))
                mn = (piv["ls_pair"][:, j].mean(1) / base[j].mean() - 1) * 100
                target = (piv["ls_pair"][:, rest].mean(1) / base[rest].mean() - 1) * 100 if half else full.measured.to_numpy()
                sp_law.append(spearmanr(ln, target)[0])
                sp_dir.append(spearmanr(mn, target)[0])
                dl.append(np.median(np.abs(ln - full.law.to_numpy())))
                sign.append(np.mean(np.sign(ln[sig]) == np.sign(full.measured.to_numpy()[sig])) if sig.any() else np.nan)
            row = {"domain": dom, "n": n, "target": "other half" if half else "full domain",
                   "spearman_law": float(np.median(sp_law)), "spearman_law_p05": float(np.percentile(sp_law, 5)),
                   "spearman_law_p95": float(np.percentile(sp_law, 95)), "spearman_direct": float(np.median(sp_dir)),
                   "law_shift": float(np.median(dl)), "sign_ok": float(np.nanmean(sign))}
            sub_rows.append(row)
            print(f"  {dom:13s} n={n:3d} ({row['target']:11s}) Spearman law {row['spearman_law']:.3f} [{row['spearman_law_p05']:.3f},{row['spearman_law_p95']:.3f}]"
                  f" direct {row['spearman_direct']:.3f} | median |law_n - law_all| {row['law_shift']:.2f}%p | sign {row['sign_ok'] * 100:.1f}%")
    sub = pd.DataFrame(sub_rows)
    sub.to_csv(run_dir / "subsample.csv", index=False)

    at = lambda dom, n: sub[(sub.domain == dom) & (sub.n == n) & (sub.target == "full domain")].iloc[0]  # noqa: E731
    reach = {dom: next((int(r.n) for _, r in sub[(sub.domain == dom) & (sub.target == "full domain")].sort_values("n").iterrows()
                        if r.spearman_law >= 0.8), None) for dom in DOMAINS}
    verdict = {
        "anchor": anchor <= 0.05,
        "Q1": all(stats[f"Q1/{d}"]["spearman"] >= 0.8 and stats[f"Q1/{d}"]["median_abs_diff"] <= 1.0 for d in DOMAINS)
        and stats["Q1/all"]["sign_ok"] >= 0.9 * stats["Q1/all"]["n_sig"],
        "Q2": q2["measured_better"] >= 0.75 * q2["n"] and 1.1 <= q2["slope"] <= 1.6,
        "Q3": stats["Q3/nyuv2"]["q_inside"] >= 0.8 * stats["Q3/nyuv2"]["n"]
        and all(stats[f"Q3/{d}"]["q_inside"] >= 0.6 * stats[f"Q3/{d}"]["n"] for d in DOMAINS[1:]),
        "Q4": all(at(d, 100).spearman_law < 0.8 and at(d, 100).law_shift >= 0.5 for d in DOMAINS),
    }
    stats["Q4/smallest_n_reaching_0.8"] = reach
    print("\nsmallest n with median Spearman >= 0.8:", reach)
    print("verdicts:", {k: "pass" if v else "FAIL" for k, v in verdict.items()})
    write_json(run_dir / "stats.json", {"stats": stats, "verdict": {k: bool(v) for k, v in verdict.items()}})
    figures(s, sub, fig_dirs)


def figures(s, sub, out_dirs):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    from methods.analysis.correlation.two_number_law import CATS, COLORS, MARKERS

    plt.rcParams.update({"font.size": 10, "axes.edgecolor": "#c2c2c2", "axes.labelcolor": "#666666", "xtick.color": "#666666",
                         "ytick.color": "#666666", "text.color": "#191919", "axes.spines.top": False, "axes.spines.right": False,
                         "grid.color": "#e7e7e7", "grid.linewidth": 0.6, "axes.grid": True, "axes.axisbelow": True})
    title = {"nyuv2": "NYUv2 (654)", "diode_indoor": "DIODE indoor (281)", "diode_outdoor": "DIODE outdoor (390)"}
    fig, axes = plt.subplots(2, 3, figsize=(15, 10.4))
    for ax, dom in zip(axes[0], DOMAINS):
        t = s[s.domain == dom]
        lim = (min(-7, t.law.min() - 0.5, t.measured.min() - 0.5), max(3, t.law.max() + 0.5, t.measured.max() + 0.5))
        ax.plot(lim, lim, color="#c2c2c2", lw=1, zorder=2)
        ax.errorbar(t.law, t.measured, yerr=[t.measured - t.lo, t.hi - t.measured], fmt="none", ecolor="#c2c2c2", lw=0.8, zorder=2)
        for k, cat in enumerate(CATS):
            for filled in (False, True):
                g = t[(t.category == cat) & ((t.hi < 0) == filled)]
                ax.scatter(g.law, g.measured, s=46, marker=MARKERS[k], linewidths=1.4 if not filled else 0.8, zorder=3,
                           facecolors=COLORS[k] if filled else "white", edgecolors="white" if filled else COLORS[k])
        ax.set(xlim=lim, ylim=lim, xlabel="two-number law from the same images (%)", title=title[dom])
    axes[0, 0].set_ylabel("measured change of pair error (%), 95% group CI")
    for ax, dom in zip(axes[1], DOMAINS):
        t = sub[(sub.domain == dom) & (sub.target == "full domain")].sort_values("n")
        ax.fill_between(t.n, t.spearman_law_p05, t.spearman_law_p95, color=COLORS[0], alpha=0.12, lw=0, zorder=1)
        ax.plot(t.n, t.spearman_law, color=COLORS[0], lw=2, marker="o", ms=6, mec="white", zorder=3, label="law from n images (median, 5-95% band)")
        ax.plot(t.n, t.spearman_direct, color=COLORS[1], lw=2, marker="s", ms=6, mec="white", zorder=3, label="pair measured directly on n images (median)")
        ax.axhline(0.8, color="#191919", lw=0.8, ls=(0, (4, 3)), zorder=2)
        ax.set(ylim=(-0.2, 1.02), xlabel="images used to estimate rho, q", xscale="log", xticks=list(t.n), xticklabels=[str(int(n)) for n in t.n])
        ax.minorticks_off()
    axes[1, 0].set_ylabel("Spearman with the full-domain measured gain")
    axes[1, 0].text(axes[1, 0].get_xlim()[0] * 1.05, 0.815, "0.8", fontsize=9, color="#666666")
    axes[1, 0].legend(frameon=False, loc="lower right", fontsize=9)
    h = [plt.Line2D([], [], ls="", marker=MARKERS[k], color=COLORS[k], ms=7, label=c) for k, c in enumerate(CATS) if (s.category == c).any()]
    h += [plt.Line2D([], [], ls="", marker="o", color="#666666", ms=7, label="filled: measured gain, CI below 0"),
          plt.Line2D([], [], ls="", marker="o", mfc="white", color="#666666", ms=7, label="hollow: no significant gain")]
    fig.legend(handles=h, loc="lower center", ncol=4, frameon=False, fontsize=9)
    fig.suptitle("Evaluation sets. Top: law vs measured pair gain (uniform mean; negative = better). "
                 "Bottom: how well n images recover the full-domain ranking", x=0.01, ha="left")
    fig.tight_layout(rect=(0, 0.07, 1, 0.97))
    for d in out_dirs:
        fig.savefig(f"{d}/fig_eval_law.png", dpi=130)
    plt.close(fig)


def main():
    pa = argparse.ArgumentParser()
    pa.add_argument("--workers", type=int, default=24)
    pa.add_argument("--limit", type=int, default=None)
    pa.add_argument("--from-run", default=None, help="reuse per_image.csv of an earlier eval_law run (analysis only)")
    pa.add_argument("--fig-dir", default=None)
    a = pa.parse_args()
    import shutil
    from pathlib import Path

    from methods.common import new_run, write_json

    run_dir = new_run("eval_law", {
        "script": "methods/analysis/correlation/eval_law.py", "source_runs": RUNS, "first_member": FIRST, "inference": "none (saved predictions)",
        "per_image_from": a.from_run, "selection_tables": SELECTION, "limit": a.limit,
        "alignment": "least squares in log space on the official evaluation pixels",
        "law": "sqrt((1-w)^2 + w^2 q^2 + 2 w (1-w) rho q); q = AbsRel ratio, rho = median per-image error correlation",
        "bootstrap": "paired, groups (scan / scene), 5000, seed 2025", "subsampling": "images without replacement, seed 2025"})
    print(f"RUN_DIR={run_dir}", flush=True)
    if a.from_run:
        shutil.copyfile(Path(a.from_run) / "per_image.csv", run_dir / "per_image.csv")
    else:
        compute(a, run_dir)
    if a.limit:
        print("limit set: tables skipped")
    else:
        analyze(run_dir, [str(run_dir)] + ([a.fig_dir] if a.fig_dir else []))
    write_json(run_dir / "status.json", {"status": "complete"})


if __name__ == "__main__":
    main()
