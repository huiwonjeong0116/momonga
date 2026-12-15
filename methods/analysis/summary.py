"""Final comparisons and paired scene/scan bootstrap from experiment 32."""

import csv

METHODS = ("official", "plain single", "plain pair", "fast single", "fast pair", "fast pair lstsq")


def summarize(rows, out):
    import numpy as np

    table = []
    for dom in ("nyuv2", "diode", "diode_indoor", "diode_outdoor"):
        key = "dataset" if dom in ("nyuv2", "diode") else "domain"
        x = {m: sorted((r for r in rows if r[key] == dom and r["method"] == m), key=lambda r: r["index"]) for m in METHODS}
        if not x["official"]:
            continue
        v = {m: {k: np.array([r[k] for r in q]) for k in ("absrel", "delta1", "ls")} for m, q in x.items()}
        groups = sorted({r["group"] for r in x["official"]})
        members = [np.array([n for n, r in enumerate(x["official"]) if r["group"] == g]) for g in groups]
        rng = np.random.default_rng(2025)
        boot = [np.concatenate([members[g] for g in rng.integers(0, len(groups), len(groups))]) for _ in range(5000)]
        n = len(x["official"])

        def ci(f):
            lo, hi = np.percentile([f(j) for j in boot], [2.5, 97.5])
            return f(np.arange(n)), lo, hi

        print(f"\n{dom}: n={n}, groups={len(groups)}, baseline AbsRel {100 * v['official']['absrel'].mean():.3f}%, "
              f"delta1 {100 * v['official']['delta1'].mean():.3f}%, LS {100 * v['official']['ls'].mean():.3f}% | "
              f"mean abs difference fast vs plain: first {np.mean([r['first_mad'] for r in x['official']]):.5f}, "
              f"second {np.mean([r['second_mad'] for r in x['official']]):.5f}")
        print(f"  {'method':16s} {'vs':13s} AbsRel   d1    | official reduction %      | LS reduction %            | delta1 diff (points)")
        for m, ref in (("plain single", "official"), ("fast single", "official"), ("plain pair", "official"),
                       ("fast pair", "official"), ("fast pair lstsq", "official"), ("fast single", "plain single"),
                       ("fast pair", "plain pair"), ("fast pair", "fast pair lstsq"), ("fast pair", "fast single")):
            row = {"domain": dom, "n": n, "groups": len(groups), "method": m, "against": ref,
                   "absrel": 100 * v[m]["absrel"].mean(), "delta1": 100 * v[m]["delta1"].mean(),
                   "ls_absrel": 100 * v[m]["ls"].mean()}
            for k, name in (("absrel", "off42"), ("ls", "ls")):
                row[name], row[name + "_lo"], row[name + "_hi"] = ci(
                    lambda j, k=k: 100 * (1 - v[m][k][j].mean() / v[ref][k][j].mean()))
            row["d1"], row["d1_lo"], row["d1_hi"] = ci(lambda j: 100 * (v[m]["delta1"][j].mean() - v[ref]["delta1"][j].mean()))
            table.append(row)
            f = lambda k: f"{row[k]:+6.2f} [{row[k + '_lo']:+6.2f}, {row[k + '_hi']:+6.2f}]"  # noqa: E731
            print(f"  {m:16s} {ref:13s} {row['absrel']:6.3f} {row['delta1']:6.2f} | {f('off42')} | {f('ls')} | {f('d1')}",
                  flush=True)
        d = 100 * (v["fast pair"]["absrel"] - v["plain pair"]["absrel"])
        o = np.argsort(-np.abs(d))[:3]
        print("  largest per-image official AbsRel differences fast pair - plain pair (points): "
              + ", ".join(f"index {x['official'][k]['index']}: {d[k]:+.2f}" for k in o)
              + f" | mean {d.mean():+.4f}, mean without the largest {np.delete(d, o[0]).mean():+.4f}")
    with open(out, "w", newline="") as f:
        w = csv.DictWriter(f, list(table[0]))
        w.writeheader()
        w.writerows(table)
