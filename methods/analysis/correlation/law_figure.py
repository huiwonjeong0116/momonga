"""Report figure: gain computed by the two-number formula against the measured gain (no inference).

Left: the 321 selection-set combinations with |measured change| < 10% (same sample). Right: the 34 combinations whose
q and rho come from the selection set and whose gain is measured on the evaluation set (new sample). Reads the saved
run two_number_law_20261215T034315.461187Z and writes report/figures/fig_law_scatter.pdf.

Usage: python -m methods.analysis.correlation.law_figure [en]   ("en" writes fig_law_scatter_en.pdf with English labels)
"""

import csv
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager
from scipy.stats import spearmanr

RUN = "results/runs/hwjeong/two_number_law_20261215T034315.461187Z"
PICK = "stage-1 + flip"  # the second prediction the pair uses

EN = sys.argv[1:] == ["en"]
T = (dict(other="other candidates", pick="flip + Stage-1", rs="rank corr.", y="measured error change (%)",
          x="error change computed by the formula (%)", out="fig_law_scatter_en") if EN else
     dict(other="그 밖의 후보", pick="반전 + 중간 모델", rs="순위 상관", y="측정한 오차 변화 (%)",
          x="식으로 계산한 오차 변화 (%)", out="fig_law_scatter"))
font_manager.fontManager.addfont("report/fonts/NotoSerifKR-Regular.otf")
plt.rcParams.update({"font.family": "STIXGeneral" if EN else "Noto Serif KR", "mathtext.fontset": "stix", "font.size": 7,
                     "axes.linewidth": 0.5, "pdf.fonttype": 42})

sel = [r for r in csv.DictReader(open(f"{RUN}/selection.csv")) if abs(float(r["measured"])) < 10]
tra = list(csv.DictReader(open(f"{RUN}/transfer.csv")))
panels = [("Development set", [(float(r["law"]), float(r["measured"]), r["category"]) for r in sel]),
          ("Development → test set", [(float(r["law"]), float(r["eval"]), r["category"]) for r in tra])]

fig, axes = plt.subplots(1, 2, figsize=(3.15, 1.95), sharex=True, sharey=True)
for ax, (title, pts) in zip(axes, panels):
    rs = spearmanr([p[0] for p in pts], [p[1] for p in pts])[0]
    print(f"{title}: n={len(pts)}  spearman={rs:.3f}  picked={sum(p[2] == PICK for p in pts)}")
    ax.plot([-9, 15], [-9, 15], color="#888888", lw=0.5, ls=(0, (3, 2)), zorder=1)
    ax.axhline(0, color="#cccccc", lw=0.4, zorder=0)
    ax.axvline(0, color="#cccccc", lw=0.4, zorder=0)
    other = [p for p in pts if p[2] != PICK]
    pick = [p for p in pts if p[2] == PICK]
    ax.scatter([p[0] for p in other], [p[1] for p in other], s=5, c="#5b7fa6", edgecolors="white", linewidths=0.2,
               label=T["other"], zorder=2)
    ax.scatter([p[0] for p in pick], [p[1] for p in pick], s=9, c="#d1661b", marker="D", edgecolors="white",
               linewidths=0.2, label=T["pick"], zorder=3)
    ax.set_title(f"{title}\n$n$ = {len(pts)}, {T['rs']} {rs:.3f}", fontsize=6.5, pad=3)
    ax.set_xlim(-9, 15)
    ax.set_ylim(-9, 15)
    ax.set_xticks([-5, 0, 5, 10, 15])
    ax.set_yticks([-5, 0, 5, 10, 15])
    ax.tick_params(width=0.4, length=2, pad=1.5)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
axes[0].set_ylabel(T["y"])
fig.supxlabel(T["x"], fontsize=7, y=0.01)
axes[0].legend(loc="upper left", frameon=False, fontsize=5.5, handletextpad=0.1, borderpad=0, labelspacing=0.2)
fig.subplots_adjust(left=0.14, right=0.985, top=0.84, bottom=0.2, wspace=0.14)
fig.savefig(f"report/figures/{T['out']}.pdf")
fig.savefig(f"report/figures/{T['out']}.png", dpi=300)
