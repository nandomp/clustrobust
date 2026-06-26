#!/usr/bin/env python3
"""Compact, professional dataset overview: meta-feature landscape (left) and
size / dimensionality / cluster-count distributions (right, enlarged)."""
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import MaxNLocator
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA

DUSK, LAV, ROSE, CORAL, BRONZE = "#355070", "#6D597A", "#B56576", "#E56B6F", "#EAAC8B"
INK, EDGE, GRID, MUTE = "#2A2A35", "#B8B8C0", "#E2E2E8", "#6B6B78"
C_SYN, C_BEN = DUSK, CORAL

plt.rcParams.update({
    "figure.dpi": 120, "savefig.dpi": 250, "savefig.bbox": "tight", "savefig.pad_inches": 0.02,
    "font.family": "sans-serif", "font.sans-serif": ["DejaVu Sans"],
    "font.size": 10.5, "axes.labelsize": 11.5, "axes.labelcolor": INK, "text.color": INK,
    "xtick.color": INK, "ytick.color": INK, "xtick.labelsize": 9.5, "ytick.labelsize": 9.5,
    "axes.edgecolor": EDGE, "axes.linewidth": 0.8,
    "axes.spines.top": False, "axes.spines.right": False,
    "legend.frameon": False, "figure.facecolor": "white", "axes.facecolor": "white",
})

mf = pd.read_parquet("/home/claude/ds_used_mf.parquet")
syn = mf["kind"].values == "synthetic"
ben = ~syn

drop = ["mf_true_k", "mf_imbalance", "mf_label_entropy"]
feat = [c for c in mf.columns if c.startswith("mf_") and c not in drop]
Xf = mf[feat].replace([np.inf, -np.inf], np.nan)
Xf = Xf.fillna(Xf.median())
Zs = StandardScaler().fit_transform(Xf)
pca = PCA(n_components=2, random_state=0).fit(Zs)
ev = pca.explained_variance_ratio_
Y = pca.transform(Zs)
if np.corrcoef(Y[:, 0], mf["mf_sil_mean"].fillna(0))[0, 1] < 0:
    Y[:, 0] *= -1
if np.corrcoef(Y[:, 1], mf["mf_d"].values)[0, 1] < 0:
    Y[:, 1] *= -1
kv = mf["mf_true_k"].values

def ksize(k):
    return 11 + 4.2 * np.sqrt(k)

fig = plt.figure(figsize=(9.4, 5.7))
gs = fig.add_gridspec(1, 2, width_ratios=[1.5, 1], wspace=0.20,
                      left=0.068, right=0.987, top=0.975, bottom=0.095)
axA = fig.add_subplot(gs[0, 0])
gsR = gs[0, 1].subgridspec(3, 1, hspace=0.34)
axn = fig.add_subplot(gsR[0]); axd = fig.add_subplot(gsR[1]); axk = fig.add_subplot(gsR[2])

# ---- atlas ----
axA.axhline(0, color=EDGE, lw=0.7, ls=(0, (4, 4)), zorder=1)
axA.axvline(0, color=EDGE, lw=0.7, ls=(0, (4, 4)), zorder=1)
for m, c in [(syn, C_SYN), (ben, C_BEN)]:
    axA.scatter(Y[m, 0], Y[m, 1], s=ksize(kv[m]), c=c, alpha=0.6,
                edgecolors="white", linewidths=0.5, zorder=3)
axA.set_xlim(-7.6, 7.4)
axA.set_yscale("symlog", linthresh=4.0)
axA.set_ylim(-5.2, 16.0)
axA.set_yticks([-4, -2, 0, 2, 4, 10])
axA.yaxis.set_minor_locator(plt.NullLocator())
from matplotlib.ticker import ScalarFormatter
axA.yaxis.set_major_formatter(ScalarFormatter())
axA.set_xlabel(f"meta-feature PC1  ({ev[0]*100:.0f}%)   \u2192 better separated")
axA.set_ylabel(f"PC2  ({ev[1]*100:.0f}%)   \u2192 higher-dim")
axA.grid(True, color=GRID, lw=0.6, alpha=0.7, zorder=0)

src_h = [Line2D([0], [0], marker="o", ls="none", mfc=C_SYN, mec="white", ms=7.5, label="synthetic (150)"),
         Line2D([0], [0], marker="o", ls="none", mfc=C_BEN, mec="white", ms=7.5, label="benchmark (69)")]
leg1 = axA.legend(handles=src_h, loc="upper left", fontsize=9.5, handletextpad=0.3,
                  borderpad=0.3, labelspacing=0.3)
axA.add_artist(leg1)
size_h = [Line2D([0], [0], marker="o", ls="none", mfc="#AEB4C2", mec="white",
                 ms=np.sqrt(ksize(k)), label=f"{k}") for k in (3, 10, 30)]
axA.legend(handles=size_h, loc="lower right", fontsize=9, title="clusters $k$",
           title_fontsize=9, labelspacing=0.55, handletextpad=0.3, borderpad=0.4)

# ---- distribution panels (inline titles -> no wasted header row) ----
def panel(ax, col, bins, xlabel, title, title_loc="left", logx=False):
    a, b = mf[syn][col].dropna().values, mf[ben][col].dropna().values
    ax.hist([a, b], bins=bins, stacked=True, color=[C_SYN, C_BEN],
            edgecolor="white", linewidth=0.4)
    if logx:
        ax.set_xscale("log")
    med = np.median(np.concatenate([a, b]))
    ax.axvline(med, color=INK, lw=0.9, ls=(0, (2.5, 2)), alpha=0.8)
    maxh = (np.histogram(a, bins)[0] + np.histogram(b, bins)[0]).max()
    ax.set_ylim(0, maxh * 1.28)
    ax.yaxis.set_major_locator(MaxNLocator(nbins=2, integer=True))
    xt, ha = (0.025, "left") if title_loc == "left" else (0.975, "right")
    ax.text(xt, 0.90, title, transform=ax.transAxes, ha=ha, va="top",
            fontsize=11, fontweight="bold", color=INK)
    ax.set_xlabel(xlabel, labelpad=1.5)
    ax.grid(True, axis="y", color=GRID, lw=0.6, alpha=0.7)
    ax.margins(x=0.02)
    ax.tick_params(length=2.5)

panel(axn, "mf_n", np.logspace(np.log10(mf.mf_n.min()), np.log10(mf.mf_n.max()), 15),
      r"points $n$", "Size", title_loc="left", logx=True)
panel(axd, "mf_d", np.logspace(np.log10(mf.mf_d.min()), np.log10(mf.mf_d.max()), 15),
      r"features $d$", "Dimensionality", title_loc="right", logx=True)
panel(axk, "mf_true_k", np.arange(1.5, mf.mf_true_k.max() + 2.5, 3),
      r"clusters $k$", "Cluster count", title_loc="right")
axk.text(0.975, 0.66, "dashed: median", transform=axk.transAxes, ha="right", va="top",
         fontsize=8.5, color=MUTE)

outdir = Path("/home/claude/fig_datasets_out")
outdir.mkdir(parents=True, exist_ok=True)
fig.savefig(outdir / "fig_datasets.pdf")
fig.savefig(outdir / "fig_datasets.png")
plt.close(fig)
import PIL.Image as I
im = I.open(outdir / "fig_datasets.png")
print("saved; aspect", round(im.size[0] / im.size[1], 3))
