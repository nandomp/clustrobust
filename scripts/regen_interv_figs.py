#!/usr/bin/env python3
"""Regenerate the three intervention figures from the FULL 7-perturbation grid.

Fixes:
  fig8 (effect)   : trimmed-kmeans n/a cells marked with hatch + "n/a" (was blank grey).
  fig9 (pareto)   : faceted by intervention (2x2 small multiples) to kill overplotting.
  fig10 (target)  : now 7 perturbation columns (was 3); widened.
"""
import sys
from pathlib import Path

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))
import figures as F                                   # palette, helpers, save, style
from clustrobust import interventions as IV

DATA = ROOT / "results_interv" / "raw_interv_full.parquet"
OUT = Path(sys.argv[1]) if len(sys.argv) > 1 else (ROOT / "results_interv" / "figures_pub")
COLOR = {"pca_reduce": F.DUSK, "outlier_removal": F.CORAL,
         "consensus": F.LAV, "trimmed_kmeans": F.BRONZE}


def fig_effect(full, out):
    summ = IV.summarize(full)
    piv = summ.pivot_table(index="base_algorithm", columns="intervention", values="robustness")
    cols = [c for c in ["none", "pca_reduce", "outlier_removal", "consensus", "trimmed_kmeans"]
            if c in piv.columns]
    piv = piv[cols].reindex(piv["none"].sort_values().index)
    vals = piv.values
    cmap = F.CMAP.copy(); cmap.set_bad("#F1F1F3")
    fig, ax = plt.subplots(figsize=(7.8, 4.7))
    im = ax.imshow(np.ma.masked_invalid(vals), cmap=cmap, vmin=0, vmax=1, aspect="auto")
    ax.set_xticks(range(len(cols))); ax.set_xticklabels([F.INTERV_NAME[c] for c in cols], fontsize=9.5)
    ax.set_yticks(range(piv.shape[0])); ax.set_yticklabels([F.ALGO_NAME.get(r, r) for r in piv.index])
    ax.set_xticks(np.arange(-.5, len(cols), 1), minor=True)
    ax.set_yticks(np.arange(-.5, piv.shape[0], 1), minor=True)
    ax.grid(which="minor", color="white", linewidth=1.5); ax.grid(which="major", visible=False)
    ax.tick_params(which="both", length=0)
    for i in range(piv.shape[0]):
        for j in range(len(cols)):
            v = vals[i, j]
            if np.isnan(v):
                ax.add_patch(Rectangle((j - .5, i - .5), 1, 1, fill=False,
                                       hatch="////", edgecolor="#CFCFD6", linewidth=0))
                ax.text(j, i, "n/a", ha="center", va="center", fontsize=8.5,
                        color="#9A9AA5", style="italic")
            else:
                ax.text(j, i, f"{v:.2f}", ha="center", va="center", fontsize=9,
                        color="white" if v < 0.55 else F.INK)
    cb = fig.colorbar(im, ax=ax, fraction=0.045, pad=0.03); cb.outline.set_visible(False)
    cb.set_label("Mean robustness $\\mathcal{R}$ (over 7 perturbations)", fontsize=10)
    F.save(fig, out, "fig8_intervention_effect")


def fig_pareto(full, out):
    dl = IV.deltas(IV.summarize(full))
    order = [i for i in ["outlier_removal", "consensus", "pca_reduce", "trimmed_kmeans"]
             if i in dl.intervention.unique()]
    xmax = float(np.nanmax(np.abs(dl["d_robustness"]))) * 1.08
    ymax = min(float(np.nanmax(np.abs(dl["d_fidelity"]))) * 1.15, 0.5)  # cap: 2/272 pts off-scale
    fig, axes = plt.subplots(2, 2, figsize=(8.8, 6.5), sharex=True, sharey=True)
    axes = axes.ravel()
    for ax, iv in zip(axes, order):
        s = dl[dl.intervention == iv]
        ax.axvspan(0, xmax, color="#EAAC8B", alpha=0.07)
        ax.axhline(0, color="#C5C5CE", lw=0.9); ax.axvline(0, color="#C5C5CE", lw=0.9)
        ax.scatter(s["d_robustness"], s["d_fidelity"], s=16, color=COLOR[iv],
                   alpha=0.5, edgecolors="none", zorder=3)
        mx, my = s["d_robustness"].mean(), s["d_fidelity"].mean()
        ax.scatter([mx], [my], s=185, color=COLOR[iv], edgecolors="white",
                   linewidths=1.9, marker="D", zorder=6)
        ax.set_title(F.INTERV_NAME[iv], fontsize=11.5)
        ax.text(0.035, 0.965, f"mean $\\Delta\\mathcal{{R}}={mx:+.2f}$", transform=ax.transAxes,
                va="top", ha="left", fontsize=9, color=F.INK,
                bbox=dict(boxstyle="round,pad=0.2", fc="white", ec="none", alpha=0.7))
        ax.set_xlim(-xmax, xmax); ax.set_ylim(-ymax, ymax)
        ax.grid(True, alpha=0.4)
    for ax in axes[len(order):]:
        ax.set_visible(False)
    fig.text(0.5, 0.025, "\u0394 robustness vs no intervention", ha="center", fontsize=11.5)
    fig.text(0.02, 0.5, "\u0394 fidelity vs no intervention", va="center",
             rotation="vertical", fontsize=11.5)
    fig.tight_layout(rect=[0.045, 0.05, 1, 1])
    F.save(fig, out, "fig9_intervention_pareto")


def fig_target(full, out, fragile=("agglo_single", "dbscan")):
    pa = F._interv_auc_by_pert(full)
    names = {"agglo_single": "Single linkage", "dbscan": "DBSCAN"}
    perts = [p for p in F.PERT_ORDER if p in set(pa.perturbation.unique())]
    intervs = [i for i in ["outlier_removal", "consensus", "pca_reduce"] if i in set(pa.intervention.unique())]
    mats, vmax = {}, 0.0
    for m in fragile:
        sub = pa[pa.base_algorithm == m]
        base = sub[sub.intervention == "none"].groupby("perturbation")["auc"].mean()
        g = sub[sub.intervention != "none"].copy()
        g["gain"] = g.apply(lambda r: r["auc"] - base.get(r["perturbation"], np.nan), axis=1)
        piv = g.pivot_table(index="intervention", columns="perturbation", values="gain", aggfunc="mean")
        piv = piv.reindex(index=intervs, columns=perts)
        mats[m] = piv
        vmax = max(vmax, float(np.nanmax(np.abs(piv.values))))
    fig, axes = plt.subplots(len(fragile), 1, figsize=(9.7, 2.45 * len(fragile) + 0.5), sharex=True)
    axes = np.atleast_1d(axes)
    for ax, m in zip(axes, fragile):
        piv = mats[m]
        im = ax.imshow(piv.values, cmap=F.CMAP_DIV, vmin=-vmax, vmax=vmax, aspect="auto")
        ax.set_yticks(range(piv.shape[0])); ax.set_yticklabels([F.INTERV_NAME[i] for i in piv.index])
        ax.set_xticks(np.arange(-.5, piv.shape[1], 1), minor=True)
        ax.set_yticks(np.arange(-.5, piv.shape[0], 1), minor=True)
        ax.grid(which="minor", color="white", linewidth=1.5); ax.grid(which="major", visible=False)
        ax.tick_params(which="both", length=0)
        ax.set_title(names.get(m, m), fontsize=10.5, loc="left", pad=3)
        for i in range(piv.shape[0]):
            for j in range(piv.shape[1]):
                v = piv.values[i, j]
                if not np.isnan(v):
                    ax.text(j, i, f"{v:+.2f}", ha="center", va="center", fontsize=9,
                            color="white" if abs(v) > 0.62 * vmax else F.INK)
    axes[-1].set_xticks(range(len(perts)))
    axes[-1].set_xticklabels([F.PERT_NAME.get(c, c) for c in perts], fontsize=9.5)
    cb = fig.colorbar(im, ax=list(axes), fraction=0.022, pad=0.02); cb.outline.set_visible(False)
    cb.set_label("\u0394 robustness vs no intervention", fontsize=10)
    F.save(fig, out, "fig10_intervention_targeting")


def main():
    F.setup_style()
    OUT.mkdir(parents=True, exist_ok=True)
    full = __import__("pandas").read_parquet(DATA)
    print(f"loaded {len(full)} rows, {full.perturbation.nunique()} perturbations -> {OUT}")
    fig_effect(full, OUT)
    fig_pareto(full, OUT)
    fig_target(full, OUT)
    print("done.")


if __name__ == "__main__":
    main()
