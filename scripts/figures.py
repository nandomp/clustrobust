#!/usr/bin/env python3
"""Publication-quality figures for the clustering-robustness paper.

Generates a cohesive figure suite in the "Ocean Sunset" palette from a results
directory, saving both PDF (for LaTeX) and PNG (for preview) into
<results>/figures_pub/.

    python scripts/figures.py --results results_full

Figures:
  fig1_atlas               algorithm x perturbation robustness heatmap
  fig2_difficulty          perturbation difficulty (mean AUC + IQR)
  fig3_decomposition       intrinsic vs perturbation instability (dumbbell)
  fig4_curves              robustness curves, small multiples per perturbation
  fig5_transferability     cross-perturbation correlation + dimensionality
  fig6_prediction          predicted vs actual robustness (held-out data / family)
  fig7_importance          predictor feature importances
"""
import argparse
import sys
import warnings
from pathlib import Path

warnings.filterwarnings("ignore")
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import LinearSegmentedColormap, to_rgb

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from clustrobust import predict as P, robustness as rob  # noqa: E402

# ---- Ocean Sunset palette --------------------------------------------------
DUSK, LAV, ROSE, CORAL, BRONZE = "#355070", "#6D597A", "#B56576", "#E56B6F", "#EAAC8B"
SUNSET = [DUSK, LAV, ROSE, CORAL, BRONZE]
CMAP = LinearSegmentedColormap.from_list("sunset", SUNSET)              # low->high
CMAP_R = LinearSegmentedColormap.from_list("sunset_r", SUNSET[::-1])
CMAP_DIV = LinearSegmentedColormap.from_list("sunset_div", [DUSK, "#F4F2F2", CORAL])
INK = "#2A2A35"
INTERV_NAME = {"none": "None", "pca_reduce": "PCA reduction",
               "outlier_removal": "Outlier removal", "consensus": "Consensus",
               "trimmed_kmeans": "Trimmed k-means"}

PERT_ORDER = ["heavy_tail_noise", "feature_noise", "outliers", "adversarial_boundary",
              "subsample", "feature_subset", "rescale"]
PERT_NAME = {"heavy_tail_noise": "Heavy-tail\nnoise", "feature_noise": "Feature\nnoise",
             "outliers": "Outliers", "adversarial_boundary": "Adversarial",
             "subsample": "Subsample", "feature_subset": "Feature\nsubset", "rescale": "Rescale"}
ALGO_NAME = {"kmeans": "k-means", "minibatch_kmeans": "MiniBatch k-means",
             "gmm_full": "GMM (full)", "gmm_diag": "GMM (diag)", "birch": "BIRCH",
             "agglo_ward": "Agglo (Ward)", "agglo_average": "Agglo (average)",
             "agglo_complete": "Agglo (complete)", "agglo_single": "Agglo (single)",
             "spectral": "Spectral", "dbscan": "DBSCAN", "hdbscan": "HDBSCAN"}
FEAT_NAME = {
    "mf_davies_bouldin": "Davies-Bouldin index", "mf_margin_p10": "Assignment margin (p10)",
    "mf_margin_low_frac": "Low-margin fraction", "mf_margin_mean": "Assignment margin (mean)",
    "mf_sil_mean": "Silhouette (mean)", "mf_sil_p10": "Silhouette (p10)",
    "mf_sil_low_frac": "Low-silhouette fraction", "mf_sil_neg_frac": "Negative-silhouette frac.",
    "mf_eigengap_k": "Spectral eigengap", "mf_eigengap_ratio": "Eigengap ratio",
    "mf_n_components": "Connected components", "mf_hopkins": "Hopkins statistic",
    "mf_intrinsic_dim_ratio": "Intrinsic dim. (PCA)", "mf_id_twonn": "Intrinsic dim. (TwoNN)",
    "mf_id_twonn_over_d": "Intrinsic dim. ratio", "mf_density_cv": "Density variation",
    "mf_mean_abs_corr": "Feature correlation", "mf_mean_skew": "Feature skew",
    "mf_best_silhouette": "Best silhouette (k-means)", "mf_n_over_d": "Samples / dimensions",
    "mf_calinski_harabasz": "Calinski-Harabasz", "mf_base_size_cv": "Cluster-size variation",
    "mf_inertia_per_pt": "Inertia per point", "mf_label_entropy": "Label entropy",
    "mf_imbalance": "Class imbalance", "mf_true_k": "Number of clusters",
    "mf_n": "Sample size", "mf_d": "Dimensionality", "mf_lof_mean": "Outlier score (mean)",
    "mf_lof_high_frac": "Outlier fraction", "mf_probe_noise_ami": "Probe: noise",
    "mf_probe_subsample_ami": "Probe: subsample", "algo_stochastic": "Algorithm: stochastic",
    "algo_needs_k": "Algorithm: needs k",
}
KEEP = ["outliers", "feature_noise", "heavy_tail_noise", "adversarial_boundary",
        "subsample", "feature_subset"]
COLLIDE = [f"syn_circles_s{s}" for s in (0, 1, 2)] + \
          [f"syn_hd_info5_noise{n}_s{s}" for n in (20, 95) for s in (0, 1, 2)]
# meta-features that require ground-truth labels: excluded for a strictly label-free predictor
LABEL_DEP = ["mf_true_k", "mf_imbalance", "mf_label_entropy"]


def feat_label(f):
    if f in FEAT_NAME:
        return FEAT_NAME[f]
    if f.startswith("algorithm_"):
        return "Is " + ALGO_NAME.get(f[len("algorithm_"):], f[len("algorithm_"):])
    return f


def setup_style():
    plt.rcParams.update({
        "figure.dpi": 120, "savefig.dpi": 220, "savefig.bbox": "tight",
        "font.family": "sans-serif", "font.sans-serif": ["DejaVu Sans"],
        "font.size": 11, "axes.titlesize": 13.5, "axes.titleweight": "bold",
        "axes.labelsize": 11.5, "axes.labelcolor": INK, "text.color": INK,
        "xtick.color": INK, "ytick.color": INK, "axes.edgecolor": "#B8B8C0",
        "axes.linewidth": 0.9, "axes.spines.top": False, "axes.spines.right": False,
        "axes.grid": True, "grid.color": "#D9D9E0", "grid.linewidth": 0.6, "grid.alpha": 0.5,
        "legend.frameon": False, "figure.facecolor": "white", "axes.facecolor": "white",
    })


def save(fig, out: Path, name: str):
    out.mkdir(parents=True, exist_ok=True)
    fig.savefig(out / f"{name}.pdf")
    fig.savefig(out / f"{name}.png")
    plt.close(fig)
    print(f"  {name}")


# ---------------------------------------------------------------------------
def fig_atlas(sc, out):
    mat = sc.pivot_table(index="algorithm", columns="perturbation", values="auc_ami")
    mat = mat.reindex(columns=[p for p in PERT_ORDER if p in mat.columns])
    mat = mat.reindex(mat.mean(axis=1).sort_values(ascending=False).index)
    fig, ax = plt.subplots(figsize=(8.2, 6.4))
    im = ax.imshow(mat.values, cmap=CMAP, vmin=0, vmax=1, aspect="auto")
    ax.set_xticks(range(mat.shape[1]))
    ax.set_xticklabels([PERT_NAME.get(c, c) for c in mat.columns], fontsize=9.5)
    ax.set_yticks(range(mat.shape[0]))
    ax.set_yticklabels([ALGO_NAME.get(r, r) for r in mat.index], fontsize=10)
    ax.set_xticks(np.arange(-.5, mat.shape[1], 1), minor=True)
    ax.set_yticks(np.arange(-.5, mat.shape[0], 1), minor=True)
    ax.grid(which="minor", color="white", linewidth=1.5)
    ax.grid(which="major", visible=False)
    ax.tick_params(which="both", length=0)
    for i in range(mat.shape[0]):
        for j in range(mat.shape[1]):
            v = mat.values[i, j]
            ax.text(j, i, f"{v:.2f}", ha="center", va="center", fontsize=8.5,
                    color="white" if v < 0.55 else INK, fontweight="medium")
    cbar = fig.colorbar(im, ax=ax, fraction=0.045, pad=0.03)
    cbar.set_label("Robustness score $\\mathcal{R}$", fontsize=10.5)
    cbar.outline.set_visible(False)
    save(fig, out, "fig1_atlas")


def fig_difficulty(sc, out):
    g = sc[sc.perturbation != "rescale"].groupby("perturbation")["auc_ami"]
    d = g.agg(mean="mean", q1=lambda v: np.percentile(v, 25),
              q3=lambda v: np.percentile(v, 75)).sort_values("mean")
    names = [PERT_NAME.get(p, p).replace("\n", " ") for p in d.index]
    colors = [CMAP(x) for x in np.linspace(0.1, 0.92, len(d))]
    fig, ax = plt.subplots(figsize=(7.6, 4.2))
    y = np.arange(len(d))
    ax.barh(y, d["mean"], color=colors, height=0.62, zorder=3)
    ax.hlines(y, d["q1"], d["q3"], color=INK, lw=1.6, alpha=0.55, zorder=4)
    for i, v in enumerate(d["mean"]):
        ax.text(v + 0.012, i, f"{v:.2f}", va="center", fontsize=10, color=INK)
    ax.set_yticks(y); ax.set_yticklabels(names)
    ax.set_xlim(0, 1.02); ax.set_xlabel("Mean robustness $\\mathcal{R}$ (lower = harder)")
    ax.grid(axis="y", visible=False)
    save(fig, out, "fig2_difficulty")


def fig_decomposition(raw, out):
    intr = (raw[raw.perturbation == "__intrinsic__"].groupby("algorithm")["ami"].mean())
    pert = (raw[raw.perturbation.isin(KEEP)].groupby("algorithm")["ami"].mean())
    d = pd.DataFrame({"intrinsic": intr, "perturbed": pert}).dropna().sort_values("perturbed")
    y = np.arange(len(d))
    fig, ax = plt.subplots(figsize=(8.0, 5.6))
    ax.hlines(y, d["perturbed"], d["intrinsic"], color="#C9C9D2", lw=2.4, zorder=2)
    ax.scatter(d["perturbed"], y, s=70, color=CORAL, zorder=3, label="under perturbation")
    ax.scatter(d["intrinsic"], y, s=70, color=DUSK, zorder=3, label="intrinsic (re-seed only)")
    ax.set_yticks(y); ax.set_yticklabels([ALGO_NAME.get(a, a) for a in d.index])
    ax.set_xlim(0, 1.02); ax.set_xlabel("Self-agreement (AMI)")
    ax.legend(loc="lower left", fontsize=10)
    ax.grid(axis="y", visible=False)
    save(fig, out, "fig3_decomposition")


def fig_curves(raw, out):
    perts = [p for p in PERT_ORDER if p in raw.perturbation.unique()]
    algos = (raw[raw.perturbation.isin(KEEP)].groupby("algorithm")["ami"].mean()
             .sort_values(ascending=False).index.tolist())
    colors = {a: CMAP(x) for a, x in zip(algos, np.linspace(0.92, 0.08, len(algos)))}
    ncol = 4; nrow = 2
    fig, axes = plt.subplots(nrow, ncol, figsize=(13, 6.2), sharex=True, sharey=True)
    axes = axes.ravel()
    for idx, p in enumerate(perts):
        ax = axes[idx]
        sub = raw[raw.perturbation == p]
        gg = sub.groupby(["algorithm", "magnitude"])["ami"].mean().reset_index()
        for a in algos:
            s = gg[gg.algorithm == a]
            ax.plot(s["magnitude"], s["ami"], color=colors[a], lw=1.7, alpha=0.95)
        ax.set_title(PERT_NAME.get(p, p).replace("\n", " "), fontsize=11.5)
        ax.set_ylim(-0.03, 1.03); ax.set_xlim(0, 1)
        ax.grid(alpha=0.4)
    # legend panel
    for j in range(len(perts), len(axes)):
        axes[j].axis("off")
    handles = [plt.Line2D([0], [0], color=colors[a], lw=2.4) for a in algos]
    axes[-1].legend(handles, [ALGO_NAME.get(a, a) for a in algos],
                    loc="center", fontsize=9.2, title="Algorithm\n(robust \u2192 fragile)",
                    title_fontsize=9.5)
    fig.supxlabel("Perturbation magnitude", fontsize=12, y=0.02)
    fig.supylabel("Agreement with reference (AMI)", fontsize=12, x=0.015)
    fig.tight_layout(rect=[0.02, 0.03, 1, 1.0])
    save(fig, out, "fig4_curves")


def fig_transferability(sc, out):
    M = (sc[sc.perturbation.isin(KEEP)]
         .pivot_table(index=["dataset", "algorithm"], columns="perturbation",
                      values="auc_ami").dropna())
    order = [p for p in PERT_ORDER if p in M.columns]
    M = M[order]
    corr = M.corr(method="spearman")
    from sklearn.preprocessing import StandardScaler
    from sklearn.decomposition import PCA
    evr = PCA().fit(StandardScaler().fit_transform(M.values)).explained_variance_ratio_

    fig, (a0, a1) = plt.subplots(1, 2, figsize=(12.4, 5.0),
                                 gridspec_kw={"width_ratios": [1.25, 1]})
    im = a0.imshow(corr.values, cmap=CMAP, vmin=0, vmax=1, aspect="auto")
    labs = [PERT_NAME.get(c, c).replace("\n", " ") for c in corr.columns]
    a0.set_xticks(range(len(labs))); a0.set_xticklabels(labs, rotation=35, ha="right", fontsize=9.2)
    a0.set_yticks(range(len(labs))); a0.set_yticklabels(labs, fontsize=9.2)
    a0.tick_params(length=0)
    for i in range(len(labs)):
        for j in range(len(labs)):
            v = corr.values[i, j]
            a0.text(j, i, f"{v:.2f}", ha="center", va="center", fontsize=8.4,
                    color="white" if v < 0.55 else INK)
    cb = fig.colorbar(im, ax=a0, fraction=0.046, pad=0.03); cb.outline.set_visible(False)
    cb.set_label("rank correlation", fontsize=10)

    x = np.arange(1, len(evr) + 1)
    a1.bar(x, evr, color=[CMAP(v) for v in np.linspace(0.15, 0.9, len(evr))], zorder=3, width=0.62)
    a1.plot(x, np.cumsum(evr), "-o", color=INK, lw=1.6, ms=5, zorder=4, label="cumulative")
    for xi, v in zip(x, evr):
        a1.text(xi, v + 0.02, f"{v:.0%}", ha="center", fontsize=9, color=INK)
    a1.set_xticks(x); a1.set_xlabel("Robustness component"); a1.set_ylim(0, 1.05)
    a1.set_ylabel("Variance explained")
    a1.legend(loc="center right", fontsize=9.5)
    a1.grid(axis="x", visible=False)
    fig.tight_layout()
    save(fig, out, "fig5_transferability")


def _predict_clean(results, split):
    df = P.load_joined(results)
    drop = [c for c in df.columns if c.startswith("mf_probe_")] + LABEL_DEP
    df = df.drop(columns=[c for c in drop if c in df.columns])
    df = df[~df.dataset.isin(COLLIDE)]
    t = P.build_target(df, kind="auc_per_algo", perturbations=KEEP)
    res = P.evaluate(t, split=split)
    return res


def fig_prediction(results, out):
    fig, axes = plt.subplots(1, 2, figsize=(11.4, 5.3))
    for ax, split, title in zip(axes, ["dataset", "family"],
                                ["Held-out datasets", "Held-out benchmark families"]):
        res = _predict_clean(results, split)
        pr = res["_predictions"]
        hb = ax.hexbin(pr["y_true"], pr["y_pred"], gridsize=34, cmap=CMAP,
                       bins="log", mincnt=1, linewidths=0.2)
        ax.plot([0, 1], [0, 1], ls="--", lw=1.3, color=INK, alpha=0.7)
        ax.set_xlim(0, 1.02); ax.set_ylim(0, 1.02)
        ax.set_xlabel("Actual robustness $\\mathcal{R}$")
        if split == "dataset":
            ax.set_ylabel("Predicted robustness $\\mathcal{R}$")
        txt = (f"$R^2$ = {res['r2']:.3f}\n$\\rho$ = {res['spearman']:.3f}\n"
               f"MAE = {res['mae']:.3f}\nregret = {res['mean_selection_regret']:.3f}")
        ax.text(0.04, 0.96, txt, transform=ax.transAxes, va="top", fontsize=10.5,
                bbox=dict(boxstyle="round,pad=0.45", fc="white", ec="#D9D9E0"))
        ax.set_title(title)
    fig.tight_layout()
    save(fig, out, "fig6_prediction")


def fig_importance(results, out):
    df = P.load_joined(results)
    drop = [c for c in df.columns if c.startswith("mf_probe_")] + LABEL_DEP
    df = df.drop(columns=[c for c in drop if c in df.columns])
    df = df[~df.dataset.isin(COLLIDE)]
    t = P.build_target(df, kind="auc_per_algo", perturbations=KEEP)
    imp = P.importance(t, split="family").head(12).iloc[::-1]
    colors = [CMAP(x) for x in np.linspace(0.12, 0.92, len(imp))]
    fig, ax = plt.subplots(figsize=(8.2, 5.4))
    y = np.arange(len(imp))
    ax.barh(y, imp["importance"], xerr=imp["std"], color=colors, height=0.66,
            error_kw=dict(ecolor="#9A9AA5", lw=1, capsize=2.5), zorder=3)
    ax.set_yticks(y); ax.set_yticklabels([feat_label(f) for f in imp["feature"]], fontsize=10)
    ax.set_xlabel("Permutation importance (drop in $R^2$)")
    ax.grid(axis="y", visible=False)
    save(fig, out, "fig7_importance")


def _interv_auc_by_pert(raw, metric="ami"):
    from clustrobust.robustness import _auc
    rows = []
    rr = raw[raw["perturbation"].notna()] if "perturbation" in raw else raw
    for (ds, b, iv, p), s in rr.groupby(["dataset", "base_algorithm", "intervention", "perturbation"]):
        cur = s.groupby("magnitude")[metric].mean()
        if cur.notna().sum() >= 2:
            rows.append({"dataset": ds, "base_algorithm": b, "intervention": iv,
                         "perturbation": p, "auc": _auc(cur.index.to_numpy(float), cur.to_numpy(float))})
    return pd.DataFrame(rows)


def fig_interv_effect(raw, out):
    from clustrobust import interventions as IV
    summ = IV.summarize(raw)
    piv = summ.pivot_table(index="base_algorithm", columns="intervention", values="robustness")
    cols = [c for c in ["none", "pca_reduce", "outlier_removal", "consensus", "trimmed_kmeans"]
            if c in piv.columns]
    piv = piv[cols].reindex(piv["none"].sort_values().index)
    data = np.ma.masked_invalid(piv.values)
    cmap = CMAP.copy(); cmap.set_bad("#ECECEF")
    fig, ax = plt.subplots(figsize=(7.6, 4.6))
    im = ax.imshow(data, cmap=cmap, vmin=0, vmax=1, aspect="auto")
    ax.set_xticks(range(len(cols))); ax.set_xticklabels([INTERV_NAME[c] for c in cols], fontsize=9.5)
    ax.set_yticks(range(piv.shape[0])); ax.set_yticklabels([ALGO_NAME.get(r, r) for r in piv.index])
    ax.set_xticks(np.arange(-.5, len(cols), 1), minor=True)
    ax.set_yticks(np.arange(-.5, piv.shape[0], 1), minor=True)
    ax.grid(which="minor", color="white", linewidth=1.5); ax.grid(which="major", visible=False)
    ax.tick_params(which="both", length=0)
    for i in range(piv.shape[0]):
        for j in range(len(cols)):
            v = piv.values[i, j]
            if not np.isnan(v):
                ax.text(j, i, f"{v:.2f}", ha="center", va="center", fontsize=9,
                        color="white" if v < 0.55 else INK)
    cb = fig.colorbar(im, ax=ax, fraction=0.045, pad=0.03); cb.outline.set_visible(False)
    cb.set_label("Mean robustness $\\mathcal{R}$", fontsize=10.5)
    save(fig, out, "fig8_intervention_effect")


def fig_interv_pareto(raw, out):
    from clustrobust import interventions as IV
    dl = IV.deltas(IV.summarize(raw))
    fixed = {"pca_reduce": DUSK, "outlier_removal": CORAL, "consensus": LAV,
             "trimmed_kmeans": BRONZE}
    ivs = [i for i in ["outlier_removal", "trimmed_kmeans", "consensus", "pca_reduce"]
           if i in dl.intervention.unique()]
    fig, ax = plt.subplots(figsize=(7.8, 6.0))
    ax.axhline(0, color="#C9C9D2", lw=1); ax.axvline(0, color="#C9C9D2", lw=1)
    xmax = float(np.nanmax(np.abs(dl["d_robustness"]))) * 1.1
    ax.axvspan(0, xmax, color="#EAAC8B", alpha=0.08)  # robustness-gain half
    for iv in ivs:
        s = dl[dl.intervention == iv]
        ax.scatter(s["d_robustness"], s["d_fidelity"], s=28, color=fixed[iv],
                   alpha=0.45, edgecolors="none", label=INTERV_NAME[iv])
    for iv in ivs:
        s = dl[dl.intervention == iv]
        ax.scatter(s["d_robustness"].mean(), s["d_fidelity"].mean(), s=200, color=fixed[iv],
                   edgecolors="white", linewidths=1.8, marker="D", zorder=6)
    ax.set_xlabel("\u0394 robustness vs no intervention")
    ax.set_ylabel("\u0394 fidelity vs no intervention")
    ax.set_xlim(-xmax, xmax)
    ax.legend(loc="lower left", fontsize=9.5, title="Intervention (\u25c6 = mean)")
    save(fig, out, "fig9_intervention_pareto")


def fig_interv_targeting(raw, out, fragile=("agglo_single", "dbscan")):
    pa = _interv_auc_by_pert(raw)
    pa = pa[pa.base_algorithm.isin(fragile)]
    base = pa[pa.intervention == "none"].groupby("perturbation")["auc"].mean()
    g = pa[pa.intervention != "none"].copy()
    g["gain"] = g.apply(lambda r: r["auc"] - base.get(r["perturbation"], np.nan), axis=1)
    piv = g.pivot_table(index="intervention", columns="perturbation", values="gain", aggfunc="mean")
    pert_cols = [p for p in PERT_ORDER if p in piv.columns]
    piv = piv[pert_cols]
    iv_rows = [i for i in ["outlier_removal", "consensus", "pca_reduce"] if i in piv.index]
    piv = piv.reindex(iv_rows)
    vmax = float(np.nanmax(np.abs(piv.values)))
    fig, ax = plt.subplots(figsize=(6.8, 3.6))
    im = ax.imshow(piv.values, cmap=CMAP_DIV, vmin=-vmax, vmax=vmax, aspect="auto")
    ax.set_xticks(range(piv.shape[1]))
    ax.set_xticklabels([PERT_NAME.get(c, c).replace("\n", " ") for c in piv.columns], fontsize=9.5)
    ax.set_yticks(range(piv.shape[0])); ax.set_yticklabels([INTERV_NAME[i] for i in piv.index])
    ax.set_xticks(np.arange(-.5, piv.shape[1], 1), minor=True)
    ax.set_yticks(np.arange(-.5, piv.shape[0], 1), minor=True)
    ax.grid(which="minor", color="white", linewidth=1.5); ax.grid(which="major", visible=False)
    ax.tick_params(which="both", length=0)
    for i in range(piv.shape[0]):
        for j in range(piv.shape[1]):
            v = piv.values[i, j]
            if not np.isnan(v):
                ax.text(j, i, f"{v:+.2f}", ha="center", va="center", fontsize=9,
                        color="white" if abs(v) > 0.18 else INK)
    cb = fig.colorbar(im, ax=ax, fraction=0.05, pad=0.03); cb.outline.set_visible(False)
    cb.set_label("\u0394 robustness (fragile bases)", fontsize=10)
    save(fig, out, "fig10_intervention_targeting")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", default="results_full")
    ap.add_argument("--interv-results", default=None,
                    help="Experiment 4 results dir (with raw_interv.parquet)")
    args = ap.parse_args()
    setup_style()
    results = Path(args.results)
    out = results / "figures_pub"
    raw = pd.read_parquet(results / "raw.parquet")
    sc = rob.scalars(raw, metric="ami")
    print(f"figures -> {out}")
    fig_atlas(sc, out)
    fig_difficulty(sc, out)
    fig_decomposition(raw, out)
    fig_curves(raw, out)
    fig_transferability(sc, out)
    fig_prediction(results, out)
    fig_importance(results, out)
    iv_dir = Path(args.interv_results) if args.interv_results else results
    iv_path = iv_dir / "raw_interv.parquet"
    if iv_path.exists():
        raw_iv = pd.read_parquet(iv_path)
        fig_interv_effect(raw_iv, out)
        fig_interv_pareto(raw_iv, out)
        fig_interv_targeting(raw_iv, out)
    print("done.")


if __name__ == "__main__":
    main()

