"""Experiment 2 scaffold: predicting clustering robustness without running the battery.

This is the analysis-agnostic machinery. Everything here is fixed regardless of
what the Experiment 1 analysis concludes:

  * load_joined      - join per-(dataset,algorithm,perturbation) robustness scalars
                       to per-dataset meta-features, and derive a benchmark `family`.
  * build_target     - THE SLOT. Picks what we predict and on which perturbations.
                       Fill the choice in once Experiment 1 is analysed; the rest
                       of the file does not change.
  * design_matrix    - meta-features + algorithm descriptors + one-hot categoricals.
  * evaluate         - leave-one-dataset-out and leave-one-family-out CV, with a
                       baseline, pooled regression metrics, and (when the grain has
                       an algorithm axis) per-dataset ranking + selection regret,
                       the bridge to the Experiment 3 robustness-aware selector.
  * importance       - permutation importance on a grouped hold-out.

What Experiment 1 decides, and therefore what you pass in later:
  1. the perturbation subset (drop degenerate ones whose AUC is ~constant, e.g.
     rescale under standardised pipelines), and
  2. the target (per-algorithm AUC, per-dataset fragility, or per-(algo,pert) AUC).
Both are arguments here, not assumptions baked into the model.
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import List, Optional, Tuple

import numpy as np
import pandas as pd

from . import robustness as rob

MF = "mf_"  # meta-feature column prefix


# --------------------------------------------------------------------------- #
# data assembly
# --------------------------------------------------------------------------- #
def derive_family(dataset: str, source: str) -> str:
    """Benchmark family for leave-one-family-out: battery for real data, generator
    kind for synthetic (so each synthetic generator is its own held-out family)."""
    if isinstance(source, str) and source.startswith("clustbench:"):
        return source.split(":", 1)[1]
    if dataset.startswith("syn_"):
        return "syn_" + dataset.split("_", 2)[1]  # syn_blobs_... -> syn_blobs
    return source or "unknown"


def _algo_descriptors(name: str) -> dict:
    """Cheap, known algorithm properties usable as features (guarded so a name
    that ran on another machine but is unregistered here does not break loading)."""
    try:
        from .algorithms import ALGORITHMS

        a = ALGORITHMS.get(name)
        return {"algo_needs_k": float(a.needs_k), "algo_stochastic": float(a.stochastic)}
    except Exception:
        return {"algo_needs_k": np.nan, "algo_stochastic": np.nan}


def load_joined(results_dir: str | Path, metric: str = "ami",
                mf_file: Optional[str] = None) -> pd.DataFrame:
    """Per-(dataset, algorithm, perturbation) scalars joined to dataset meta-features.

    mf_file overrides the default metafeatures.parquet, so an upgraded feature set
    can be A/B-tested against the original without rerunning the battery.
    """
    out = Path(results_dir)
    raw = pd.read_parquet(out / "raw.parquet")
    sc = rob.scalars(raw, metric=metric)  # dataset, algorithm, perturbation, auc_*, breakdown, mean_dk_abs
    mf = pd.read_parquet(Path(mf_file) if mf_file else out / "metafeatures.parquet")
    df = sc.merge(mf, on="dataset", how="left")
    df["family"] = [derive_family(d, s) for d, s in zip(df["dataset"], df["source"])]
    desc = pd.DataFrame([_algo_descriptors(a) for a in df["algorithm"]], index=df.index)
    return pd.concat([df, desc], axis=1)


def meta_feature_cols(df: pd.DataFrame) -> List[str]:
    return [c for c in df.columns if c.startswith(MF)]


# --------------------------------------------------------------------------- #
# THE SLOT: what to predict, and on which perturbations
# --------------------------------------------------------------------------- #
@dataclass
class Target:
    frame: pd.DataFrame          # one row per grain unit, includes y in column `y`
    feature_cols: List[str]      # numeric/boolean feature columns
    cat_cols: List[str]          # categorical feature columns to one-hot
    grain: List[str]             # keys identifying a unit (e.g. dataset, algorithm)
    has_algorithm_axis: bool     # whether ranking/selection metrics are meaningful
    name: str


def build_target(df: pd.DataFrame, kind: str = "auc_per_algo",
                 perturbations: Optional[List[str]] = None,
                 metric: str = "ami") -> Target:
    """Construct the prediction target.

    kind:
      auc_per_algo       y = mean AUC across the chosen perturbations, per
                         (dataset, algorithm). Best for robustness-aware selection.
      auc_per_algo_pert  y = AUC per (dataset, algorithm, perturbation). Most
                         granular; perturbation enters as a feature.
      dataset_fragility  y = mean AUC across algorithms & perturbations, per
                         dataset. "How unstable will clustering be here?"

    perturbations: subset to include (None = all present). Decided by Experiment 1.

    # ---- CUSTOM TARGET SLOT --------------------------------------------------
    # If Experiment 1 suggests a different label (e.g. predicting the breakdown
    # point, or Delta-k, or a per-dataset robustness *rank vector*), add a branch
    # here that returns a Target. Nothing downstream needs to change.
    # -------------------------------------------------------------------------
    """
    auc = f"auc_{metric}"
    d = df.copy()
    if perturbations:
        d = d[d["perturbation"].isin(perturbations)]
    mf_cols = meta_feature_cols(d)
    desc_cols = ["algo_needs_k", "algo_stochastic"]

    if kind == "auc_per_algo":
        keys = ["dataset", "algorithm", "family"] + mf_cols + desc_cols
        g = d.groupby(keys, dropna=False)[auc].mean().reset_index().rename(columns={auc: "y"})
        return Target(g, mf_cols + desc_cols, ["algorithm"], ["dataset", "algorithm"], True, kind)

    if kind == "auc_per_algo_pert":
        g = d.rename(columns={auc: "y"}).copy()
        return Target(g, mf_cols + desc_cols, ["algorithm", "perturbation"],
                      ["dataset", "algorithm", "perturbation"], True, kind)

    if kind == "dataset_fragility":
        keys = ["dataset", "family"] + mf_cols
        g = d.groupby(keys, dropna=False)[auc].mean().reset_index().rename(columns={auc: "y"})
        return Target(g, mf_cols, [], ["dataset"], False, kind)

    raise ValueError(f"unknown target kind '{kind}'")


# --------------------------------------------------------------------------- #
# design matrix
# --------------------------------------------------------------------------- #
def design_matrix(t: Target) -> Tuple[pd.DataFrame, pd.Series, np.ndarray, np.ndarray]:
    """Return (X, y, group_dataset, group_family). Categoricals are one-hot encoded;
    HistGradientBoosting tolerates the NaNs in meta-features natively."""
    parts = [t.frame[t.feature_cols].reset_index(drop=True)]
    for c in t.cat_cols:
        parts.append(pd.get_dummies(t.frame[c], prefix=c).reset_index(drop=True))
    X = pd.concat(parts, axis=1)
    X = X.loc[:, ~X.columns.duplicated()]
    y = t.frame["y"].reset_index(drop=True)
    g_ds = t.frame["dataset"].to_numpy()
    g_fam = t.frame["family"].to_numpy()
    return X, y, g_ds, g_fam


# --------------------------------------------------------------------------- #
# evaluation
# --------------------------------------------------------------------------- #
def _model():
    from sklearn.ensemble import HistGradientBoostingRegressor

    return HistGradientBoostingRegressor(max_iter=400, learning_rate=0.05,
                                         max_leaf_nodes=31, random_state=0)


def _ranking_metrics(frame: pd.DataFrame) -> dict:
    """Per-dataset algorithm ranking quality + selection regret.

    frame has columns dataset, y (true AUC), pred (predicted AUC), one row/algo.
    selection regret = best achievable AUC on a dataset minus the AUC of the
    algorithm the predictor would pick (argmax pred). Lower is better.
    """
    from scipy.stats import spearmanr

    rhos, regret, regret_silh_ref = [], [], []
    for _ds, sub in frame.groupby("dataset"):
        if sub["algorithm"].nunique() < 3 or sub["y"].nunique() < 2:
            continue
        rho = spearmanr(sub["pred"], sub["y"]).correlation
        if not np.isnan(rho):
            rhos.append(rho)
        best = sub["y"].max()
        picked = sub.loc[sub["pred"].idxmax(), "y"]
        regret.append(best - picked)
        regret_silh_ref.append(best - sub["y"].mean())  # vs picking an average algo
    return {
        "mean_per_dataset_spearman": float(np.mean(rhos)) if rhos else float("nan"),
        "mean_selection_regret": float(np.mean(regret)) if regret else float("nan"),
        "mean_regret_random_algo": float(np.mean(regret_silh_ref)) if regret_silh_ref else float("nan"),
        "n_datasets_scored": len(regret),
    }


def evaluate(t: Target, split: str = "dataset", n_splits: int = 10) -> dict:
    """Grouped CV. split='dataset' or 'family'. With more groups than n_splits,
    uses GroupKFold(n_splits) (standard held-out-group estimate); with few groups
    (e.g. the handful of benchmark families) it becomes leave-one-group-out."""
    from sklearn.dummy import DummyRegressor
    from sklearn.metrics import mean_absolute_error, r2_score
    from sklearn.model_selection import GroupKFold, LeaveOneGroupOut
    from scipy.stats import spearmanr

    X, y, g_ds, g_fam = design_matrix(t)
    groups = g_ds if split == "dataset" else g_fam
    n_groups = int(len(np.unique(groups)))
    Xv = X.to_numpy(dtype=float)
    yv = y.to_numpy(dtype=float)
    if n_groups > n_splits:
        folds = list(GroupKFold(n_splits=n_splits).split(Xv, yv, groups))
        cv_name = f"{n_splits}-fold-grouped"
    else:
        folds = list(LeaveOneGroupOut().split(Xv, yv, groups))
        cv_name = "leave-one-group-out"

    pred = np.full(len(y), np.nan)
    base = np.full(len(y), np.nan)
    for tr, te in folds:
        m = _model().fit(Xv[tr], yv[tr])
        pred[te] = m.predict(Xv[te])
        base[te] = DummyRegressor(strategy="mean").fit(Xv[tr], yv[tr]).predict(Xv[te])

    ok = ~np.isnan(pred)
    res = {
        "target": t.name, "split": split, "cv": cv_name, "n_groups": n_groups,
        "n_rows": int(ok.sum()),
        "r2": float(r2_score(yv[ok], pred[ok])),
        "mae": float(mean_absolute_error(yv[ok], pred[ok])),
        "spearman": float(spearmanr(pred[ok], yv[ok]).correlation),
        "baseline_mae": float(mean_absolute_error(yv[ok], base[ok])),
    }
    res["mae_improvement_vs_baseline"] = res["baseline_mae"] - res["mae"]

    if t.has_algorithm_axis:
        rf = t.frame.loc[ok, ["dataset", "algorithm"]].copy()
        rf["y"] = yv[ok]
        rf["pred"] = pred[ok]
        res.update(_ranking_metrics(rf))
    res["_predictions"] = pd.DataFrame({
        **{k: t.frame.loc[ok, k].to_numpy() for k in t.grain},
        "y_true": yv[ok], "y_pred": pred[ok],
    })
    return res


def importance(t: Target, split: str = "family", n_repeats: int = 10) -> pd.DataFrame:
    """Permutation importance on a grouped hold-out (whole groups held out)."""
    from sklearn.inspection import permutation_importance
    from sklearn.model_selection import GroupShuffleSplit

    X, y, g_ds, g_fam = design_matrix(t)
    groups = g_ds if split == "dataset" else g_fam
    Xv = X.to_numpy(dtype=float)
    yv = y.to_numpy(dtype=float)
    tr, te = next(GroupShuffleSplit(n_splits=1, test_size=0.3, random_state=0)
                  .split(Xv, yv, groups))
    m = _model().fit(Xv[tr], yv[tr])
    r = permutation_importance(m, Xv[te], yv[te], n_repeats=n_repeats, random_state=0)
    return (pd.DataFrame({"feature": X.columns, "importance": r.importances_mean,
                          "std": r.importances_std})
            .sort_values("importance", ascending=False).reset_index(drop=True))
