"""From raw agreement rows to robustness summaries.

The runner emits one row per (dataset, algorithm, perturbation, magnitude,
replicate). Here we turn those into:

  * robustness curves: mean agreement vs perturbation magnitude;
  * a scalar AUC (area under the agreement curve over normalised magnitude);
  * a breakdown point (smallest magnitude where mean agreement drops below tau);
  * the intrinsic-vs-perturbation decomposition, which separates "this algorithm
    is just randomly different run to run" from "this algorithm is sensitive to
    the data being perturbed" - the distinction that answers the standard
    objection that clustering stability merely reflects whether k is well chosen.
"""
from __future__ import annotations

from typing import Dict, List

import numpy as np

KEYS = ["dataset", "algorithm", "perturbation"]


def curve(df, metric: str = "ami"):
    """Mean and std agreement per magnitude for each (dataset, algo, perturbation)."""
    g = (df[df["perturbation"] != "__intrinsic__"]
         .groupby(KEYS + ["magnitude"])[metric]
         .agg(["mean", "std", "count"]).reset_index())
    return g


_trapz = getattr(np, "trapezoid", getattr(np, "trapz", None))


def _auc(mags: np.ndarray, vals: np.ndarray) -> float:
    order = np.argsort(mags)
    m, v = mags[order], vals[order]
    if m.max() > m.min():
        m = (m - m.min()) / (m.max() - m.min())
    return float(_trapz(v, m))


def _breakdown(mags: np.ndarray, vals: np.ndarray, tau: float) -> float:
    order = np.argsort(mags)
    m, v = mags[order], vals[order]
    below = np.where(v < tau)[0]
    if len(below) == 0:
        return float(m.max())  # never breaks down within the swept range
    j = below[0]
    if j == 0:
        return float(m[0])
    # linear interpolation between the last point above tau and the first below
    m0, m1, v0, v1 = m[j - 1], m[j], v[j - 1], v[j]
    if v1 == v0:
        return float(m1)
    return float(m0 + (tau - v0) * (m1 - m0) / (v1 - v0))


def scalars(df, metric: str = "ami", tau: float = 0.5):
    """Per (dataset, algo, perturbation) AUC, breakdown point and mean |dk|."""
    c = curve(df, metric=metric)
    rows: List[Dict] = []
    for (ds, alg, pert), sub in c.groupby(KEYS):
        mags = sub["magnitude"].to_numpy(float)
        vals = sub["mean"].to_numpy(float)
        ok = ~np.isnan(vals)
        if ok.sum() < 2:
            continue
        rows.append({
            "dataset": ds, "algorithm": alg, "perturbation": pert,
            f"auc_{metric}": _auc(mags[ok], vals[ok]),
            "breakdown": _breakdown(mags[ok], vals[ok], tau),
        })
    import pandas as pd

    out = pd.DataFrame(rows)
    dk = (df[df["perturbation"] != "__intrinsic__"]
          .groupby(KEYS)["dk_abs"].mean().reset_index()
          .rename(columns={"dk_abs": "mean_dk_abs"}))
    return out.merge(dk, on=KEYS, how="left")


def intrinsic_table(df, metric: str = "ami"):
    """Per (dataset, algo) intrinsic self-agreement, from the __intrinsic__ rows."""
    intr = df[df["perturbation"] == "__intrinsic__"]
    if len(intr) == 0:
        return None
    return (intr.groupby(["dataset", "algorithm"])[metric]
            .mean().reset_index().rename(columns={metric: f"intrinsic_{metric}"}))


def leaderboard(df, metric: str = "ami"):
    """Algorithm x perturbation robustness leaderboard (mean AUC across datasets)."""
    sc = scalars(df, metric=metric)
    lb = (sc.groupby(["algorithm", "perturbation"])[f"auc_{metric}"]
          .agg(["mean", "std", "count"]).reset_index()
          .sort_values("mean", ascending=False))
    overall = (sc.groupby("algorithm")[f"auc_{metric}"]
               .mean().reset_index().sort_values(f"auc_{metric}", ascending=False)
               .rename(columns={f"auc_{metric}": f"mean_auc_{metric}"}))
    return lb, overall
