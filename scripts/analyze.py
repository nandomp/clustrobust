#!/usr/bin/env python3
"""Step 8 analysis, focused on the two decisions the predictor needs.

Run after the battery finishes (and after recomputing meta-features). It answers:

  1. Which perturbations are worth predicting?  -> perturbation spread. A
     perturbation whose AUC is nearly constant across datasets and algorithms
     (e.g. rescale under standardised pipelines) is degenerate: a predictor
     "succeeds" by outputting the mean. Drop those from the target.

  2. Which target should we predict?  -> a dataset x algorithm variance
     decomposition plus Kendall's W. If which algorithm is most robust depends on
     the dataset (large interaction / low W), per-dataset prediction and
     robustness-aware selection are the real problem. If rankings are stable
     across datasets (high W), absolute-AUC or dataset-fragility prediction is the
     cleaner framing.

  3. Do the (upgraded) meta-features carry signal?  -> Spearman of each feature
     with the robustness target, so you can see what drives it before modelling.

It ends by printing the recommended predict.py command.

    python scripts/analyze.py --results results_full
"""
import argparse
import sys
from itertools import combinations
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from clustrobust import robustness as rob  # noqa: E402

DEGENERATE_STD = 0.02  # AUC std below this => treat perturbation as degenerate


def kendalls_w(pivot: pd.DataFrame) -> float:
    """Concordance of algorithm rankings across datasets (rows=datasets, cols=algos)."""
    m, n = pivot.shape  # m judges (datasets), n items (algorithms)
    if m < 2 or n < 3:
        return float("nan")
    ranks = pivot.rank(axis=1)
    R = ranks.sum(axis=0)
    S = ((R - R.mean()) ** 2).sum()
    return float(12 * S / (m ** 2 * (n ** 3 - n)))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", default="results_full")
    ap.add_argument("--metric", default="ami")
    args = ap.parse_args()
    out = Path(args.results)
    metric = args.metric
    auc = f"auc_{metric}"

    raw = pd.read_parquet(out / "raw.parquet")
    sc = rob.scalars(raw, metric=metric)
    print(f"{len(raw)} rows | {raw.dataset.nunique()} datasets | "
          f"{raw.algorithm.nunique()} algorithms | {sc.perturbation.nunique()} perturbations\n")

    # 1) perturbation spread ------------------------------------------------
    print("1) PERTURBATION SPREAD (is there variance to predict?)")
    sp = sc.groupby("perturbation")[auc].agg(
        mean="mean", std="std",
        iqr=lambda v: float(np.percentile(v, 75) - np.percentile(v, 25))).reset_index()
    sp["cv"] = sp["std"] / sp["mean"].clip(lower=1e-9)
    sp["degenerate"] = sp["std"] < DEGENERATE_STD
    sp = sp.sort_values("std", ascending=False)
    print(sp.round(3).to_string(index=False))
    keep = sp.loc[~sp["degenerate"], "perturbation"].tolist()
    drop = sp.loc[sp["degenerate"], "perturbation"].tolist()
    print(f"\n  keep (informative): {keep}")
    print(f"  drop (degenerate):  {drop if drop else 'none'}\n")

    # per-(dataset, algorithm) AUC over the informative perturbations
    pa = (sc[sc.perturbation.isin(keep)]
          .groupby(["dataset", "algorithm"])[auc].mean().reset_index())

    # 2) variance decomposition + Kendall's W -------------------------------
    print("2) TARGET CHOICE (does the best algorithm depend on the dataset?)")
    grand = pa[auc].mean()
    ss_tot = ((pa[auc] - grand) ** 2).sum()
    ds_mean = pa.groupby("dataset")[auc].transform("mean")
    al_mean = pa.groupby("algorithm")[auc].transform("mean")
    ss_ds = ((ds_mean - grand) ** 2).sum()
    ss_al = ((al_mean - grand) ** 2).sum()
    ss_int = max(ss_tot - ss_ds - ss_al, 0.0)
    print(f"  variance from dataset      : {ss_ds/ss_tot:5.1%}")
    print(f"  variance from algorithm    : {ss_al/ss_tot:5.1%}")
    print(f"  variance from interaction  : {ss_int/ss_tot:5.1%}  "
          f"(dataset x algorithm; high => selection matters)")
    pivot = pa.pivot(index="dataset", columns="algorithm", values=auc).dropna(axis=1)
    W = kendalls_w(pivot)
    print(f"  Kendall's W across datasets: {W:.3f}  "
          f"(1=identical rankings, 0=none; low => predict per-dataset ranking)\n")

    # 3) meta-feature signal -------------------------------------------------
    print("3) META-FEATURE SIGNAL (Spearman with per-(dataset,algorithm) AUC)")
    try:
        mf = pd.read_parquet(out / "metafeatures.parquet")
        joined = pa.merge(mf, on="dataset", how="left")
        mf_cols = [c for c in joined.columns if c.startswith("mf_")]
        cors = (joined[mf_cols + [auc]].corr(method="spearman")[auc]
                .drop(auc).dropna().sort_values(key=lambda s: s.abs(), ascending=False))
        print(cors.round(3).head(15).to_string())
        has_probe = any(c.startswith("mf_probe_") for c in mf_cols)
        print(f"\n  ({len(mf_cols)} features present; probe landmarks "
              f"{'INCLUDED' if has_probe else 'absent'})")
    except FileNotFoundError:
        print("  metafeatures.parquet not found; recompute with scripts/metafeatures.py")
        has_probe = False

    # recommendation ---------------------------------------------------------
    print("\n" + "=" * 64)
    selection_matters = (ss_int / ss_tot > 0.25) or (not np.isnan(W) and W < 0.6)
    target = "auc_per_algo"
    print("RECOMMENDATION")
    if selection_matters:
        print("  The best algorithm depends on the dataset, so per-dataset")
        print("  prediction and robustness-aware selection are the real problem.")
    else:
        print("  Algorithm rankings are fairly stable across datasets; absolute-AUC")
        print("  prediction is clean, and dataset_fragility is also worth trying.")
    pert_arg = " ".join(keep)
    print("\n  suggested command:")
    print(f"    python scripts/predict.py --results {out} --target {target} \\")
    print(f"        --perturbations {pert_arg}")
    print("  then add --no-probes for the honest pure-meta-feature comparison.")


if __name__ == "__main__":
    main()
