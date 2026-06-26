#!/usr/bin/env python3
"""Headline analyses from a results directory.

Turns raw.parquet into the numbers the paper is built on: which perturbations are
hardest, the algorithm x perturbation robustness matrix, how well robustness
transfers across perturbation types (Spearman rank correlation of per-algorithm
robustness), the intrinsic-vs-perturbation decomposition, and cluster-count
instability. Writes a few CSVs alongside.

    python scripts/findings.py --results results_medium
"""
import argparse
import itertools
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from clustrobust import robustness as rob  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", default="results_medium")
    ap.add_argument("--metric", default="ami")
    args = ap.parse_args()
    out = Path(args.results)
    raw = pd.read_parquet(out / "raw.parquet")
    m = args.metric
    sc = rob.scalars(raw, metric=m)
    real_perts = raw.loc[~raw.perturbation.str.startswith("__"), "perturbation"]

    print(f"{len(raw)} rows | {raw.dataset.nunique()} datasets | {raw.algorithm.nunique()} algorithms\n")

    print("PERTURBATION DIFFICULTY (mean AUC; lower = harder)")
    diff = sc.groupby("perturbation")[f"auc_{m}"].agg(["mean", "std"]).sort_values("mean")
    print(diff.round(3).to_string(), "\n")

    print("ALGORITHM x PERTURBATION (mean AUC)")
    mat = sc.pivot_table(index="algorithm", columns="perturbation", values=f"auc_{m}")
    mat = mat.reindex(mat.mean(axis=1).sort_values(ascending=False).index)
    print(mat.round(2).to_string(), "\n")
    mat.to_csv(out / "algo_by_perturbation_auc.csv")

    print("TRANSFERABILITY: Spearman corr of per-algorithm robustness across perturbations")
    apm = sc.groupby(["algorithm", "perturbation"])[f"auc_{m}"].mean().unstack()
    corr = apm.corr(method="spearman")
    print(corr.round(2).to_string())
    off = [corr.iloc[i, j] for i, j in itertools.combinations(range(len(corr)), 2)]
    print(f"mean off-diagonal rank corr = {np.mean(off):.2f} (1.0 => one number would suffice)\n")
    corr.to_csv(out / "transferability_spearman.csv")

    intr = rob.intrinsic_table(raw, metric=m)
    if intr is not None:
        merged = sc.merge(intr, on=["dataset", "algorithm"], how="left")
        si = merged.dropna(subset=[f"intrinsic_{m}"])
        print("INTRINSIC vs PERTURBATION")
        print(f"  mean intrinsic self-agreement (stochastic algos) = {si[f'intrinsic_{m}'].mean():.3f}\n")

    print("CLUSTER-COUNT INSTABILITY: mean |delta k| per perturbation")
    dk = (raw[~raw.perturbation.str.startswith("__")]
          .groupby("perturbation")["dk_abs"].mean().sort_values(ascending=False))
    print(dk.round(2).to_string())


if __name__ == "__main__":
    main()
