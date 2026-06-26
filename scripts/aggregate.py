#!/usr/bin/env python3
"""Aggregate raw results into curves, leaderboards and plots.

    python scripts/aggregate.py --results results
"""
import argparse
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from clustrobust import robustness as rob  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", default="results")
    ap.add_argument("--metric", default="ami", choices=["ami", "ari"])
    ap.add_argument("--tau", type=float, default=0.5)
    ap.add_argument("--no-plots", action="store_true")
    args = ap.parse_args()

    out = Path(args.results)
    raw = pd.read_parquet(out / "raw.parquet")
    print(f"[info] {len(raw)} rows, "
          f"{raw['dataset'].nunique()} datasets, {raw['algorithm'].nunique()} algorithms")

    sc = rob.scalars(raw, metric=args.metric, tau=args.tau)
    sc.to_csv(out / "scalars.csv", index=False)

    lb, overall = rob.leaderboard(raw, metric=args.metric)
    lb.to_csv(out / "leaderboard_by_perturbation.csv", index=False)
    overall.to_csv(out / "leaderboard_overall.csv", index=False)

    intr = rob.intrinsic_table(raw, metric=args.metric)
    if intr is not None:
        intr.to_csv(out / "intrinsic.csv", index=False)
        # perturbation-induced drop = intrinsic self-agreement minus mean curve value
        merged = sc.merge(intr, on=["dataset", "algorithm"], how="left")
        merged.to_csv(out / "decomposition.csv", index=False)

    print("\n=== overall robustness (mean AUC across datasets & perturbations) ===")
    print(overall.to_string(index=False))
    print("\n=== top algorithm per perturbation ===")
    top = (lb.sort_values("mean", ascending=False)
             .groupby("perturbation").head(1)
             .sort_values("perturbation"))
    print(top.to_string(index=False))

    if not args.no_plots:
        _plots(raw, out, args.metric)


def _plots(raw, out, metric):
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except Exception as e:  # noqa: BLE001
        print(f"[warn] plotting unavailable: {e}")
        return
    fig_dir = out / "figures"
    fig_dir.mkdir(exist_ok=True)
    c = rob.curve(raw, metric=metric)
    perts = [p for p in c["perturbation"].unique()]
    algos = sorted(c["algorithm"].unique())
    for pert in perts:
        plt.figure(figsize=(6, 4))
        sub = c[c["perturbation"] == pert]
        for alg in algos:
            s = (sub[sub["algorithm"] == alg]
                 .groupby("magnitude")["mean"].mean().reset_index())
            if len(s):
                plt.plot(s["magnitude"], s["mean"], marker="o", ms=3, label=alg)
        plt.title(f"Robustness curve: {pert}")
        plt.xlabel("perturbation magnitude")
        plt.ylabel(f"agreement ({metric.upper()})")
        plt.ylim(-0.05, 1.05)
        plt.legend(fontsize=6, ncol=2)
        plt.tight_layout()
        plt.savefig(fig_dir / f"curve_{pert}.png", dpi=120)
        plt.close()
    print(f"[info] curves saved to {fig_dir}")


if __name__ == "__main__":
    main()
