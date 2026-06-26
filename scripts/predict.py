#!/usr/bin/env python3
"""Run the Experiment 2 robustness predictor.

    # default: predict per-algorithm robustness, both CV splits, all perturbations
    python scripts/predict.py --results results_medium

    # after Experiment 1: pick a target and drop degenerate perturbations
    python scripts/predict.py --results results_full --target auc_per_algo \
        --perturbations feature_noise outliers subsample adversarial_boundary

Targets: auc_per_algo (default), auc_per_algo_pert, dataset_fragility.
The target and the perturbation subset are the only choices Experiment 1 informs;
everything else (features, splits, metrics) is fixed.
"""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from clustrobust import predict as P  # noqa: E402


def _print_block(res: dict):
    print(f"\n[{res['target']}  |  split=leave-one-{res['split']}-out  |  "
          f"{res['n_groups']} groups, {res['n_rows']} rows]")
    print(f"  R2                       {res['r2']:+.3f}")
    print(f"  Spearman(pred,true)      {res['spearman']:+.3f}")
    print(f"  MAE                      {res['mae']:.4f}   (mean-baseline {res['baseline_mae']:.4f}, "
          f"improvement {res['mae_improvement_vs_baseline']:+.4f})")
    if "mean_per_dataset_spearman" in res:
        print(f"  per-dataset rank rho     {res['mean_per_dataset_spearman']:+.3f}   "
              f"(over {res['n_datasets_scored']} datasets)")
        print(f"  selection regret         {res['mean_selection_regret']:.4f}   "
              f"(vs avg-algo {res['mean_regret_random_algo']:.4f}); lower is better")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", default="results_medium")
    ap.add_argument("--target", default="auc_per_algo",
                    choices=["auc_per_algo", "auc_per_algo_pert", "dataset_fragility"])
    ap.add_argument("--perturbations", nargs="*", default=None,
                    help="subset to include (default: all). Drop degenerate ones after Exp 1.")
    ap.add_argument("--metric", default="ami")
    ap.add_argument("--mf-file", default=None,
                    help="alternative metafeatures parquet (for A/B testing feature sets)")
    ap.add_argument("--no-probes", action="store_true",
                    help="exclude mf_probe_* columns (pure meta-feature result, no landmarking)")
    ap.add_argument("--splits", nargs="*", default=["dataset", "family"],
                    choices=["dataset", "family"])
    args = ap.parse_args()

    out = Path(args.results)
    df = P.load_joined(out, metric=args.metric, mf_file=args.mf_file)
    if args.no_probes:
        df = df.drop(columns=[c for c in df.columns if c.startswith("mf_probe_")])
    t = P.build_target(df, kind=args.target, perturbations=args.perturbations, metric=args.metric)
    print(f"target='{t.name}'  grain={t.grain}  units={len(t.frame)}  "
          f"perturbations={'all' if not args.perturbations else args.perturbations}")

    for split in args.splits:
        res = P.evaluate(t, split=split)
        _print_block(res)
        res["_predictions"].to_csv(out / f"pred_{t.name}_{split}.csv", index=False)

    imp = P.importance(t, split="family" if "family" in args.splits else "dataset")
    imp.to_csv(out / f"importance_{t.name}.csv", index=False)
    print("\nTop feature importances (permutation, grouped hold-out):")
    print(imp.head(12).to_string(index=False))
    print(f"\n[saved] predictions and importance_{t.name}.csv -> {out}")


if __name__ == "__main__":
    main()
