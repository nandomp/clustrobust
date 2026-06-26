#!/usr/bin/env python3
"""Estimate how long a config will take ON THIS machine before committing to it.

Builds the full (dataset x algorithm) shard list the run would execute, times a
small sample of clustering calls per algorithm, and extrapolates a wall-clock ETA
(for n_jobs=1 and for all cores). Prints a per-algorithm breakdown so you can see
which algorithms dominate and decide what to drop or cap.

    python scripts/estimate.py --config config/full.yaml --sample 3
"""
import argparse
import os
import random
import sys
import time
from pathlib import Path

import numpy as np
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from clustrobust.algorithms import ALGORITHMS          # noqa: E402
from clustrobust.datasets import build_datasets         # noqa: E402
from clustrobust.runner import RunConfig                # noqa: E402


def _fmt(sec):
    h = int(sec // 3600); m = int((sec % 3600) // 60); s = int(sec % 60)
    return f"{h}h{m:02d}m{s:02d}s"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--sample", type=int, default=3, help="datasets timed per algorithm")
    args = ap.parse_args()

    cfg_dict = yaml.safe_load(open(args.config))
    cfg = RunConfig.from_dict(cfg_dict)
    datasets = build_datasets(cfg_dict.get("datasets", {}))
    algo_names = ALGORITHMS.resolve(cfg.algorithms)
    n_perts = len(cfg.perturbations)
    n_mags = len(cfg.magnitudes)

    print(f"{len(datasets)} datasets x {len(algo_names)} algorithms")
    print(f"sizes: n in [{min(d.n for d in datasets)}, {max(d.n for d in datasets)}], "
          f"perturbations={n_perts}, magnitudes={n_mags}, replicates={cfg.replicates}\n")

    total = 0.0
    per_algo_total = {}
    rng = random.Random(0)
    for an in algo_names:
        algo = ALGORITHMS.get(an)
        eligible = [d for d in datasets if not (algo.max_n and d.n > algo.max_n)]
        if not eligible:
            print(f"{an:22s} no eligible datasets (max_n={algo.max_n})")
            continue
        # time a few reference calls to get a mean per-call cost
        sample = rng.sample(eligible, min(args.sample, len(eligible)))
        times = []
        for d in sample:
            k = d.true_k if d.true_k is not None else cfg.fallback_k
            t = time.time()
            try:
                algo.run(d.X, k, 0)
                times.append(time.time() - t)
            except Exception:
                times.append(np.nan)
        per_call = float(np.nanmean(times)) if times else float("nan")
        clusterings_per_shard = 1 + (cfg.intrinsic_reps if algo.stochastic else 1) \
            + n_perts * n_mags * cfg.replicates
        algo_total = per_call * clusterings_per_shard * len(eligible)
        per_algo_total[an] = algo_total
        total += algo_total
        print(f"{an:22s} {per_call*1000:7.1f} ms/call x {clusterings_per_shard:4d} "
              f"x {len(eligible):4d} shards = {_fmt(algo_total)}")

    print("\n" + "=" * 60)
    print("dominant algorithms:")
    for an, t in sorted(per_algo_total.items(), key=lambda x: -x[1])[:5]:
        print(f"  {an:22s} {_fmt(t)}  ({100*t/total:4.1f}%)")
    cores = os.cpu_count() or 1
    print("\nESTIMATED WALL-CLOCK")
    print(f"  serial (n_jobs=1)      ~ {_fmt(total)}")
    print(f"  all cores (n_jobs=-1)  ~ {_fmt(total / cores)}  on this machine's {cores} cores")
    print("\n(rough: ignores per-point-growth from outlier/adversarial perturbations and "
          "parallel overhead; treat as an order-of-magnitude guide.)")


if __name__ == "__main__":
    main()
