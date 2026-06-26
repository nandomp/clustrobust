#!/usr/bin/env python3
"""Correctness checks for the core measurement logic.

Run: python tests/test_core.py
"""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from clustrobust import perturbations as P  # noqa: E402
from clustrobust.algorithms import ALGORITHMS  # noqa: E402
from clustrobust.datasets import synthetic_suite  # noqa: E402
from clustrobust.metrics import agreement, align  # noqa: E402
from clustrobust.runner import RunConfig, run_shard  # noqa: E402


def _blobs():
    ds = synthetic_suite([{"kind": "blobs", "n": 600, "d": 2, "k": 4, "sep": 12.0, "seed": 0}])[0]
    return ds


def test_identity_is_perfect():
    ds = _blobs()
    km = ALGORITHMS.get("kmeans")
    ref = km.run(ds.X, 4, 0)
    pert = P.PERTURBATIONS.get("feature_noise")
    rng = np.random.default_rng(0)
    Xp, origin = pert(ds.X, rng, 0.0)
    lab = km.run(Xp, 4, 0)
    a = agreement(ref, lab, origin)
    assert a["ami"] > 0.99, a
    print("ok  identity perturbation -> AMI ~1 :", round(a["ami"], 4))


def test_heavy_noise_degrades():
    ds = _blobs()
    km = ALGORITHMS.get("kmeans")
    ref = km.run(ds.X, 4, 0)
    pert = P.FeatureNoise(max_scale=5.0)
    rng = np.random.default_rng(1)
    Xp, origin = pert(ds.X, rng, 1.0)
    lab = km.run(Xp, 4, 0)
    a = agreement(ref, lab, origin)
    assert a["ami"] < 0.95, a
    print("ok  heavy noise -> agreement drops :", round(a["ami"], 4))


def test_subsample_alignment():
    ds = _blobs()
    ref = np.arange(ds.n) % 4  # arbitrary reference labels
    pert = P.Subsample(max_drop=0.5)
    rng = np.random.default_rng(2)
    Xp, origin = pert(ds.X, rng, 1.0)
    assert len(Xp) == len(origin)
    assert (origin >= 0).all() and origin.max() < ds.n
    ref_sub, pert_sub = align(ref, ref[origin], origin)
    assert np.array_equal(ref_sub, pert_sub)  # labels carried through correctly
    print("ok  subsample alignment consistent, kept", len(origin), "of", ds.n)


def test_outlier_injection():
    ds = _blobs()
    pert = P.Outliers(max_frac=0.3)
    rng = np.random.default_rng(3)
    Xp, origin = pert(ds.X, rng, 1.0)
    n_inj = int((origin < 0).sum())
    assert Xp.shape[0] == ds.n + n_inj
    assert n_inj > 0
    # injected rows are excluded from the comparison
    ref = np.zeros(ds.n, int)
    pert_labels = np.r_[np.zeros(ds.n, int), np.ones(n_inj, int)]
    a = agreement(ref, pert_labels, origin)
    assert a["n_compared"] == ds.n
    print("ok  outlier injection adds", n_inj, "points, compared on original", a["n_compared"])


def test_mini_shard():
    ds = _blobs()
    cfg = RunConfig(replicates=2, intrinsic_reps=2, magnitudes=[0.0, 0.5, 1.0], timeout_s=30)
    perts = [P.FeatureNoise(), P.Subsample()]
    df = run_shard(ds, "kmeans", cfg, perts, cfg.magnitudes)
    assert len(df) > 0
    assert {"ami", "ari", "magnitude", "perturbation"}.issubset(df.columns)
    assert (df["perturbation"] == "__intrinsic__").any()
    sweep = df[df["perturbation"] == "feature_noise"]
    # agreement should be non-increasing on average as magnitude rises
    means = sweep.groupby("magnitude")["ami"].mean()
    assert means.loc[0.0] >= means.loc[1.0] - 0.05, means.to_dict()
    print("ok  mini shard produced", len(df), "rows; curve:",
          {round(k, 2): round(v, 3) for k, v in means.items()})


if __name__ == "__main__":
    for fn in [test_identity_is_perfect, test_heavy_noise_degrades,
               test_subsample_alignment, test_outlier_injection, test_mini_shard]:
        fn()
    print("\nAll core tests passed.")
