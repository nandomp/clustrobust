"""Perturbation taxonomy.

Every perturbation maps an unlabelled dataset ``X`` to a perturbed version and an
``origin`` array that records, for each perturbed row, which original row it came
from (or -1 if it is a newly injected point). The ``origin`` array is what lets
the metric layer compare two partitions even when the point set changed (a
problem that has no analogue in the supervised robustness setting).

Convention: ``magnitude`` is always in [0, 1]. magnitude 0 is (near) identity, so
the robustness curve starts at agreement ~1 and we can read a breakdown point off
it. Each perturbation maps magnitude onto its own natural parameter via
``param_at`` so the raw parameter is logged alongside the normalised magnitude.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Tuple

import numpy as np

from .registry import Registry

PERTURBATIONS = Registry("perturbation")

Array = np.ndarray
Result = Tuple[Array, Array]  # (X_perturbed, origin)


def _identity_origin(n: int) -> Array:
    return np.arange(n, dtype=np.int64)


@dataclass
class FeatureNoise:
    """Additive Gaussian noise, scaled per-feature by that feature's std.

    param = magnitude * max_scale is the noise std as a multiple of feature std.
    """

    max_scale: float = 1.0
    name: str = "feature_noise"

    def param_at(self, magnitude: float) -> float:
        return magnitude * self.max_scale

    def __call__(self, X: Array, rng: np.random.Generator, magnitude: float) -> Result:
        n = X.shape[0]
        if magnitude <= 0:
            return X.copy(), _identity_origin(n)
        sigma = X.std(axis=0, keepdims=True)
        sigma[sigma == 0] = 1.0
        noise = rng.standard_normal(X.shape) * (self.param_at(magnitude) * sigma)
        return X + noise, _identity_origin(n)


@dataclass
class HeavyTailNoise:
    """Additive Student-t (df=3) noise; same scaling as FeatureNoise.

    Heavy tails create occasional large jumps, a different failure mode than
    Gaussian jitter and a useful second point in the noise family.
    """

    max_scale: float = 1.0
    df: float = 3.0
    name: str = "heavy_tail_noise"

    def param_at(self, magnitude: float) -> float:
        return magnitude * self.max_scale

    def __call__(self, X: Array, rng: np.random.Generator, magnitude: float) -> Result:
        n = X.shape[0]
        if magnitude <= 0:
            return X.copy(), _identity_origin(n)
        sigma = X.std(axis=0, keepdims=True)
        sigma[sigma == 0] = 1.0
        t = rng.standard_t(self.df, size=X.shape)
        return X + t * (self.param_at(magnitude) * sigma), _identity_origin(n)


@dataclass
class Subsample:
    """Keep a random fraction of points (the classic stability perturbation).

    fraction kept = 1 - magnitude * max_drop.
    """

    max_drop: float = 0.5
    name: str = "subsample"

    def param_at(self, magnitude: float) -> float:
        return 1.0 - magnitude * self.max_drop  # fraction kept

    def __call__(self, X: Array, rng: np.random.Generator, magnitude: float) -> Result:
        n = X.shape[0]
        keep = max(2, int(round(self.param_at(magnitude) * n)))
        idx = np.sort(rng.choice(n, size=keep, replace=False))
        return X[idx].copy(), idx.astype(np.int64)


@dataclass
class Outliers:
    """Inject uniform background points inside an expanded bounding box.

    number injected = round(magnitude * max_frac * n). Injected rows get origin -1.
    """

    max_frac: float = 0.3
    expand: float = 1.1
    name: str = "outliers"

    def param_at(self, magnitude: float) -> float:
        return magnitude * self.max_frac

    def __call__(self, X: Array, rng: np.random.Generator, magnitude: float) -> Result:
        n, d = X.shape
        n_inj = int(round(self.param_at(magnitude) * n))
        origin = _identity_origin(n)
        if n_inj <= 0:
            return X.copy(), origin
        lo, hi = X.min(axis=0), X.max(axis=0)
        mid = (lo + hi) / 2.0
        half = (hi - lo) / 2.0 * self.expand
        half[half == 0] = 1.0
        inj = mid + (rng.uniform(-1, 1, size=(n_inj, d)) * half)
        Xp = np.vstack([X, inj])
        origin = np.concatenate([origin, np.full(n_inj, -1, dtype=np.int64)])
        return Xp, origin


@dataclass
class FeatureSubset:
    """Drop a random fraction of features (rows unchanged).

    Tests sensitivity to which measurements happen to be available. At least two
    features are always retained.
    """

    max_drop: float = 0.5
    name: str = "feature_subset"

    def param_at(self, magnitude: float) -> float:
        return magnitude * self.max_drop  # fraction of features dropped

    def __call__(self, X: Array, rng: np.random.Generator, magnitude: float) -> Result:
        n, d = X.shape
        keep = max(2, int(round((1.0 - self.param_at(magnitude)) * d)))
        keep = min(keep, d)
        cols = np.sort(rng.choice(d, size=keep, replace=False))
        return X[:, cols].copy(), _identity_origin(n)


@dataclass
class Rescale:
    """Multiply each feature by a random log-uniform factor (rows unchanged).

    Probes scale sensitivity. With a standardising pipeline this is largely
    absorbed, which is itself the finding (standardisation as a cheap robustness
    lever); run the same algorithm with standardize=False to expose the effect.
    """

    max_log: float = np.log(10.0)
    name: str = "rescale"

    def param_at(self, magnitude: float) -> float:
        return magnitude * self.max_log  # half-width of log-uniform scaling

    def __call__(self, X: Array, rng: np.random.Generator, magnitude: float) -> Result:
        n, d = X.shape
        if magnitude <= 0:
            return X.copy(), _identity_origin(n)
        a = self.param_at(magnitude)
        factors = np.exp(rng.uniform(-a, a, size=(1, d)))
        return X * factors, _identity_origin(n)


@dataclass
class AdversarialBoundary:
    """Heuristic worst-case insertion: blur cluster boundaries.

    Estimates a rough partition with a quick k-means, then injects points along
    the segments between cluster centroids to erode separation. A cheap stand-in
    for an optimisation-based poisoning attack; ``attack_fn`` can be swapped in
    for the real thing without touching the rest of the pipeline.
    """

    max_frac: float = 0.3
    probe_k: int = 8
    name: str = "adversarial_boundary"

    def param_at(self, magnitude: float) -> float:
        return magnitude * self.max_frac

    def __call__(self, X: Array, rng: np.random.Generator, magnitude: float) -> Result:
        from sklearn.cluster import KMeans

        n, d = X.shape
        n_inj = int(round(self.param_at(magnitude) * n))
        origin = _identity_origin(n)
        if n_inj <= 0:
            return X.copy(), origin
        k = int(min(self.probe_k, max(2, n // 5)))
        try:
            km = KMeans(n_clusters=k, n_init=3, random_state=0).fit(X)
            C = km.cluster_centers_
        except Exception:
            return X.copy(), origin
        # sample random centroid pairs and place points on the connecting segment
        i = rng.integers(0, k, size=n_inj)
        j = rng.integers(0, k, size=n_inj)
        t = rng.uniform(0.3, 0.7, size=(n_inj, 1))
        inj = C[i] * t + C[j] * (1 - t)
        inj = inj + rng.standard_normal((n_inj, d)) * (X.std(axis=0) * 0.02)
        Xp = np.vstack([X, inj])
        origin = np.concatenate([origin, np.full(n_inj, -1, dtype=np.int64)])
        return Xp, origin


# Register default instances. Parameters can be overridden from config via
# build_perturbation below.
for _p in [
    FeatureNoise(),
    HeavyTailNoise(),
    Subsample(),
    Outliers(),
    FeatureSubset(),
    Rescale(),
    AdversarialBoundary(),
]:
    PERTURBATIONS.register(_p.name, _p)


_CLASSES = {
    "feature_noise": FeatureNoise,
    "heavy_tail_noise": HeavyTailNoise,
    "subsample": Subsample,
    "outliers": Outliers,
    "feature_subset": FeatureSubset,
    "rescale": Rescale,
    "adversarial_boundary": AdversarialBoundary,
}


def build_perturbation(name: str, params: dict | None = None):
    """Instantiate a perturbation, optionally overriding its parameters."""
    if params:
        return _CLASSES[name](**params)
    return PERTURBATIONS.get(name)
