"""Clustering algorithms under a single interface.

Each algorithm is a ``ClusterAlgo`` that knows whether it needs k, whether it is
stochastic (so the intrinsic-instability baseline knows to re-seed it), whether
to standardise first, and an optional size cap for the super-quadratic methods.
``run`` returns an integer label vector where -1 denotes noise (density methods).

Algorithms whose optional dependency is missing simply do not register, so the
core install runs a large classical battery and a fully-provisioned machine adds
k-medoids and deep clustering on top without any code change.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Optional

import numpy as np
from sklearn.preprocessing import StandardScaler

from .registry import Registry

ALGORITHMS = Registry("algorithm")
Array = np.ndarray


@dataclass
class ClusterAlgo:
    name: str
    build: Callable  # (k: Optional[int], seed: int) -> estimator with fit_predict/predict
    needs_k: bool = True
    stochastic: bool = True
    standardize: bool = True
    max_n: Optional[int] = None  # skip (or caller subsamples) above this many points
    predict: str = "fit_predict"  # "fit_predict" or "fit_then_predict" (GMM-style)

    def run(self, X: Array, k: Optional[int], seed: int) -> Array:
        Xs = StandardScaler().fit_transform(X) if self.standardize else X
        est = self.build(k, seed)
        if self.predict == "fit_then_predict":
            est.fit(Xs)
            labels = est.predict(Xs)
        else:
            labels = est.fit_predict(Xs)
        return np.asarray(labels, dtype=np.int64)


def _dbscan_eps(X: Array, min_samples: int, pct: float = 75.0) -> float:
    from sklearn.neighbors import NearestNeighbors

    nn = NearestNeighbors(n_neighbors=min_samples).fit(X)
    d, _ = nn.kneighbors(X)
    return float(np.percentile(d[:, -1], pct))


# --- centroid / model based -------------------------------------------------
def _kmeans(k, seed):
    from sklearn.cluster import KMeans

    return KMeans(n_clusters=k, n_init=10, random_state=seed)


def _minibatch_kmeans(k, seed):
    from sklearn.cluster import MiniBatchKMeans

    return MiniBatchKMeans(n_clusters=k, n_init=5, random_state=seed)


def _gmm(k, seed):
    from sklearn.mixture import GaussianMixture

    return GaussianMixture(n_components=k, covariance_type="full", random_state=seed)


def _gmm_diag(k, seed):
    from sklearn.mixture import GaussianMixture

    return GaussianMixture(n_components=k, covariance_type="diag", random_state=seed)


def _bayesian_gmm(k, seed):
    # selects an effective number of components <= upper bound
    from sklearn.mixture import BayesianGaussianMixture

    upper = max(2, (k or 10) * 2)
    return BayesianGaussianMixture(
        n_components=upper, covariance_type="full",
        weight_concentration_prior_type="dirichlet_process", random_state=seed,
    )


def _birch(k, seed):
    from sklearn.cluster import Birch

    return Birch(n_clusters=k)


# --- hierarchical -----------------------------------------------------------
def _agglo(linkage):
    def build(k, seed):
        from sklearn.cluster import AgglomerativeClustering

        return AgglomerativeClustering(n_clusters=k, linkage=linkage)

    return build


# --- spectral ---------------------------------------------------------------
def _spectral(k, seed):
    from sklearn.cluster import SpectralClustering

    return SpectralClustering(
        n_clusters=k, affinity="nearest_neighbors", assign_labels="kmeans",
        random_state=seed,
    )


# --- density / k-free -------------------------------------------------------
class _DBSCAN:
    def __init__(self, min_samples=5, pct=75.0):
        self.min_samples = min_samples
        self.pct = pct

    def fit_predict(self, X):
        from sklearn.cluster import DBSCAN

        eps = _dbscan_eps(X, self.min_samples, self.pct)
        eps = eps if eps > 0 else 0.5
        return DBSCAN(eps=eps, min_samples=self.min_samples).fit_predict(X)


def _dbscan(k, seed):
    return _DBSCAN()


def _hdbscan(k, seed):
    from sklearn.cluster import HDBSCAN

    return HDBSCAN(min_cluster_size=10)


def _optics(k, seed):
    from sklearn.cluster import OPTICS

    return OPTICS(min_samples=5)


def _affinity_propagation(k, seed):
    from sklearn.cluster import AffinityPropagation

    return AffinityPropagation(random_state=seed)


class _MeanShift:
    def fit_predict(self, X):
        from sklearn.cluster import MeanShift, estimate_bandwidth

        bw = estimate_bandwidth(X, quantile=0.2, n_samples=min(500, len(X)))
        bw = bw if bw and bw > 0 else None
        return MeanShift(bandwidth=bw, bin_seeding=True).fit_predict(X)


def _meanshift(k, seed):
    return _MeanShift()


# --- registration -----------------------------------------------------------
_SPECS = [
    ClusterAlgo("kmeans", _kmeans, needs_k=True, stochastic=True),
    ClusterAlgo("minibatch_kmeans", _minibatch_kmeans, needs_k=True, stochastic=True),
    ClusterAlgo("gmm_full", _gmm, needs_k=True, stochastic=True, predict="fit_then_predict"),
    ClusterAlgo("gmm_diag", _gmm_diag, needs_k=True, stochastic=True, predict="fit_then_predict"),
    ClusterAlgo("bayesian_gmm", _bayesian_gmm, needs_k=True, stochastic=True, predict="fit_then_predict"),
    ClusterAlgo("birch", _birch, needs_k=True, stochastic=False),
    ClusterAlgo("agglo_ward", _agglo("ward"), needs_k=True, stochastic=False, max_n=20000),
    ClusterAlgo("agglo_average", _agglo("average"), needs_k=True, stochastic=False, max_n=20000),
    ClusterAlgo("agglo_complete", _agglo("complete"), needs_k=True, stochastic=False, max_n=20000),
    ClusterAlgo("agglo_single", _agglo("single"), needs_k=True, stochastic=False, max_n=20000),
    ClusterAlgo("spectral", _spectral, needs_k=True, stochastic=True, max_n=10000),
    ClusterAlgo("dbscan", _dbscan, needs_k=False, stochastic=False, max_n=50000),
    ClusterAlgo("hdbscan", _hdbscan, needs_k=False, stochastic=False, max_n=50000),
    ClusterAlgo("optics", _optics, needs_k=False, stochastic=False, max_n=20000),
    ClusterAlgo("affinity_propagation", _affinity_propagation, needs_k=False, stochastic=False, max_n=5000),
    ClusterAlgo("meanshift", _meanshift, needs_k=False, stochastic=False, max_n=5000),
]

for _a in _SPECS:
    ALGORITHMS.register(_a.name, _a)


# Optional: k-medoids (scikit-learn-extra). Registers only if importable.
try:  # pragma: no cover
    import sklearn_extra.cluster  # noqa: F401

    def _kmedoids(k, seed):
        from sklearn_extra.cluster import KMedoids

        return KMedoids(n_clusters=k, random_state=seed)

    ALGORITHMS.register(
        "kmedoids", ClusterAlgo("kmedoids", _kmedoids, needs_k=True, stochastic=True, max_n=20000)
    )
except Exception:
    pass


# Optional: deep clustering (torch). Registered by clustrobust.deep if available.
try:  # pragma: no cover
    from . import deep as _deep  # noqa: F401

    _deep.register(ALGORITHMS, ClusterAlgo)
except Exception:
    pass
