"""Cheap dataset meta-features for the predictability study.

These are computed once per dataset and stored alongside the robustness results
so that, later, a meta-model can be trained to predict an algorithm's robustness
on an unseen dataset *without* running the perturbation battery. They are
deliberately inexpensive relative to the battery they aim to forecast.
"""
from __future__ import annotations

from typing import Dict, Optional

import numpy as np
from sklearn.preprocessing import StandardScaler

Array = np.ndarray


def _hopkins(X: Array, rng: np.random.Generator, m: Optional[int] = None) -> float:
    """Hopkins clusterability statistic (~0.5 random, ->1 highly clusterable)."""
    from sklearn.neighbors import NearestNeighbors

    n, d = X.shape
    m = m or min(max(10, n // 20), 100)
    m = min(m, n - 1)
    nn = NearestNeighbors(n_neighbors=2).fit(X)
    sample_idx = rng.choice(n, size=m, replace=False)
    u_dist, _ = nn.kneighbors(X[sample_idx], n_neighbors=2)
    u = u_dist[:, 1]  # nearest real neighbour (excluding self)
    lo, hi = X.min(0), X.max(0)
    synth = rng.uniform(lo, hi, size=(m, d))
    w_dist, _ = nn.kneighbors(synth, n_neighbors=1)
    w = w_dist[:, 0]
    denom = (u.sum() + w.sum())
    return float(w.sum() / denom) if denom > 0 else 0.5


def _intrinsic_dim_pca(X: Array, var: float = 0.95) -> float:
    from sklearn.decomposition import PCA

    d = X.shape[1]
    if d <= 1:
        return 1.0
    p = PCA(n_components=min(d, X.shape[0] - 1)).fit(X)
    cum = np.cumsum(p.explained_variance_ratio_)
    comps = int(np.searchsorted(cum, var) + 1)
    return comps / d


def _best_silhouette(X: Array, rng: np.random.Generator, ks=(2, 3, 4, 6, 8)) -> float:
    from sklearn.cluster import KMeans
    from sklearn.metrics import silhouette_score

    n = X.shape[0]
    if n > 3000:
        idx = rng.choice(n, 3000, replace=False)
        Xs = X[idx]
    else:
        Xs = X
    best = -1.0
    for k in ks:
        if k >= len(Xs):
            continue
        try:
            lab = KMeans(n_clusters=k, n_init=5, random_state=0).fit_predict(Xs)
            best = max(best, silhouette_score(Xs, lab))
        except Exception:
            continue
    return float(best)


def _density_cv(X: Array) -> float:
    """Coefficient of variation of nearest-neighbour distances (density spread)."""
    from sklearn.neighbors import NearestNeighbors

    k = min(5, X.shape[0] - 1)
    if k < 1:
        return 0.0
    nn = NearestNeighbors(n_neighbors=k + 1).fit(X)
    d, _ = nn.kneighbors(X)
    dk = d[:, -1]
    mu = dk.mean()
    return float(dk.std() / mu) if mu > 0 else 0.0


def extract(X: Array, y: Optional[Array] = None, seed: int = 0,
            level: str = "extended", probes: bool = False) -> Dict[str, float]:
    """Dataset meta-features.

    level="basic"     the original ~10 global scalars.
    level="extended"  adds boundary-margin distribution, partition-quality indices,
                      spectral eigengap, outlier-score distribution and a TwoNN
                      intrinsic-dimension estimate. These describe where mass sits
                      relative to a clustering boundary, which is what robustness
                      actually depends on.
    probes=True       adds two cheap perturbation-probe landmarks (one k-means run
                      under a small noise / subsample perturbation). Strongly
                      predictive, but see the caveat in _probe_features.
    """
    rng = np.random.default_rng(seed)
    Xs = StandardScaler().fit_transform(X)
    n, d = Xs.shape
    feats: Dict[str, float] = {
        "mf_n": float(n),
        "mf_d": float(d),
        "mf_log_n": float(np.log(n)),
        "mf_n_over_d": float(n / d),
        "mf_intrinsic_dim_ratio": _intrinsic_dim_pca(Xs),
        "mf_hopkins": _hopkins(Xs, rng),
        "mf_best_silhouette": _best_silhouette(Xs, rng),
        "mf_density_cv": _density_cv(Xs),
        "mf_mean_abs_corr": float(np.mean(np.abs(np.corrcoef(Xs, rowvar=False) - np.eye(d))))
        if d > 1 else 0.0,
        "mf_mean_skew": float(np.mean(np.abs(_skew(Xs)))),
    }
    if y is not None:
        _, counts = np.unique(y, return_counts=True)
        p = counts / counts.sum()
        feats["mf_true_k"] = float(len(counts))
        feats["mf_imbalance"] = float(counts.max() / counts.min())
        feats["mf_label_entropy"] = float(-(p * np.log(p + 1e-12)).sum())

    if level == "extended":
        k = int(feats.get("mf_true_k", min(8, max(2, n // 50))))
        k = max(2, min(k, n - 1))
        for fn in (_margin_features, _partition_quality, _spectral_features,
                   _outlier_features, _twonn_id):
            try:
                feats.update(fn(Xs, k, rng))
            except Exception:
                pass
        if probes:
            try:
                feats.update(_probe_features(Xs, k, rng))
            except Exception:
                pass
    return feats


def _skew(X: Array) -> Array:
    mu = X.mean(0)
    sd = X.std(0)
    sd[sd == 0] = 1.0
    return (((X - mu) / sd) ** 3).mean(0)


# --------------------------------------------------------------------------- #
# extended features
# --------------------------------------------------------------------------- #
def _base_kmeans(X: Array, k: int, rng):
    from sklearn.cluster import KMeans

    return KMeans(n_clusters=k, n_init=5, random_state=0).fit(X)


def _margin_features(X: Array, k: int, rng) -> Dict[str, float]:
    """Distribution of the assignment margin against a reference k-means partition.

    For each point, margin = (distance to 2nd-nearest centroid) / (nearest). Points
    with margin near 1 sit on a boundary and flip easily under perturbation, so the
    boundary mass (fraction of low-margin points) is a direct robustness proxy.
    """
    from scipy.spatial.distance import cdist
    from sklearn.metrics import silhouette_samples

    km = _base_kmeans(X, k, rng)
    D = np.sort(cdist(X, km.cluster_centers_), axis=1)
    d1 = np.clip(D[:, 0], 1e-9, None)
    margin = D[:, 1] / d1
    out = {
        "mf_margin_mean": float(margin.mean()),
        "mf_margin_p10": float(np.percentile(margin, 10)),
        "mf_margin_low_frac": float(np.mean(margin < 1.25)),
    }
    if X.shape[0] <= 4000:  # silhouette is O(n^2)
        sil = silhouette_samples(X, km.labels_)
        out.update({
            "mf_sil_mean": float(sil.mean()),
            "mf_sil_p10": float(np.percentile(sil, 10)),
            "mf_sil_neg_frac": float(np.mean(sil < 0.0)),
            "mf_sil_low_frac": float(np.mean(sil < 0.1)),
        })
    return out


def _partition_quality(X: Array, k: int, rng) -> Dict[str, float]:
    from sklearn.metrics import calinski_harabasz_score, davies_bouldin_score

    km = _base_kmeans(X, k, rng)
    lab = km.labels_
    _, sizes = np.unique(lab, return_counts=True)
    return {
        "mf_calinski_harabasz": float(np.log1p(calinski_harabasz_score(X, lab))),
        "mf_davies_bouldin": float(davies_bouldin_score(X, lab)),
        "mf_base_size_cv": float(sizes.std() / max(sizes.mean(), 1e-9)),
        "mf_inertia_per_pt": float(km.inertia_ / X.shape[0]),
    }


def _spectral_features(X: Array, k: int, rng) -> Dict[str, float]:
    """Normalised-Laplacian eigengap of the kNN graph.

    A large gap between the k-th and (k+1)-th eigenvalue is the classic spectral
    signature of k well-separated clusters, which clustering-stability theory ties
    directly to stability. Also report the number of connected components.
    """
    from scipy.sparse.csgraph import connected_components, laplacian
    from sklearn.neighbors import kneighbors_graph

    # eigengap is a structural summary; subsample large sets to keep the dense
    # eigendecomposition cheap when recomputing features over the full suite.
    if X.shape[0] > 2500:
        X = X[rng.choice(X.shape[0], 2500, replace=False)]
    n = X.shape[0]
    nn = min(15, n - 1)
    A = kneighbors_graph(X, n_neighbors=nn, mode="connectivity", include_self=False)
    A = 0.5 * (A + A.T)
    ncomp, _ = connected_components(A, directed=False)
    L = laplacian(A, normed=True).toarray()
    ev = np.sort(np.linalg.eigvalsh(L))
    kk = min(k, len(ev) - 2)
    gap = float(ev[kk] - ev[kk - 1]) if kk >= 1 else float("nan")
    return {
        "mf_n_components": float(ncomp),
        "mf_eigengap_k": gap,
        "mf_eigengap_ratio": float(ev[kk] / max(ev[kk - 1], 1e-6)) if kk >= 1 else float("nan"),
        "mf_eig_energy_k": float(ev[:kk].sum() / max(ev.sum(), 1e-9)) if kk >= 1 else float("nan"),
    }


def _outlier_features(X: Array, k: int, rng) -> Dict[str, float]:
    """Local Outlier Factor distribution: how outlier-prone the data are, which
    governs sensitivity to the outlier and heavy-tail perturbations."""
    from sklearn.neighbors import LocalOutlierFactor

    n = X.shape[0]
    lof = LocalOutlierFactor(n_neighbors=min(20, n - 1))
    lof.fit(X)
    s = -lof.negative_outlier_factor_  # ~1 inlier, >1 outlier
    return {
        "mf_lof_mean": float(s.mean()),
        "mf_lof_p90": float(np.percentile(s, 90)),
        "mf_lof_high_frac": float(np.mean(s > 1.5)),
    }


def _twonn_id(X: Array, k: int, rng) -> Dict[str, float]:
    """TwoNN intrinsic-dimension estimate (Facco et al.), complementary to the
    PCA ratio: uses the ratio of 2nd to 1st nearest-neighbour distances."""
    from sklearn.neighbors import NearestNeighbors

    n, d = X.shape
    nn = NearestNeighbors(n_neighbors=3).fit(X)
    dist, _ = nn.kneighbors(X)
    r1 = np.clip(dist[:, 1], 1e-12, None)
    r2 = np.clip(dist[:, 2], 1e-12, None)
    mu = r2 / r1
    mu = mu[mu > 1.0]
    idim = float((len(mu)) / np.sum(np.log(mu))) if len(mu) else float("nan")
    return {"mf_id_twonn": idim, "mf_id_twonn_over_d": idim / d if d else float("nan")}


def _probe_features(X: Array, k: int, rng) -> Dict[str, float]:
    """Cheap perturbation-probe landmarks.

    Run ONE fast k-means on the data and on a single small perturbation, and record
    the agreement. These are direct, inexpensive samples of robustness and tend to
    be the strongest single predictors.

    Caveat for the paper: because a probe is itself a robustness measurement, using
    it to predict k-means's own robustness is partly circular. The honest framing is
    "one cheap probe predicts the FULL profile across all algorithms and
    perturbations"; report probe-based results separately and validate them on
    algorithms other than the probe's (cross-algorithm), so the claim is meta-
    learning (landmarking), not leakage.
    """
    from sklearn.cluster import KMeans
    from sklearn.metrics import adjusted_mutual_info_score

    base = KMeans(n_clusters=k, n_init=3, random_state=0).fit_predict(X)
    sigma = X.std(0, keepdims=True)
    Xn = X + rng.standard_normal(X.shape) * (0.3 * sigma)
    noise_lab = KMeans(n_clusters=k, n_init=3, random_state=0).fit_predict(Xn)
    probe_noise = float(adjusted_mutual_info_score(base, noise_lab))

    n = X.shape[0]
    idx = np.sort(rng.choice(n, size=max(2, int(0.8 * n)), replace=False))
    sub_lab = KMeans(n_clusters=k, n_init=3, random_state=0).fit_predict(X[idx])
    probe_sub = float(adjusted_mutual_info_score(base[idx], sub_lab))
    return {"mf_probe_noise_ami": probe_noise, "mf_probe_subsample_ami": probe_sub}
