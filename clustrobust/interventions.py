"""Experiment 4: improvability via interventions.

Each intervention is a way to make a base clustering more robust, and we measure
its cost as the trade-off between robustness gain and fidelity (agreement with the
ground-truth partition on clean data). Interventions are of two kinds:

  * preprocessing applied before the base algorithm  - pca_reduce, outlier_removal
  * meta-algorithms wrapping or replacing the base    - consensus (co-association
    evidence accumulation), trimmed_kmeans (robust k-means)

All interventions standardise once up front, then cluster, so the comparison is
like-for-like with the main battery. The runner sweeps the same perturbations and
records, per (dataset, base, intervention): the robustness curve and a clean-data
fidelity score. Aggregation turns these into the robustness-vs-fidelity frontier
and the per-intervention gains used to ask *when* an intervention is worth it.
"""
from __future__ import annotations

import hashlib
import time
from pathlib import Path
from typing import Callable, Dict, List

import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from sklearn.preprocessing import StandardScaler

from .algorithms import ALGORITHMS
from .datasets import build_datasets
from .metrics import agreement, external_score
from .perturbations import build_perturbation
from .registry import Registry
from .robustness import _auc

INTERVENTIONS = Registry("intervention")
Array = np.ndarray

# centroid-style bases that trimmed k-means can stand in for
_CENTROIDISH = {"kmeans", "minibatch_kmeans", "gmm_full", "gmm_diag", "birch"}


def _cluster_processed(base, X: Array, k: int, seed: int) -> Array:
    """Run a base algorithm on already-standardised/processed X (no re-scaling)."""
    est = base.build(k, seed)
    if base.predict == "fit_then_predict":
        est.fit(X)
        return np.asarray(est.predict(X), dtype=np.int64)
    return np.asarray(est.fit_predict(X), dtype=np.int64)


# --- interventions ----------------------------------------------------------
def _none(base, X, k, seed, **kw):
    return _cluster_processed(base, X, k, seed)


def _pca_reduce(base, X, k, seed, var=0.95, **kw):
    from sklearn.decomposition import PCA

    d = X.shape[1]
    if d <= 2:
        return _cluster_processed(base, X, k, seed)
    comps = min(d, X.shape[0] - 1)
    Xr = PCA(n_components=comps).fit_transform(X)
    cum = np.cumsum(PCA(n_components=comps).fit(X).explained_variance_ratio_)
    keep = int(np.searchsorted(cum, var) + 1)
    return _cluster_processed(base, Xr[:, :max(2, keep)], k, seed)


def _outlier_removal(base, X, k, seed, frac=0.1, **kw):
    """Drop the most outlying fraction (LOF), cluster the rest, reassign by 1-NN."""
    from sklearn.neighbors import LocalOutlierFactor, NearestNeighbors

    n = X.shape[0]
    lof = LocalOutlierFactor(n_neighbors=min(20, n - 1))
    lof.fit(X)
    score = -lof.negative_outlier_factor_
    thr = np.quantile(score, 1.0 - frac)
    inlier = score <= thr
    if inlier.sum() < k + 1:
        return _cluster_processed(base, X, k, seed)
    lab_in = _cluster_processed(base, X[inlier], k, seed)
    labels = np.full(n, -1, dtype=np.int64)
    labels[inlier] = lab_in
    if (~inlier).any():
        nn = NearestNeighbors(n_neighbors=1).fit(X[inlier])
        _, idx = nn.kneighbors(X[~inlier])
        labels[~inlier] = lab_in[idx[:, 0]]
    return labels


def _consensus(base, X, k, seed, n_runs=8, sample=0.8, **kw):
    """Evidence-accumulation consensus (Fred & Jain): co-association then link."""
    from sklearn.cluster import AgglomerativeClustering

    rng = np.random.default_rng(seed)
    n = X.shape[0]
    C = np.zeros((n, n), dtype=np.float32)
    cnt = np.zeros((n, n), dtype=np.float32)
    for b in range(n_runs):
        idx = np.sort(rng.choice(n, max(k + 1, int(sample * n)), replace=False))
        lab = _cluster_processed(base, X[idx], k, b)
        same = (lab[:, None] == lab[None, :]).astype(np.float32)
        C[np.ix_(idx, idx)] += same
        cnt[np.ix_(idx, idx)] += 1.0
    co = C / np.maximum(cnt, 1.0)
    dist = 1.0 - co
    np.fill_diagonal(dist, 0.0)
    return np.asarray(
        AgglomerativeClustering(n_clusters=k, metric="precomputed", linkage="average")
        .fit_predict(dist), dtype=np.int64)


def _trimmed_kmeans(base, X, k, seed, alpha=0.1, iters=40, **kw):
    """Trimmed k-means: each step discards the alpha fraction of farthest points."""
    from scipy.spatial.distance import cdist
    from sklearn.cluster import kmeans_plusplus

    n = X.shape[0]
    centers, _ = kmeans_plusplus(X, n_clusters=k, random_state=seed)
    n_keep = max(k, int((1 - alpha) * n))
    for _ in range(iters):
        D = cdist(X, centers)
        nearest = D.argmin(1)
        dmin = D.min(1)
        keep = np.argsort(dmin)[:n_keep]
        new = centers.copy()
        for c in range(k):
            pts = X[keep][nearest[keep] == c]
            if len(pts):
                new[c] = pts.mean(0)
        if np.allclose(new, centers):
            break
        centers = new
    return cdist(X, centers).argmin(1).astype(np.int64)


_FN: Dict[str, Callable] = {
    "none": _none, "pca_reduce": _pca_reduce, "outlier_removal": _outlier_removal,
    "consensus": _consensus, "trimmed_kmeans": _trimmed_kmeans,
}
for _n in _FN:
    INTERVENTIONS.register(_n, _FN[_n])

# qualitative cost + applicability
_EXPENSIVE = {"consensus"}


def applies(name: str, base_name: str) -> bool:
    if name == "trimmed_kmeans":
        return base_name in _CENTROIDISH
    return True


def apply_intervention(name: str, base, X: Array, k: int, seed: int, params: dict) -> Array:
    Xs = StandardScaler().fit_transform(X)
    return _FN[name](base, Xs, k, seed, **(params.get(name, {}) or {}))


# --- runner -----------------------------------------------------------------
def _seed(*parts) -> int:
    return int(hashlib.sha256("::".join(map(str, parts)).encode()).hexdigest()[:8], 16)


def _safe(s: str) -> str:
    return s.replace("/", "__").replace(":", "_").replace(" ", "_")


def _interv_shard(ds, base_name, interv_name, params, perts, mags, reps, timeout_dummy=None):
    base = ALGORITHMS.get(base_name)
    k = ds.true_k if ds.true_k is not None else params.get("fallback_k", 8)
    rows: List[Dict] = []
    meta = {"dataset": ds.name, "source": ds.source, "n": ds.n, "d": ds.d,
            "base_algorithm": base_name, "intervention": interv_name}
    # reference on clean data + fidelity vs ground truth
    try:
        ref = apply_intervention(interv_name, base, ds.X, k, 0, params)
    except Exception as e:  # noqa: BLE001
        return pd.DataFrame([{**meta, "status": type(e).__name__, "error": str(e)[:140]}])
    fid = external_score(ds.y, ref)["ext_ami"] if ds.y is not None else np.nan
    n_idx = np.arange(ds.n, dtype=np.int64)
    for pert in perts:
        for mag in mags:
            for rep in range(reps):
                rng = np.random.default_rng(_seed(ds.name, base_name, interv_name, pert.name, mag, rep))
                t = time.time()
                try:
                    Xp, origin = pert(ds.X, rng, float(mag))
                    lab = apply_intervention(interv_name, base, Xp, k, 0, params)
                    a = agreement(ref, lab, origin)
                    st, er = "ok", ""
                except Exception as e:  # noqa: BLE001
                    a = {"ami": np.nan, "ari": np.nan}
                    st, er = type(e).__name__, str(e)[:140]
                rows.append({**meta, "perturbation": pert.name, "magnitude": float(mag),
                             "replicate": rep, "fidelity_ami": fid, "status": st,
                             "error": er, "runtime_s": time.time() - t, **a})
    return pd.DataFrame(rows)


def run_interventions(cfg: dict) -> pd.DataFrame:
    out = Path(cfg["out_dir"])
    shards = out / "shards"
    shards.mkdir(parents=True, exist_ok=True)
    datasets = build_datasets(cfg.get("datasets", {}))
    bases = cfg["base_algorithms"]
    intervs = INTERVENTIONS.resolve(cfg["interventions"])
    perts = [build_perturbation(p["name"], p.get("params")) for p in cfg["perturbations"]]
    mags = cfg["magnitudes"]
    reps = cfg.get("replicates", 2)
    params = cfg.get("intervention_params", {})
    params["fallback_k"] = cfg.get("fallback_k", 8)
    n_jobs = cfg.get("n_jobs", 1)
    resume = cfg.get("resume", True)

    tasks = []
    for ds in datasets:
        for b in bases:
            for iv in intervs:
                if not applies(iv, b):
                    continue
                p = shards / f"{_safe(ds.name)}__{b}__{iv}.parquet"
                if resume and p.exists():
                    continue
                tasks.append((ds, b, iv, p))
    print(f"[info] {len(datasets)} datasets x {len(bases)} bases x {len(intervs)} interventions")
    print(f"[info] {len(tasks)} shards to run")

    def _do(ds, b, iv, p):
        df = _interv_shard(ds, b, iv, params, perts, mags, reps)
        if len(df):
            tmp = Path(str(p) + ".tmp")
            df.to_parquet(tmp)
            tmp.replace(p)
        return p

    Parallel(n_jobs=n_jobs, verbose=5)(delayed(_do)(ds, b, iv, p) for ds, b, iv, p in tasks)
    frames = [pd.read_parquet(p) for p in sorted(shards.glob("*.parquet"))]
    raw = pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()
    raw.to_parquet(out / "raw_interv.parquet")
    print(f"[done] {len(raw)} rows -> {out/'raw_interv.parquet'}")
    return raw


# --- aggregation ------------------------------------------------------------
def summarize(raw: pd.DataFrame, metric: str = "ami") -> pd.DataFrame:
    """Per (dataset, base, intervention): robustness (mean AUC over perturbations)
    and clean-data fidelity."""
    rows = []
    keys = ["dataset", "base_algorithm", "intervention"]
    rr = raw[raw.get("perturbation").notna()] if "perturbation" in raw else raw
    for (ds, b, iv), sub in rr.groupby(keys):
        aucs = []
        for _p, s2 in sub.groupby("perturbation"):
            cur = s2.groupby("magnitude")[metric].mean()
            if cur.notna().sum() >= 2:
                aucs.append(_auc(cur.index.to_numpy(float), cur.to_numpy(float)))
        rows.append({"dataset": ds, "base_algorithm": b, "intervention": iv,
                     "robustness": float(np.mean(aucs)) if aucs else np.nan,
                     "fidelity": float(sub["fidelity_ami"].iloc[0])})
    return pd.DataFrame(rows)


def deltas(summary: pd.DataFrame) -> pd.DataFrame:
    """Change in robustness and fidelity vs the 'none' baseline, per (dataset, base)."""
    base = (summary[summary.intervention == "none"]
            .set_index(["dataset", "base_algorithm"])[["robustness", "fidelity"]])
    out = summary[summary.intervention != "none"].copy()
    out["d_robustness"] = out.apply(
        lambda r: r["robustness"] - base.loc[(r["dataset"], r["base_algorithm"]), "robustness"], axis=1)
    out["d_fidelity"] = out.apply(
        lambda r: r["fidelity"] - base.loc[(r["dataset"], r["base_algorithm"]), "fidelity"], axis=1)
    return out
