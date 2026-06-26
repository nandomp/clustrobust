"""Datasets: a controlled synthetic suite plus real benchmarks.

Two sources:

  * Synthetic generators with knobs on separation, density, dimensionality,
    anisotropy and imbalance. These expand to hundreds of configs and, because
    their structure is known, drive the predictability study's meta-features.

  * The Gagolewski clustering benchmark suite (via the ``clustbench`` package),
    a curated collection with reference partitions. ``DEFAULT_REMOTE_CATALOG``
    lists names verified to fetch from the canonical mirror; on a machine where
    you have cloned the data, ``list_clustbench_local`` enumerates the *entire*
    suite (including the large sipu sets and the g2mg/h2mg families).
"""
from __future__ import annotations

import itertools
from dataclasses import dataclass
from typing import List, Optional

import numpy as np

Array = np.ndarray

CLUSTBENCH_URL = "https://github.com/gagolews/clustering-data-v1/raw/v1.1.0"

# Verified to fetch from the mirror (battery -> dataset names).
DEFAULT_REMOTE_CATALOG = {
    "fcps": ["atom", "chainlink", "engytime", "hepta", "lsun", "target", "tetra",
             "twodiamonds", "wingnut"],
    "graves": ["dense", "fuzzyx", "line", "parabolic", "ring", "ring_noisy",
               "ring_outliers", "zigzag", "zigzag_noisy", "zigzag_outliers"],
    "sipu": ["a1", "a2", "a3", "aggregation", "compound", "d31", "flame", "jain",
             "pathbased", "r15", "s1", "s2", "s3", "s4", "spiral", "unbalance"],
    "uci": ["ecoli", "glass", "ionosphere", "sonar", "statlog", "wdbc", "wine",
            "yeast"],
    "wut": ["circles", "cross", "graph", "isolation", "labirynth", "mk1", "mk2",
            "mk3", "mk4", "olympic", "smile", "stripes", "twosplashes", "windows",
            "x1", "x2", "x3", "z1", "z2", "z3", "trajectories", "trapped_lovers"],
    "other": ["iris", "iris5", "square", "hdbscan"],
}


@dataclass
class Dataset:
    name: str
    X: Array
    y: Optional[Array]  # reference partition, or None
    true_k: Optional[int]
    source: str

    @property
    def n(self) -> int:
        return self.X.shape[0]

    @property
    def d(self) -> int:
        return self.X.shape[1]


def _cap(ds: Dataset, max_points: Optional[int], seed: int = 0) -> Dataset:
    """Subsample (stratified by y if present) to at most max_points."""
    if not max_points or ds.n <= max_points:
        return ds
    rng = np.random.default_rng(seed)
    if ds.y is not None:
        idx_parts = []
        for lab in np.unique(ds.y):
            pos = np.where(ds.y == lab)[0]
            take = max(1, int(round(len(pos) * max_points / ds.n)))
            idx_parts.append(rng.choice(pos, size=min(take, len(pos)), replace=False))
        idx = np.sort(np.concatenate(idx_parts))[:max_points]
    else:
        idx = np.sort(rng.choice(ds.n, size=max_points, replace=False))
    return Dataset(ds.name, ds.X[idx], None if ds.y is None else ds.y[idx],
                   ds.true_k, ds.source)


# --- synthetic generators ---------------------------------------------------
def _blobs(n, k, d, sep, seed, imbalance=1.0, aniso=False):
    from sklearn.datasets import make_blobs

    if imbalance > 1.0:
        base = n // k
        sizes = [int(base * (imbalance ** (i / max(1, k - 1)))) for i in range(k)]
        sizes = [max(5, s) for s in sizes]
    else:
        sizes = n
    X, y = make_blobs(n_samples=sizes, n_features=d, centers=None if imbalance > 1 else k,
                      cluster_std=1.0, center_box=(-sep, sep), random_state=seed)
    if aniso:
        rng = np.random.default_rng(seed)
        T = rng.standard_normal((d, d))
        X = X @ T
    return X, y


def synthetic_suite(configs: List[dict]) -> List[Dataset]:
    """Expand a list of grid specs into concrete synthetic datasets.

    Each spec is a dict with a ``kind`` and grids of parameters; the cartesian
    product of the grids becomes individual datasets.
    """
    out: List[Dataset] = []
    for spec in configs:
        kind = spec["kind"]
        grid_keys = [k for k in spec if isinstance(spec[k], list)]
        grids = [spec[k] for k in grid_keys]
        combos = list(itertools.product(*grids)) if grids else [()]
        for combo in combos:
            p = {k: v for k, v in spec.items() if not isinstance(v, list)}
            p.update(dict(zip(grid_keys, combo)))
            seed = int(p.get("seed", 0))
            n = int(p.get("n", 1000))
            d = int(p.get("d", 2))
            if kind == "blobs":
                k = int(p.get("k", 5)); sep = float(p.get("sep", 10.0))
                X, y = _blobs(n, k, d, sep, seed, imbalance=float(p.get("imbalance", 1.0)))
                name = f"syn_blobs_k{k}_d{d}_sep{sep}_s{seed}"
            elif kind == "aniso":
                k = int(p.get("k", 5)); sep = float(p.get("sep", 10.0))
                X, y = _blobs(n, k, d, sep, seed, aniso=True)
                name = f"syn_aniso_k{k}_d{d}_sep{sep}_s{seed}"
            elif kind == "imbalanced":
                k = int(p.get("k", 5)); sep = float(p.get("sep", 10.0))
                imb = float(p.get("imbalance", 8.0))
                X, y = _blobs(n, k, d, sep, seed, imbalance=imb)
                name = f"syn_imb_k{k}_imb{imb}_s{seed}"
            elif kind == "moons":
                from sklearn.datasets import make_moons

                X, y = make_moons(n_samples=n, noise=float(p.get("noise", 0.08)), random_state=seed)
                k = 2; name = f"syn_moons_noise{p.get('noise',0.08)}_s{seed}"
            elif kind == "circles":
                from sklearn.datasets import make_circles

                noise_ = float(p.get("noise", 0.06)); factor_ = float(p.get("factor", 0.5))
                X, y = make_circles(n_samples=n, noise=noise_, factor=factor_, random_state=seed)
                k = 2; name = f"syn_circles_noise{noise_}_f{factor_}_s{seed}"
            elif kind == "highdim_noise":
                k = int(p.get("k", 5)); d_info = int(p.get("d_info", 5))
                d_noise = int(p.get("d_noise", 45)); sep = float(p.get("sep", 8.0))
                Xi, y = _blobs(n, k, d_info, sep, seed)
                rng = np.random.default_rng(seed)
                Xn = rng.standard_normal((Xi.shape[0], d_noise))
                X = np.hstack([Xi, Xn]); name = f"syn_hd_k{k}_info{d_info}_noise{d_noise}_s{seed}"
            else:
                raise ValueError(f"unknown synthetic kind '{kind}'")
            out.append(Dataset(name, np.asarray(X, float), np.asarray(y), int(k), "synthetic"))
    return out


# --- real benchmarks --------------------------------------------------------
def load_clustbench(battery: str, name: str, url: Optional[str] = None,
                    path: Optional[str] = None) -> Dataset:
    import clustbench

    b = clustbench.load_dataset(battery, name, url=None if path else (url or CLUSTBENCH_URL),
                                path=path, preprocess=True)
    # primary labelling = the first reference partition
    y = np.asarray(b.labels[0], dtype=np.int64)
    true_k = int(b.n_clusters[0])
    return Dataset(f"{battery}/{name}", np.asarray(b.data, float), y, true_k, f"clustbench:{battery}")


def list_clustbench_local(data_root: str):
    """Enumerate the full local clustbench suite -> list of (battery, name)."""
    import clustbench

    pairs = []
    for bat in clustbench.get_battery_names(path=data_root):
        for nm in clustbench.get_dataset_names(bat, path=data_root):
            pairs.append((bat, nm))
    return pairs


def load_openml(data_id: int) -> Dataset:
    """Optional extra real tabular data (requires network access to openml.org)."""
    from sklearn.datasets import fetch_openml

    ds = fetch_openml(data_id=data_id, as_frame=False)
    X = np.asarray(ds.data, float)
    y = None
    k = None
    if ds.target is not None:
        _, y = np.unique(ds.target, return_inverse=True)
        k = int(len(np.unique(y)))
    return Dataset(f"openml/{data_id}", X, y, k, "openml")


# --- top-level builder ------------------------------------------------------
def build_datasets(cfg: dict) -> List[Dataset]:
    """Build the dataset list described by a config dict.

    cfg keys:
      synthetic: list of grid specs (see synthetic_suite)
      clustbench: {"use_catalog": bool, "include": {battery: [names]} | "all",
                   "local_path": str | None}
      openml: list of data ids (optional)
      max_points: int | None
    """
    datasets: List[Dataset] = []
    max_points = cfg.get("max_points")

    if cfg.get("synthetic"):
        datasets += synthetic_suite(cfg["synthetic"])

    cb = cfg.get("clustbench")
    if cb:
        local = cb.get("local_path")
        if local:
            pairs = list_clustbench_local(local)
            include = cb.get("include")
            if include and include != "all":
                allow = {(b, n) for b, names in include.items() for n in names}
                pairs = [p for p in pairs if p in allow]
            for bat, nm in pairs:
                try:
                    datasets.append(load_clustbench(bat, nm, path=local))
                except Exception as e:  # noqa: BLE001
                    print(f"[warn] clustbench {bat}/{nm} failed: {e}")
        else:
            catalog = DEFAULT_REMOTE_CATALOG
            include = cb.get("include")
            if include and include != "all":
                catalog = include
            for bat, names in catalog.items():
                for nm in names:
                    try:
                        datasets.append(load_clustbench(bat, nm))
                    except Exception as e:  # noqa: BLE001
                        print(f"[warn] clustbench {bat}/{nm} failed: {e}")

    for did in cfg.get("openml", []) or []:
        try:
            datasets.append(load_openml(int(did)))
        except Exception as e:  # noqa: BLE001
            print(f"[warn] openml {did} failed: {e}")

    # Defensive: guarantee unique names so a naming gap can never silently
    # overwrite/skip a shard or duplicate a meta-feature row.
    seen: dict = {}
    for ds in datasets:
        if ds.name in seen:
            seen[ds.name] += 1
            ds.name = f"{ds.name}#{seen[ds.name]}"
        else:
            seen[ds.name] = 0

    if max_points:
        datasets = [_cap(d, max_points) for d in datasets]
    return datasets
