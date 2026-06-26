"""The experiment runner.

The unit of parallel, resumable work is one (dataset, algorithm) shard. Inside a
shard we compute the reference clustering once, measure the algorithm's intrinsic
run-to-run instability, then sweep every perturbation x magnitude x replicate.
Each shard writes its own parquet, so a huge run is interruptible and resumes by
skipping shards already on disk. Failures and timeouts are recorded as rows with
NaN metrics rather than killing the run.
"""
from __future__ import annotations

import hashlib
import signal
import time
from contextlib import contextmanager
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np
import pandas as pd
from joblib import Parallel, delayed

from . import metafeatures as mf
from .algorithms import ALGORITHMS
from .datasets import Dataset, build_datasets
from .metrics import agreement
from .perturbations import PERTURBATIONS, build_perturbation


@contextmanager
def time_limit(seconds: Optional[float]):
    if not seconds or not hasattr(signal, "SIGALRM"):
        yield
        return

    def _handler(signum, frame):
        raise TimeoutError(f"exceeded {seconds}s")

    old = signal.signal(signal.SIGALRM, _handler)
    signal.setitimer(signal.ITIMER_REAL, seconds)
    try:
        yield
    finally:
        signal.setitimer(signal.ITIMER_REAL, 0)
        signal.signal(signal.SIGALRM, old)


def _seed(*parts) -> int:
    h = hashlib.sha256("::".join(map(str, parts)).encode()).hexdigest()
    return int(h[:8], 16)


def _safe(name: str) -> str:
    return name.replace("/", "__").replace(":", "_").replace(" ", "_")


@dataclass
class RunConfig:
    name: str = "run"
    out_dir: str = "results"
    algorithms: List[str] = field(default_factory=lambda: ["all"])
    perturbations: List[dict] = field(default_factory=list)
    magnitudes: List[float] = field(default_factory=lambda: [0.0, 0.25, 0.5, 0.75, 1.0])
    replicates: int = 5
    intrinsic_reps: int = 5
    ref_seed: int = 0
    vary_seed: bool = False
    fallback_k: int = 8
    timeout_s: Optional[float] = 120.0
    n_jobs: int = 4
    resume: bool = True

    @classmethod
    def from_dict(cls, d: dict) -> "RunConfig":
        known = {f for f in cls.__dataclass_fields__}
        return cls(**{k: v for k, v in d.items() if k in known})


def _label_runs(algo, X, k, seeds):
    out = []
    for s in seeds:
        with time_limit(None):  # individual calls timed by caller
            out.append(algo.run(X, k, s))
    return out


def run_shard(ds: Dataset, algo_name: str, cfg: RunConfig,
              perturbations: List, magnitudes: List[float]) -> pd.DataFrame:
    algo = ALGORITHMS.get(algo_name)
    if algo.max_n and ds.n > algo.max_n:
        return pd.DataFrame()  # too large for this algorithm; skip
    k = ds.true_k if (ds.true_k is not None) else cfg.fallback_k
    base = {"dataset": ds.name, "source": ds.source, "n": ds.n, "d": ds.d,
            "true_k": ds.true_k, "algorithm": algo_name}
    rows: List[Dict] = []

    # reference clustering (cached for the whole shard)
    t0 = time.time()
    try:
        with time_limit(cfg.timeout_s):
            ref = algo.run(ds.X, k, cfg.ref_seed)
        ref_status, ref_err = "ok", ""
    except Exception as e:  # noqa: BLE001
        ref, ref_status, ref_err = None, type(e).__name__, str(e)[:160]
    ref_time = time.time() - t0
    if ref is None:
        rows.append({**base, "perturbation": "__reference__", "magnitude": 0.0,
                     "replicate": -1, "ami": np.nan, "ari": np.nan, "status": ref_status,
                     "error": ref_err, "runtime_s": ref_time})
        return pd.DataFrame(rows)

    n_idx = np.arange(ds.n, dtype=np.int64)

    # intrinsic instability baseline
    if algo.stochastic and cfg.intrinsic_reps >= 2:
        seeds = list(range(cfg.intrinsic_reps))
        runs = []
        for s in seeds:
            try:
                with time_limit(cfg.timeout_s):
                    runs.append(algo.run(ds.X, k, s))
            except Exception:
                runs.append(None)
        good = [(s, r) for s, r in zip(seeds, runs) if r is not None]
        for i in range(len(good)):
            for j in range(i + 1, len(good)):
                a = agreement(good[i][1], good[j][1], n_idx)
                rows.append({**base, "perturbation": "__intrinsic__", "magnitude": 0.0,
                             "replicate": i * 100 + j, "param": np.nan,
                             "status": "ok", "error": "", "runtime_s": np.nan, **a})
    else:
        rows.append({**base, "perturbation": "__intrinsic__", "magnitude": 0.0,
                     "replicate": 0, "param": np.nan, "ami": 1.0, "ari": 1.0,
                     "k_ref": int(len(set(ref.tolist()) - {-1})), "status": "ok",
                     "error": "", "runtime_s": np.nan})

    # perturbation sweep
    for pert in perturbations:
        pname = pert.name
        for mag in magnitudes:
            for rep in range(cfg.replicates):
                seed = _seed(ds.name, algo_name, pname, mag, rep)
                rng = np.random.default_rng(seed)
                run_seed = (cfg.ref_seed if not cfg.vary_seed else rep)
                t1 = time.time()
                try:
                    Xp, origin = pert(ds.X, rng, float(mag))
                    with time_limit(cfg.timeout_s):
                        lab = algo.run(Xp, k, run_seed)
                    a = agreement(ref, lab, origin)
                    status, err = "ok", ""
                except Exception as e:  # noqa: BLE001
                    a = {"ami": np.nan, "ari": np.nan}
                    status, err = type(e).__name__, str(e)[:160]
                rows.append({**base, "perturbation": pname, "magnitude": float(mag),
                             "replicate": rep, "param": float(pert.param_at(float(mag))),
                             "status": status, "error": err,
                             "runtime_s": time.time() - t1, **a})
    return pd.DataFrame(rows)


def _run_one(ds: Dataset, an: str, path: Path, cfg: "RunConfig",
             perts: list, magnitudes: list) -> Path:
    """Top-level worker (picklable under Windows spawn) for one shard."""
    df = run_shard(ds, an, cfg, perts, magnitudes)
    if len(df):
        tmp = Path(str(path) + ".tmp")
        df.to_parquet(tmp)
        tmp.replace(path)  # atomic: a killed run never leaves a partial shard
    return path


def run(cfg_dict: dict) -> pd.DataFrame:
    cfg = RunConfig.from_dict(cfg_dict)
    out = Path(cfg.out_dir)
    shards_dir = out / "shards"
    shards_dir.mkdir(parents=True, exist_ok=True)

    # build datasets (once, in the main process)
    datasets = build_datasets(cfg_dict.get("datasets", {}))
    print(f"[info] {len(datasets)} datasets")

    # meta-features (once per dataset; skip if already computed)
    mf_path = out / "metafeatures.parquet"
    if not mf_path.exists():
        mf_rows = []
        for ds in datasets:
            try:
                row = {"dataset": ds.name, "source": ds.source}
                row.update(mf.extract(ds.X, ds.y))
                mf_rows.append(row)
            except Exception as e:  # noqa: BLE001
                print(f"[warn] metafeatures {ds.name}: {e}")
        if mf_rows:
            pd.DataFrame(mf_rows).to_parquet(mf_path)

    # build perturbation instances (with optional per-perturbation params)
    perts = [build_perturbation(p["name"], p.get("params")) for p in cfg.perturbations]
    algo_names = ALGORITHMS.resolve(cfg.algorithms)
    print(f"[info] {len(algo_names)} algorithms: {algo_names}")
    print(f"[info] {len(perts)} perturbations x {len(cfg.magnitudes)} magnitudes "
          f"x {cfg.replicates} replicates")

    # shard tasks, skipping any already on disk
    tasks = []
    for ds in datasets:
        for an in algo_names:
            shard_path = shards_dir / f"{_safe(ds.name)}__{an}.parquet"
            if cfg.resume and shard_path.exists():
                continue
            tasks.append((ds, an, shard_path))
    print(f"[info] {len(tasks)} shards to run "
          f"({len(datasets) * len(algo_names) - len(tasks)} already cached)")

    Parallel(n_jobs=cfg.n_jobs, verbose=5)(
        delayed(_run_one)(ds, an, path, cfg, perts, cfg.magnitudes)
        for ds, an, path in tasks
    )

    # assemble everything on disk into one raw table
    frames = [pd.read_parquet(p) for p in sorted(shards_dir.glob("*.parquet"))]
    raw = pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()
    raw.to_parquet(out / "raw.parquet")
    print(f"[done] {len(raw)} result rows -> {out/'raw.parquet'}")
    return raw
