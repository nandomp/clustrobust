<div align="center">

# clustrobust

### Characterising, Predicting, and Improving the Robustness of Clustering Algorithms

**Clustering robustness is a label-free, geometric property of a dataset, and it can be predicted before any clustering is run.**

[![Python](https://img.shields.io/badge/python-3.10%2B-blue.svg)](https://www.python.org/)
[![License: MIT](https://img.shields.io/badge/license-MIT-green.svg)](LICENSE)
[![Paper](https://img.shields.io/badge/paper-TKDD%20(manuscript)-b56576.svg)](paper/clustrobust_TKDD.pdf)
[![Measurements](https://img.shields.io/badge/measurements-840%2C303-355070.svg)](#whats-in-this-repository)
[![Datasets](https://img.shields.io/badge/datasets-219-6d597a.svg)](#the-benchmark)

<img src="figures/png/fig_curve_schematic.png" width="760" alt="How robustness is measured: cluster the data, cluster a perturbed copy, measure agreement, sweep the magnitude, take the area under the curve."/>

</div>

---

`clustrobust` is the benchmark, measurement harness, and trained predictor behind the paper
*Characterising, Predicting, and Improving the Robustness of Clustering Algorithms*. It treats the
**robustness** of a clustering algorithm as a property in its own right: cluster a dataset, cluster a
slightly perturbed copy, measure how closely the two groupings agree, sweep the perturbation from mild to
severe, and take the area under the resulting agreement curve. No ground-truth labels are ever used, because
in clustering there are none; the only reference that always exists is the algorithm's agreement with itself.

With this one measure we run a large controlled study, **12 algorithms × 7 perturbations × 219 datasets, more
than 840,000 measurements**, and show four things:

| | Finding | Headline number |
|---|---|---|
| **1. Characterise** | Robustness has a legible structure that matches clustering theory | single linkage collapses under contamination (𝓡 = 0.10); *k*-means barely moves (0.91) |
| **2. Predict** | Robustness can be forecast from cheap, label-free descriptors *before clustering* | 𝑅² ≈ **0.88** on unseen datasets, **0.70** on unseen dataset families |
| **3. Transfer** | Robustness to one perturbation largely predicts the others, but not entirely | one component explains 59% of the variance; three are needed for 84% |
| **4. Improve** | The right intervention rescues a fragile method on the perturbation it fails under | outlier removal lifts single linkage from 0.22 to 0.51 under contamination |

> The full paper is in [`paper/clustrobust_TKDD.pdf`](paper/clustrobust_TKDD.pdf).

---

## Table of contents

- [The idea in one minute](#the-idea-in-one-minute)
- [Results at a glance](#results-at-a-glance)
- [Install](#install)
- [Quick start](#quick-start)
- [Reproducing the paper](#reproducing-the-paper)
- [What's in this repository](#whats-in-this-repository)
- [The benchmark](#the-benchmark)
- [Data dictionary](#data-dictionary)
- [Extending it](#extending-it)
- [Why it works (the theory in brief)](#why-it-works-the-theory-in-brief)
- [Citation](#citation)
- [License and acknowledgements](#license-and-acknowledgements)

---

## The idea in one minute

A clustering you cannot trust to reappear under a trivial change to the input, one more record, a redundant
feature removed, the same measurements on a slightly different scale, was never describing the data so much as
one accidental sample of it. We make that intuition measurable.

For each `(dataset, algorithm)` pair the harness computes a reference clustering once, then for every
perturbation it sweeps the magnitude from 0 (identity) to 1 (severe) and records the agreement
(adjusted mutual information, also adjusted Rand) between the reference partition and the partition on the
perturbed data. The **area under that agreement curve is the robustness score 𝓡**, comparable across
algorithms, datasets, and perturbations. Points that are added (outliers) or removed (sub-sampling) are
tracked by an `origin` map so the comparison stays well defined under point-set changes.

Crucially, the harness also re-seeds each stochastic algorithm on *identical* data to measure its
**intrinsic** run-to-run wobble (mean self-agreement 0.97 across the battery), so the instability we report is
genuine sensitivity to the data and not optimiser noise or a badly chosen *k*.

---

## Results at a glance

All tables below are generated from the released battery and live in [`results/`](results/).

### The robustness atlas — who withstands what

<img src="figures/png/fig1_atlas.png" width="760" alt="Robustness atlas: algorithms by perturbations, warmer is more robust."/>

The map reads like clustering theory rendered as a heatmap: single linkage all but disintegrates under
contamination, density methods (DBSCAN, HDBSCAN) are the mirror image (fragile to noise, tough under
outliers), and centroid methods led by *k*-means are the most robust across the board.
Full table: [`results/atlas_algorithm_by_perturbation.csv`](results/atlas_algorithm_by_perturbation.csv).

| Algorithm | Overall 𝓡 | Outliers | Heavy-tail noise |
|---|:--:|:--:|:--:|
| *k*-means | **0.841** | 0.909 | 0.604 |
| GMM (diag) | 0.816 | 0.870 | 0.563 |
| Spectral | 0.798 | 0.864 | 0.565 |
| BIRCH | 0.757 | 0.770 | 0.507 |
| HDBSCAN | 0.713 | 0.890 | 0.349 |
| DBSCAN | 0.664 | 0.808 | 0.253 |
| Single linkage | **0.492** | **0.100** | 0.132 |

### Predictability — the central result

<img src="figures/png/fig6_prediction.png" width="760" alt="Predicted versus true robustness, in and out of distribution."/>

A gradient-boosted model trained **only on label-free meta-features** (separation, silhouette and margin
distributions, the spectral eigengap, density and intrinsic-dimension descriptors) forecasts robustness for an
algorithm–dataset pair it has never seen, and degrades only gracefully on entirely new families of dataset.
Source: [`results/predictor_performance.csv`](results/predictor_performance.csv).

| Target | Split | 𝑅² | Spearman ρ | MAE |
|---|---|:--:|:--:|:--:|
| Per-algorithm robustness | In-distribution (held-out datasets) | **0.875** | 0.948 | 0.035 |
| Per-algorithm robustness | Out-of-distribution (held-out *families*) | **0.702** | 0.874 | 0.068 |
| Dataset fragility | In-distribution | 0.943 | 0.975 | 0.018 |
| Dataset fragility | Out-of-distribution | 0.736 | 0.925 | 0.047 |

### Improvability — no free lunch, so target it

<img src="figures/png/fig10_intervention_targeting.png" width="760" alt="Intervention gains by perturbation for the two fragile methods."/>

Averaged over all perturbations no intervention helps; the effect is entirely in the targeting. Outlier removal
more than doubles single linkage's robustness **under contamination** (+0.29) at almost no cost in fidelity,
because it deletes exactly the bridging points that cause the chaining collapse, yet the same move *hurts* the
same method under sub-sampling. This is precisely why the predictor matters: apply the targeted intervention
only where fragility is flagged.

---

## Install

```bash
git clone https://github.com/nandomp/clustrobust.git
cd clustrobust
pip install -r requirements.txt          # core: numpy, scipy, scikit-learn, pandas, pyarrow, matplotlib, pyyaml

# optional extras
pip install scikit-learn-extra           # adds k-medoids to the battery
pip install torch                        # adds the lightweight deep-clustering reference (ae_kmeans, dec_lite)
```

The core install runs the full **classical** battery untouched; optional algorithms simply do not register if
their dependency is absent. Python 3.10+ recommended.

---

## Quick start

```bash
# 1) a fast end-to-end smoke run (~80s) that validates everything
python scripts/run.py --config config/smoke.yaml
python scripts/aggregate.py --results results_smoke      # leaderboards, curves, decomposition

# 2) inspect the released full-battery results without re-running anything
python - <<'PY'
import pandas as pd
b = pd.read_parquet("data/battery.parquet")          # 840,303 rows
print(b.shape, "rows")
print(b[["dataset","algorithm","perturbation","magnitude","ami","ari"]].head())
PY
```

Outputs of a run land in the results directory: `raw.parquet` (one row per
`dataset × algorithm × perturbation × magnitude × replicate`), `metafeatures.parquet`, `scalars.csv`,
`leaderboard_*.csv`, `decomposition.csv`, `intrinsic.csv`, and `figures/curve_<perturbation>.png`.

---

## Reproducing the paper

The whole paper runs off this one codebase. Experiments 1–3 read the battery; Experiment 4 has its own run.

```bash
# Experiment 1 — Characterisation (atlas, difficulty, intrinsic/perturbation decomposition)
python scripts/run.py       --config config/full.yaml          # the full battery (heavy, fully resumable)
python scripts/aggregate.py --results results_full

# Experiment 2 — Predictability (the centrepiece): forecast robustness from label-free meta-features
python scripts/predict.py   --results results_full --target auc_per_algo     --no-probes   # headline
python scripts/predict.py   --results results_full --target dataset_fragility --no-probes

# Experiment 3 — Transferability: cross-perturbation correlation + dimensionality (inside the figure script)
python scripts/figures.py   --results results_full

# Experiment 4 — Improvability (interventions): robustness-vs-fidelity trade-off
python scripts/run_interventions.py --config config/interventions_full.yaml
python scripts/figures.py   --results results_full --interv-results results_interv_full
```

**Note on the predictor.** The headline forecast uses the **six informative perturbations** (the degenerate
`rescale`, on which every method is near-perfectly robust, carries no signal) and holds out **nine
near-duplicate synthetic datasets** to avoid train/test leakage under grouped cross-validation, leaving 210
datasets. The `--no-probes` result is the headline; the optional landmark probes are reported separately.

The figure script writes title-free PDFs (captions live in the LaTeX `\caption{}`); the rendered versions used
in the paper are in [`figures/`](figures/).

> The released `data/battery.parquet` reproduces the atlas, the predictor, the transferability analysis, and
> the selection results end to end without re-running the (heavy) battery. `data/interventions.parquet` does
> the same for Experiment 4.

---

## What's in this repository

```
clustrobust/
├── clustrobust/                 the package
│   ├── registry.py              name-based registries (add an algorithm or perturbation with a decorator)
│   ├── perturbations.py         the 7 perturbations + origin maps for point-set changes
│   ├── algorithms.py            classical algorithms under one interface (+ optional k-medoids/deep)
│   ├── deep.py                  optional torch deep-clustering reference (ae_kmeans, dec_lite)
│   ├── metrics.py               label alignment + AMI/ARI + Δk
│   ├── metafeatures.py          strictly label-free dataset descriptors
│   ├── robustness.py            curves, AUC, breakdown point, intrinsic decomposition, leaderboards
│   ├── predict.py               Experiment 2: build targets, train, grouped/leave-family-out evaluation
│   ├── interventions.py         Experiment 4: PCA, outlier removal, consensus, trimmed k-means
│   └── runner.py                parallel, checkpointed, resumable experiment loop
├── scripts/                     run, aggregate, predict, run_interventions, figures, analyze, findings, …
├── config/                      smoke · medium · full (paper scale) · interventions{,_full}
├── data/
│   ├── battery.parquet          the full battery: 840,303 measurements, 219 datasets, 12 algorithms
│   ├── metafeatures.parquet     reconciled label-free meta-features for the 219 datasets
│   └── interventions.parquet    Experiment 4 raw results (16 datasets × 5 base methods × 7 perturbations)
├── results/                     browsable aggregated tables (CSV) regenerated from the battery
├── figures/                     the 12 paper figures (PDF) + PNG previews used in this README
├── paper/clustrobust_TKDD.pdf   the manuscript
└── tests/test_core.py           correctness checks
```

The two things that scale, **algorithms** and **datasets**, are both registries: adding either is a decorator
plus a line of YAML, never a change to the runner. The runner is fully resumable, every `(dataset, algorithm)`
shard writes its own parquet and is skipped on restart, so a run can be interrupted and continued, or fanned
out across a cluster by running disjoint dataset slices into the same output directory.

---

## The benchmark

**12 algorithms** in the main battery, all under one interface, each declaring whether it needs *k*, whether it
is stochastic (so the intrinsic baseline re-seeds it), and whether to standardise first:

> *k*-means · MiniBatch *k*-means · GMM (full) · GMM (diag) · Bayesian GMM · BIRCH ·
> Agglomerative (Ward / average / complete / single linkage) · Spectral · DBSCAN · HDBSCAN
>
> <sub>`k-medoids` registers with `scikit-learn-extra`; `ae_kmeans` and `dec_lite` register with `torch`; the
> registry also ships OPTICS, affinity propagation, and mean shift.</sub>

**7 perturbations**, benign by design (modelling the ordinary shifts a deployed pipeline meets, not an
optimised attack):

| Perturbation | What it does |
|---|---|
| `feature_noise` | per-feature scaled Gaussian noise |
| `heavy_tail_noise` | Student-*t* noise (heavy tails) |
| `subsample` | drop a fraction of points |
| `outliers` | inject uniform background points (contamination) |
| `feature_subset` | drop a fraction of features |
| `rescale` | per-feature log-uniform rescaling |
| `adversarial_boundary` | blur points near cluster boundaries (a hook for a real poisoning attack) |

**219 datasets** = **150 synthetic** (blobs over separation / *k* / dimensionality / imbalance grids,
anisotropic, varied density, moons, circles, and high-dimensional informative-plus-noise mixtures, whose known
structure drives the meta-features) **+ 69 real benchmarks** from the
[Gagolewski clustering-benchmarks](https://github.com/gagolews/clustering-benchmarks) suite
(`fcps`, `graves`, `sipu`, `uci`, `wut`, and others), each with a reference partition.

<div align="center"><img src="figures/png/fig2_difficulty.png" width="620" alt="Per-perturbation difficulty across the dataset collection."/></div>

To use the **entire** Gagolewski suite rather than the verified 69-dataset remote catalogue, clone the data
once and point `clustbench.local_path` at it in `config/full.yaml`:

```bash
git clone https://github.com/gagolews/clustering-data-v1
# config/full.yaml:  clustbench: { local_path: /path/to/clustering-data-v1, include: all }
```

---

## Data dictionary

`data/battery.parquet` — one row per `dataset × algorithm × perturbation × magnitude × replicate`:

| Column | Meaning |
|---|---|
| `dataset`, `source`, `n`, `d`, `true_k` | dataset id, origin (synthetic/benchmark battery), size, dimensionality, reference *k* |
| `algorithm`, `perturbation`, `magnitude`, `replicate` | the cell of the design |
| `ami`, `ari` | agreement (adjusted mutual information / adjusted Rand) between the reference and perturbed partitions |
| `k_ref` | number of clusters recovered |
| `status`, `error` | run bookkeeping |

`data/metafeatures.parquet` — the strictly label-free descriptors per dataset (basic geometry; separation /
validity / eigengap; and two cheap stability probes). Every non-excluded feature comes from the data or a
cheap reference clustering of it, never from the reference partition.

`data/interventions.parquet` — Experiment 4 raw results, with `fidelity_ami` (agreement of the intervention's
clustering of the *clean* data with the ground-truth reference partition) alongside the self-consistency
columns; magnitudes on a coarser 4-level grid.

`results/*.csv` — aggregated, human-readable tables: the atlas, the algorithm ranking (AMI and ARI), per-dataset
difficulty, the predictor scores, the cross-perturbation correlation matrix, and the selection winner
distribution.

---

## Extending it

```python
from clustrobust.registry import register_algorithm, register_perturbation

@register_algorithm("my_method", needs_k=True, stochastic=True, standardize=True)
def my_method(X, k, seed):
    ...                     # return an integer label per row
    return labels

@register_perturbation("my_shift")
def my_shift(X, magnitude, rng):
    ...                     # return (X_perturbed, origin) where origin maps perturbed rows to originals
    return X2, origin
```

Add the name to a YAML config and it joins the battery, leaderboards, atlas, and predictor automatically.
`adversarial_boundary` is deliberately a heuristic with the interface ready for an optimisation-based attack,
and `deep.py` is a working but lightweight reference (AE + *k*-means and a DEC-style refinement) meant as a
starting point for scale.

---

## Why it works (the theory in brief)

Prediction is possible because robustness is governed by **how cleanly separated the clusters are**, exactly
what the cheap descriptors capture. The paper makes this precise per family:

- **Centroid methods** (*k*-means, diagonal mixtures): a margin bound shows the instability rate is controlled
  by the distribution of distances to the Voronoi facets, and re-centring changes it only by a vanishing amount
  for well-populated clusters.
- **Spectral clustering**: a Davis–Kahan argument makes the embedding Lipschitz-stable in the perturbation with
  a constant set by the **eigengap**, which then feeds the centroid bound on the embedded points.
- **Single linkage**: a contamination-breakdown result explains why a handful of bridging points, however large
  the dataset, chains two clusters into one (𝓡 = 0.10 under outliers), while centroid methods need a constant
  *fraction* of the data to break.
- **Interventions** face a structural trade-off: the deletion that removes contamination shrinks the sample that
  sub-sampling robustness depends on, so no single intervention can be uniformly beneficial.

The map read in AMI is essentially unchanged under the adjusted Rand index (per-algorithm rank correlation
0.99), so the measured atlas is the one the Rand-based bounds govern.

---

## Citation

If you use this benchmark, harness, or predictor, please cite:

```bibtex
@article{martinezplumed_clustrobust,
  title   = {Characterising, Predicting, and Improving the Robustness of Clustering Algorithms},
  author  = {Mart{\'i}nez-Plumed, Fernando},
  journal = {ACM Transactions on Knowledge Discovery from Data},
  note    = {Manuscript},
  year    = {2026}
}
```

In keeping with the recommendation to report evaluation results at the instance level rather than as aggregates
(Burnell et al., *Rethink reporting of evaluation results in AI*, Science 380(6641), 2023), the full per-instance
measurements are released here, not only the summary scores.

This is the clustering instalment of a wider programme on the robustness of learning methods under input
perturbation; the supervised-regression counterpart is Martínez-Plumed, Padró-Ferragud, and Ramírez-Quintana,
*Targeted Robustness for Regression via Top-Feature Noise* (ECML PKDD 2026).

---

## License and acknowledgements

Released under the [MIT License](LICENSE).

Real-world datasets come from Marek Gagolewski's
[clustering-benchmarks](https://github.com/gagolews/clustering-benchmarks) suite; please cite it if you use the
benchmark portion. Built with NumPy, SciPy, scikit-learn, pandas, and Matplotlib.
