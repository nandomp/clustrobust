"""Agreement metrics for two partitions, robust to point-set changes.

The reference clustering is computed on the original X. A perturbation may drop,
add, or keep points, so before scoring we align via the ``origin`` map: keep only
perturbed rows that correspond to an original point, and compare them against the
reference labels of those same original points. Cluster labels are arbitrary, so
agreement uses chance-corrected, permutation-invariant indices (AMI, ARI). AMI is
preferred when the number of clusters varies or classes are imbalanced.
"""
from __future__ import annotations

from typing import Dict

import numpy as np
from sklearn.metrics import adjusted_mutual_info_score, adjusted_rand_score

Array = np.ndarray


def align(ref_labels: Array, pert_labels: Array, origin: Array):
    """Return (ref_sub, pert_sub) over the points present in both clusterings."""
    mask = origin >= 0
    pert_sub = pert_labels[mask]
    ref_sub = ref_labels[origin[mask]]
    return ref_sub, pert_sub


def n_clusters(labels: Array, exclude_noise: bool = True) -> int:
    u = set(np.unique(labels).tolist())
    if exclude_noise:
        u.discard(-1)
    return len(u)


def noise_fraction(labels: Array) -> float:
    if len(labels) == 0:
        return float("nan")
    return float(np.mean(labels == -1))


def agreement(ref_labels: Array, pert_labels: Array, origin: Array) -> Dict[str, float]:
    """Compute AMI/ARI on the aligned subset plus k-change diagnostics.

    delta_k is computed on the full perturbed labelling (so injected points that
    spawn a new cluster count), since a change in the number of recovered groups
    is itself an instability signal with no analogue in classification.
    """
    ref_sub, pert_sub = align(ref_labels, pert_labels, origin)
    k_ref = n_clusters(ref_labels)
    k_pert = n_clusters(pert_labels)
    out = {
        "k_ref": k_ref,
        "k_pert": k_pert,
        "dk_signed": k_pert - k_ref,
        "dk_abs": abs(k_pert - k_ref),
        "noise_frac_ref": noise_fraction(ref_labels),
        "noise_frac_pert": noise_fraction(pert_labels),
        "n_compared": int(len(ref_sub)),
    }
    if len(ref_sub) < 2 or len(np.unique(ref_sub)) < 1:
        out["ami"] = float("nan")
        out["ari"] = float("nan")
        return out
    try:
        out["ami"] = float(adjusted_mutual_info_score(ref_sub, pert_sub))
    except Exception:
        out["ami"] = float("nan")
    try:
        out["ari"] = float(adjusted_rand_score(ref_sub, pert_sub))
    except Exception:
        out["ari"] = float("nan")
    return out


def external_score(true_labels: Array, pred_labels: Array) -> Dict[str, float]:
    """Agreement with ground truth, for datasets that have it.

    Used to validate that *internal* robustness tracks recovery of real structure
    rather than merely reflecting how well-separated the data happen to be.
    """
    try:
        ami = float(adjusted_mutual_info_score(true_labels, pred_labels))
    except Exception:
        ami = float("nan")
    try:
        ari = float(adjusted_rand_score(true_labels, pred_labels))
    except Exception:
        ari = float("nan")
    return {"ext_ami": ami, "ext_ari": ari}
