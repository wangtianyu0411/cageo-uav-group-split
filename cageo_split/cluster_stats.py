"""Cluster-aware statistical inference utilities for grouped UAV benchmarks.

Hardened against empty inputs, non-finite values, high-dimensional confusion matrices
(e.g. shape (G, S, C, C)), axis-consistent per-seed macro-IoU averaging, and
multi-stream reproducibility.
"""
from __future__ import annotations

import itertools
import math
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple
import numpy as np


def _validate_finite_array(arr: Any, name: str, min_len: int = 1) -> np.ndarray:
    a = np.asarray(arr, dtype=np.float64)
    if a.size == 0 or (a.ndim >= 1 and a.shape[0] < min_len):
        raise ValueError(f"{name} must be non-empty with leading length >= {min_len}")
    if not np.all(np.isfinite(a)):
        raise ValueError(f"{name} contains NaN or non-finite values")
    return a


def kish_geff(counts: Sequence[int]) -> float:
    """Image-weighted Kish effective group count G_eff = (sum n_g)^2 / sum n_g^2."""
    arr = _validate_finite_array(counts, "counts", min_len=1)
    if np.any(arr < 0) or float(arr.sum()) <= 0.0:
        raise ValueError("counts must be non-negative with positive sum")
    return float((arr.sum() ** 2) / np.sum(arr ** 2))


def holm_adjust(pvals: Sequence[float]) -> List[float]:
    """Holm-Bonferroni step-down multiplicity adjustment."""
    p = _validate_finite_array(pvals, "pvals", min_len=1)
    if p.ndim != 1 or np.any(p < 0.0) or np.any(p > 1.0):
        raise ValueError("pvals must be a 1D sequence of finite probabilities in [0, 1]")
    order = np.argsort(p)
    m = len(p)
    adj = np.zeros(m, dtype=np.float64)
    running = 0.0
    for rank, idx in enumerate(order):
        val = min(1.0, float(p[idx]) * (m - rank))
        running = max(running, val)
        adj[idx] = running
    return [float(x) for x in adj]


def bootstrap_two_sided_p(draws: np.ndarray) -> float:
    """Empirical two-sided bootstrap tail frequency min(1, 2*(1 + min(n<=0, n>=0))/(B + 1)).

    Interpreted as a finite-sample descriptive tail indicator rather than an exact calibrated
    confirmatory p-value when cluster counts are small (e.g., G = 7-8). Rejects empty or
    non-finite arrays so unestimable statistics cannot appear significant.
    """
    d = _validate_finite_array(draws, "draws", min_len=1)
    if d.ndim != 1:
        raise ValueError("draws must be a 1D array")
    n = len(d)
    return float(min(1.0, 2.0 * (1 + min(int(np.sum(d <= 0.0)), int(np.sum(d >= 0.0)))) / (n + 1)))


def cm_macro_iou_union_pos(
    cm: np.ndarray,
    class_indices: Sequence[int],
    allow_empty: bool = False,
) -> float:
    """Compute positive-union macro IoU over selected classes from a confusion matrix.

    For multi-seed arrays of shape ``(S, C, C)`` (or higher leading replicate axes), first
    averages over classes with positive union *within each replicate* along ``axis=-1``, and
    then computes the equal-weight mean across replicates.

    Distinguishes three empty-class cases explicitly:
      1. Ground-truth pixels > 0, predicted pixels = 0 -> union > 0, IoU = 0.0.
      2. Ground-truth pixels = 0, predicted pixels = 0 -> union = 0, excluded from that replicate's mean.
      3. Any replicate (or all replicates) has union = 0 across all selected classes -> raises
         ValueError by default (or returns np.nan if ``allow_empty=True``) so unestimable draws
         cannot be silently dropped during outer averaging.
    """
    arr = np.asarray(cm, dtype=np.float64)
    if arr.size == 0 or arr.ndim < 2 or arr.shape[-1] != arr.shape[-2]:
        raise ValueError(f"Expected non-empty square trailing confusion matrix, got shape {arr.shape}")
    if not np.all(np.isfinite(arr)) or np.any(arr < 0.0):
        raise ValueError("Confusion matrix must contain finite non-negative counts")
    if len(class_indices) == 0:
        raise ValueError("class_indices must be non-empty")
    c_dim = arr.shape[-1]
    sel = np.asarray(list(class_indices), dtype=int)
    if np.any(sel < 0) or np.any(sel >= c_dim):
        raise ValueError(f"class_indices out of bounds for C={c_dim}: {class_indices}")

    tp = np.diagonal(arr, axis1=-2, axis2=-1)
    union = arr.sum(axis=-1) + arr.sum(axis=-2) - tp
    tp_s = tp[..., sel]
    u_s = union[..., sel]
    valid = u_s > 0.0
    valid_counts = np.sum(valid, axis=-1)
    if np.any(valid_counts == 0):
        if allow_empty:
            return float("nan")
        raise ValueError("All selected classes have zero union in at least one replicate (unestimable macro IoU)")

    ious = np.divide(tp_s, u_s, out=np.zeros_like(tp_s, dtype=np.float64), where=valid)
    per_rep = ious.sum(axis=-1) / valid_counts.astype(np.float64)
    return float(np.mean(per_rep))


def paired_cluster_bootstrap(
    group_stats_a: np.ndarray,
    group_stats_b: np.ndarray,
    metric_fn: Callable[[np.ndarray], float],
    n_boot: int = 5000,
    alpha: float = 0.05,
    n_family: int = 1,
    seed: int = 20260819,
) -> Dict[str, Any]:
    """Paired cluster bootstrap resampling identical group indices for systems A and B."""
    a = _validate_finite_array(group_stats_a, "group_stats_a", min_len=2)
    b = _validate_finite_array(group_stats_b, "group_stats_b", min_len=2)
    if a.shape != b.shape:
        raise ValueError(f"Mismatched shapes in paired bootstrap: {a.shape} vs {b.shape}")
    if n_boot < 1 or n_family < 1 or not (0.0 < alpha < 1.0):
        raise ValueError("Invalid n_boot, n_family, or alpha")

    rng = np.random.default_rng(seed)
    G = a.shape[0]
    pt = float(metric_fn(a) - metric_fn(b))
    if not math.isfinite(pt):
        raise ValueError("Point estimate is non-finite")
    draws = np.empty(n_boot, dtype=np.float64)
    for k in range(n_boot):
        idx = rng.integers(0, G, size=G)
        val = float(metric_fn(a[idx]) - metric_fn(b[idx]))
        if not math.isfinite(val):
            raise ValueError(f"Non-finite bootstrap draw at index {k}")
        draws[k] = val
    q_lo = 100.0 * (alpha / (2.0 * n_family))
    q_hi = 100.0 * (1.0 - alpha / (2.0 * n_family))
    return {
        "point_diff": pt,
        "se": float(np.std(draws, ddof=1)),
        "bonf_ci": [float(np.percentile(draws, q_lo)), float(np.percentile(draws, q_hi))],
        "p_tail": bootstrap_two_sided_p(draws),
        "n_boot": n_boot,
        "n_family": n_family,
    }


def two_sample_cluster_bootstrap(
    val_group_stats: np.ndarray,
    test_group_stats: np.ndarray,
    metric_fn: Callable[[np.ndarray], float],
    n_boot: int = 5000,
    alpha: float = 0.05,
    n_family: int = 1,
    seed_val: int = 20260820,
    seed_test: int = 20260819,
) -> Dict[str, Any]:
    """Two-sample cluster bootstrap resampling validation and test groups independently.

    Uses explicit independent RNG streams (``seed_val``, ``seed_test``) matching the manuscript's
    reproducibility specification.
    """
    va = _validate_finite_array(val_group_stats, "val_group_stats", min_len=2)
    te = _validate_finite_array(test_group_stats, "test_group_stats", min_len=2)
    if va.shape[1:] != te.shape[1:]:
        raise ValueError(f"Mismatched trailing shapes: {va.shape} vs {te.shape}")
    if n_boot < 1 or n_family < 1 or not (0.0 < alpha < 1.0):
        raise ValueError("Invalid n_boot, n_family, or alpha")

    rng_va = np.random.default_rng(seed_val)
    rng_te = np.random.default_rng(seed_test)
    Gv, Gt = va.shape[0], te.shape[0]
    pt = float(metric_fn(va) - metric_fn(te))
    if not math.isfinite(pt):
        raise ValueError("Point estimate is non-finite")
    draws = np.empty(n_boot, dtype=np.float64)
    for k in range(n_boot):
        iv = rng_va.integers(0, Gv, size=Gv)
        it = rng_te.integers(0, Gt, size=Gt)
        val = float(metric_fn(va[iv]) - metric_fn(te[it]))
        if not math.isfinite(val):
            raise ValueError(f"Non-finite two-sample draw at index {k}")
        draws[k] = val
    q_lo = 100.0 * (alpha / (2.0 * n_family))
    q_hi = 100.0 * (1.0 - alpha / (2.0 * n_family))
    return {
        "point_diff": pt,
        "se": float(np.std(draws, ddof=1)),
        "bonf_ci": [float(np.percentile(draws, q_lo)), float(np.percentile(draws, q_hi))],
        "p_tail": bootstrap_two_sided_p(draws),
        "n_boot": n_boot,
        "n_family": n_family,
    }


def exact_pooled_group_swap_test(
    group_stats_a: np.ndarray,
    group_stats_b: np.ndarray,
    metric_fn: Callable[[np.ndarray], float],
) -> Tuple[float, float]:
    """Exhaustive 2^G group-swap randomization test on a pooled cluster metric.

    Supports arbitrary array shapes ``(G, ...)`` (e.g., ``(7, 3, 10, 10)`` confusion matrices)
    by reshaping the swap mask across all trailing axes cleanly. Relies on group independence
    and within-group exchangeability under the null.
    """
    a = _validate_finite_array(group_stats_a, "group_stats_a", min_len=2)
    b = _validate_finite_array(group_stats_b, "group_stats_b", min_len=2)
    if a.shape != b.shape:
        raise ValueError(f"Mismatched shapes in group swap test: {a.shape} vs {b.shape}")
    G = a.shape[0]
    obs = float(metric_fn(a) - metric_fn(b))
    if not math.isfinite(obs):
        raise ValueError("Observed statistic is non-finite")
    reshape_dims = (G,) + (1,) * (a.ndim - 1)
    ge_cnt = 0
    total = 1 << G
    for bits in itertools.product((0, 1), repeat=G):
        mask = np.asarray(bits, dtype=bool).reshape(reshape_dims)
        swapped_a = np.where(mask, b, a)
        swapped_b = np.where(mask, a, b)
        diff = float(metric_fn(swapped_a) - metric_fn(swapped_b))
        if not math.isfinite(diff):
            raise ValueError("Non-finite statistic during permutation")
        if abs(diff) >= abs(obs) - 1e-12:
            ge_cnt += 1
    return obs, float(ge_cnt / total)
