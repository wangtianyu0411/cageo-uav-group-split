"""Reproduce Tables 3-5 and Supplementary Tables S1, S3, and S5 from bundled non-image measurements.

Uses ONLY bundled non-image metadata in ``data_metadata/``:
  - ``floodnet_group_confusion_matrices.json.gz`` (27 primary runs with ALL validation & test 10x10
    integer CMs + image 6412 + 6 Split A-C [crosswalk S1-S3] runs + P1 per-image 8-class tp/union arrays)
  - ``seadronessee_coco_match_cache.npz`` (18 test + 9 P1 val + 2 FCOS LR runs; sorted scores, group
    indices, 10-bit IoU-threshold TP bitmasks, and 5,000-draw test/val multiplicities)
  - ``seadronessee_eval_summary.json.gz`` (P0 validation mAP scalars and archived per-class APs)
  - ``validation_lr_screening_cache.npz`` (first-seed P1 LR screening pairs for all 6 models: per-group
    integer CMs for FloodNet and ranked COCO match arrays for SeaDronesSee; zero test data)
  - ``seadronessee_shared389_val_cache.npz`` (389 shared P0/P1 validation frames across the 6 P1
    validation videos for all 18 SeaDronesSee runs, plus P0 nearest-same-video training temporal gaps)

Recomputes directly from raw measurements:
  - FloodNet: All 27 Val mIoU8, Test mIoU8/SD, Test Dice8, Desc10, C1/C3 IoUs, image-6412 C1->C2
    confusion, paired P0-P1 and P1-P1' contrasts (bootstrap + exact 128 swaps), fixed-val & exact
    216,216-state (and 5,000-draw MC) two-sample P1 Val-Test CIs (separating unweighted state counts
    from multinomial bootstrap probability mass), 2x2 factorial omit-G25 x masked-C1C3 decomposition
    including explicit omit-G25 validation increments and C1+C3 pixel share, per-image positive-union
    ICC(1) and image-vs-group bootstrap SE ratios, 10-class zero-union audit, U-Net C7/C8 pixel audit,
    supplementary Split A-C (crosswalk S1-S3) runs, and P1 vs. Split C shared-391 validation check.
  - SeaDronesSee: All 18 test mAP50-95/SD/AP50 and 9 P1 validation mAP50-95, BOTH exact 6,435-state
    multinomial cluster-bootstrap distributions (zero Monte Carlo jitter on G=8 test groups), exact
    2,972,970-state (462 x 6,435) two-sample Val-Test CIs, exact 462-state 6-group validation bootstrap
    FCOS LR flip rate, AND 5,000-draw MC checks across all 7 support regimes (complete-5/4, available-5/4,
    excl. seed 1, common-2, plus exact 8-vs-7 swaps), full 6-pair inter-model CIs and Holm p_H, Faster
    R-CNN @0.20 cutoff & 3-pair interaction shifts, and 6-choose-3 validation-subset reversal counts (9/19).

Usage:
    python examples/reproduce_evaluation_stats.py
    python examples/reproduce_evaluation_stats.py --fast   # skip 6,435-state SeaDronesSee bootstrap (~3 s)
"""
from __future__ import annotations

import argparse
import gzip
import itertools
import json
import math
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from cageo_split.cluster_stats import (
    bootstrap_two_sided_p,
    cm_macro_iou_union_pos,
    exact_pooled_group_swap_test,
    holm_adjust,
    paired_cluster_bootstrap,
    two_sample_cluster_bootstrap,
)

SEA_MODELS = ["FasterRCNN_R50_FPN", "FCOS_R50_FPN", "DeformableDETR_R50"]
FLOOD_MODELS = ["DeepLabV3_R50", "UNet_R34", "SegFormer_B1"]
REC_THRS = np.linspace(0.0, 1.0, 101)
BIT_MASKS = (1 << np.arange(10, dtype=np.uint16))[:, None]


def _two_sample_support_diagnostics(
    val_ap5_ex: np.ndarray,
    test_ap5_ex: np.ndarray,
    val_probs: np.ndarray,
    test_probs: np.ndarray,
    val_mc_idx: np.ndarray,
    test_mc_idx: np.ndarray,
) -> Dict[str, Any]:
    """Compare available-class vs. shared-class two-sample differences across exact and MC draws.

    For each paired (val_state, test_state), averages AP across seeds per class (keeping missing
    classes as NaN), then compares available-class mean difference ``A`` against shared-class
    intersection difference ``C`` and counts strict sign reversals ``A * C < 0`` (zeros excluded).
    """
    v_cls = np.mean(val_ap5_ex, axis=1)   # (n_v, C)
    t_cls = np.mean(test_ap5_ex, axis=1)  # (n_t, C)
    v_pres = np.isfinite(v_cls)
    t_pres = np.isfinite(t_cls)
    mismatch = np.any(v_pres[:, None, :] != t_pres[None, :, :], axis=2)
    both_complete = v_pres.all(axis=1)[:, None] & t_pres.all(axis=1)[None, :]
    avail_diff = np.nanmean(v_cls, axis=1)[:, None] - np.nanmean(t_cls, axis=1)[None, :]
    # Shared-class intersection difference; handle empty intersection cleanly for generic inputs
    pair_diff = v_cls[:, None, :] - t_cls[None, :, :]
    has_shared = np.any(np.isfinite(pair_diff), axis=2)
    shared_diff = np.full(avail_diff.shape, np.nan, dtype=np.float64)
    if np.any(has_shared):
        shared_diff[has_shared] = np.nanmean(pair_diff[has_shared], axis=1)

    w = np.outer(np.asarray(val_probs, dtype=np.float64), np.asarray(test_probs, dtype=np.float64))
    w /= float(w.sum())
    incomparable_prob = float(w[~has_shared].sum())
    reversal = has_shared & ((avail_diff * shared_diff) < 0.0)

    mc_pair = (val_mc_idx, test_mc_idx)
    mc_sh = shared_diff[mc_pair]
    mc_has_sh = has_shared[mc_pair]
    mc_comp = both_complete[mc_pair] & mc_has_sh
    q_lo, q_hi = 0.05 / 6.0, 1.0 - 0.05 / 6.0
    mc_sh_valid = mc_sh[mc_has_sh]
    mc_comp_valid = mc_sh[mc_comp]
    return {
        "exact_states": int(w.size),
        "exact_mismatch_prob": float(w[mismatch].sum()),
        "exact_mismatch_prob_pct": round(100.0 * float(w[mismatch].sum()), 4),
        "exact_incomparable_prob": incomparable_prob,
        "exact_sign_change_prob": float(w[reversal].sum()),
        "exact_sign_change_prob_pct": round(100.0 * float(w[reversal].sum()), 4),
        "mc_draws": int(len(test_mc_idx)),
        "mc_mismatch_count": int(mismatch[mc_pair].sum()),
        "mc_incomparable_count": int((~mc_has_sh).sum()),
        "mc_sign_change_count": int(reversal[mc_pair].sum()),
        "mc_sign_change_prob_pct": round(100.0 * float(reversal[mc_pair].sum()) / float(len(test_mc_idx)), 4),
        "mc_both_complete_count": int(mc_comp.sum()),
        "mc_shared_bonferroni_ci": [
            round(float(np.quantile(mc_sh_valid, q_lo)), 4),
            round(float(np.quantile(mc_sh_valid, q_hi)), 4),
        ] if mc_sh_valid.size > 0 else [None, None],
        "mc_both_complete_bonferroni_ci": [
            round(float(np.quantile(mc_comp_valid, q_lo)), 4),
            round(float(np.quantile(mc_comp_valid, q_hi)), 4),
        ] if mc_comp_valid.size > 0 else [None, None],
    }


def cm_macro_dice_union_pos(cm: np.ndarray, classes: List[int]) -> float:
    """Exact macro-Dice over classes with positive union (2*TP / (2*TP + FP + FN))."""
    tp = np.diag(cm).astype(np.float64)
    den = (cm.sum(axis=1) + cm.sum(axis=0)).astype(np.float64)
    vals = [2.0 * tp[c] / den[c] for c in classes if den[c] > 0.0]
    if not vals:
        raise ValueError("Empty union across all requested classes")
    return float(np.mean(vals))


def _exact_multinomial_states(G: int = 8) -> Tuple[np.ndarray, np.ndarray]:
    """Generate all C(2G-1, G) distinct multinomial multiplicity vectors (sum=G) and exact probabilities."""
    states: List[List[int]] = []
    probs: List[float] = []
    fact_G = math.factorial(G)
    inv_pow = float(G) ** (-G)
    # Stars-and-bars: choose G-1 divider positions among 2G-1 slots
    for bars in itertools.combinations(range(2 * G - 1), G - 1):
        vec = []
        prev = -1
        for b in bars:
            vec.append(b - prev - 1)
            prev = b
        vec.append(2 * G - 1 - prev - 1)
        denom = 1
        for m in vec:
            denom *= math.factorial(m)
        states.append(vec)
        probs.append((fact_G / denom) * inv_pow)
    arr_s = np.asarray(states, dtype=np.int64)
    arr_p = np.asarray(probs, dtype=np.float64)
    assert abs(float(arr_p.sum()) - 1.0) < 1e-12
    return arr_s, arr_p


def _weighted_quantile(vals: np.ndarray, weights: np.ndarray, q: float) -> float:
    """Exact discrete CDF quantile inf{x : F(x) >= q} for weighted finite support."""
    w = weights / float(np.sum(weights))
    ord_i = np.argsort(vals, kind="mergesort")
    sv = vals[ord_i]
    cdf = np.cumsum(w[ord_i])
    idx = int(np.searchsorted(cdf, q, side="left"))
    return float(sv[min(idx, len(sv) - 1)])


def _weighted_two_sided_p(vals: np.ndarray, weights: np.ndarray) -> float:
    """Exact weighted two-sided cluster-bootstrap tail frequency 2*min(P(d<=0), P(d>=0))."""
    w = weights / float(np.sum(weights))
    p_le = float(np.sum(w[vals <= 0.0]))
    p_ge = float(np.sum(w[vals >= 0.0]))
    return float(min(1.0, 2.0 * min(p_le, p_ge)))


def _prepare_sparse_tp(
    scores: np.ndarray,
    gidx: np.ndarray,
    tpbits: np.ndarray,
    n_groups: int,
    score_min: float = -1.0,
) -> Dict[str, Any]:
    """Precompute exact cumulative per-group detection counts at TP indices (tpbits > 0)."""
    if score_min > 0.0 and scores.size > 0:
        keep_sc = scores >= score_min
        gidx = gidx[keep_sc]
        tpbits = tpbits[keep_sc]
    tp_pos = np.flatnonzero(tpbits != 0)
    if tp_pos.size == 0:
        return {"empty": True}
    cum_all = np.empty((n_groups, tp_pos.size), dtype=np.int32)
    for g in range(n_groups):
        c_g = np.cumsum(gidx == g, dtype=np.int32)
        cum_all[g] = c_g[tp_pos]
    tp_10 = (tpbits[tp_pos][None, :] & BIT_MASKS) != 0
    return {
        "empty": False,
        "cum_all": cum_all,
        "tp_10": tp_10,
        "gidx_tp": gidx[tp_pos],
    }


def _ap10_sparse(prep: Dict[str, Any], mults: np.ndarray, n_gt: int) -> Tuple[float, float]:
    """Exact 101-point COCO AP50:95 and AP50 from precomputed sparse TP structure."""
    if n_gt == 0:
        return float("nan"), float("nan")
    if prep["empty"]:
        return 0.0, 0.0
    w_tp = mults[prep["gidx_tp"]]
    keep = w_tp > 0
    if not np.any(keep):
        return 0.0, 0.0
    tot_w = (mults.astype(np.float64) @ prep["cum_all"])[keep]
    wk = w_tp[keep].astype(np.float64)
    tp_10 = prep["tp_10"][:, keep]
    tpc = np.cumsum(tp_10 * wk[None, :], axis=1)
    rc = tpc / float(n_gt)
    pr = tpc / np.maximum(1e-12, tot_w[None, :])
    pr_e = np.maximum.accumulate(pr[:, ::-1], axis=1)[:, ::-1]
    n_len = pr_e.shape[1]
    aps = []
    for ti in range(10):
        idx = np.searchsorted(rc[ti], REC_THRS, side="left")
        vals = np.where(idx < n_len, pr_e[ti, np.minimum(idx, n_len - 1)], 0.0)
        aps.append(float(np.mean(vals)))
    return float(np.mean(aps)), float(aps[0])


def _ap10_full_reference(
    scores: np.ndarray, gidx: np.ndarray, tpbits: np.ndarray, mults: np.ndarray, n_gt: int
) -> float:
    """Reference full-array evaluator used solely for self-checking sparse TP equivalence."""
    if n_gt == 0:
        return float("nan")
    w = mults[gidx]
    keep = w > 0
    if not np.any(keep):
        return 0.0
    wk = w[keep].astype(np.float64)
    tp_10 = (tpbits[keep][None, :] & BIT_MASKS) != 0
    tpc = np.cumsum(tp_10 * wk[None, :], axis=1)
    fpc = np.cumsum((~tp_10) * wk[None, :], axis=1)
    rc = tpc / float(n_gt)
    pr = tpc / np.maximum(1e-12, tpc + fpc)
    pr_e = np.maximum.accumulate(pr[:, ::-1], axis=1)[:, ::-1]
    n_len = pr_e.shape[1]
    return float(np.mean([
        float(np.mean(np.where((idx := np.searchsorted(rc[ti], REC_THRS, side="left")) < n_len, pr_e[ti, np.minimum(idx, n_len - 1)], 0.0)))
        for ti in range(10)
    ]))


def _get_cls_slice(npz: Any, pfx: str, ci: int):
    off = npz[f"{pfx}__offsets"]
    s0, s1 = int(off[ci]), int(off[ci + 1])
    return (
        npz[f"{pfx}__gt"][ci],
        npz[f"{pfx}__scores"][s0:s1],
        npz[f"{pfx}__gidx"][s0:s1],
        npz[f"{pfx}__tpbits"][s0:s1],
    )


def _eval_run_mults(npz: Any, pfx: str, mults: np.ndarray, n_groups: int, score_min: float = -1.0) -> Tuple[np.ndarray, np.ndarray]:
    ap5 = np.full(5, np.nan, dtype=np.float64)
    ap50 = np.full(5, np.nan, dtype=np.float64)
    for ci in range(5):
        gt_g, sc, gi, tb = _get_cls_slice(npz, pfx, ci)
        n_gt = int(np.dot(gt_g, mults))
        prep = _prepare_sparse_tp(sc, gi, tb, n_groups, score_min=score_min)
        ap5[ci], ap50[ci] = _ap10_sparse(prep, mults, n_gt)
    return ap5, ap50


def _eval_coco_draws(
    npz: Any, pfx: str, draws: np.ndarray, n_groups: int
) -> Tuple[np.ndarray, np.ndarray]:
    """Evaluate exact 101-point COCO mAP50:95 across a matrix of group-multiplicity draws."""
    n_draws = int(draws.shape[0])
    aps = np.full((n_draws, 5), np.nan, dtype=np.float64)
    all5_complete = np.ones(n_draws, dtype=bool)
    for ci in range(5):
        gt_g, sc, gi, tb = _get_cls_slice(npz, pfx, ci)
        prep = _prepare_sparse_tp(sc, gi, tb, n_groups)
        ngs = draws @ gt_g
        all5_complete &= (ngs > 0)
        for di in range(n_draws):
            ng = int(ngs[di])
            if ng > 0:
                aps[di, ci], _ = _ap10_sparse(prep, draws[di], ng)
    return np.nanmean(aps, axis=1), all5_complete


def recompute_validation_lr_screening(data_dir: Path) -> Dict[str, Any]:
    """Recompute Supplementary Table S3D (first-seed P1 LR checkpoint screening stability across all 6 models)."""
    lr_npz = np.load(data_dir / "validation_lr_screening_cache.npz", allow_pickle=False)
    sup8 = [0, 2, 4, 5, 6, 7, 8, 9]
    results: Dict[str, Any] = {}

    # FloodNet (G=5 validation groups; 126 unordered states representing 5^5 = 3,125 ordered draws)
    va5_states, va5_probs = _exact_multinomial_states(5)
    va5_ord_weights = np.rint(va5_probs * float(5 ** 5)).astype(np.int64)
    assert int(va5_ord_weights.sum()) == 3125
    pt5_idx = int(np.flatnonzero(np.all(va5_states == 1, axis=1))[0])
    loco5 = 1 - np.eye(5, dtype=np.int64)
    fl_val_grps = [str(x) for x in lr_npz["flood_val_groups"]]
    g25_col = fl_val_grps.index("G25")
    omit_g25_mask = (va5_states[:, g25_col] == 0)

    for mod in [str(x) for x in lr_npz["flood_models"]]:
        ch_cm = lr_npz[f"flood__{mod}__chosen__cm"].astype(np.int64)
        ot_cm = lr_npz[f"flood__{mod}__other__cm"].astype(np.int64)
        all_draws = np.vstack([va5_states, loco5])
        ch_sc = np.array([cm_macro_iou_union_pos(np.tensordot(d, ch_cm, axes=(0, 0)), sup8) for d in all_draws], dtype=np.float64)
        ot_sc = np.array([cm_macro_iou_union_pos(np.tensordot(d, ot_cm, axes=(0, 0)), sup8) for d in all_draws], dtype=np.float64)
        diff = ch_sc - ot_sc
        n_st = len(va5_states)
        flip_st = diff[:n_st] < 0.0
        flip_ord = int(va5_ord_weights[flip_st].sum())
        flip_no25 = int(va5_ord_weights[flip_st & omit_g25_mask].sum())
        tot_no25 = int(va5_ord_weights[omit_g25_mask].sum())
        loco_flips = int(np.sum(diff[n_st:] < 0.0))
        results[mod] = {
            "dataset": "FloodNet",
            "chosen_lr": float(lr_npz[f"flood__{mod}__chosen__lr"]),
            "chosen_epoch": int(lr_npz[f"flood__{mod}__chosen__epoch"]),
            "other_lr": float(lr_npz[f"flood__{mod}__other__lr"]),
            "other_epoch": int(lr_npz[f"flood__{mod}__other__epoch"]),
            "advantage": round(float(diff[pt5_idx]), 6),
            "flip_ordered": flip_ord,
            "total_ordered": 3125,
            "flip_pct": round(100.0 * flip_ord / 3125.0, 4),
            "loco_flips": loco_flips,
            "loco_total": 5,
            "flips_without_G25": flip_no25,
            "ordered_without_G25": tot_no25,
        }

    # SeaDronesSee (G=6 validation videos; 462 unordered states representing 6^6 = 46,656 ordered draws)
    va6_states, va6_probs = _exact_multinomial_states(6)
    va6_ord_weights = np.rint(va6_probs * float(6 ** 6)).astype(np.int64)
    assert int(va6_ord_weights.sum()) == 46656
    pt6_idx = int(np.flatnonzero(np.all(va6_states == 1, axis=1))[0])
    loco6 = 1 - np.eye(6, dtype=np.int64)
    triples6 = np.array([
        [1 if g in comb else 0 for g in range(6)]
        for comb in itertools.combinations(range(6), 3)
    ], dtype=np.int64)
    all_draws6 = np.vstack([va6_states, loco6, triples6])
    n_st6 = len(va6_states)

    for mod in [str(x) for x in lr_npz["sea_models"]]:
        ch_sc, comp_ch = _eval_coco_draws(lr_npz, f"sea__{mod}__chosen", all_draws6, 6)
        ot_sc, _ = _eval_coco_draws(lr_npz, f"sea__{mod}__other", all_draws6, 6)
        diff = ch_sc - ot_sc
        flip_st = diff[:n_st6] < 0.0
        flip_ord = int(va6_ord_weights[flip_st].sum())
        loco_flips = int(np.sum(diff[n_st6:n_st6 + 6] < 0.0))
        trio_slice = slice(n_st6 + 6, None)
        trio_comp = comp_ch[trio_slice]
        trio_flips = int(np.sum(trio_comp & (diff[trio_slice] < 0.0)))
        results[mod] = {
            "dataset": "SeaDronesSee",
            "chosen_lr": float(lr_npz[f"sea__{mod}__chosen__lr"]),
            "chosen_epoch": int(lr_npz[f"sea__{mod}__chosen__epoch"]),
            "other_lr": float(lr_npz[f"sea__{mod}__other__lr"]),
            "other_epoch": int(lr_npz[f"sea__{mod}__other__epoch"]),
            "advantage": round(float(diff[pt6_idx]), 6),
            "flip_ordered": flip_ord,
            "total_ordered": 46656,
            "flip_pct": round(100.0 * flip_ord / 46656.0, 4),
            "loco_flips": loco_flips,
            "loco_total": 6,
            "flips_triples_complete": trio_flips,
            "triples_complete": int(np.sum(trio_comp)),
        }
    return results


def recompute_seadronessee_shared389_contrast(data_dir: Path) -> Dict[str, Any]:
    """Recompute Supplementary Table S3E (389-frame matched P0 vs P1 fixed-weight post-hoc validation contrast)."""
    sh_npz = np.load(data_dir / "seadronessee_shared389_val_cache.npz", allow_pickle=False)
    va6_states, va6_probs = _exact_multinomial_states(6)
    n_st6 = len(va6_states)
    pt6_idx = int(np.flatnonzero(np.all(va6_states == 1, axis=1))[0])
    loco6 = 1 - np.eye(6, dtype=np.int64)
    all_draws6 = np.vstack([va6_states, loco6])

    dt_arr = sh_npz["p0_nearest_same_video_train_dt_s"].astype(np.float64)
    p0_tr_cnts = sh_npz["p0_train_frames_in_val_groups"].astype(np.int64)
    sh_cnts = sh_npz["shared_frames_per_group"].astype(np.int64)
    gt_totals_5 = [int(sh_npz["shared389__FasterRCNN_R50_FPN__P0__s1__gt"][ci].sum()) for ci in range(5)]

    ql = 0.05 / 6.0
    qh = 1.0 - ql
    models_out: Dict[str, Any] = {}
    for mod in SEA_MODELS:
        p0_runs, p1_runs = [], []
        comp_mask = None
        for si in (1, 2, 3):
            s0, comp0 = _eval_coco_draws(sh_npz, f"shared389__{mod}__P0__s{si}", all_draws6, 6)
            s1, _ = _eval_coco_draws(sh_npz, f"shared389__{mod}__P1__s{si}", all_draws6, 6)
            p0_runs.append(s0)
            p1_runs.append(s1)
            comp_mask = comp0
        arr0 = np.stack(p0_runs, axis=0)  # (3, n_draws)
        arr1 = np.stack(p1_runs, axis=0)
        assert comp_mask is not None and bool(np.all(comp_mask[n_st6:]))
        delta = np.mean(arr0 - arr1, axis=0)
        loo = delta[n_st6:]
        boot_d = delta[:n_st6]
        nonpos_mass = float(np.sum(va6_probs[boot_d <= 0.0]))
        ci_lo = _weighted_quantile(boot_d, va6_probs, ql)
        ci_hi = _weighted_quantile(boot_d, va6_probs, qh)
        comp_prob = float(np.sum(va6_probs[comp_mask[:n_st6]]))
        models_out[mod] = {
            "val_shared_P0": round(float(arr0[:, pt6_idx].mean()), 6),
            "val_shared_P1": round(float(arr1[:, pt6_idx].mean()), 6),
            "shared_gap_P0_minus_P1": round(float(delta[pt6_idx]), 6),
            "per_seed_gap": [round(float(x), 6) for x in (arr0[:, pt6_idx] - arr1[:, pt6_idx])],
            "loco_range": [round(float(loo.min()), 6), round(float(loo.max()), 6)],
            "loco_positive": int(np.sum(loo > 0.0)),
            "loco_total": 6,
            "bonferroni_sim_ci": [round(ci_lo, 4), round(ci_hi, 4)],
            "bonferroni_sim_ci_exact": [round(ci_lo, 6), round(ci_hi, 6)],
            "boot_nonpositive_mass": round(nonpos_mass, 6),
            "class_complete_prob": round(comp_prob, 6),
        }

    return {
        "n_shared_frames": int(sh_npz["n_shared_frames"]),
        "n_val_videos": len(sh_npz["val_groups"]),
        "shared_frames_per_video": [int(x) for x in sh_cnts],
        "p0_train_frames_in_val_videos_total": int(p0_tr_cnts.sum()),
        "p0_train_frames_per_val_video": [int(x) for x in p0_tr_cnts],
        "p0_nearest_same_video_train_median_s": round(float(np.median(dt_arr)), 6),
        "p0_nearest_same_video_train_le_1s_count": int(np.sum(dt_arr <= 1.0)),
        "p0_nearest_same_video_train_max_s": round(float(np.max(dt_arr)), 6),
        "gt_counts_5cls": gt_totals_5,
        "models": models_out,
    }


def run_reproduction(fast: bool = False, save_json: Optional[Path] = None) -> Dict[str, Any]:
    t0 = time.perf_counter()
    data_dir = ROOT / "data_metadata"
    with gzip.open(data_dir / "floodnet_group_confusion_matrices.json.gz", "rt", encoding="utf-8") as fh:
        fdat = json.load(fh)
    with gzip.open(data_dir / "seadronessee_eval_summary.json.gz", "rt", encoding="utf-8") as fh:
        sdat = json.load(fh)
    npz = np.load(data_dir / "seadronessee_coco_match_cache.npz", allow_pickle=False)

    out_summary: Dict[str, Any] = {
        "manuscript_table_map": {
            "Table_3_summary_scores": ["floodnet.summary_scores", "seadronessee.summary_scores"],
            "Table_4_protocol_contrasts": [
                "floodnet.protocol_contrasts",
                "seadronessee.protocol_contrasts_exact6435",
                "seadronessee.protocol_contrasts_mc5000",
                "seadronessee.twosample_exact2972970",
            ],
            "Table_5_rare_class_and_splits_ABC": [
                "floodnet.summary_scores",
                "floodnet.sensitivity_splits_ABC",
            ],
            "Table_S1_score_threshold_interactions": [
                "seadronessee.pre020_interactions_exact6435",
                "seadronessee.faster_020_interactions_exact6435",
                "seadronessee.faster_020_minus_fcos_P1",
            ],
            "Table_S3_seadronessee_support_and_intermodel": [
                "seadronessee.support_regimes_exact6435",
                "seadronessee.inter_model_6pair_exact6435",
                "seadronessee.val_6choose3_audit",
                "seadronessee.val_boot6_fcos_flip",
                "seadronessee.twosample_exact2972970",
                "validation_lr_screening_6models",
                "seadronessee.shared389_val_contrast",
            ],
            "Table_S5_floodnet_diagnostics": [
                "floodnet.diagnostics",
                "floodnet.p1_vs_splitC_shared391",
                "floodnet.protocol_contrasts",
            ],
        },
        "floodnet": {
            "summary_scores": {},
            "protocol_contrasts": {},
            "diagnostics": {},
            "sensitivity_splits_ABC": [],
            "p1_vs_splitC_shared391": {},
        },
        "seadronessee": {
            "summary_scores": {},
            "protocol_contrasts_exact6435": {},
            "protocol_contrasts_mc5000": {},
            "support_regimes_exact6435": {},
            "support_regimes_mc5000": {},
            "exact_swaps": {},
        },
    }
    sup8 = fdat["supported_8_classes"]
    all10 = list(range(10))

    # =========================================================================
    # PART 1: FLOODNET TABLES 2-5 (100% FROM EXACT INTEGER 10x10 CMs)
    # =========================================================================
    print("=== 1. FloodNet Tables 3 & 5 (ALL 27 val + test runs from exact integer 10x10 CMs) ===", flush=True)
    te_cm_by_mp: Dict[Tuple[str, str], np.ndarray] = {}
    va_cm_tot_by_mp: Dict[Tuple[str, str], List[np.ndarray]] = {}
    va_cm_p1: Dict[str, Tuple[List[str], np.ndarray]] = {}
    img6412_c1_to_c2_pcts: Dict[str, float] = {}

    for mod in FLOOD_MODELS:
        for prot in ("P0", "P1", "P1_prime"):
            runs = [fdat["runs"][f"{mod}__{prot}__seed{i}"] for i in (1, 2, 3)]
            te_grps = sorted(runs[0]["test_group_cms"].keys())
            arr = np.zeros((len(te_grps), 3, 10, 10), dtype=np.int64)
            va_tots: List[np.ndarray] = []
            vals_cm, m8s, dice8s, m10s, c1s, c3s = [], [], [], [], [], []
            for si, r in enumerate(runs):
                vcm = np.asarray(r["val_cm_total"], dtype=np.int64)
                va_tots.append(vcm)
                vals_cm.append(cm_macro_iou_union_pos(vcm, sup8))
                tot = np.zeros((10, 10), dtype=np.int64)
                for gi, g in enumerate(te_grps):
                    cm = np.asarray(r["test_group_cms"][g], dtype=np.int64)
                    arr[gi, si] = cm
                    tot += cm
                m8s.append(cm_macro_iou_union_pos(tot, sup8))
                dice8s.append(cm_macro_dice_union_pos(tot, sup8))
                m10s.append(cm_macro_iou_union_pos(tot, all10))
                tp = np.diag(tot)
                u = tot.sum(1) + tot.sum(0) - tp
                c1s.append(float(tp[1] / u[1]) if u[1] > 0 else 0.0)
                c3s.append(float(tp[3] / u[3]) if u[3] > 0 else 0.0)
                cm6412 = np.asarray(r["test_img6412_cm"], dtype=np.int64)
                c1_gt = int(cm6412[1, :].sum())
                img6412_c1_to_c2_pcts[f"{mod}__{prot}__s{si+1}"] = round(100.0 * float(cm6412[1, 2]) / float(c1_gt), 2) if c1_gt > 0 else 0.0

            te_cm_by_mp[(mod, prot)] = arr
            va_cm_tot_by_mp[(mod, prot)] = va_tots
            if prot == "P1":
                va_grps = sorted(runs[0]["val_group_cms"].keys())
                varr = np.zeros((len(va_grps), 3, 10, 10), dtype=np.int64)
                for si, r in enumerate(runs):
                    for gi, g in enumerate(va_grps):
                        varr[gi, si] = np.asarray(r["val_group_cms"][g], dtype=np.int64)
                va_cm_p1[mod] = (va_grps, varr)

            out_summary["floodnet"]["summary_scores"][f"{mod}__{prot}"] = {
                "val_miou8_mean": round(float(np.mean(vals_cm)), 6),
                "test_miou8_mean": round(float(np.mean(m8s)), 6),
                "test_miou8_sd": round(float(np.std(m8s, ddof=1)), 6),
                "test_dice8_mean": round(float(np.mean(dice8s)), 6),
                "test_desc10_mean": round(float(np.mean(m10s)), 6),
                "test_c1_mean": round(float(np.mean(c1s)), 6),
                "test_c3_mean": round(float(np.mean(c3s)), 6),
                "per_seed_val": [round(float(x), 6) for x in vals_cm],
                "per_seed_test8": [round(float(x), 6) for x in m8s],
            }
            print(
                f"  {mod:13s} {prot:8s}: Val={np.mean(vals_cm):.4f}  Test8={np.mean(m8s):.4f} "
                f"(SD={np.std(m8s, ddof=1):.4f})  Dice8={np.mean(dice8s):.4f}  Desc10={np.mean(m10s):.4f}  "
                f"C1={np.mean(c1s):.4f}  C3={np.mean(c3s):.4f}"
            )

    out_summary["floodnet"]["diagnostics"]["img6412_c1_to_c2_pct"] = {
        "min": min(img6412_c1_to_c2_pcts.values()),
        "max": max(img6412_c1_to_c2_pcts.values()),
        "by_run": img6412_c1_to_c2_pcts,
    }
    print(f"  Image 6412 C1->C2 confusion across all 27 runs: {min(img6412_c1_to_c2_pcts.values()):.2f}% - {max(img6412_c1_to_c2_pcts.values()):.2f}%")

    def m8_pooled(cms: np.ndarray) -> float:
        return cm_macro_iou_union_pos(cms.sum(axis=0), sup8)

    print("\n=== 2. FloodNet Table 4 Contrasts, Exact 128 Swaps, Omit-G25 & C1+C3 Masked-Row FP Diagnostic ===", flush=True)
    p_a1, a1_res, p_ts, ts_res = [], [], [], []
    rng_fix = np.random.default_rng(20260819)
    fix_idx = rng_fix.integers(0, 7, size=(5000, 7))
    fix_results: Dict[str, List[Tuple[str, float, np.ndarray]]] = {"P0": [], "P1": [], "P1_prime": []}

    for mod in FLOOD_MODELS:
        r1 = paired_cluster_bootstrap(te_cm_by_mp[(mod, "P0")], te_cm_by_mp[(mod, "P1")], m8_pooled, n_boot=5000, n_family=3, seed=20260819)
        obs_sw, p_sw = exact_pooled_group_swap_test(te_cm_by_mp[(mod, "P0")], te_cm_by_mp[(mod, "P1")], m8_pooled)
        p_a1.append(r1["p_tail"]); a1_res.append((mod, r1, p_sw))

        va_grps, varr = va_cm_p1[mod]
        r2 = two_sample_cluster_bootstrap(varr, te_cm_by_mp[(mod, "P1")], m8_pooled, n_boot=5000, n_family=3, seed_val=20260820, seed_test=20260819)
        p_ts.append(r2["p_tail"]); ts_res.append((mod, r2))

        keep_idx = [i for i, g in enumerate(va_grps) if g != "G25"]
        g25_idx_d = va_grps.index("G25")
        val_full_m8 = m8_pooled(varr)
        val_no25_m8 = m8_pooled(varr[keep_idx])
        test_full_m8 = m8_pooled(te_cm_by_mp[(mod, "P1")])
        gap_no25 = val_no25_m8 - test_full_m8
        omit_g25_val_increment = val_no25_m8 - val_full_m8

        # 2x2 factorial sensitivity on P1 Val-Test: raw, mask C1+C3 rows, omit G25, and both simultaneously
        v_sum = varr.sum(axis=0)   # (3, 10, 10)
        t_sum = te_cm_by_mp[(mod, "P1")].sum(axis=0)
        v_no25 = varr[keep_idx].sum(axis=0)
        v_mask = v_sum.copy(); v_mask[:, 1, :] = 0; v_mask[:, 3, :] = 0
        t_mask = t_sum.copy(); t_mask[:, 1, :] = 0; t_mask[:, 3, :] = 0
        v_both = v_no25.copy(); v_both[:, 1, :] = 0; v_both[:, 3, :] = 0
        raw_gap = cm_macro_iou_union_pos(v_sum, sup8) - cm_macro_iou_union_pos(t_sum, sup8)
        masked_gap = cm_macro_iou_union_pos(v_mask, sup8) - cm_macro_iou_union_pos(t_mask, sup8)
        both_gap = cm_macro_iou_union_pos(v_both, sup8) - cm_macro_iou_union_pos(t_mask, sup8)
        tot_val_c1c3_px = int(v_sum[0, [1, 3], :].sum())
        g25_val_c1c3_px = int(varr[g25_idx_d, 0, [1, 3], :].sum())
        rem_val_c1c3_px = int(v_no25[0, [1, 3], :].sum())
        out_summary["floodnet"]["diagnostics"][f"{mod}_P1_gap_decompositions"] = {
            "val_full_miou8": round(val_full_m8, 6),
            "val_omit_G25_miou8": round(val_no25_m8, 6),
            "omit_G25_val_increment": round(omit_g25_val_increment, 6),
            "raw_val_minus_test": round(raw_gap, 6),
            "omit_G25_val_minus_test": round(gap_no25, 6),
            "masked_C1C3_rows_val_minus_test": round(masked_gap, 6),
            "both_omit_G25_and_masked_C1C3": round(both_gap, 6),
            "val_C1C3_gt_pixel_pct": round(100.0 * float(tot_val_c1c3_px) / float(v_sum[0].sum()), 4),
            "test_C1C3_gt_pixel_pct": round(100.0 * float(t_sum[0, [1, 3], :].sum()) / float(t_sum[0].sum()), 4),
            "val_G25_share_of_C1C3_gt_pixels_pct": round(100.0 * float(g25_val_c1c3_px) / float(tot_val_c1c3_px), 4) if tot_val_c1c3_px > 0 else None,
            "val_nonG25_C1C3_gt_pixels": rem_val_c1c3_px,
        }
        print(
            f"  {mod:13s} P1 Val-Test: raw={raw_gap:+.4f} | mask-C1C3={masked_gap:+.4f} | "
            f"omit-G25={gap_no25:+.4f} (val inc={omit_g25_val_increment:+.4f}) | both={both_gap:+.4f}"
        )

        # Fixed-val bootstrap for P0, P1, P1'
        for prot in ("P0", "P1", "P1_prime"):
            v_mean = out_summary["floodnet"]["summary_scores"][f"{mod}__{prot}"]["val_miou8_mean"]
            te_arr = te_cm_by_mp[(mod, prot)]
            pt_t = m8_pooled(te_arr)
            dr = np.array([v_mean - m8_pooled(te_arr[row_i]) for row_i in fix_idx], dtype=np.float64)
            fix_results[prot].append((mod, v_mean - pt_t, dr))

    def _fam_mc(items: List[Tuple[str, float, np.ndarray]], m_fam: int = 3) -> Dict[str, Any]:
        q_lo = 100.0 * (0.05 / (2.0 * m_fam))
        q_hi = 100.0 * (1.0 - 0.05 / (2.0 * m_fam))
        prs = [bootstrap_two_sided_p(dr) for _, _, dr in items]
        phs = holm_adjust(prs)
        return {
            k: {
                "point_diff": round(float(pt), 6),
                "bonferroni_sim_ci": [round(float(np.percentile(dr, q_lo)), 4), round(float(np.percentile(dr, q_hi)), 4)],
                "p_raw": round(float(pr), 5),
                "p_holm": round(float(ph), 5),
            }
            for (k, pt, dr), pr, ph in zip(items, prs, phs)
        }

    for prot in ("P0", "P1", "P1_prime"):
        out_summary["floodnet"]["protocol_contrasts"][f"fixed_val_{prot}"] = _fam_mc(fix_results[prot], 3)

    for (mod, r1, p_sw), ph1, (_, r2), ph2 in zip(a1_res, holm_adjust(p_a1), ts_res, holm_adjust(p_ts)):
        out_summary["floodnet"]["protocol_contrasts"][f"paired_P0_P1__{mod}"] = {
            "point_diff": round(float(r1["point_diff"]), 6),
            "bonferroni_sim_ci": [round(float(r1["bonf_ci"][0]), 4), round(float(r1["bonf_ci"][1]), 4)],
            "p_raw": round(float(r1["p_tail"]), 5),
            "p_holm": round(float(ph1), 5),
            "exact_128_swap_p": round(float(p_sw), 5),
        }
        out_summary["floodnet"]["protocol_contrasts"][f"twosample_P1__{mod}"] = {
            "point_diff": round(float(r2["point_diff"]), 6),
            "bonferroni_sim_ci": [round(float(r2["bonf_ci"][0]), 4), round(float(r2["bonf_ci"][1]), 4)],
            "p_raw": round(float(r2["p_tail"]), 5),
            "p_holm": round(float(ph2), 5),
        }
        print(
            f"  {mod:13s}: Test P0-P1 = {r1['point_diff']:+.4f} CI=[{r1['bonf_ci'][0]:+.4f},{r1['bonf_ci'][1]:+.4f}] "
            f"(p_H={ph1:.4f}, swap128={p_sw:.4f}) | 2-samp P1 CI=[{r2['bonf_ci'][0]:+.4f},{r2['bonf_ci'][1]:+.4f}] (p_H={ph2:.4f})"
        )

    # Paired P1 - P1' test contrasts (matching Table 4 note)
    p_p1p, p1p_res = [], []
    for mod in FLOOD_MODELS:
        rp = paired_cluster_bootstrap(te_cm_by_mp[(mod, "P1")], te_cm_by_mp[(mod, "P1_prime")], m8_pooled, n_boot=5000, n_family=3, seed=20260819)
        p_p1p.append(rp["p_tail"]); p1p_res.append((mod, rp))
    for (mod, rp), ph in zip(p1p_res, holm_adjust(p_p1p)):
        out_summary["floodnet"]["protocol_contrasts"][f"paired_P1_P1prime__{mod}"] = {
            "point_diff": round(float(rp["point_diff"]), 6),
            "bonferroni_sim_ci": [round(float(rp["bonf_ci"][0]), 4), round(float(rp["bonf_ci"][1]), 4)],
            "p_raw": round(float(rp["p_tail"]), 5),
            "p_holm": round(float(ph), 5),
        }

    # Exact 216,216-state (126 val x 1,716 test) FloodNet two-sample cluster resampling (zero MC error!)
    va_states_5, va_probs_5 = _exact_multinomial_states(5)
    te_states_7, te_probs_7 = _exact_multinomial_states(7)
    joint_probs_2d = va_probs_5[:, None] * te_probs_7[None, :]
    joint_probs_fl = joint_probs_2d.ravel()

    # Audit FloodNet P1 validation <8 classes: ground-truth support AND per-run positive-union across all 9 runs
    _, varr_dl = va_cm_p1["DeepLabV3_R50"]
    gt_lt8_flags = [
        int(np.sum(np.tensordot(mv, varr_dl, axes=(0, 0))[0].sum(1)[sup8] > 0)) < 8
        for mv in va_states_5
    ]
    gt_lt8_mask = np.asarray(gt_lt8_flags, dtype=bool)
    union_lt8_by_run: Dict[str, Dict[str, Any]] = {}
    for mod_u in FLOOD_MODELS:
        _, varr_u = va_cm_p1[mod_u]
        for si_u in range(3):
            u_flags = []
            for mv in va_states_5:
                cm_u = np.tensordot(mv, varr_u, axes=(0, 0))[si_u]
                un_u = cm_u.sum(1) + cm_u.sum(0) - np.diag(cm_u)
                u_flags.append(int(np.sum(un_u[sup8] > 0)) < 8)
            u_mask = np.asarray(u_flags, dtype=bool)
            union_lt8_by_run[f"{mod_u}__s{si_u+1}"] = {
                "n_unweighted_states": int(np.sum(u_mask)),
                "bootstrap_prob_mass_pct": round(100.0 * float(np.sum(va_probs_5[u_mask])), 4),
            }
    out_summary["floodnet"]["diagnostics"]["val_p1_lt8_classes"] = {
        "total_val_states": int(len(va_states_5)),
        "gt_n_unweighted_states": int(np.sum(gt_lt8_mask)),
        "gt_unweighted_state_pct": round(100.0 * float(np.sum(gt_lt8_mask)) / float(len(va_states_5)), 4),
        "gt_bootstrap_prob_mass": round(float(np.sum(va_probs_5[gt_lt8_mask])), 6),
        "gt_bootstrap_prob_mass_pct": round(100.0 * float(np.sum(va_probs_5[gt_lt8_mask])), 4),
        "positive_union_by_run": union_lt8_by_run,
        "positive_union_max_prob_mass_pct": max(v["bootstrap_prob_mass_pct"] for v in union_lt8_by_run.values()),
    }

    fl_exact_2s_p = []
    fl_exact_2s_tmp = []
    for mod in FLOOD_MODELS:
        va_grps, varr = va_cm_p1[mod]
        g25_idx = va_grps.index("G25")
        te_arr = te_cm_by_mp[(mod, "P1")]
        v_scores = np.array([
            cm_macro_iou_union_pos(np.tensordot(mv, varr, axes=(0, 0)), sup8)
            for mv in va_states_5
        ], dtype=np.float64)
        t_scores = np.array([
            cm_macro_iou_union_pos(np.tensordot(mt, te_arr, axes=(0, 0)), sup8)
            for mt in te_states_7
        ], dtype=np.float64)
        diffs_2d = v_scores[:, None] - t_scores[None, :]
        diffs_flat = diffs_2d.ravel()
        has_g25_2d = np.broadcast_to((va_states_5[:, g25_idx] > 0)[:, None], diffs_2d.shape)
        nonneg_mask = diffs_2d >= 0.0
        n_nonneg_states = int(np.sum(nonneg_mask))
        n_pos_with_g25 = int(np.sum(nonneg_mask & has_g25_2d))
        n_pos_no_g25 = n_nonneg_states - n_pos_with_g25
        unweighted_omit_ratio = (float(n_pos_no_g25) / float(n_nonneg_states)) if n_nonneg_states > 0 else None
        pr_nonneg = float(np.sum(joint_probs_2d[nonneg_mask]))
        pr_nonneg_g25 = float(np.sum(joint_probs_2d[nonneg_mask & has_g25_2d]))
        pr_omit_given_nonneg = (1.0 - pr_nonneg_g25 / pr_nonneg) if pr_nonneg > 0.0 else None
        ql3, qh3 = 0.05 / 6.0, 1.0 - 0.05 / 6.0
        ci_ex = [round(_weighted_quantile(diffs_flat, joint_probs_fl, ql3), 4), round(_weighted_quantile(diffs_flat, joint_probs_fl, qh3), 4)]
        p_ex = _weighted_two_sided_p(diffs_flat, joint_probs_fl)
        fl_exact_2s_p.append(p_ex)
        fl_exact_2s_tmp.append((mod, ci_ex, p_ex, n_nonneg_states, n_pos_with_g25, unweighted_omit_ratio, pr_nonneg, pr_omit_given_nonneg))
    for (mod, ci_ex, p_ex, n_nn, n_pos_g25, unw_omit, pr_nn, p_omit), ph_ex in zip(fl_exact_2s_tmp, holm_adjust(fl_exact_2s_p)):
        out_summary["floodnet"]["protocol_contrasts"][f"twosample_P1_exact216216__{mod}"] = {
            "bonferroni_sim_ci": ci_ex,
            "p_raw": round(float(p_ex), 5),
            "p_holm": round(float(ph_ex), 5),
            "n_nonneg_states_total": n_nn,
            "n_nonneg_states_with_G25": n_pos_g25,
            "unweighted_omit_G25_ratio_given_nonneg": round(float(unw_omit), 6) if unw_omit is not None else None,
            "pr_nonneg_mass": round(float(pr_nn), 6),
            "pr_omit_G25_mass_given_nonneg": round(float(p_omit), 6) if p_omit is not None else None,
        }
        p_omit_str = f"{100.0 * p_omit:.4f}%" if p_omit is not None else "None"
        unw_str = f"{100.0 * unw_omit:.4f}%" if unw_omit is not None else "None"
        print(
            f"  FloodNet exact 216,216 2-sample {mod:13s}: CI={ci_ex} (p_H={ph_ex:.4f}), "
            f"states(G25 & >=0)={n_pos_g25}/{n_nn} (unw omit={unw_str}; prob mass omit={p_omit_str})"
        )

    # FloodNet per-image positive-union ICC(1) & image-vs-group bootstrap SE ratio (recomputed from bundled tp/union)
    print("\n=== 2b. FloodNet Per-Image ICC(1) & Image-vs-Group Bootstrap SE Ratio ===", flush=True)
    rng_im = np.random.default_rng(20260819)
    im_boot_idx = rng_im.integers(0, 468, size=(5000, 468))
    rng_gr = np.random.default_rng(20260819)
    gr_boot_idx = rng_gr.integers(0, 7, size=(5000, 7))
    out_summary["floodnet"]["diagnostics"]["icc1_and_se_ratio_P1"] = {}
    for mod in FLOOD_MODELS:
        iccs = []
        im_tp_seeds, im_un_seeds = [], []
        for si in (1, 2, 3):
            rows_im = fdat["runs"][f"{mod}__P1__seed{si}"]["test_image_8class_tp_union"]
            tp_mat = np.array([r["tp8"] for r in rows_im], dtype=np.int64)      # (468, 8)
            un_mat = np.array([r["union8"] for r in rows_im], dtype=np.int64)   # (468, 8)
            gids_im = [r["group_id"] for r in rows_im]
            im_tp_seeds.append(tp_mat); im_un_seeds.append(un_mat)
            # Per-image positive-union 8-class mIoU -> one-way random-effects ICC(1)
            y_im = np.array([
                float(np.mean([tp_mat[i, c] / un_mat[i, c] for c in range(8) if un_mat[i, c] > 0]))
                for i in range(len(rows_im))
            ], dtype=np.float64)
            ug = sorted(set(gids_im))
            groups_y = [y_im[[i for i, g in enumerate(gids_im) if g == gg]] for gg in ug]
            n_tot = len(y_im); k_g = len(ug)
            grand = float(np.mean(y_im))
            ss_b = sum(len(gv) * (float(np.mean(gv)) - grand) ** 2 for gv in groups_y)
            ss_w = sum(float(np.sum((gv - float(np.mean(gv))) ** 2)) for gv in groups_y)
            ms_b = ss_b / (k_g - 1); ms_w = ss_w / (n_tot - k_g)
            k0 = (n_tot - sum(len(gv) ** 2 for gv in groups_y) / n_tot) / (k_g - 1)
            iccs.append((ms_b - ms_w) / (ms_b + (k0 - 1.0) * ms_w))

        # Vectorized image-level bootstrap vs group-level bootstrap pooled 8-class mIoU SE (3-seed mean)
        tp_s = np.stack(im_tp_seeds, axis=0)  # (3, 468, 8)
        un_s = np.stack(im_un_seeds, axis=0)  # (3, 468, 8)
        im_scores = np.empty(5000, dtype=np.float64)
        for b in range(5000):
            cnts = np.bincount(im_boot_idx[b], minlength=468).astype(np.int64)
            tp_b = np.tensordot(tp_s, cnts, axes=([1], [0]))  # (3, 8)
            un_b = np.tensordot(un_s, cnts, axes=([1], [0]))  # (3, 8)
            per_seed_vals = []
            for s_i in range(tp_b.shape[0]):
                pos_c = un_b[s_i] > 0
                if not np.any(pos_c):
                    per_seed_vals.append(float("nan"))
                else:
                    per_seed_vals.append(float(np.mean(tp_b[s_i, pos_c] / un_b[s_i, pos_c])))
            im_scores[b] = float(np.mean(per_seed_vals))
        finite_im = im_scores[np.isfinite(im_scores)]
        te_arr = te_cm_by_mp[(mod, "P1")]
        gr_scores = np.array([m8_pooled(te_arr[row_i]) for row_i in gr_boot_idx], dtype=np.float64)
        se_im = float(np.std(finite_im, ddof=1)) if len(finite_im) > 1 else None
        se_gr = float(np.std(gr_scores, ddof=1))
        ratio = (se_gr / se_im) if (se_im is not None and se_im > 0.0) else None
        out_summary["floodnet"]["diagnostics"]["icc1_and_se_ratio_P1"][mod] = {
            "icc1_mean": round(float(np.mean(iccs)), 4),
            "icc1_per_seed": [round(float(x), 4) for x in iccs],
            "se_image_boot": round(se_im, 6) if se_im is not None else None,
            "se_group_boot": round(se_gr, 6),
            "se_ratio_group_over_image": round(ratio, 4) if ratio is not None else None,
            "n_valid_image_draws": int(len(finite_im)),
        }
        print(f"  {mod:13s}: ICC(1)={np.mean(iccs):.3f} | SE_grp={se_gr:.5f}, SE_img={se_im:.5f}, ratio={ratio:.2f}x")

    # 10-class P1 empty-union count across the 5,000 test draws
    empty_c1, empty_c3 = 0, 0
    arr_dl = te_cm_by_mp[("DeepLabV3_R50", "P1")][:, 0]
    for row_i in fix_idx:
        cm_d = arr_dl[row_i].sum(axis=0)
        tp = np.diag(cm_d); u = cm_d.sum(1) + cm_d.sum(0) - tp
        if u[1] == 0: empty_c1 += 1
        if u[3] == 0: empty_c3 += 1
    out_summary["floodnet"]["diagnostics"]["empty_union_10cls_P1_5000"] = {"C1_zero_union": empty_c1, "C3_zero_union": empty_c3}

    # U-Net exact C7 & C8 TP/pred audit
    unet_tp_audit = {}
    for prot in ("P0", "P1", "P1_prime"):
        for si in (1, 2, 3):
            r = fdat["runs"][f"UNet_R34__{prot}__seed{si}"]
            tot = sum(np.asarray(m, dtype=np.int64) for m in r["test_group_cms"].values())
            unet_tp_audit[f"{prot}_s{si}"] = {
                "c7_tp": int(tot[7, 7]), "c7_pred": int(tot[:, 7].sum()),
                "c8_tp": int(tot[8, 8]), "c8_pred": int(tot[:, 8].sum()),
            }
    out_summary["floodnet"]["diagnostics"]["unet_c7_c8_pixel_audit"] = unet_tp_audit

    print("\n=== 3. FloodNet Table 5 Supplementary Split A-C (Crosswalk S1-S3) & P1-vs-Split C Shared-391 Check ===", flush=True)
    split_label_map = {"S1": "Split A", "S2": "Split B", "S3": "Split C"}
    s3_val_grps_by_mod: Dict[str, Dict[str, Any]] = {}
    for entry in fdat["supplementary_single_seed"]:
        va_tot = sum(np.asarray(m, dtype=np.int64) for m in entry["val_group_cms"].values())
        te_tot = sum(np.asarray(m, dtype=np.int64) for m in entry["test_group_cms"].values())
        va_m8 = cm_macro_iou_union_pos(va_tot, sup8)
        te_m8 = cm_macro_iou_union_pos(te_tot, sup8)
        sp_lbl = split_label_map.get(entry["split"], entry["split"])
        out_summary["floodnet"]["sensitivity_splits_ABC"].append({
            "model": entry["model"],
            "split": sp_lbl,
            "crosswalk_code": entry["split"],
            "selected_epoch": entry["selected_epoch"],
            "val_miou8": round(va_m8, 6),
            "test_miou8": round(te_m8, 6),
        })
        if entry["split"] == "S3":
            s3_val_grps_by_mod[entry["model"]] = entry["val_group_cms"]
        print(f"  {entry['model']:13s} {sp_lbl:7s} [{entry['split']}] (ep {entry['selected_epoch']:2d}): Val={va_m8:.4f}  Test={te_m8:.4f}")

    # P1 vs Split C (crosswalk S3) on shared 391 validation images ({G03, G07, G25})
    for mod in ("SegFormer_B1", "DeepLabV3_R50"):
        p1_s1 = fdat["runs"][f"{mod}__P1__seed1"]
        p1_vg = p1_s1["val_group_cms"]
        s3_vg = s3_val_grps_by_mod[mod]
        shared_g = sorted(set(p1_vg.keys()) & set(s3_vg.keys()))
        p1_full = cm_macro_iou_union_pos(sum(np.asarray(m, dtype=np.int64) for m in p1_vg.values()), sup8)
        s3_full = cm_macro_iou_union_pos(sum(np.asarray(m, dtype=np.int64) for m in s3_vg.values()), sup8)
        p1_sh = cm_macro_iou_union_pos(sum(np.asarray(p1_vg[g], dtype=np.int64) for g in shared_g), sup8)
        s3_sh = cm_macro_iou_union_pos(sum(np.asarray(s3_vg[g], dtype=np.int64) for g in shared_g), sup8)
        out_summary["floodnet"]["p1_vs_splitC_shared391"][mod] = {
            "shared_groups": shared_g,
            "p1_full_val": round(p1_full, 6), "splitC_full_val": round(s3_full, 6),
            "full_val_diff_p1_minus_splitC": round(p1_full - s3_full, 6),
            "p1_shared391_val": round(p1_sh, 6), "splitC_shared391_val": round(s3_sh, 6),
            "shared391_diff_p1_minus_splitC": round(p1_sh - s3_sh, 6),
        }
        print(
            f"  P1 vs Split C {mod:13s} (shared {shared_g}): full Val diff={p1_full-s3_full:+.4f} "
            f"({p1_full:.4f} vs {s3_full:.4f}) -> shared-391 diff={p1_sh-s3_sh:+.4f} ({p1_sh:.4f} vs {s3_sh:.4f})"
        )

    # =========================================================================
    # PART 2: SEADRONESSEE TABLES 2-3 & EXACT 6,435-STATE MULTINOMIAL BOOTSTRAP
    # =========================================================================
    test_grps = list(npz["test_groups"])
    val_grps = list(npz["val_groups"])
    n_te, n_va = len(test_grps), len(val_grps)
    ones8 = np.ones(n_te, dtype=np.int64)
    ones6 = np.ones(n_va, dtype=np.int64)

    # Bit-for-bit sparse TP self-check
    gt_chk, sc_chk, gi_chk, tb_chk = _get_cls_slice(npz, "test__FasterRCNN_R50_FPN__P1__s1", 0)
    sp_val, _ = _ap10_sparse(_prepare_sparse_tp(sc_chk, gi_chk, tb_chk, n_te), ones8, int(gt_chk.sum()))
    ref_val = _ap10_full_reference(sc_chk, gi_chk, tb_chk, ones8, int(gt_chk.sum()))
    assert abs(sp_val - ref_val) < 1e-12

    print("\n=== 4. SeaDronesSee Table 3 (recomputed from bundled COCO match cache) ===", flush=True)
    pt_ap5: Dict[Tuple[str, str], np.ndarray] = {}
    pt_ap5_020: Dict[Tuple[str, str], np.ndarray] = {}
    val_scalar_mean: Dict[Tuple[str, str], float] = {}
    for mod in SEA_MODELS:
        for prot in ("P0", "P1"):
            ap5_s = np.zeros((3, 5), dtype=np.float64)
            ap50_s = np.zeros((3, 5), dtype=np.float64)
            val_m = []
            for si in range(3):
                ap5_s[si], ap50_s[si] = _eval_run_mults(npz, f"test__{mod}__{prot}__s{si+1}", ones8, n_te)
                if prot == "P1":
                    vp5, _ = _eval_run_mults(npz, f"valP1__{mod}__s{si+1}", ones6, n_va)
                    val_m.append(float(np.mean(vp5)))
                else:
                    val_m.append(float(sdat["runs"][f"{mod}__P0__seed{si+1}"]["val_map"]))
            pt_ap5[(mod, prot)] = ap5_s
            val_scalar_mean[(mod, prot)] = float(np.mean(val_m))
            te_m = np.mean(ap5_s, axis=1)
            out_summary["seadronessee"]["summary_scores"][f"{mod}__{prot}"] = {
                "val_map_mean": round(val_scalar_mean[(mod, prot)], 6),
                "test_map_mean": round(float(np.mean(te_m)), 6),
                "test_map_sd": round(float(np.std(te_m, ddof=1)), 6),
                "test_ap50_mean": round(float(np.mean(ap50_s)), 6),
                "per_seed_test_map": [round(float(x), 6) for x in te_m],
            }
            print(
                f"  {mod:18s} {prot}: Val={val_scalar_mean[(mod, prot)]:.4f}  Test={np.mean(te_m):.4f} "
                f"(SD={np.std(te_m, ddof=1):.4f})  AP50={np.mean(ap50_s):.4f}"
            )
            if mod == "FasterRCNN_R50_FPN":
                a020 = np.zeros((3, 5), dtype=np.float64)
                for si in range(3):
                    a020[si], _ = _eval_run_mults(npz, f"test__{mod}__{prot}__s{si+1}", ones8, n_te, score_min=0.20)
                pt_ap5_020[(mod, prot)] = a020

    # 6-choose-3 validation subset audit
    print("\n=== 5. SeaDronesSee 6-choose-3 Validation Subset Audit ===", flush=True)
    n_5cls, n_fcos_rev, n_all3_up, n_both = 0, 0, 0, 0
    full_val_means = {mod: val_scalar_mean[(mod, "P1")] for mod in SEA_MODELS}
    prep_lr1 = [_prepare_sparse_tp(*_get_cls_slice(npz, "valLR__FCOS__lr1e-4", ci)[1:], n_va) for ci in range(5)]
    prep_lr3 = [_prepare_sparse_tp(*_get_cls_slice(npz, "valLR__FCOS__lr3e-4", ci)[1:], n_va) for ci in range(5)]
    gt_val5 = np.stack([npz["valLR__FCOS__lr1e-4__gt"][ci] for ci in range(5)], axis=0)
    prep_val_p1 = {
        (mod, si): [_prepare_sparse_tp(*_get_cls_slice(npz, f"valP1__{mod}__s{si+1}", ci)[1:], n_va) for ci in range(5)]
        for mod in SEA_MODELS for si in range(3)
    }
    for sub in itertools.combinations(range(n_va), 3):
        m6 = np.zeros(n_va, dtype=np.int64)
        for idx in sub:
            m6[idx] = 1
        ngs = gt_val5 @ m6
        if np.any(ngs == 0):
            continue
        n_5cls += 1
        m_lr1 = float(np.mean([_ap10_sparse(prep_lr1[ci], m6, int(ngs[ci]))[0] for ci in range(5)]))
        m_lr3 = float(np.mean([_ap10_sparse(prep_lr3[ci], m6, int(ngs[ci]))[0] for ci in range(5)]))
        rev = (m_lr3 - m_lr1) < 0.0
        if rev:
            n_fcos_rev += 1
        up_all = all(
            float(np.mean([np.mean([_ap10_sparse(prep_val_p1[(mod, si)][ci], m6, int(ngs[ci]))[0] for ci in range(5)]) for si in range(3)])) > full_val_means[mod]
            for mod in SEA_MODELS
        )
        if up_all:
            n_all3_up += 1
        if rev and up_all:
            n_both += 1
    out_summary["seadronessee"]["val_6choose3_audit"] = {
        "n_subsets_total": 20, "n_all5cls": n_5cls, "n_fcos_lr_reversed": n_fcos_rev,
        "n_all3_models_val_higher": n_all3_up, "n_both_reversed_and_all3_higher": n_both,
    }
    print(f"  All-5-class subsets: {n_5cls}/20 | FCOS LR reversed: {n_fcos_rev}/{n_5cls} | All-3 higher: {n_all3_up}/{n_5cls} (both: {n_both}/{n_5cls})")

    # Exact 462-state 6-group validation bootstrap for FCOS first-seed LR flip rate
    val_states_6, val_probs_6 = _exact_multinomial_states(n_va)
    val_state_to_idx = {tuple(int(v) for v in row): idx for idx, row in enumerate(val_states_6)}
    fcos_flip_mask = np.zeros(len(val_states_6), dtype=bool)
    fcos_all5_mask = np.zeros(len(val_states_6), dtype=bool)
    for ui, mv in enumerate(val_states_6):
        ngs = gt_val5 @ mv
        pos_c = [ci for ci in range(5) if int(ngs[ci]) > 0]
        fcos_all5_mask[ui] = (len(pos_c) == 5)
        if pos_c:
            m1 = float(np.mean([_ap10_sparse(prep_lr1[ci], mv, int(ngs[ci]))[0] for ci in pos_c]))
            m3 = float(np.mean([_ap10_sparse(prep_lr3[ci], mv, int(ngs[ci]))[0] for ci in pos_c]))
            fcos_flip_mask[ui] = (m3 < m1)
    out_summary["seadronessee"]["val_boot6_fcos_flip"] = {
        "n_val_states": int(len(val_states_6)),
        "exact_flip_prob_all_draws_pct": round(100.0 * float(np.sum(val_probs_6[fcos_flip_mask])), 4),
        "exact_flip_prob_all5_cond_pct": round(
            100.0 * float(np.sum(val_probs_6[fcos_flip_mask & fcos_all5_mask])) / float(np.sum(val_probs_6[fcos_all5_mask])),
            4,
        ),
        "n_unweighted_flip_states": int(np.sum(fcos_flip_mask)),
    }
    print(
        f"  Exact 6-group val bootstrap FCOS LR flip mass: "
        f"{out_summary['seadronessee']['val_boot6_fcos_flip']['exact_flip_prob_all_draws_pct']:.2f}% "
        f"(unweighted {int(np.sum(fcos_flip_mask))}/{len(val_states_6)})"
    )

    # Table S3D: All 6 models first-seed P1 LR checkpoint screening stability
    print("\n=== 5b. Table S3D: First-Seed P1 LR Checkpoint Screening Stability (All 6 Models) ===", flush=True)
    lr6 = recompute_validation_lr_screening(data_dir)
    out_summary["validation_lr_screening_6models"] = lr6
    for mod, r in lr6.items():
        extra = (
            f"omit-G25={r['flips_without_G25']}/{r['ordered_without_G25']}"
            if r["dataset"] == "FloodNet"
            else f"3-video={r['flips_triples_complete']}/{r['triples_complete']}"
        )
        print(
            f"  {mod:18s} ({r['chosen_lr']:g} ep{r['chosen_epoch']:2d} vs {r['other_lr']:g} ep{r['other_epoch']:2d}): "
            f"adv={r['advantage']:+.6f} | flip={r['flip_ordered']}/{r['total_ordered']} ({r['flip_pct']:.2f}%) | "
            f"LOCO={r['loco_flips']}/{r['loco_total']} | {extra}"
        )

    # Table S3E: SeaDronesSee 389-frame matched validation contrast (fixed-weight post-hoc diagnostic)
    print("\n=== 5c. Table S3E: SeaDronesSee 389-Frame Matched Validation Contrast (Fixed-Weight Post-Hoc) ===", flush=True)
    sh389 = recompute_seadronessee_shared389_contrast(data_dir)
    out_summary["seadronessee"]["shared389_val_contrast"] = sh389
    print(
        f"  Shared frames={sh389['n_shared_frames']} across {sh389['n_val_videos']} videos | "
        f"P0 train frames in same videos={sh389['p0_train_frames_in_val_videos_total']} (P1=0) | "
        f"P0 nearest train median={sh389['p0_nearest_same_video_train_median_s']:.4f} s "
        f"({sh389['p0_nearest_same_video_train_le_1s_count']}/{sh389['n_shared_frames']} <= 1 s)"
    )
    for mod in SEA_MODELS:
        rm = sh389["models"][mod]
        print(
            f"  {mod:18s}: P0={rm['val_shared_P0']:.4f}, P1={rm['val_shared_P1']:.4f}, "
            f"diff={rm['shared_gap_P0_minus_P1']:+.4f} | LOCO=[{rm['loco_range'][0]:.4f}, {rm['loco_range'][1]:.4f}] "
            f"({rm['loco_positive']}/{rm['loco_total']}) | 462-state Bonf CI={rm['bonferroni_sim_ci']} "
            f"(nonpos={rm['boot_nonpositive_mass']:.4f})"
        )

    if fast:
        print(f"\n(--fast mode finished in {time.perf_counter() - t0:.2f} s; skipped exact 6,435-state SeaDronesSee bootstrap.)")
        return out_summary

    # =========================================================================
    # PART 3: EXACT 6,435-STATE MULTINOMIAL + 2,972,970-STATE TWO-SAMPLE + 5,000-DRAW MC + EXACT 8/7 SWAPS
    # =========================================================================
    exact_states, exact_probs = _exact_multinomial_states(n_te)
    state_to_idx = {tuple(int(v) for v in row): idx for idx, row in enumerate(exact_states)}
    test_mults_mc = npz["test_boot_mults"].astype(np.int64)
    mc_idx = np.array([state_to_idx[tuple(int(v) for v in row)] for row in test_mults_mc], dtype=np.int64)

    val_mults = npz["val_boot_mults"].astype(np.int64)
    inv_v = np.array([val_state_to_idx[tuple(int(v) for v in row)] for row in val_mults], dtype=np.int64)

    print(
        f"\n=== 6. SeaDronesSee Exact 6,435-State & 2,972,970-State Bootstrap (+ 5,000-draw MC & {len(val_states_6)} exact val states) ===",
        flush=True,
    )
    ap5_ex: Dict[Tuple[str, str], np.ndarray] = {}
    ap5_ex_f020: Dict[str, np.ndarray] = {}
    for mod in SEA_MODELS:
        for prot in ("P0", "P1"):
            arr = np.full((len(exact_states), 3, 5), np.nan, dtype=np.float64)
            arr020 = np.full((len(exact_states), 3, 5), np.nan, dtype=np.float64) if mod == "FasterRCNN_R50_FPN" else None
            for si in range(3):
                pfx = f"test__{mod}__{prot}__s{si+1}"
                for ci in range(5):
                    gt_g, sc, gi, tb = _get_cls_slice(npz, pfx, ci)
                    prep = _prepare_sparse_tp(sc, gi, tb, n_te)
                    prep020 = _prepare_sparse_tp(sc, gi, tb, n_te, score_min=0.20) if arr020 is not None else None
                    ngs = exact_states @ gt_g
                    for ui, mv in enumerate(exact_states):
                        ng = int(ngs[ui])
                        if ng > 0:
                            arr[ui, si, ci], _ = _ap10_sparse(prep, mv, ng)
                            if prep020 is not None:
                                arr020[ui, si, ci], _ = _ap10_sparse(prep020, mv, ng)
            ap5_ex[(mod, prot)] = arr
            if arr020 is not None:
                ap5_ex_f020[prot] = arr020

    # P1 validation exact 462-state multinomial evaluation (powers BOTH 5,000-draw MC AND exact 2,972,970 two-sample CIs)
    val_ap5_ex: Dict[str, np.ndarray] = {}
    for mod in SEA_MODELS:
        varr = np.full((len(val_states_6), 3, 5), np.nan, dtype=np.float64)
        for si in range(3):
            pfx = f"valP1__{mod}__s{si+1}"
            for ci in range(5):
                gt_g, sc, gi, tb = _get_cls_slice(npz, pfx, ci)
                prep = _prepare_sparse_tp(sc, gi, tb, n_va)
                ngs = val_states_6 @ gt_g
                for ui, mv in enumerate(val_states_6):
                    ng = int(ngs[ui])
                    if ng > 0:
                        varr[ui, si, ci], _ = _ap10_sparse(prep, mv, ng)
        val_ap5_ex[mod] = varr

    # Helper for exact weighted family summaries
    def _fam_exact(items: List[Tuple[str, float, np.ndarray]], weights: np.ndarray, m_fam: int = 3) -> Dict[str, Any]:
        ql = 0.05 / (2.0 * m_fam)
        qh = 1.0 - ql
        prs = [_weighted_two_sided_p(vals, weights) for _, _, vals in items]
        phs = holm_adjust(prs)
        return {
            k: {
                "point_diff": round(float(pt), 6),
                "bonferroni_sim_ci": [round(_weighted_quantile(vals, weights, ql), 4), round(_weighted_quantile(vals, weights, qh), 4)],
                "p_raw": round(float(pr), 5),
                "p_holm": round(float(ph), 5),
            }
            for (k, pt, vals), pr, ph in zip(items, prs, phs)
        }

    # Exact presence masks on the 6,435 states
    gt_mat_te = np.stack([npz["test__FasterRCNN_R50_FPN__P0__s1__gt"][ci] for ci in range(5)], axis=1)  # (8, 5)
    pres_ex = (exact_states @ gt_mat_te) > 0  # (6435, 5)
    mask_c5_ex = np.all(pres_ex, axis=1)
    # 4-class excluding life-saving (index 3): swimmer(0), boat(1), jetski(2), buoy(4)
    mask_c4_ex = np.all(pres_ex[:, [0, 1, 2, 4]], axis=1)
    mask_c5_mc = mask_c5_ex[mc_idx]
    mask_c4_mc = mask_c4_ex[mc_idx]
    out_summary["seadronessee"]["complete5_exact_prob"] = round(float(exact_probs[mask_c5_ex].sum()), 6)
    out_summary["seadronessee"]["complete4_exact_prob"] = round(float(exact_probs[mask_c4_ex].sum()), 6)
    out_summary["seadronessee"]["complete5_mc_count"] = int(mask_c5_mc.sum())
    out_summary["seadronessee"]["complete4_mc_count"] = int(mask_c4_mc.sum())
    print(
        f"  Complete-5 exact mass = {exact_probs[mask_c5_ex].sum():.5f} (MC {int(mask_c5_mc.sum())}/5000) | "
        f"Complete-4 (excl. LS) exact mass = {exact_probs[mask_c4_ex].sum():.5f} (MC {int(mask_c4_mc.sum())}/5000)"
    )

    # Evaluate all 7 support regimes (both exact 6,435 and 5,000-draw MC)
    regimes_spec = [
        ("available_5", [0, 1, 2, 3, 4], [0, 1, 2], None),
        ("complete_5", [0, 1, 2, 3, 4], [0, 1, 2], "c5"),
        ("available_4_no_ls", [0, 1, 2, 4], [0, 1, 2], None),
        ("complete_4_no_ls", [0, 1, 2, 4], [0, 1, 2], "c4"),
        ("complete_5_excl_s1", [0, 1, 2, 3, 4], [1, 2], "c5"),
        ("complete_4_excl_s1", [0, 1, 2, 4], [1, 2], "c4"),
        ("common_2_swim_boat", [0, 1], [0, 1, 2], None),
    ]
    for rname, cls_idx, seed_idx, cond in regimes_spec:
        ex_items, mc_items = [], []
        if cond == "c5":
            ex_sel, mc_sel = mask_c5_ex, mask_c5_mc
        elif cond == "c4":
            ex_sel, mc_sel = mask_c4_ex, mask_c4_mc
        else:
            ex_sel = np.ones(len(exact_states), dtype=bool)
            mc_sel = np.ones(len(mc_idx), dtype=bool)
        for mod in SEA_MODELS:
            pt0 = float(np.mean(pt_ap5[(mod, "P0")][np.ix_(seed_idx, cls_idx)]))
            pt1 = float(np.mean(pt_ap5[(mod, "P1")][np.ix_(seed_idx, cls_idx)]))
            d_ex = (
                np.mean(np.nanmean(ap5_ex[(mod, "P0")][:, seed_idx, :][:, :, cls_idx], axis=2), axis=1)
                - np.mean(np.nanmean(ap5_ex[(mod, "P1")][:, seed_idx, :][:, :, cls_idx], axis=2), axis=1)
            )
            ex_items.append((mod, pt0 - pt1, d_ex[ex_sel]))
            mc_items.append((mod, pt0 - pt1, d_ex[mc_idx][mc_sel]))
        out_summary["seadronessee"]["support_regimes_exact6435"][rname] = _fam_exact(ex_items, exact_probs[ex_sel], 3)
        out_summary["seadronessee"]["support_regimes_mc5000"][rname] = _fam_mc(mc_items, 3)

    # Print all 6 support regimes (exact 6,435)
    print("\n=== 7. SeaDronesSee Support-Regime Sensitivity (Exact 6,435 Multinomial vs 5,000 MC) ===", flush=True)
    for rname in [x[0] for x in regimes_spec]:
        ex_r = out_summary["seadronessee"]["support_regimes_exact6435"][rname]
        mc_r = out_summary["seadronessee"]["support_regimes_mc5000"][rname]
        parts = [f"{m.split('_')[0]}:{ex_r[m]['point_diff']:+.4f} {ex_r[m]['bonferroni_sim_ci']} (pH={ex_r[m]['p_holm']:.4f}, MC={mc_r[m]['p_holm']:.4f})" for m in SEA_MODELS]
        print(f"  {rname:20s} | " + " ; ".join(parts))

    # Exact 8-group (256) and 7-cluster (128, merging proximate test pair DJI_0039 + DJI_0041) pooled swaps on SeaDronesSee
    idx_0039 = next(i for i, g in enumerate(test_grps) if "0039" in str(g))
    idx_0041 = next(i for i, g in enumerate(test_grps) if "0041" in str(g))
    clusters_8 = [[i] for i in range(8)]
    clusters_7 = [[i] for i in range(8) if i not in (idx_0039, idx_0041)] + [[idx_0039, idx_0041]]

    for sw_label, cluster_list in (("exact_8grp_256", clusters_8), ("exact_7cluster_merge39_41_128", clusters_7)):
        sw_p_raw = []
        sw_res = {}
        G_sw = len(cluster_list)
        for mod in SEA_MODELS:
            preps_sw = {}
            for si in range(3):
                for ci in range(5):
                    gt_g, sc0, gi0, tb0 = _get_cls_slice(npz, f"test__{mod}__P0__s{si+1}", ci)
                    _, sc1, gi1, tb1 = _get_cls_slice(npz, f"test__{mod}__P1__s{si+1}", ci)
                    # Pre-merge P0 & P1 sorted once per (si, ci) with a 1-bit source flag (0=P0, 1=P1)
                    sc_cat = np.concatenate([sc0, sc1])
                    gi_cat = np.concatenate([gi0, gi1])
                    tb_cat = np.concatenate([tb0, tb1])
                    src_cat = np.concatenate([np.zeros(len(sc0), dtype=np.uint8), np.ones(len(sc1), dtype=np.uint8)])
                    ord_c = np.argsort(-sc_cat, kind="mergesort")
                    # Keep slot index in 0..15: slot = 2*g + src (P0 on g -> 2g, P1 on g -> 2g+1)
                    slot_cat = (2 * gi_cat[ord_c] + src_cat[ord_c]).astype(np.uint8)
                    prep16 = _prepare_sparse_tp(sc_cat[ord_c], slot_cat, tb_cat[ord_c], 16)
                    preps_sw[(si, ci)] = (int(gt_g.sum()), prep16)

            def _eval_pooled_swap(swap_bits: Tuple[int, ...]) -> float:
                m_a = np.zeros(16, dtype=np.int64)
                m_b = np.zeros(16, dtype=np.int64)
                for c_idx, grp_members in enumerate(cluster_list):
                    sw = swap_bits[c_idx]
                    for g in grp_members:
                        if sw == 0:
                            m_a[2 * g] = 1
                            m_b[2 * g + 1] = 1
                        else:
                            m_a[2 * g + 1] = 1
                            m_b[2 * g] = 1
                arm_a_s, arm_b_s = [], []
                for si in range(3):
                    ap_a, ap_b = [], []
                    for ci in range(5):
                        n_gt, p16 = preps_sw[(si, ci)]
                        ap_a.append(_ap10_sparse(p16, m_a, n_gt)[0])
                        ap_b.append(_ap10_sparse(p16, m_b, n_gt)[0])
                    arm_a_s.append(float(np.mean(ap_a)))
                    arm_b_s.append(float(np.mean(ap_b)))
                return float(np.mean(arm_a_s) - np.mean(arm_b_s))

            obs_sw = _eval_pooled_swap(tuple([0] * G_sw))
            diffs = []
            for tail in itertools.product((0, 1), repeat=G_sw - 1):
                d = _eval_pooled_swap((0,) + tail)
                diffs.append(d)
                diffs.append(-d)
            p_sw = float(np.mean(np.abs(diffs) >= abs(obs_sw) - 1e-12))
            sw_p_raw.append(p_sw)
            sw_res[mod] = {"obs_diff": round(obs_sw, 6), "p_raw": round(p_sw, 5)}
        for mod, ph in zip(SEA_MODELS, holm_adjust(sw_p_raw)):
            sw_res[mod]["p_holm"] = round(float(ph), 5)
        out_summary["seadronessee"]["exact_swaps"][sw_label] = sw_res
        print(f"  {sw_label:30s} | " + " ; ".join(f"{m.split('_')[0]}:{sw_res[m]['obs_diff']:+.4f} (p={sw_res[m]['p_raw']:.4f}, pH={sw_res[m]['p_holm']:.4f})" for m in SEA_MODELS))

    # Table 4 primary protocol contrasts (exact 6,435 + exact 2,972,970 two-sample + 5,000 MC)
    a2_p0_ex = _fam_exact([(m, val_scalar_mean[(m, "P0")] - float(np.mean(pt_ap5[(m, "P0")])), val_scalar_mean[(m, "P0")] - np.mean(np.nanmean(ap5_ex[(m, "P0")], axis=2), axis=1)) for m in SEA_MODELS], exact_probs, 3)
    a2_p1_fix_ex = _fam_exact([(m, val_scalar_mean[(m, "P1")] - float(np.mean(pt_ap5[(m, "P1")])), val_scalar_mean[(m, "P1")] - np.mean(np.nanmean(ap5_ex[(m, "P1")], axis=2), axis=1)) for m in SEA_MODELS], exact_probs, 3)
    joint_probs_sea = (val_probs_6[:, None] * exact_probs[None, :]).ravel()
    a2_p1_2s_ex_items = [
        (
            m,
            val_scalar_mean[(m, "P1")] - float(np.mean(pt_ap5[(m, "P1")])),
            (np.mean(np.nanmean(val_ap5_ex[m], axis=2), axis=1)[:, None] - np.mean(np.nanmean(ap5_ex[(m, "P1")], axis=2), axis=1)[None, :]).ravel(),
        )
        for m in SEA_MODELS
    ]
    a2_p1_2s_ex = _fam_exact(a2_p1_2s_ex_items, joint_probs_sea, 3)
    support_diag: Dict[str, Any] = {}
    for m, _, d_flat in a2_p1_2s_ex_items:
        sd_m = _two_sample_support_diagnostics(
            val_ap5_ex[m], ap5_ex[(m, "P1")], val_probs_6, exact_probs, inv_v, mc_idx
        )
        support_diag[m] = sd_m
        a2_p1_2s_ex[m]["sign_change_prob_pct"] = sd_m["exact_sign_change_prob_pct"]
        a2_p1_2s_ex[m]["avail_nonpos_prob_pct"] = round(100.0 * float(np.sum(joint_probs_sea[d_flat <= 0.0])), 4)
    out_summary["seadronessee"]["twosample_exact2972970"] = a2_p1_2s_ex
    out_summary["seadronessee"]["twosample_support_diagnostics"] = support_diag
    print("\n=== 7b. SeaDronesSee Exact 2,972,970-State (462 x 6,435) Two-Sample P1 Val-Test CIs ===", flush=True)
    for m in SEA_MODELS:
        r2s = a2_p1_2s_ex[m]
        sd_m = support_diag[m]
        print(
            f"  {m:18s}: pt={r2s['point_diff']:+.4f} CI={r2s['bonferroni_sim_ci']} "
            f"(p_raw={r2s['p_raw']:.4f}, p_H={r2s['p_holm']:.4f}, "
            f"avail_vs_shared_sign_change={sd_m['exact_sign_change_prob_pct']:.4f}% "
            f"[MC {sd_m['mc_sign_change_count']}/{sd_m['mc_draws']}={sd_m['mc_sign_change_prob_pct']:.2f}%], "
            f"support_mismatch={sd_m['exact_mismatch_prob_pct']:.2f}%)"
        )

    a2_p0_mc = _fam_mc([(m, val_scalar_mean[(m, "P0")] - float(np.mean(pt_ap5[(m, "P0")])), val_scalar_mean[(m, "P0")] - np.mean(np.nanmean(ap5_ex[(m, "P0")], axis=2), axis=1)[mc_idx]) for m in SEA_MODELS], 3)
    a2_p1_fix_mc = _fam_mc([(m, val_scalar_mean[(m, "P1")] - float(np.mean(pt_ap5[(m, "P1")])), val_scalar_mean[(m, "P1")] - np.mean(np.nanmean(ap5_ex[(m, "P1")], axis=2), axis=1)[mc_idx]) for m in SEA_MODELS], 3)
    a2_p1_2s_mc_items = [(m, val_scalar_mean[(m, "P1")] - float(np.mean(pt_ap5[(m, "P1")])), np.mean(np.nanmean(val_ap5_ex[m], axis=2), axis=1)[inv_v] - np.mean(np.nanmean(ap5_ex[(m, "P1")], axis=2), axis=1)[mc_idx]) for m in SEA_MODELS]
    a2_p1_2s_mc = _fam_mc(a2_p1_2s_mc_items, 3)
    for m, _, d_mc in a2_p1_2s_mc_items:
        a2_p1_2s_mc[m]["sign_change_prob_pct"] = support_diag[m]["mc_sign_change_prob_pct"]
        a2_p1_2s_mc[m]["avail_nonpos_prob_pct"] = round(100.0 * float(np.mean(d_mc <= 0.0)), 4)

    for mod in SEA_MODELS:
        out_summary["seadronessee"]["protocol_contrasts_exact6435"][mod] = {
            "A1_avail5": out_summary["seadronessee"]["support_regimes_exact6435"]["available_5"][mod],
            "A1_complete5": out_summary["seadronessee"]["support_regimes_exact6435"]["complete_5"][mod],
            "A2_P0_fixed": a2_p0_ex[mod],
            "A2_P1_fixed": a2_p1_fix_ex[mod],
            "A2_P1_twosample_exact2972970": a2_p1_2s_ex[mod],
        }
        out_summary["seadronessee"]["protocol_contrasts_mc5000"][mod] = {
            "A1_avail5": out_summary["seadronessee"]["support_regimes_mc5000"]["available_5"][mod],
            "A1_complete5": out_summary["seadronessee"]["support_regimes_mc5000"]["complete_5"][mod],
            "A2_P0_fixed": a2_p0_mc[mod],
            "A2_P1_fixed": a2_p1_fix_mc[mod],
            "A2_P1_twosample": a2_p1_2s_mc[mod],
        }

    # Pre-0.20 AND Post-0.20 3-pair interactions (Exact 6,435 + 5,000 MC)
    d_f_raw = np.mean(np.nanmean(ap5_ex[("FasterRCNN_R50_FPN", "P0")], axis=2), axis=1) - np.mean(np.nanmean(ap5_ex[("FasterRCNN_R50_FPN", "P1")], axis=2), axis=1)
    d_f020 = np.mean(np.nanmean(ap5_ex_f020["P0"], axis=2), axis=1) - np.mean(np.nanmean(ap5_ex_f020["P1"], axis=2), axis=1)
    d_fcos = np.mean(np.nanmean(ap5_ex[("FCOS_R50_FPN", "P0")], axis=2), axis=1) - np.mean(np.nanmean(ap5_ex[("FCOS_R50_FPN", "P1")], axis=2), axis=1)
    d_detr = np.mean(np.nanmean(ap5_ex[("DeformableDETR_R50", "P0")], axis=2), axis=1) - np.mean(np.nanmean(ap5_ex[("DeformableDETR_R50", "P1")], axis=2), axis=1)

    pt_f_raw = float(np.mean(pt_ap5[("FasterRCNN_R50_FPN", "P0")]) - np.mean(pt_ap5[("FasterRCNN_R50_FPN", "P1")]))
    pt_f020 = float(np.mean(pt_ap5_020[("FasterRCNN_R50_FPN", "P0")]) - np.mean(pt_ap5_020[("FasterRCNN_R50_FPN", "P1")]))
    pt_fcos = float(np.mean(pt_ap5[("FCOS_R50_FPN", "P0")]) - np.mean(pt_ap5[("FCOS_R50_FPN", "P1")]))
    pt_detr = float(np.mean(pt_ap5[("DeformableDETR_R50", "P0")]) - np.mean(pt_ap5[("DeformableDETR_R50", "P1")]))

    out_summary["seadronessee"]["pre020_interactions_exact6435"] = _fam_exact([
        ("Faster-FCOS", pt_f_raw - pt_fcos, d_f_raw - d_fcos),
        ("Faster-DETR", pt_f_raw - pt_detr, d_f_raw - d_detr),
        ("FCOS-DETR", pt_fcos - pt_detr, d_fcos - d_detr),
    ], exact_probs, 3)
    out_summary["seadronessee"]["pre020_interactions_mc5000"] = _fam_mc([
        ("Faster-FCOS", pt_f_raw - pt_fcos, (d_f_raw - d_fcos)[mc_idx]),
        ("Faster-DETR", pt_f_raw - pt_detr, (d_f_raw - d_detr)[mc_idx]),
        ("FCOS-DETR", pt_fcos - pt_detr, (d_fcos - d_detr)[mc_idx]),
    ], 3)
    out_summary["seadronessee"]["faster_020_interactions_exact6435"] = _fam_exact([
        ("Faster020-FCOS", pt_f020 - pt_fcos, d_f020 - d_fcos),
        ("Faster020-DETR", pt_f020 - pt_detr, d_f020 - d_detr),
        ("FCOS-DETR", pt_fcos - pt_detr, d_fcos - d_detr),
    ], exact_probs, 3)
    out_summary["seadronessee"]["faster_020_interactions_mc5000"] = _fam_mc([
        ("Faster020-FCOS", pt_f020 - pt_fcos, (d_f020 - d_fcos)[mc_idx]),
        ("Faster020-DETR", pt_f020 - pt_detr, (d_f020 - d_detr)[mc_idx]),
        ("FCOS-DETR", pt_fcos - pt_detr, (d_fcos - d_detr)[mc_idx]),
    ], 3)
    out_summary["seadronessee"]["faster_020_minus_fcos_P1"] = {
        "per_seed": [round(float(np.mean(pt_ap5_020[("FasterRCNN_R50_FPN", "P1")][si]) - np.mean(pt_ap5[("FCOS_R50_FPN", "P1")][si])), 6) for si in range(3)],
        "mean": round(float(np.mean(pt_ap5_020[("FasterRCNN_R50_FPN", "P1")]) - np.mean(pt_ap5[("FCOS_R50_FPN", "P1")])), 6),
    }

    # Full 6-pair inter-model family on SeaDronesSee (P0 and P1, Exact 6,435 + 5,000 MC)
    pair_specs = [
        ("P0_Faster-FCOS", "P0", "FasterRCNN_R50_FPN", "FCOS_R50_FPN"),
        ("P0_Faster-DETR", "P0", "FasterRCNN_R50_FPN", "DeformableDETR_R50"),
        ("P0_FCOS-DETR", "P0", "FCOS_R50_FPN", "DeformableDETR_R50"),
        ("P1_Faster-FCOS", "P1", "FasterRCNN_R50_FPN", "FCOS_R50_FPN"),
        ("P1_Faster-DETR", "P1", "FasterRCNN_R50_FPN", "DeformableDETR_R50"),
        ("P1_FCOS-DETR", "P1", "FCOS_R50_FPN", "DeformableDETR_R50"),
    ]
    ex_6p, mc_6p = [], []
    for pname, prt, ma, mb in pair_specs:
        pt_d = float(np.mean(pt_ap5[(ma, prt)]) - np.mean(pt_ap5[(mb, prt)]))
        dv = np.mean(np.nanmean(ap5_ex[(ma, prt)], axis=2), axis=1) - np.mean(np.nanmean(ap5_ex[(mb, prt)], axis=2), axis=1)
        ex_6p.append((pname, pt_d, dv))
        mc_6p.append((pname, pt_d, dv[mc_idx]))
    out_summary["seadronessee"]["inter_model_6pair_exact6435"] = _fam_exact(ex_6p, exact_probs, 6)
    out_summary["seadronessee"]["inter_model_6pair_mc5000"] = _fam_mc(mc_6p, 6)
    out_summary["seadronessee"]["faster_minus_fcos_P0_bonf6_exact6435"] = out_summary["seadronessee"]["inter_model_6pair_exact6435"]["P0_Faster-FCOS"]["bonferroni_sim_ci"]
    out_summary["seadronessee"]["faster_minus_fcos_P0_bonf6_mc5000"] = out_summary["seadronessee"]["inter_model_6pair_mc5000"]["P0_Faster-FCOS"]["bonferroni_sim_ci"]

    print("\n=== 8. Pre-0.20 vs Post-0.20 Interactions & 6-Pair Inter-Model Contrasts (Exact 6,435) ===", flush=True)
    print("  Pre-0.20 Faster-FCOS exact6435:", out_summary["seadronessee"]["pre020_interactions_exact6435"]["Faster-FCOS"])
    print("  Pre-0.20 Faster-FCOS mc5000   :", out_summary["seadronessee"]["pre020_interactions_mc5000"]["Faster-FCOS"])
    print("  Post-0.20 Faster-FCOS exact6435:", out_summary["seadronessee"]["faster_020_interactions_exact6435"]["Faster020-FCOS"])
    print("  Post-0.20 Faster-FCOS mc5000   :", out_summary["seadronessee"]["faster_020_interactions_mc5000"]["Faster020-FCOS"])
    print("  Faster@0.20 - FCOS P1:", out_summary["seadronessee"]["faster_020_minus_fcos_P1"])
    print("  P0 Faster-FCOS (6-pair exact):", out_summary["seadronessee"]["inter_model_6pair_exact6435"]["P0_Faster-FCOS"])
    print("  P1 Faster-FCOS (6-pair exact):", out_summary["seadronessee"]["inter_model_6pair_exact6435"]["P1_Faster-FCOS"])
    print(f"Completed full evaluation-statistics reproduction in {time.perf_counter() - t0:.2f} s", flush=True)

    if save_json is not None:
        save_json.parent.mkdir(parents=True, exist_ok=True)
        save_json.write_text(json.dumps(out_summary, indent=2, allow_nan=False), encoding="utf-8")
        print(f"Saved full verified summary to {save_json}", flush=True)
    return out_summary


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--fast", action="store_true")
    ap.add_argument("--save-json", type=Path, default=None)
    args = ap.parse_args()
    run_reproduction(fast=args.fast, save_json=args.save_json)
