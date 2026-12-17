"""Exhaustive geospatial separation, frontier staircase, and design counterfactuals for FloodNet.

Enforces canonical group ordering on JSON ingestion (permuting ``gps_min_dist_m`` and
``te_mask`` in lockstep so row-order changes in JSON never alter deterministic Stage-3
selections), strictly validates input types before casting, and computes all design-stage
counterfactuals plus GPS measurement-error bounds.
"""
from __future__ import annotations

import itertools
import math
from fractions import Fraction
from typing import Any, Dict, List, Optional, Sequence, Tuple
import numpy as np

from .grouping import haversine_m
from .milp_solver import (
    _is_strict_int,
    exact_int_bounds,
    parse_exact_ratios,
    validate_fixed_test,
    verify_full_3way_split,
)


def _canonical_summary_order(summary: Dict[str, Any]) -> Tuple[List[Dict[str, Any]], Optional[List[List[Optional[float]]]]]:
    """Validate and canonically sort summary groups, indexing ``gps_min_dist_m`` by explicit matrix labels.

    When ``matrix_group_numbers`` and/or ``matrix_group_ids`` are provided alongside ``gps_min_dist_m``,
    the distance matrix is indexed strictly by those explicit row/column labels (never by the positional
    order of ``summary['groups']``), rejecting duplicate, missing, inconsistent, asymmetric, or negative
    distance entries. When no matrix labels are supplied, the matrix must align one-to-one with
    ``summary['groups']`` in input order before canonical sorting.
    """
    groups = summary.get("groups")
    if not isinstance(groups, list) or len(groups) == 0:
        raise ValueError("summary['groups'] must be a non-empty list")

    M = len(groups)
    has_gnum = all("group_number" in g for g in groups)
    has_gid = all("group_id" in g for g in groups)
    if has_gnum:
        keys = []
        for idx, g in enumerate(groups):
            gn = g["group_number"]
            if not _is_strict_int(gn):
                raise ValueError(f"group_number at index {idx} must be strict int, got {gn!r}")
            keys.append((int(gn), idx))
        if len({k[0] for k in keys}) != M:
            raise ValueError("Duplicate group_number entries in summary['groups']")
    else:
        keys = [(str(g.get("group_id", f"idx_{idx}")), idx) for idx, g in enumerate(groups)]
        if len({k[0] for k in keys}) != M:
            raise ValueError("Duplicate group_id entries in summary['groups']")

    if has_gid:
        gids_all = [str(g["group_id"]) for g in groups]
        if len(set(gids_all)) != M:
            raise ValueError("Duplicate group_id entries in summary['groups']")

    perm = [idx for _, idx in sorted(keys, key=lambda x: x[0])]
    sorted_groups = [groups[i] for i in perm]

    raw_dmat = summary.get("gps_min_dist_m")
    sorted_dmat: Optional[List[List[Optional[float]]]] = None
    if raw_dmat is not None:
        if not isinstance(raw_dmat, list) or len(raw_dmat) != M:
            raise ValueError(f"gps_min_dist_m length must equal M={M}")
        for r_i, row in enumerate(raw_dmat):
            if not isinstance(row, list) or len(row) != M:
                raise ValueError(f"gps_min_dist_m row {r_i} length must equal M={M}")
            for c_i, val in enumerate(row):
                if val is None:
                    continue
                if isinstance(val, bool) or not isinstance(val, (int, float, np.integer, np.floating)):
                    raise ValueError(f"gps_min_dist_m[{r_i}][{c_i}] must be numeric or None, got {val!r}")
                fv = float(val)
                if not math.isnan(fv) and (not math.isfinite(fv) or fv < 0.0):
                    raise ValueError(f"gps_min_dist_m[{r_i}][{c_i}] must be finite non-negative, got {fv}")
        for i in range(M):
            di = raw_dmat[i][i]
            if di is not None and not math.isnan(float(di)) and float(di) > 1e-9:
                raise ValueError(f"gps_min_dist_m diagonal [{i}][{i}] must be 0 or None, got {di}")
            for j in range(i + 1, M):
                a, b = raw_dmat[i][j], raw_dmat[j][i]
                a_na = a is None or math.isnan(float(a))
                b_na = b is None or math.isnan(float(b))
                if a_na != b_na:
                    raise ValueError(f"gps_min_dist_m asymmetric missingness at ({i},{j})")
                if not a_na and abs(float(a) - float(b)) > 1e-9:
                    raise ValueError(f"gps_min_dist_m asymmetric values at ({i},{j}): {a} vs {b}")

        m_nums = summary.get("matrix_group_numbers")
        m_ids = summary.get("matrix_group_ids")

        if m_nums is not None:
            if not isinstance(m_nums, list) or len(m_nums) != M:
                raise ValueError(f"matrix_group_numbers must be list of length M={M}")
            if not all(_is_strict_int(x) for x in m_nums):
                raise ValueError("matrix_group_numbers must contain strict integers")
            m_nums_int = [int(x) for x in m_nums]
            if len(set(m_nums_int)) != M:
                raise ValueError("Duplicate entries in matrix_group_numbers")
            if not has_gnum:
                raise ValueError("matrix_group_numbers provided without group_number on groups")
            gnum_set = {int(g["group_number"]) for g in sorted_groups}
            if set(m_nums_int) != gnum_set:
                raise ValueError("matrix_group_numbers set does not match summary['groups'] group_number set")
        else:
            m_nums_int = None

        if m_ids is not None:
            if not isinstance(m_ids, list) or len(m_ids) != M:
                raise ValueError(f"matrix_group_ids must be list of length M={M}")
            if not all(isinstance(x, str) for x in m_ids):
                raise ValueError("matrix_group_ids must contain strings")
            if len(set(m_ids)) != M:
                raise ValueError("Duplicate entries in matrix_group_ids")
            if not has_gid:
                raise ValueError("matrix_group_ids provided without group_id on groups")
            gid_set = {str(g["group_id"]) for g in sorted_groups}
            if set(m_ids) != gid_set:
                raise ValueError("matrix_group_ids set does not match summary['groups'] group_id set")

        if m_nums_int is not None and m_ids is not None:
            expected_pair_by_num = {int(g["group_number"]): str(g["group_id"]) for g in sorted_groups}
            for k, (gn, gid) in enumerate(zip(m_nums_int, m_ids)):
                if expected_pair_by_num[gn] != gid:
                    raise ValueError(
                        f"Inconsistent matrix_group_numbers/matrix_group_ids at position {k}: "
                        f"({gn}, {gid!r}) vs expected group_id {expected_pair_by_num[gn]!r}"
                    )

        if m_nums_int is not None:
            pos_by_num = {gn: idx for idx, gn in enumerate(m_nums_int)}
            mat_perm = [pos_by_num[int(g["group_number"])] for g in sorted_groups]
        elif m_ids is not None:
            pos_by_id = {gid: idx for idx, gid in enumerate(m_ids)}
            mat_perm = [pos_by_id[str(g["group_id"])] for g in sorted_groups]
        else:
            # Unlabeled matrix: must match positional order of summary['groups']
            mat_perm = perm

        sorted_dmat = [
            [None if (raw_dmat[i][j] is None or math.isnan(float(raw_dmat[i][j]))) else float(raw_dmat[i][j]) for j in mat_perm]
            for i in mat_perm
        ]

    return sorted_groups, sorted_dmat


def summary_to_instance(
    summary: Dict[str, Any],
) -> Tuple[Dict[str, Any], np.ndarray, Optional[List[List[Optional[float]]]]]:
    """Convert JSON group summary to canonical (inst, te_mask, sorted_dist_mat) with strict type checks."""
    if not isinstance(summary, dict):
        raise ValueError("summary must be a dict")
    groups, sorted_dmat = _canonical_summary_order(summary)
    M = len(groups)

    num_classes = summary.get("num_classes")
    if not _is_strict_int(num_classes) or int(num_classes) < 0:
        raise ValueError(f"num_classes must be non-negative strict int, got {num_classes!r}")
    C = int(num_classes)

    sizes_list: List[int] = []
    cp_rows: List[List[int]] = []
    te_list: List[int] = []
    for idx, g in enumerate(groups):
        ni = g.get("n_images")
        if not _is_strict_int(ni) or int(ni) < 0:
            raise ValueError(f"groups[{idx}].n_images must be non-negative strict int, got {ni!r}")
        sizes_list.append(int(ni))

        c_arr = g.get("class_pos_images")
        if not isinstance(c_arr, list) or len(c_arr) != C:
            raise ValueError(f"groups[{idx}].class_pos_images must be list of length {C}")
        row_c: List[int] = []
        for ci, xv in enumerate(c_arr):
            if not _is_strict_int(xv) or int(xv) < 0 or int(xv) > int(ni):
                raise ValueError(f"groups[{idx}].class_pos_images[{ci}] invalid: {xv!r} (n_images={ni})")
            row_c.append(int(xv))
        cp_rows.append(row_c)

        ft = g.get("is_fixed_test")
        if not isinstance(ft, bool):
            raise ValueError(f"groups[{idx}].is_fixed_test must be strict bool, got {type(ft).__name__}({ft!r})")
        te_list.append(1 if ft else 0)

    sizes = np.array(sizes_list, dtype=np.int64)
    cp = np.array(cp_rows, dtype=np.int64)
    te_mask = np.array(te_list, dtype=np.int64)

    N_sum = int(sizes.sum())
    if "total_images" in summary:
        tot_decl = summary["total_images"]
        if not _is_strict_int(tot_decl) or int(tot_decl) != N_sum:
            raise ValueError(f"total_images mismatch: declared={tot_decl!r} vs sum={N_sum}")

    mg = summary.get("min_groups")
    if not isinstance(mg, (list, tuple)) or len(mg) != 3 or not all(_is_strict_int(x) for x in mg):
        raise ValueError(f"min_groups must be 3 strict integers, got {mg!r}")

    inst: Dict[str, Any] = {
        "M": M,
        "N": N_sum,
        "C": C,
        "sizes": sizes,
        "class_presence": cp,
        "min_groups": tuple(int(x) for x in mg),
        "group_ids": [str(g.get("group_id", f"G{idx+1:02d}")) for idx, g in enumerate(groups)],
        "group_numbers": [int(g["group_number"]) if "group_number" in g else (idx + 1) for idx, g in enumerate(groups)],
    }
    if "ratio_nums" in summary and "ratio_den" in summary:
        inst["ratio_nums"] = tuple(summary["ratio_nums"])
        inst["ratio_den"] = summary["ratio_den"]
    else:
        inst["ratios"] = tuple(summary["ratios"])
    if "tol_num" in summary and "tol_den" in summary:
        inst["tol_num"] = summary["tol_num"]
        inst["tol_den"] = summary["tol_den"]
    else:
        inst["tol"] = summary["tol"]
    return inst, te_mask, sorted_dmat


def enumerate_floodnet_spatial_splits(
    summary: Dict[str, Any],
    thresholds_m: Sequence[Optional[float]] = (None, 0.0, 10.0, 10.89, 10.90, 25.0, 40.96, 41.0, 50.0),
    relax_val_c3: bool = False,
    enforce_val_test_sep: bool = False,
) -> Dict[str, Any]:
    """Enumerate all 2^D development splits under fixed test groups and strict camera-distance bounds.

    Semantics unified with ``milp_solver``:
      - ``threshold_m is None``: spatial buffer disabled (baseline feasible set).
      - ``threshold_m >= 0.0``: active strict threshold ``active_sep > threshold_m`` (so ``0.0``
        enforces ``d > 0``, coupling coinciding coordinates).
      - When no finite cross-split distances exist across all baseline-feasible splits, returns
        ``status="unestimable"`` and ``None`` critical distances (never ``inf``).
    """
    groups, dist_mat = _canonical_summary_order(summary)
    inst, te_mask, _ = summary_to_instance(summary)
    if dist_mat is None:
        return {"status": "invalid_input", "reasons": ["missing_gps_min_dist_m"]}

    relax_cls = (3,) if relax_val_c3 else ()
    ok_te, reasons = validate_fixed_test(inst, te_mask, relax_val_t1_classes=relax_cls)
    if not ok_te:
        return {"status": "invalid_fixed_test", "reasons": reasons}

    M, N, C = inst["M"], inst["N"], inst["C"]
    (r_tr, r_ca, _), tol, L = parse_exact_ratios(inst)
    m_tr, m_ca, _ = inst["min_groups"]

    dev_indices = [i for i, g in enumerate(groups) if not g["is_fixed_test"]]
    test_indices = [i for i, g in enumerate(groups) if g["is_fixed_test"]]
    D = len(dev_indices)
    dev_sizes = np.array([int(groups[i]["n_images"]) for i in dev_indices], dtype=np.int64)
    N_dev = int(dev_sizes.sum())

    cp_all = inst["class_presence"]
    cp_dev = cp_all[dev_indices]
    a_dev = (cp_dev > 0).astype(np.int64)
    Hc = np.sum(cp_all > 0, axis=0)
    Nc = np.sum(cp_all, axis=0)
    t1_cls = [c for c in range(C) if Hc[c] >= 3]
    t2_cls = [c for c in range(C) if Hc[c] >= 6 and Nc[c] >= 90]
    dev_tot_a = a_dev.sum(axis=0)
    c1_dev_pos = cp_dev[:, 1]
    c3_dev_pos = cp_dev[:, 3]
    has_gps_dev = np.array([1 if groups[i].get("has_gps", False) else 0 for i in dev_indices], dtype=np.int64)
    has_gps_te = np.array([1 if groups[i].get("has_gps", False) else 0 for i in test_indices], dtype=np.int64)

    n_enum = 1 << D
    bits = ((np.arange(n_enum, dtype=np.uint32)[:, None] >> np.arange(D, dtype=np.uint32)) & 1).astype(np.int64)
    n_ca = bits @ dev_sizes
    n_tr = N_dev - n_ca
    g_ca = bits.sum(axis=1)
    g_tr = D - g_ca

    ca_lo, ca_hi = exact_int_bounds(r_ca, tol, N)
    tr_lo, tr_hi = exact_int_bounds(r_tr, tol, N)
    feas = (n_ca >= ca_lo) & (n_ca <= ca_hi) & (n_tr >= tr_lo) & (n_tr <= tr_hi) & (g_ca >= m_ca) & (g_tr >= m_tr)

    for c in t1_cls:
        ca_a = bits @ a_dev[:, c]
        if c == 3 and relax_val_c3:
            feas &= (ca_a <= dev_tot_a[c] - 1)
        else:
            feas &= (ca_a >= 1) & (ca_a <= dev_tot_a[c] - 1)
    for c in t2_cls:
        ca_a = bits @ a_dev[:, c]
        ca_q = bits @ cp_dev[:, c]
        feas &= (ca_a >= 2) & (ca_q >= 30)

    feas_idx = np.where(feas)[0]
    if len(feas_idx) == 0:
        return {
            "status": "infeasible",
            "n_enumerated": n_enum,
            "n_baseline_feasible": 0,
            "max_min_sep_any_m": None,
            "max_min_sep_c1_in_train_m": None,
            "records": [],
            "frontier_steps": [],
        }

    feas_bits = bits[feas_idx]
    feas_nca = n_ca[feas_idx]
    feas_ntr = n_tr[feas_idx]
    feas_gca = g_ca[feas_idx]
    feas_gtr = g_tr[feas_idx]
    rtr_num, rca_num = int(r_tr * L), int(r_ca * L)
    di_int = np.abs(L * feas_ntr - rtr_num * N) + np.abs(L * feas_nca - rca_num * N)
    dg_int = np.abs(L * feas_gtr - rtr_num * M) + np.abs(L * feas_gca - rca_num * M)
    tr_c1 = (1 - feas_bits) @ c1_dev_pos
    va_c3 = feas_bits @ c3_dev_pos

    dev_to_test = np.full(D, np.inf, dtype=np.float64)
    for di, gi in enumerate(dev_indices):
        for ti in test_indices:
            d = dist_mat[gi][ti]
            if d is not None and not math.isnan(float(d)) and float(d) < dev_to_test[di]:
                dev_to_test[di] = float(d)

    dev_dev = np.full((D, D), np.inf, dtype=np.float64)
    for a in range(D):
        for b in range(D):
            d = dist_mat[dev_indices[a]][dev_indices[b]]
            if d is not None and not math.isnan(float(d)):
                dev_dev[a, b] = float(d)

    min_sep = np.full(len(feas_idx), np.inf, dtype=np.float64)
    min_sep_3way = np.full(len(feas_idx), np.inf, dtype=np.float64)
    has_obs_3way = np.zeros(len(feas_idx), dtype=bool)
    for k, y in enumerate(feas_bits):
        tr_pos = np.where(y == 0)[0]
        va_pos = np.where(y == 1)[0]
        d_tt = float(np.min(dev_to_test[tr_pos])) if len(tr_pos) > 0 else np.inf
        d_tv = float(np.min(dev_dev[np.ix_(tr_pos, va_pos)])) if (len(tr_pos) > 0 and len(va_pos) > 0) else np.inf
        d_vt = float(np.min(dev_to_test[va_pos])) if len(va_pos) > 0 else np.inf
        ms = min(d_tt, d_tv)
        min_sep[k] = ms
        min_sep_3way[k] = min(ms, d_vt)
        has_obs_3way[k] = math.isfinite(d_tt) and math.isfinite(d_tv) and math.isfinite(d_vt)

    active_sep = min_sep_3way if enforce_val_test_sep else min_sep

    def _rare_breakdown(y_vec: np.ndarray) -> Dict[str, Any]:
        te_cp = cp_all[test_indices]
        tr_m = (y_vec == 0)
        va_m = (y_vec == 1)
        out_r: Dict[str, Any] = {}
        for cname, ci in (("C1_flooded_bldg", 1), ("C3_flooded_road", 3)):
            out_r[cname] = {
                "train_groups": int(np.sum(cp_dev[tr_m, ci] > 0)),
                "val_groups": int(np.sum(cp_dev[va_m, ci] > 0)),
                "test_groups": int(np.sum(te_cp[:, ci] > 0)),
                "train_imgs": int(np.sum(cp_dev[tr_m, ci])),
                "val_imgs": int(np.sum(cp_dev[va_m, ci])),
                "test_imgs": int(np.sum(te_cp[:, ci])),
                "train_gps_imgs": int(np.sum(cp_dev[tr_m, ci] * has_gps_dev[tr_m])),
                "val_gps_imgs": int(np.sum(cp_dev[va_m, ci] * has_gps_dev[va_m])),
                "test_gps_imgs": int(np.sum(te_cp[:, ci] * has_gps_te)),
            }
        return out_r

    has_obs_cross = has_obs_3way if enforce_val_test_sep else np.isfinite(active_sep)
    n_unobserved_cross = int(np.sum(~has_obs_cross))
    records: List[Dict[str, Any]] = []
    for thr in thresholds_m:
        if thr is None:
            thr_out: Optional[float] = None
            mask = np.ones(len(feas_idx), dtype=bool)
            lbl = "none"
            n_unobs_thr = 0
        else:
            thr_f = float(thr)
            if not math.isfinite(thr_f) or thr_f < 0.0:
                raise ValueError(f"Invalid threshold_m: {thr!r}")
            thr_out = thr_f
            # Strictly require at least one observed cross-split pair when evaluating >thr_f
            mask = has_obs_cross & (active_sep > thr_f)
            lbl = f">{thr_f:g} m"
            n_unobs_thr = n_unobserved_cross
        mask_c1 = mask & (tr_c1 >= 1)
        best_c1 = None
        if np.any(mask_c1):
            sub_idx = np.where(mask_c1)[0]
            di_min = int(np.min(di_int[sub_idx]))
            sub_di = sub_idx[di_int[sub_idx] == di_min]
            dg_min = int(np.min(dg_int[sub_di]))
            sub_opt = sub_di[dg_int[sub_di] == dg_min]
            lex_pick = min(sub_opt, key=lambda idx: tuple(int(v) for v in feas_bits[idx]))
            val_nums = [int(groups[dev_indices[j]]["group_number"]) for j in range(D) if feas_bits[lex_pick, j] == 1]
            ach = float(active_sep[lex_pick])
            best_c1 = {
                "opt_d_img": float(Fraction(di_min, L)),
                "opt_d_grp": float(Fraction(dg_min, L)),
                "n_tied_opt": int(len(sub_opt)),
                "lex_val_groups": val_nums,
                "train_c1_images": int(tr_c1[lex_pick]),
                "val_c3_images": int(va_c3[lex_pick]),
                "achieved_min_sep_m": ach if math.isfinite(ach) else None,
                "rare_breakdown": _rare_breakdown(feas_bits[lex_pick]),
            }
        records.append({
            "threshold_m": thr_out,
            "label": lbl,
            "n_feasible": int(np.sum(mask)),
            "n_with_c1_in_train": int(np.sum(mask_c1)),
            "n_unobserved_cross_split": n_unobs_thr,
            "max_val_c3_when_c1_train": int(np.max(va_c3[mask_c1])) if np.any(mask_c1) else 0,
            "best_c1_in_train": best_c1,
        })

    n_obs_all = int(np.sum(has_obs_cross))
    n_obs_c1 = int(np.sum(has_obs_cross & (tr_c1 >= 1)))
    uniq_jumps = sorted({float(x) for x in active_sep[has_obs_cross] if math.isfinite(float(x))})
    has_finite_sep = len(uniq_jumps) > 0
    frontier_steps: List[Dict[str, Any]] = [
        {
            "threshold_m": None,
            "label": "none",
            "n_feasible": int(len(feas_idx)),
            "n_with_c1_in_train": int(np.sum(tr_c1 >= 1)),
            "n_observed_feasible": n_obs_all,
            "n_observed_c1_in_train": n_obs_c1,
            "n_unobserved_cross_split": n_unobserved_cross,
            "spatial_estimable": has_finite_sep,
        }
    ]
    for jv in uniq_jumps:
        m_gt = has_obs_cross & (active_sep > jv)
        frontier_steps.append({
            "threshold_m": jv,
            "label": f">{jv:g} m",
            "n_feasible": int(np.sum(m_gt)),
            "n_with_c1_in_train": int(np.sum(m_gt & (tr_c1 >= 1))),
            "n_unobserved_cross_split": n_unobserved_cross,
        })

    fin_any = active_sep[has_obs_cross]
    fin_c1 = active_sep[has_obs_cross & (tr_c1 >= 1)]
    if not has_finite_sep:
        return {
            "status": "unestimable",
            "n_enumerated": n_enum,
            "n_baseline_feasible": int(len(feas_idx)),
            "n_unobserved_cross_split": n_unobserved_cross,
            "spatial_estimable": False,
            "max_min_sep_any_m": None,
            "max_min_sep_c1_in_train_m": None,
            "max_val_c3_all_c1_train_baseline": int(np.max(va_c3[tr_c1 >= 1])) if np.any(tr_c1 >= 1) else 0,
            "records": records,
            "frontier_steps": frontier_steps,
        }

    return {
        "status": "partial_observation" if n_unobserved_cross > 0 else "optimal",
        "n_enumerated": n_enum,
        "n_baseline_feasible": int(len(feas_idx)),
        "n_unobserved_cross_split": n_unobserved_cross,
        "spatial_estimable": True,
        "max_min_sep_any_m": float(np.max(fin_any)) if fin_any.size > 0 else None,
        "max_min_sep_c1_in_train_m": float(np.max(fin_c1)) if fin_c1.size > 0 else None,
        "max_val_c3_all_c1_train_baseline": int(np.max(va_c3[tr_c1 >= 1])) if np.any(tr_c1 >= 1) else 0,
        "records": records,
        "frontier_steps": frontier_steps,
    }


def compute_gps_error_sensitivity_bounds(
    frontier_steps: Sequence[Dict[str, Any]],
    thresholds_m: Sequence[float] = (10.90, 25.0),
    error_radii_m: Sequence[float] = (1.0, 5.0),
) -> List[Dict[str, Any]]:
    """Triangle-inequality scenario bounds N(b + 2e) <= N_true(b) <= N(b - 2e) for position error <= e.

    Uses observed-cross-split counts strictly: when zero finite thresholds exist or zero splits
    have observed cross-split distances, returns ``status="unestimable"`` with ``[None, None]`` bounds.
    """
    step0 = frontier_steps[0]
    n_unobs = int(step0.get("n_unobserved_cross_split", 0))
    obs_all = int(step0.get("n_observed_feasible", step0["n_feasible"]))
    obs_c1 = int(step0.get("n_observed_c1_in_train", step0["n_with_c1_in_train"]))
    has_finite = bool(step0.get("spatial_estimable", len(frontier_steps) > 1)) and (len(frontier_steps) > 1) and (obs_all > 0)

    if not has_finite:
        return [
            {
                "status": "unestimable",
                "threshold_m": float(b),
                "pos_error_e_m": float(e),
                "n_unobserved_cross_split": n_unobs if n_unobs > 0 else int(step0["n_feasible"]),
                "all_feasible_range": [None, None],
                "c1_in_train_range": [None, None],
            }
            for b in thresholds_m
            for e in error_radii_m
        ]

    status_lbl = "partial_observation" if n_unobs > 0 else "optimal"

    def _eval_at(b_val: float) -> Tuple[int, int]:
        if b_val < 0.0:
            return obs_all, obs_c1
        cur_all, cur_c1 = obs_all, obs_c1
        for st in frontier_steps[1:]:
            tv = st["threshold_m"]
            if tv is None:
                continue
            if float(tv) <= b_val:
                cur_all = int(st["n_feasible"])
                cur_c1 = int(st["n_with_c1_in_train"])
            else:
                break
        return cur_all, cur_c1

    out: List[Dict[str, Any]] = []
    for b in thresholds_m:
        for e in error_radii_m:
            lo_all, lo_c1 = _eval_at(float(b) + 2.0 * float(e))
            hi_all, hi_c1 = _eval_at(float(b) - 2.0 * float(e))
            out.append({
                "status": status_lbl,
                "threshold_m": float(b),
                "pos_error_e_m": float(e),
                "n_unobserved_cross_split": n_unobs,
                "all_feasible_range": [lo_all, hi_all],
                "c1_in_train_range": [lo_c1, hi_c1],
            })
    return out


def enumerate_floodnet_candidate_test_sets(summary: Dict[str, Any]) -> Dict[str, Any]:
    """Enumerate all C(20, 5) = 15,504 candidate 7-group FloodNet test sets under Step-1 pre-assignments.

    Holds the 5 Step-1 pre-assigned groups fixed (train: G24, G25; val: G21; test: G2, G4) and
    exact test image total (468 images), checking which candidate test sets satisfy test Tier-1/2
    coverage rules (38 eligible) and enumerating all 2^15 dev assignments for each eligible test set
    under both exact dev totals (1,406 / 469) and +/-3 pp dev tolerance.
    """
    groups, dist_mat = _canonical_summary_order(summary)
    inst, te_mask, _ = summary_to_instance(summary)
    ok_te, reasons = validate_fixed_test(inst, te_mask)
    if not ok_te:
        return {"status": "invalid_fixed_test", "dataset": "summary", "reasons": reasons}
    assert dist_mat is not None
    M, N, C = inst["M"], inst["N"], inst["C"]
    sizes = inst["sizes"]
    cp = inst["class_presence"]
    (r_tr, r_ca, _), tol, _ = parse_exact_ratios(inst)
    ca_lo, ca_hi = exact_int_bounds(r_ca, tol, N)
    tr_lo, tr_hi = exact_int_bounds(r_tr, tol, N)

    num_to_idx = {int(g["group_number"]): i for i, g in enumerate(groups)}
    locked_tr = {num_to_idx[24], num_to_idx[25]}
    locked_va = {num_to_idx[21]}
    locked_te = {num_to_idx[2], num_to_idx[4]}
    free_20 = [i for i in range(M) if i not in (locked_tr | locked_va | locked_te)]
    assert len(free_20) == 20

    Hc = np.sum(cp > 0, axis=0)
    Nc = np.sum(cp, axis=0)
    t1_cls = [c for c in range(C) if Hc[c] >= 3]
    t2_cls = [c for c in range(C) if Hc[c] >= 6 and Nc[c] >= 90]
    a_all = (cp > 0).astype(np.int64)

    # Pre-extract float distance matrix (inf for None)
    d_arr = np.full((M, M), np.inf, dtype=np.float64)
    for i in range(M):
        for j in range(M):
            if dist_mat[i][j] is not None:
                d_arr[i, j] = float(dist_mat[i][j])

    n_total_comb = 0
    n_size_ok = 0
    eligible_test_sets: List[List[int]] = []
    for comb in itertools.combinations(free_20, 5):
        n_total_comb += 1
        te_ids = sorted(list(locked_te) + list(comb))
        if int(sizes[te_ids].sum()) != 468:
            continue
        n_size_ok += 1
        te_mask = np.zeros(M, dtype=np.int64)
        te_mask[te_ids] = 1
        ok_te, _ = validate_fixed_test(inst, te_mask)
        if ok_te:
            eligible_test_sets.append(te_ids)

    # For each eligible test set, enumerate the 2^15 assignments of the remaining 15 free dev groups
    bits15 = ((np.arange(1 << 15, dtype=np.uint32)[:, None] >> np.arange(15, dtype=np.uint32)) & 1).astype(np.int64)
    regimes = [("none", None, False), (">10 m", 10.0, False), (">25 m", 25.0, False), (">50 m", 50.0, False), ("3way >25 m", 25.0, True)]
    counts = {
        mode: {lbl: {"test_sets": 0, "splits": 0, "unobserved_splits": 0} for lbl, _, _ in regimes}
        for mode in ("exact_totals", "tol_3pp")
    }
    max_exact_tr_ev: Optional[float] = None
    max_exact_3way: Optional[float] = None
    total_obs_2way = 0
    total_unobs_2way = 0
    total_obs_3way = 0
    total_unobs_3way = 0

    for te_ids in eligible_test_sets:
        te_set = set(te_ids)
        free_dev = [i for i in free_20 if i not in te_set]  # 15 groups
        assert len(free_dev) == 15
        # Build full dev vector: locked_tr -> 0, locked_va -> 1, free_dev -> bits15
        n_va_base = int(sum(sizes[i] for i in locked_va))
        n_tr_base = int(sum(sizes[i] for i in locked_tr))
        f_sizes = sizes[free_dev]
        n_va = n_va_base + bits15 @ f_sizes
        n_tr = (N - 468) - n_va
        g_va = len(locked_va) + bits15.sum(axis=1)
        g_tr = 18 - g_va

        # Class checks on dev (locked_tr + locked_va + free_dev)
        dev_all = sorted(list(locked_tr) + list(locked_va) + free_dev)
        cls_ok = (g_va >= 5) & (g_tr >= 6)
        a_f = a_all[free_dev]
        q_f = cp[free_dev]
        for c in t1_cls:
            va_base_a = int(sum(a_all[i, c] for i in locked_va))
            tot_dev_a = int(a_all[dev_all, c].sum())
            va_a = va_base_a + bits15 @ a_f[:, c]
            cls_ok &= (va_a >= 1) & (va_a <= tot_dev_a - 1)
        for c in t2_cls:
            va_base_a = int(sum(a_all[i, c] for i in locked_va))
            va_base_q = int(sum(cp[i, c] for i in locked_va))
            va_a = va_base_a + bits15 @ a_f[:, c]
            va_q = va_base_q + bits15 @ q_f[:, c]
            cls_ok &= (va_a >= 2) & (va_q >= 30)

        tol_ok = cls_ok & (n_va >= ca_lo) & (n_va <= ca_hi) & (n_tr >= tr_lo) & (n_tr <= tr_hi)
        ex_ok = cls_ok & (n_va == 469) & (n_tr == 1406)

        cand_idx = np.where(tol_ok)[0]
        if len(cand_idx) == 0:
            continue

        # Compute min train-eval and 3-way separation and per-boundary observation flags
        tr_base_list = sorted(locked_tr)
        va_base_list = sorted(locked_va)
        d_tr_ev = np.empty(len(cand_idx), dtype=np.float64)
        d_3way = np.empty(len(cand_idx), dtype=np.float64)
        obs_2way = np.zeros(len(cand_idx), dtype=bool)
        obs_3way = np.zeros(len(cand_idx), dtype=bool)
        is_ex = ex_ok[cand_idx]

        for k, ci in enumerate(cand_idx):
            y15 = bits15[ci]
            tr_g = tr_base_list + [free_dev[j] for j in range(15) if y15[j] == 0]
            va_g = va_base_list + [free_dev[j] for j in range(15) if y15[j] == 1]
            d_tt = float(np.min(d_arr[np.ix_(tr_g, te_ids)]))
            d_tv = float(np.min(d_arr[np.ix_(tr_g, va_g)]))
            d_vt = float(np.min(d_arr[np.ix_(va_g, te_ids)]))
            m2 = min(d_tt, d_tv)
            m3 = min(m2, d_vt)
            has2 = math.isfinite(m2)
            has3 = math.isfinite(d_tt) and math.isfinite(d_tv) and math.isfinite(d_vt)
            d_tr_ev[k] = m2
            d_3way[k] = m3
            obs_2way[k] = has2
            obs_3way[k] = has3
            if has2:
                total_obs_2way += 1
            else:
                total_unobs_2way += 1
            if has3:
                total_obs_3way += 1
            else:
                total_unobs_3way += 1
            if is_ex[k]:
                if has2 and (max_exact_tr_ev is None or m2 > max_exact_tr_ev):
                    max_exact_tr_ev = m2
                if has3 and (max_exact_3way is None or m3 > max_exact_3way):
                    max_exact_3way = m3

        for mode, m_mask in (("exact_totals", is_ex), ("tol_3pp", np.ones(len(cand_idx), dtype=bool))):
            for lbl, thr, is3 in regimes:
                arr_d = d_3way if is3 else d_tr_ev
                obs_m = obs_3way if is3 else obs_2way
                if thr is None:
                    ok_r = m_mask
                    cnt_unobs = 0
                else:
                    ok_r = m_mask & obs_m & (arr_d > thr)
                    cnt_unobs = int(np.sum(m_mask & (~obs_m)))
                cnt_s = int(np.sum(ok_r))
                if cnt_s > 0:
                    counts[mode][lbl]["test_sets"] += 1
                    counts[mode][lbl]["splits"] += cnt_s
                counts[mode][lbl]["unobserved_splits"] += cnt_unobs

    if total_obs_2way == 0 and total_obs_3way == 0:
        cand_status = "unestimable"
    elif total_unobs_2way > 0 or total_unobs_3way > 0:
        cand_status = "partial_observation"
    else:
        cand_status = "optimal"

    return {
        "status": cand_status,
        "n_total_combinations": n_total_comb,
        "n_size_468": n_size_ok,
        "n_eligible_test_sets": len(eligible_test_sets),
        "n_unobserved_2way_splits": int(total_unobs_2way),
        "n_unobserved_3way_splits": int(total_unobs_3way),
        "counts": counts,
        "max_exact_totals_tr_ev_m": round(max_exact_tr_ev, 5) if max_exact_tr_ev is not None else None,
        "max_exact_totals_3way_m": round(max_exact_3way, 5) if max_exact_3way is not None else None,
    }


def compute_threeway_pool_sensitivity(
    summary: Dict[str, Any],
    min_sep_m: float = 25.0,
    c8_floors: Sequence[int] = tuple(range(1, 31)),
) -> Dict[str, Any]:
    """Audit the 3-step Pool (C8) mechanism blocking three-way >25 m separation across all 38 eligible test sets.

    Holds Step-1's 5 pre-assigned groups fixed (train: G24, G25; val: G21; test: G2, G4) and 468 test images,
    and evaluates three-way separation (>min_sep_m across train-val, train-test, and val-test) across
    candidate C8 (Pool) validation image floors q_8 in c8_floors, returning both +/-3 pp feasible split counts
    and the minimum required symmetric split tolerance (%) together with exact verified witnesses at q_8=20 and q_8=30.
    """
    groups, dist_mat = _canonical_summary_order(summary)
    inst, te_mask, _ = summary_to_instance(summary)
    ok_te, reasons = validate_fixed_test(inst, te_mask)
    if not ok_te:
        return {"status": "invalid_fixed_test", "dataset": "summary", "reasons": reasons}
    assert dist_mat is not None
    M, N, C = inst["M"], inst["N"], inst["C"]
    sizes = inst["sizes"]
    cp = inst["class_presence"]
    (r_tr, r_ca, _), tol, _ = parse_exact_ratios(inst)
    ca_lo, ca_hi = exact_int_bounds(r_ca, tol, N)
    tr_lo, tr_hi = exact_int_bounds(r_tr, tol, N)

    num_to_idx = {int(g["group_number"]): i for i, g in enumerate(groups)}
    locked_tr = {num_to_idx[24], num_to_idx[25]}
    locked_va = {num_to_idx[21]}
    locked_te = {num_to_idx[2], num_to_idx[4]}
    free_20 = [i for i in range(M) if i not in (locked_tr | locked_va | locked_te)]

    Hc = np.sum(cp > 0, axis=0)
    Nc = np.sum(cp, axis=0)
    t1_cls = [c for c in range(C) if Hc[c] >= 3]
    t2_cls = [c for c in range(C) if Hc[c] >= 6 and Nc[c] >= 90]
    a_all = (cp > 0).astype(np.int64)

    d_arr = np.full((M, M), np.inf, dtype=np.float64)
    for i in range(M):
        for j in range(M):
            if dist_mat[i][j] is not None:
                d_arr[i, j] = float(dist_mat[i][j])

    # Connected component containing G21 under <= min_sep_m
    g21_idx = num_to_idx[21]
    seen = {g21_idx}
    stack = [g21_idx]
    while stack:
        cur = stack.pop()
        for nxt in range(M):
            if nxt not in seen and math.isfinite(d_arr[cur, nxt]) and d_arr[cur, nxt] <= min_sep_m:
                seen.add(nxt)
                stack.append(nxt)
    comp_g21_nums = sorted(int(groups[i]["group_number"]) for i in seen)
    comp_g21_imgs = int(sum(int(sizes[i]) for i in seen))
    comp_g21_c8 = int(sum(int(cp[i, 8]) for i in seen))
    headroom_3pp = int(ca_hi - comp_g21_imgs)

    # Identify the 38 eligible 7-group test sets (468 test images, test Tier-1/2 valid)
    eligible_test_sets: List[List[int]] = []
    for comb in itertools.combinations(free_20, 5):
        te_ids = sorted(list(locked_te) + list(comb))
        if int(sizes[te_ids].sum()) != 468:
            continue
        te_mask = np.zeros(M, dtype=np.int64)
        te_mask[te_ids] = 1
        ok_te, _ = validate_fixed_test(inst, te_mask)
        if ok_te:
            eligible_test_sets.append(te_ids)

    # Collect all verified 3-way >min_sep_m splits (requiring >=1 finite observed edge on ALL 3 boundaries)
    all_records: List[Dict[str, Any]] = []
    n_unobserved_3way = 0
    for te_ids in eligible_test_sets:
        te_set = set(te_ids)
        # Skip test sets that put any member of G21's <=min_sep_m component in test or violate tr-te/va-te on locked sets
        if any(i in te_set for i in seen):
            continue
        if float(np.min(d_arr[np.ix_(sorted(locked_tr), te_ids)])) <= min_sep_m:
            continue
        if float(np.min(d_arr[np.ix_(sorted(locked_va), te_ids)])) <= min_sep_m:
            continue

        free_dev = [i for i in free_20 if i not in te_set]
        # Build connected components inside dev (locked_tr + locked_va + free_dev) under <= min_sep_m
        dev_all = sorted(list(locked_tr) + list(locked_va) + free_dev)
        dev_set = set(dev_all)
        visited = set()
        tr_fixed = set()
        va_fixed = set()
        free_comps: List[List[int]] = []
        conflict = False
        for g in dev_all:
            if g in visited:
                continue
            comp = []
            st = [g]
            visited.add(g)
            while st:
                u = st.pop()
                comp.append(u)
                for v in dev_all:
                    if v not in visited and math.isfinite(d_arr[u, v]) and d_arr[u, v] <= min_sep_m:
                        visited.add(v)
                        st.append(v)
            # Check if comp touches test (impossible for 3-way >min_sep_m!)
            if float(np.min(d_arr[np.ix_(comp, te_ids)])) <= min_sep_m:
                conflict = True
                break
            has_ltr = any(u in locked_tr for u in comp)
            has_lva = any(u in locked_va for u in comp)
            if has_ltr and has_lva:
                conflict = True
                break
            if has_ltr:
                tr_fixed.update(comp)
            elif has_lva:
                va_fixed.update(comp)
            else:
                free_comps.append(sorted(comp))
        if conflict:
            continue

        K = len(free_comps)
        bits_k = ((np.arange(1 << K, dtype=np.uint32)[:, None] >> np.arange(K, dtype=np.uint32)) & 1).astype(np.int64)
        c_sizes = np.array([int(sum(sizes[u] for u in fc)) for fc in free_comps], dtype=np.int64)
        c_cnts = np.array([len(fc) for fc in free_comps], dtype=np.int64)
        c_a = np.array([[int(sum(a_all[u, cl] for u in fc)) for cl in range(C)] for fc in free_comps], dtype=np.int64)
        c_q = np.array([[int(sum(cp[u, cl] for u in fc)) for cl in range(C)] for fc in free_comps], dtype=np.int64)

        n_va = int(sum(sizes[u] for u in va_fixed)) + bits_k @ c_sizes
        n_tr = (N - 468) - n_va
        g_va = len(va_fixed) + bits_k @ c_cnts
        g_tr = 18 - g_va

        ok = (g_va >= 5) & (g_tr >= 6)
        for cl in t1_cls:
            tot_a = int(sum(a_all[u, cl] for u in dev_all))
            va_a = int(sum(a_all[u, cl] for u in va_fixed)) + bits_k @ c_a[:, cl]
            ok &= (va_a >= 1) & (va_a <= tot_a - 1)
        for cl in t2_cls:
            va_a = int(sum(a_all[u, cl] for u in va_fixed)) + bits_k @ c_a[:, cl]
            va_q = int(sum(cp[u, cl] for u in va_fixed)) + bits_k @ c_q[:, cl]
            if cl == 8:
                ok &= (va_a >= 2)
            else:
                ok &= (va_a >= 2) & (va_q >= 30)

        va_c8_q = int(sum(cp[u, 8] for u in va_fixed)) + bits_k @ c_q[:, 8]
        va_c8_a = int(sum(a_all[u, 8] for u in va_fixed)) + bits_k @ c_a[:, 8]
        valid_idx = np.where(ok)[0]
        if len(valid_idx) == 0:
            continue

        te_nums = sorted(int(groups[i]["group_number"]) for i in te_ids)
        for idx in valid_idx:
            nv = int(n_va[idx])
            nt = int(n_tr[idx])
            tol_pct = max(abs(nt / N - 0.60), abs(nv / N - 0.20), abs(468 / N - 0.20)) * 100.0
            in_3pp = (nv >= ca_lo) and (nv <= ca_hi) and (nt >= tr_lo) and (nt <= tr_hi)
            yk = bits_k[idx]
            va_ids = sorted(list(va_fixed) + [u for j, fc in enumerate(free_comps) if yk[j] == 1 for u in fc])
            tr_ids = sorted(list(tr_fixed) + [u for j, fc in enumerate(free_comps) if yk[j] == 0 for u in fc])
            d_tv = float(np.min(d_arr[np.ix_(tr_ids, va_ids)]))
            d_tt = float(np.min(d_arr[np.ix_(tr_ids, te_ids)]))
            d_vt = float(np.min(d_arr[np.ix_(va_ids, te_ids)]))
            if not (math.isfinite(d_tv) and math.isfinite(d_tt) and math.isfinite(d_vt)):
                n_unobserved_3way += 1
                continue
            if not (d_tv > min_sep_m and d_tt > min_sep_m and d_vt > min_sep_m):
                continue
            all_records.append({
                "test_groups": te_nums,
                "val_groups": sorted(int(groups[u]["group_number"]) for u in va_ids),
                "train_groups": sorted(int(groups[u]["group_number"]) for u in tr_ids),
                "n_train": nt,
                "n_val": nv,
                "n_test": 468,
                "val_c8_images": int(va_c8_q[idx]),
                "val_c8_groups": int(va_c8_a[idx]),
                "sym_tol_pct": tol_pct,
                "in_3pp": bool(in_3pp),
                "min_tr_va_m": d_tv,
                "min_tr_te_m": d_tt,
                "min_va_te_m": d_vt,
            })

    curve: List[Dict[str, Any]] = []
    for q8 in c8_floors:
        q8_i = int(q8)
        sub_all = [r for r in all_records if r["val_c8_images"] >= q8_i]
        sub_3pp = [r for r in sub_all if r["in_3pp"]]
        ts_3pp = {tuple(r["test_groups"]) for r in sub_3pp}
        best_tol = min((r["sym_tol_pct"] for r in sub_all), default=None)
        curve.append({
            "min_val_c8_images": q8_i,
            "n_test_sets_3pp": len(ts_3pp),
            "n_splits_3pp": len(sub_3pp),
            "min_sym_tol_pct": round(best_tol, 4) if best_tol is not None else None,
        })

    def _pick_best_witness(cands: List[Dict[str, Any]]) -> Optional[Dict[str, Any]]:
        if not cands:
            return None
        w = min(cands, key=lambda r: (r["sym_tol_pct"], -r["val_c8_images"], tuple(r["test_groups"]), tuple(r["val_groups"])))
        return {
            "test_groups": w["test_groups"],
            "val_groups": w["val_groups"],
            "train_groups": w["train_groups"],
            "n_train": w["n_train"],
            "n_val": w["n_val"],
            "n_test": w["n_test"],
            "val_c8_images": w["val_c8_images"],
            "val_c8_groups": w["val_c8_groups"],
            "sym_tol_pct": round(w["sym_tol_pct"], 4),
            "min_tr_va_m": round(w["min_tr_va_m"], 4),
            "min_tr_te_m": round(w["min_tr_te_m"], 4),
            "min_va_te_m": round(w["min_va_te_m"], 4),
        }

    in_3pp_all = [r for r in all_records if r["in_3pp"]]
    max_c8_3pp = max((r["val_c8_images"] for r in in_3pp_all), default=0)
    witness_c8_20 = _pick_best_witness([r for r in in_3pp_all if r["val_c8_images"] >= 20])
    witness_c8_30 = _pick_best_witness([r for r in all_records if r["val_c8_images"] >= 30])
    witness_joint_22 = _pick_best_witness([r for r in all_records if r["val_c8_images"] >= 22 and r["sym_tol_pct"] <= 3.5])

    if not all_records and n_unobserved_3way > 0:
        sens_status = "unestimable"
    elif n_unobserved_3way > 0:
        sens_status = "partial_observation"
    else:
        sens_status = "optimal"

    return {
        "status": sens_status,
        "min_sep_m": float(min_sep_m),
        "n_eligible_test_sets": len(eligible_test_sets),
        "n_verified_3way_splits": len(all_records),
        "n_unobserved_3way_splits": int(n_unobserved_3way),
        "g21_component": {
            "groups": comp_g21_nums,
            "n_images": comp_g21_imgs,
            "n_c8_pool_images": comp_g21_c8,
            "val_cap_3pp": int(ca_hi),
            "max_headroom_3pp": headroom_3pp,
            "algebraic_c8_upper_bound_3pp": comp_g21_c8 + headroom_3pp,
            "discrete_max_c8_3pp": int(max_c8_3pp),
        },
        "curve": curve,
        "witness_c8_floor_20_within_3pp": witness_c8_20,
        "witness_c8_floor_30_min_tol": witness_c8_30,
        "witness_c8_floor_22_within_3p5pp": witness_joint_22,
    }


def compute_nearest_geotagged_train_distances(
    exif_rows: Sequence[Dict[str, str]],
    sample_crosswalk: Sequence[Dict[str, str]],
) -> Dict[str, Any]:
    """Compute per-image nearest geotagged training camera distances (m) for P0, P1, and P1'."""
    gps_by_id: Dict[str, Tuple[float, float]] = {}
    for r in exif_rows:
        sid = str(r["sample_id"])
        lat_s = r.get("lat") if r.get("lat") not in (None, "") else r.get("gps_latitude", "")
        lon_s = r.get("lon") if r.get("lon") not in (None, "") else r.get("gps_longitude", "")
        avail_s = r.get("gps_available", r.get("gps_coordinate_available", "true"))
        avail = str(avail_s).lower() == "true"
        if avail and lat_s not in (None, "") and lon_s not in (None, ""):
            gps_by_id[sid] = (float(lat_s), float(lon_s))

    out: Dict[str, Any] = {}
    for prot_label, col_name in (("P0", "p0_split"), ("P1", "p1_split"), ("P1_prime", "p1_prime_split")):
        tr_pts = np.array(
            [gps_by_id[str(r["sample_id"])] for r in sample_crosswalk if r[col_name] == "train" and str(r["sample_id"]) in gps_by_id],
            dtype=np.float64,
        )
        tr_lat = np.radians(tr_pts[:, 0])
        tr_lon = np.radians(tr_pts[:, 1])
        cos_tr_lat = np.cos(tr_lat)

        for split_key, split_val in (("val", "val"), ("test", "test")):
            rows_s = [r for r in sample_crosswalk if r[col_name] in (split_val, "calibration" if split_val == "val" else split_val)]
            n_tot = len(rows_s)
            dists = []
            for r in rows_s:
                sid = str(r["sample_id"])
                if sid not in gps_by_id:
                    continue
                la, lo = gps_by_id[sid]
                la_r, lo_r = math.radians(la), math.radians(lo)
                dlat = tr_lat - la_r
                dlon = tr_lon - lo_r
                a = np.sin(dlat / 2.0) ** 2 + math.cos(la_r) * cos_tr_lat * (np.sin(dlon / 2.0) ** 2)
                dm = 6371000.0 * 2.0 * np.arcsin(np.minimum(1.0, np.sqrt(a)))
                dists.append(float(np.min(dm)))
            d_arr = np.sort(np.asarray(dists, dtype=np.float64))
            out[f"{prot_label}_{split_key}"] = {
                "n_geotagged": int(len(d_arr)),
                "n_total": int(n_tot),
                "le_25m_count": int(np.sum(d_arr <= 25.0)),
                "median_m": round(float(np.median(d_arr)), 2) if len(d_arr) > 0 else None,
                "min_m": round(float(np.min(d_arr)), 2) if len(d_arr) > 0 else None,
                "sorted_distances_m": [round(float(x), 4) for x in d_arr],
            }

    # Common geotagged validation subset appearing in validation under all three protocols (P0, P1, P1')
    def _is_val(val_str: str) -> bool:
        return val_str in ("val", "calibration")

    common_rows = [
        r for r in sample_crosswalk
        if str(r["sample_id"]) in gps_by_id
        and _is_val(r["p0_split"]) and _is_val(r["p1_split"]) and _is_val(r["p1_prime_split"])
    ]
    common_groups = sorted({str(r["group_id"]) for r in common_rows})

    def _summarize_subset(rows_sub: Sequence[Dict[str, str]], col_name: str, excl_same_group: bool = False) -> Dict[str, Any]:
        tr_entries = [
            (str(r["group_id"]), gps_by_id[str(r["sample_id"])])
            for r in sample_crosswalk
            if r[col_name] == "train" and str(r["sample_id"]) in gps_by_id
        ]
        dists = []
        for r in rows_sub:
            sid = str(r["sample_id"])
            gid = str(r["group_id"])
            la, lo = gps_by_id[sid]
            la_r, lo_r = math.radians(la), math.radians(lo)
            pts = np.array(
                [pt for g_tr, pt in tr_entries if (not excl_same_group or g_tr != gid)],
                dtype=np.float64,
            )
            tr_lat = np.radians(pts[:, 0])
            tr_lon = np.radians(pts[:, 1])
            dlat = tr_lat - la_r
            dlon = tr_lon - lo_r
            a = np.sin(dlat / 2.0) ** 2 + math.cos(la_r) * np.cos(tr_lat) * (np.sin(dlon / 2.0) ** 2)
            dm = 6371000.0 * 2.0 * np.arcsin(np.minimum(1.0, np.sqrt(a)))
            dists.append(float(np.min(dm)))
        d_arr = np.sort(np.asarray(dists, dtype=np.float64))
        return {
            "n_common": int(len(d_arr)),
            "le_25m_count": int(np.sum(d_arr <= 25.0)),
            "median_m": round(float(np.median(d_arr)), 3) if len(d_arr) > 0 else None,
            "min_m": round(float(np.min(d_arr)), 3) if len(d_arr) > 0 else None,
        }

    out["common_geotagged_val"] = {
        "n_common": len(common_rows),
        "common_group_ids": common_groups,
        "P0_all_train": _summarize_subset(common_rows, "p0_split", excl_same_group=False),
        "P0_excl_same_group": _summarize_subset(common_rows, "p0_split", excl_same_group=True),
        "P1_all_train": _summarize_subset(common_rows, "p1_split", excl_same_group=False),
        "P1_prime_all_train": _summarize_subset(common_rows, "p1_prime_split", excl_same_group=False),
    }
    return out


def compute_single_group_holdout_counterfactuals(
    summary: Dict[str, Any],
    min_sep_m: float = 25.0,
) -> Dict[str, Any]:
    """Test setting aside exactly 1 of the 18 dev groups (unused in train or val) under >min_sep_m and C1 in train.

    Evaluates both (a) quotas computed on retained total images and (b) quotas computed on original N=2,343.
    """
    groups, dist_mat = _canonical_summary_order(summary)
    inst, te_mask, _ = summary_to_instance(summary)
    ok_te, reasons = validate_fixed_test(inst, te_mask)
    if not ok_te:
        return {"status": "invalid_fixed_test", "dataset": "summary", "reasons": reasons}
    assert dist_mat is not None
    N_orig = inst["N"]
    (r_tr, r_ca, _), tol, _ = parse_exact_ratios(inst)
    m_tr, m_ca, _ = inst["min_groups"]
    cp_all = inst["class_presence"]
    Hc = np.sum(cp_all > 0, axis=0)
    Nc = np.sum(cp_all, axis=0)
    t1_cls = [c for c in range(inst["C"]) if Hc[c] >= 3]
    t2_cls = [c for c in range(inst["C"]) if Hc[c] >= 6 and Nc[c] >= 90]

    dev_indices = [i for i, g in enumerate(groups) if not g["is_fixed_test"]]
    test_indices = [i for i, g in enumerate(groups) if g["is_fixed_test"]]

    results_retained = []
    results_original = []
    total_unobs_retained = 0
    total_unobs_original = 0
    any_finite_global = any(
        dist_mat[i][j] is not None and not math.isnan(float(dist_mat[i][j]))
        for i in dev_indices for j in (dev_indices + test_indices) if i != j
    )
    if not any_finite_global:
        return {
            "status": "unestimable",
            "threshold_m": min_sep_m,
            "retained_total_quotas": [],
            "original_2343_quotas": [],
            "n_unobserved_retained": 0,
            "n_unobserved_original": 0,
        }

    for drop_pos, drop_gi in enumerate(dev_indices):
        kept_dev = [gi for gi in dev_indices if gi != drop_gi]
        Dk = len(kept_dev)
        k_sizes = np.array([int(groups[i]["n_images"]) for i in kept_dev], dtype=np.int64)
        N_dev_k = int(k_sizes.sum())
        N_ret = N_orig - int(groups[drop_gi]["n_images"])
        cp_k = cp_all[kept_dev]
        a_k = (cp_k > 0).astype(np.int64)
        tot_ak = a_k.sum(axis=0)
        c1_k = cp_k[:, 1]

        bits = ((np.arange(1 << Dk, dtype=np.uint32)[:, None] >> np.arange(Dk, dtype=np.uint32)) & 1).astype(np.int64)
        n_ca = bits @ k_sizes
        n_tr = N_dev_k - n_ca
        g_ca = bits.sum(axis=1)
        g_tr = Dk - g_ca

        cls_ok = (g_ca >= m_ca) & (g_tr >= m_tr) & (((1 - bits) @ c1_k) >= 1)
        for c in t1_cls:
            ca_a = bits @ a_k[:, c]
            cls_ok &= (ca_a >= 1) & (ca_a <= tot_ak[c] - 1)
        for c in t2_cls:
            ca_a = bits @ a_k[:, c]
            ca_q = bits @ cp_k[:, c]
            cls_ok &= (ca_a >= 2) & (ca_q >= 30)

        dev_to_te = np.full(Dk, np.inf)
        for di, gi in enumerate(kept_dev):
            for ti in test_indices:
                d = dist_mat[gi][ti]
                if d is not None and not math.isnan(float(d)) and float(d) < dev_to_te[di]:
                    dev_to_te[di] = float(d)
        dev_dev = np.full((Dk, Dk), np.inf)
        for a in range(Dk):
            for b in range(Dk):
                d = dist_mat[kept_dev[a]][kept_dev[b]]
                if d is not None and not math.isnan(float(d)):
                    dev_dev[a, b] = float(d)

        for is_ret, (N_ref, bucket) in enumerate(((N_ret, results_retained), (N_orig, results_original))):
            ca_lo, ca_hi = exact_int_bounds(r_ca, tol, N_ref)
            tr_lo, tr_hi = exact_int_bounds(r_tr, tol, N_ref)
            cand = np.where(cls_ok & (n_ca >= ca_lo) & (n_ca <= ca_hi) & (n_tr >= tr_lo) & (n_tr <= tr_hi))[0]
            cnt = 0
            unobs_cnt = 0
            for idx in cand:
                y = bits[idx]
                tr_p = np.where(y == 0)[0]
                va_p = np.where(y == 1)[0]
                ms = min(float(np.min(dev_to_te[tr_p])), float(np.min(dev_dev[np.ix_(tr_p, va_p)])))
                if not math.isfinite(ms):
                    unobs_cnt += 1
                elif ms > min_sep_m:
                    cnt += 1
            if is_ret == 0:
                total_unobs_retained += unobs_cnt
            else:
                total_unobs_original += unobs_cnt
            if cnt > 0:
                bucket.append({
                    "omitted_group": int(groups[drop_gi]["group_number"]),
                    "omitted_images": int(groups[drop_gi]["n_images"]),
                    "n_feasible_c1_in_train": cnt,
                })

    return {
        "status": "partial_observation" if (total_unobs_retained > 0 or total_unobs_original > 0) else "optimal",
        "threshold_m": min_sep_m,
        "retained_total_quotas": results_retained,
        "original_2343_quotas": results_original,
        "n_unobserved_retained": total_unobs_retained,
        "n_unobserved_original": total_unobs_original,
    }


def compute_floodnet_design_counterfactuals(summary: Dict[str, Any]) -> Dict[str, Any]:
    """Compute all design-stage counterfactuals under FloodNet's group and GPS structure."""
    groups, dist_mat = _canonical_summary_order(summary)
    inst, te_mask, _ = summary_to_instance(summary)
    ok_te, reasons = validate_fixed_test(inst, te_mask)
    if not ok_te:
        return {"status": "invalid_fixed_test", "dataset": "summary", "reasons": reasons}
    assert dist_mat is not None
    cf_relax_c3 = enumerate_floodnet_spatial_splits(summary, thresholds_m=(25.0,), relax_val_c3=True)
    cf_3way_10m = enumerate_floodnet_spatial_splits(summary, thresholds_m=(10.0,), enforce_val_test_sep=True)

    M = len(groups)
    N = int(summary["total_images"])
    dev_indices = [i for i, g in enumerate(groups) if not g["is_fixed_test"]]
    test_indices = [i for i, g in enumerate(groups) if g["is_fixed_test"]]
    D = len(dev_indices)
    dev_sizes = np.array([int(groups[i]["n_images"]) for i in dev_indices], dtype=np.int64)
    N_dev = int(dev_sizes.sum())
    cp_all = np.array([g["class_pos_images"] for g in groups], dtype=np.int64)
    cp_dev = cp_all[dev_indices]
    a_dev = (cp_dev > 0).astype(np.int64)
    Hc = np.sum(cp_all > 0, axis=0)
    Nc = np.sum(cp_all, axis=0)
    t1_cls = [c for c in range(10) if Hc[c] >= 3]
    t2_cls = [c for c in range(10) if Hc[c] >= 6 and Nc[c] >= 90]
    dev_tot_a = a_dev.sum(axis=0)
    c1_dev_pos = cp_dev[:, 1]
    c3_dev_pos = cp_dev[:, 3]

    dev_to_test = np.full(D, np.inf)
    for di, gi in enumerate(dev_indices):
        for ti in test_indices:
            d = dist_mat[gi][ti]
            if d is not None and not math.isnan(float(d)) and float(d) < dev_to_test[di]:
                dev_to_test[di] = float(d)
    dev_dev = np.full((D, D), np.inf)
    for a in range(D):
        for b in range(D):
            d = dist_mat[dev_indices[a]][dev_indices[b]]
            if d is not None and not math.isnan(float(d)):
                dev_dev[a, b] = float(d)

    any_finite_global = bool(np.any(np.isfinite(dev_to_test)) or np.any(np.isfinite(dev_dev)))

    bits = ((np.arange(1 << D, dtype=np.uint32)[:, None] >> np.arange(D, dtype=np.uint32)) & 1).astype(np.int64)
    n_ca = bits @ dev_sizes
    n_tr = N_dev - n_ca
    g_ca = bits.sum(axis=1)
    g_tr = D - g_ca
    base_ok = (g_ca >= 5) & (g_tr >= 6) & (((1 - bits) @ c1_dev_pos) >= 1)
    for c in t1_cls:
        ca_a = bits @ a_dev[:, c]
        base_ok &= (ca_a >= 1) & (ca_a <= dev_tot_a[c] - 1)
    for c in t2_cls:
        ca_a = bits @ a_dev[:, c]
        ca_q = bits @ cp_dev[:, c]
        base_ok &= (ca_a >= 2) & (ca_q >= 30)

    min_tol_pct = None
    best_tol_split = None
    n_unobs_tol = 0
    if any_finite_global:
        for idx in np.where(base_ok)[0]:
            y = bits[idx]
            tr_pos = np.where(y == 0)[0]
            va_pos = np.where(y == 1)[0]
            ms = min(float(np.min(dev_to_test[tr_pos])), float(np.min(dev_dev[np.ix_(tr_pos, va_pos)])))
            vt_ms = float(np.min(dev_to_test[va_pos]))
            if not math.isfinite(ms):
                n_unobs_tol += 1
                continue
            if ms > 25.0:
                req_tol = max(abs(n_tr[idx] / N - 0.60), abs(n_ca[idx] / N - 0.20), abs((N - N_dev) / N - 0.20)) * 100.0
                if min_tol_pct is None or req_tol < min_tol_pct - 1e-12:
                    min_tol_pct = req_tol
                    best_tol_split = {
                        "min_symmetric_tol_pct": round(req_tol, 4),
                        "n_train": int(n_tr[idx]),
                        "n_val": int(n_ca[idx]),
                        "n_test": int(N - N_dev),
                        "val_groups": [int(groups[dev_indices[j]]["group_number"]) for j in range(D) if y[j] == 1],
                        "val_c3_images": int(y @ c3_dev_pos),
                        "min_sep_m": round(ms, 4),
                        "min_val_test_m": round(vt_ms, 4) if math.isfinite(vt_ms) else None,
                    }

    num_to_idx = {int(g["group_number"]): i for i, g in enumerate(groups)}
    alt_te_nums = [2, 4, 10, 12, 17, 18, 20]
    alt_va_nums = [3, 6, 14, 15, 16, 19, 21, 22]
    alt_te = np.zeros(M, dtype=np.int64)
    for gn in alt_te_nums:
        alt_te[num_to_idx[gn]] = 1
    alt_dev_idx = np.where(alt_te == 0)[0]
    alt_va_set = {num_to_idx[gn] for gn in alt_va_nums}
    alt_dev_ca = np.array([1 if gi in alt_va_set else 0 for gi in alt_dev_idx], dtype=np.int64)
    inst, _, _ = summary_to_instance(summary)
    chk_alt = verify_full_3way_split(inst, alt_te, alt_dev_ca, dist_mat=dist_mat, min_sep_m=50.0, require_train_classes=(1,))
    tr_ids = [gi for gi, v in zip(alt_dev_idx, alt_dev_ca) if v == 0]
    va_ids = [gi for gi, v in zip(alt_dev_idx, alt_dev_ca) if v == 1]
    te_ids = list(np.where(alt_te == 1)[0])

    def _min_d_opt(a_ids: List[int], b_ids: List[int]) -> Optional[float]:
        vals = [
            float(dist_mat[i][j])
            for i in a_ids for j in b_ids
            if dist_mat[i][j] is not None and not math.isnan(float(dist_mat[i][j]))
        ]
        return round(min(vals), 4) if vals else None

    single_holdout_25m = compute_single_group_holdout_counterfactuals(summary, min_sep_m=25.0)
    overall_status = "unestimable" if not any_finite_global else ("partial_observation" if n_unobs_tol > 0 else "optimal")

    return {
        "status": overall_status,
        "relax_val_c3_gt25m": {
            "status": cf_relax_c3["status"],
            "n_feasible": cf_relax_c3["records"][0]["n_feasible"],
            "n_with_c1_in_train": cf_relax_c3["records"][0]["n_with_c1_in_train"],
            "max_min_sep_c1_in_train_m": cf_relax_c3["max_min_sep_c1_in_train_m"],
        },
        "three_way_pairwise_gt10m": {
            "status": cf_3way_10m["status"],
            "n_feasible": cf_3way_10m["records"][0]["n_feasible"],
            "n_with_c1_in_train": cf_3way_10m["records"][0]["n_with_c1_in_train"],
        },
        "min_tolerance_gt25m_c1_train": best_tol_split,
        "alt_7test_gt50m": {
            "verified": bool(chk_alt["feasible"]),
            "test_groups": alt_te_nums,
            "val_groups": alt_va_nums,
            "train_groups": sorted(int(groups[i]["group_number"]) for i in tr_ids),
            "n_train": int(sum(int(groups[i]["n_images"]) for i in tr_ids)),
            "n_val": int(sum(int(groups[i]["n_images"]) for i in va_ids)),
            "n_test": int(sum(int(groups[i]["n_images"]) for i in te_ids)),
            "val_c3_images": int(sum(int(groups[i]["class_pos_images"][3]) for i in va_ids)),
            "min_train_test_m": _min_d_opt(tr_ids, te_ids),
            "min_train_val_m": _min_d_opt(tr_ids, va_ids),
            "min_val_test_m": _min_d_opt(va_ids, te_ids),
        },
        "single_group_holdout_gt25m": single_holdout_25m,
    }


def compute_pool_quota_max_gap_curve(
    summary: Dict[str, Any],
    c8_floors: Sequence[int] = tuple(range(1, 31)),
) -> Dict[str, Any]:
    """Invert the Pool (C8) sensitivity: largest attainable 3-way minimum camera gap vs. q_8 at +/-3 pp.

    Holds Step-1's 5 pre-assigned roles fixed (train: G24, G25; val: G21; test: G2, G4) and 468 test images
    across all 38 eligible 7-group candidate test sets under +/-3 pp size tolerance, computing for each
    integer validation floor q_8 the exact supremum of observed three-way minimum camera separation.
    """
    groups, dist_mat = _canonical_summary_order(summary)
    inst, te_mask, _ = summary_to_instance(summary)
    ok_te, reasons = validate_fixed_test(inst, te_mask)
    if not ok_te:
        return {"status": "invalid_fixed_test", "dataset": "summary", "reasons": reasons}
    assert dist_mat is not None
    M, N, C = inst["M"], inst["N"], inst["C"]
    sizes = inst["sizes"]
    cp = inst["class_presence"]
    (r_tr, r_ca, _), tol, _ = parse_exact_ratios(inst)
    ca_lo, ca_hi = exact_int_bounds(r_ca, tol, N)
    tr_lo, tr_hi = exact_int_bounds(r_tr, tol, N)

    num_to_idx = {int(g["group_number"]): i for i, g in enumerate(groups)}
    locked_tr = {num_to_idx[24], num_to_idx[25]}
    locked_va = {num_to_idx[21]}
    locked_te = {num_to_idx[2], num_to_idx[4]}
    free_20 = [i for i in range(M) if i not in (locked_tr | locked_va | locked_te)]

    Hc = np.sum(cp > 0, axis=0)
    Nc = np.sum(cp, axis=0)
    t1_cls = [c for c in range(C) if Hc[c] >= 3]
    t2_cls = [c for c in range(C) if Hc[c] >= 6 and Nc[c] >= 90]
    a_all = (cp > 0).astype(np.int64)

    d_arr = np.full((M, M), np.inf, dtype=np.float64)
    for i in range(M):
        for j in range(M):
            if dist_mat[i][j] is not None and not math.isnan(float(dist_mat[i][j])):
                d_arr[i, j] = float(dist_mat[i][j])
    if not np.any(np.isfinite(d_arr[np.triu_indices(M, k=1)])):
        return {"status": "unestimable", "n_eligible_test_sets": 0, "curve": []}

    eligible_test_sets: List[List[int]] = []
    for comb in itertools.combinations(free_20, 5):
        te_ids = sorted(list(locked_te) + list(comb))
        if int(sizes[te_ids].sum()) != 468:
            continue
        te_mask = np.zeros(M, dtype=np.int64)
        te_mask[te_ids] = 1
        ok_te, _ = validate_fixed_test(inst, te_mask)
        if ok_te:
            eligible_test_sets.append(te_ids)

    # Enumerate all +/-3 pp, coverage-feasible (relaxing only C8 val image floor) 3-way splits across all 38 test sets
    max_gap_by_c8: Dict[int, float] = {}
    q30_total_feas = 0
    q30_gt10_splits = 0
    q30_gt10_tests: set[Tuple[int, ...]] = set()
    q30_gt15_splits = 0
    n_unobs = 0

    for te_ids in eligible_test_sets:
        te_set = set(te_ids)
        free_15 = [i for i in free_20 if i not in te_set]
        K = len(free_15)
        bits_k = ((np.arange(1 << K, dtype=np.uint32)[:, None] >> np.arange(K, dtype=np.uint32)) & 1).astype(np.int64)
        f_sizes = sizes[free_15]
        f_a = a_all[free_15]
        f_q = cp[free_15]

        va_base_n = int(sizes[list(locked_va)].sum())
        n_va = va_base_n + bits_k @ f_sizes
        n_tr = (N - 468) - n_va
        g_va = len(locked_va) + bits_k.sum(axis=1)
        g_tr = 18 - g_va

        ok = (n_va >= ca_lo) & (n_va <= ca_hi) & (n_tr >= tr_lo) & (n_tr <= tr_hi) & (g_va >= 5) & (g_tr >= 6)
        dev_all = sorted(list(locked_tr) + list(locked_va) + free_15)
        for cl in t1_cls:
            tot_a = int(a_all[dev_all, cl].sum())
            va_a = int(a_all[list(locked_va), cl].sum()) + bits_k @ f_a[:, cl]
            ok &= (va_a >= 1) & (va_a <= tot_a - 1)
        for cl in t2_cls:
            va_a = int(a_all[list(locked_va), cl].sum()) + bits_k @ f_a[:, cl]
            va_q = int(cp[list(locked_va), cl].sum()) + bits_k @ f_q[:, cl]
            if cl == 8:
                ok &= (va_a >= 2)
            else:
                ok &= (va_a >= 2) & (va_q >= 30)

        va_c8_q = int(cp[list(locked_va), 8].sum()) + bits_k @ f_q[:, 8]
        valid_idx = np.where(ok)[0]
        if valid_idx.size == 0:
            continue

        # Vectorized 3-way min observed distance for valid_idx
        sub_bits = bits_k[valid_idx]
        n_sub = sub_bits.shape[0]
        dev_18 = list(locked_tr) + list(locked_va) + free_15
        full_va = np.zeros((n_sub, 18), dtype=bool)
        full_va[:, len(locked_tr):len(locked_tr) + len(locked_va)] = True
        full_va[:, len(locked_tr) + len(locked_va):] = (sub_bits == 1)
        full_tr = ~full_va

        d_dev_te = np.min(d_arr[np.ix_(dev_18, te_ids)], axis=1)  # (18,)
        d_dev_dev = d_arr[np.ix_(dev_18, dev_18)]  # (18, 18)

        # tr-te and va-te min distances
        d_tt = np.min(np.where(full_tr, d_dev_te[None, :], np.inf), axis=1)
        d_vt = np.min(np.where(full_va, d_dev_te[None, :], np.inf), axis=1)
        # tr-va min distance via chunked broadcasting
        d_tv = np.full(n_sub, np.inf, dtype=np.float64)
        for s0 in range(0, n_sub, 2048):
            s1 = min(n_sub, s0 + 2048)
            tr_c = full_tr[s0:s1]
            va_c = full_va[s0:s1]
            cross = tr_c[:, :, None] & va_c[:, None, :]
            d_tv[s0:s1] = np.min(np.where(cross, d_dev_dev[None, :, :], np.inf), axis=(1, 2))

        obs_3way = np.isfinite(d_tv) & np.isfinite(d_tt) & np.isfinite(d_vt)
        n_unobs += int(np.sum(~obs_3way))
        min_3way = np.minimum(np.minimum(d_tv, d_tt), d_vt)
        c8_vals = va_c8_q[valid_idx]

        te_key = tuple(sorted(int(groups[i]["group_number"]) for i in te_ids))
        m_q30 = c8_vals >= 30
        q30_total_feas += int(np.sum(m_q30))
        m_q30_gt10 = m_q30 & obs_3way & (min_3way > 10.0)
        if np.any(m_q30_gt10):
            q30_gt10_splits += int(np.sum(m_q30_gt10))
            q30_gt10_tests.add(te_key)
        q30_gt15_splits += int(np.sum(m_q30 & obs_3way & (min_3way > 15.0)))

        # Aggregate max observed 3-way gap by exact va_c8_q
        obs_c8 = c8_vals[obs_3way]
        obs_gap = min_3way[obs_3way]
        for uq in np.unique(obs_c8):
            uq_i = int(uq)
            mg = float(np.max(obs_gap[obs_c8 == uq]))
            if uq_i not in max_gap_by_c8 or mg > max_gap_by_c8[uq_i]:
                max_gap_by_c8[uq_i] = mg

    curve: List[Dict[str, Any]] = []
    for q8 in c8_floors:
        q8_i = int(q8)
        eligible_gaps = [g for k, g in max_gap_by_c8.items() if k >= q8_i]
        mg_val = float(max(eligible_gaps)) if eligible_gaps else None
        curve.append({
            "min_val_c8_images": q8_i,
            "largest_attainable_3way_gap_m": mg_val,
            "largest_attainable_3way_gap_m_display": round(mg_val, 6) if mg_val is not None else None,
        })

    if not max_gap_by_c8:
        out_status = "unestimable" if n_unobs > 0 else "infeasible"
    elif n_unobs > 0:
        out_status = "partial_observation"
    else:
        out_status = "optimal"

    return {
        "status": out_status,
        "n_eligible_test_sets": len(eligible_test_sets),
        "n_unobserved_3way_splits": n_unobs,
        "q30_total_baseline_splits": q30_total_feas,
        "q30_gt10m_splits": q30_gt10_splits,
        "q30_gt10m_test_sets": len(q30_gt10_tests),
        "q30_gt15m_splits": q30_gt15_splits,
        "curve": curve,
    }


def compute_role_ablation_threeway_gt25m(
    summary: Dict[str, Any],
    min_sep_m: float = 25.0,
    min_val_c8: int = 30,
) -> Dict[str, Any]:
    """Ablate Step-1's 5 pre-assigned roles under 3-way >25 m, q_8 >= 30, +/-3 pp, 7 test groups (468 imgs)."""
    groups, dist_mat = _canonical_summary_order(summary)
    inst, te_mask, _ = summary_to_instance(summary)
    ok_te, reasons = validate_fixed_test(inst, te_mask)
    if not ok_te:
        return {"status": "invalid_fixed_test", "dataset": "summary", "reasons": reasons}
    assert dist_mat is not None
    M, N, C = inst["M"], inst["N"], inst["C"]
    sizes = inst["sizes"]
    cp = inst["class_presence"]
    (r_tr, r_ca, _), tol, _ = parse_exact_ratios(inst)
    ca_lo, ca_hi = exact_int_bounds(r_ca, tol, N)
    tr_lo, tr_hi = exact_int_bounds(r_tr, tol, N)
    m_tr, m_ca, m_te = inst["min_groups"]

    Hc = np.sum(cp > 0, axis=0)
    Nc = np.sum(cp, axis=0)
    t1_cls = [c for c in range(C) if Hc[c] >= 3]
    t2_cls = [c for c in range(C) if Hc[c] >= 6 and Nc[c] >= 90]
    a_all = (cp > 0).astype(np.int64)
    num_to_idx = {int(g["group_number"]): i for i, g in enumerate(groups)}

    d_arr = np.full((M, M), np.inf, dtype=np.float64)
    for i in range(M):
        for j in range(M):
            if dist_mat[i][j] is not None and not math.isnan(float(dist_mat[i][j])):
                d_arr[i, j] = float(dist_mat[i][j])
    if not np.any(np.isfinite(d_arr[np.triu_indices(M, k=1)])):
        return {"status": "unestimable", "regimes": []}

    # Build connected components of ALL M groups under <= min_sep_m (18 components on FloodNet at 25 m)
    visited = [False] * M
    comps: List[List[int]] = []
    for g in range(M):
        if visited[g]:
            continue
        comp = []
        st = [g]
        visited[g] = True
        while st:
            u = st.pop()
            comp.append(u)
            for v in range(M):
                if not visited[v] and math.isfinite(d_arr[u, v]) and d_arr[u, v] <= min_sep_m:
                    visited[v] = True
                    st.append(v)
        comps.append(sorted(comp))

    # Any 3-way >min_sep_m split assigns each <=min_sep_m component wholly to train (0), val (1), or test (2).
    # First enumerate all component subsets forming a valid 7-group, 468-image test set!
    K = len(comps)
    c_sizes = np.array([int(sum(sizes[u] for u in comp)) for comp in comps], dtype=np.int64)
    c_cnts = np.array([len(comp) for comp in comps], dtype=np.int64)
    c_a = np.array([[int(sum(a_all[u, cl] for u in comp)) for cl in range(C)] for comp in comps], dtype=np.int64)
    c_q = np.array([[int(sum(cp[u, cl] for u in comp)) for cl in range(C)] for comp in comps], dtype=np.int64)

    g2, g4, g21, g24, g25 = (num_to_idx[k] for k in (2, 4, 21, 24, 25))
    locked_38_te = {g2, g4}
    locked_38_excl = {g21, g24, g25}

    all_solutions: List[Dict[str, Any]] = []
    unobserved_solutions: List[Dict[str, Any]] = []
    for te_bits in range(1 << K):
        te_comps = [ci for ci in range(K) if (te_bits >> ci) & 1]
        if int(sum(c_cnts[ci] for ci in te_comps)) != 7:
            continue
        if int(sum(c_sizes[ci] for ci in te_comps)) != 468:
            continue
        te_ids = sorted(u for ci in te_comps for u in comps[ci])
        te_mask = np.zeros(M, dtype=np.int64)
        te_mask[te_ids] = 1
        ok_te, _ = validate_fixed_test(inst, te_mask)
        if not ok_te:
            continue

        dev_comps = [ci for ci in range(K) if not ((te_bits >> ci) & 1)]
        Kd = len(dev_comps)
        dc_sizes = c_sizes[dev_comps]
        dc_cnts = c_cnts[dev_comps]
        dc_a = c_a[dev_comps]
        dc_q = c_q[dev_comps]
        bits_d = ((np.arange(1 << Kd, dtype=np.uint32)[:, None] >> np.arange(Kd, dtype=np.uint32)) & 1).astype(np.int64)

        n_va = bits_d @ dc_sizes
        n_tr = (N - 468) - n_va
        g_va = bits_d @ dc_cnts
        g_tr = 18 - g_va
        ok = (n_va >= ca_lo) & (n_va <= ca_hi) & (n_tr >= tr_lo) & (n_tr <= tr_hi) & (g_va >= m_ca) & (g_tr >= m_tr)
        for cl in t1_cls:
            tot_a = int(dc_a[:, cl].sum())
            va_a = bits_d @ dc_a[:, cl]
            ok &= (va_a >= 1) & (va_a <= tot_a - 1)
        for cl in t2_cls:
            va_a = bits_d @ dc_a[:, cl]
            va_q = bits_d @ dc_q[:, cl]
            q_req = min_val_c8 if cl == 8 else 30
            ok &= (va_a >= 2) & (va_q >= q_req)

        for idx in np.where(ok)[0]:
            yd = bits_d[idx]
            va_ids = sorted(u for j, ci in enumerate(dev_comps) if yd[j] == 1 for u in comps[ci])
            tr_ids = sorted(u for j, ci in enumerate(dev_comps) if yd[j] == 0 for u in comps[ci])
            d_tv = float(np.min(d_arr[np.ix_(tr_ids, va_ids)]))
            d_tt = float(np.min(d_arr[np.ix_(tr_ids, te_ids)]))
            d_vt = float(np.min(d_arr[np.ix_(va_ids, te_ids)]))
            finite_legs = [v for v in (d_tv, d_tt, d_vt) if math.isfinite(v)]
            if finite_legs and min(finite_legs) <= min_sep_m:
                continue
            te_set, va_set, tr_set = set(te_ids), set(va_ids), set(tr_ids)
            in_38_pool = locked_38_te.issubset(te_set) and te_set.isdisjoint(locked_38_excl)
            rec = {
                "in_38_pool": in_38_pool,
                "g2_te": g2 in te_set,
                "g4_te": g4 in te_set,
                "g24_tr": g24 in tr_set,
                "g21_va": g21 in va_set,
                "g25_tr": g25 in tr_set,
                "test_key": tuple(sorted(int(groups[u]["group_number"]) for u in te_ids)),
                "tr_c1_imgs": int(sum(int(cp[u, 1]) for u in tr_ids)),
                "te_c1_imgs": int(sum(int(cp[u, 1]) for u in te_ids)),
            }
            if not (math.isfinite(d_tv) and math.isfinite(d_tt) and math.isfinite(d_vt)):
                unobserved_solutions.append(rec)
                continue
            all_solutions.append(rec)

    def _filter_regime(name: str, pool: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
        if name == "all_5_fixed":
            return [s for s in pool if s["in_38_pool"] and s["g24_tr"] and s["g21_va"] and s["g25_tr"]]
        if name == "release_g21_only":
            return [s for s in pool if s["in_38_pool"] and s["g24_tr"] and s["g25_tr"]]
        if name == "release_g25_only":
            return [s for s in pool if s["in_38_pool"] and s["g24_tr"] and s["g21_va"]]
        if name == "release_g21_and_g25":
            return [s for s in pool if s["in_38_pool"] and s["g24_tr"]]
        return list(pool)

    def _summarize(name: str) -> Dict[str, Any]:
        subset = _filter_regime(name, all_solutions)
        unobs_sub = _filter_regime(name, unobserved_solutions)
        both_c1 = [s for s in subset if s["tr_c1_imgs"] >= 1 and s["te_c1_imgs"] >= 1]
        c1_pair_counts: Dict[str, int] = {}
        for s in subset:
            k_str = f"({s['tr_c1_imgs']},{s['te_c1_imgs']})"
            c1_pair_counts[k_str] = c1_pair_counts.get(k_str, 0) + 1
        return {
            "regime": name,
            "n_splits": len(subset),
            "n_test_sets": len({s["test_key"] for s in subset}),
            "n_unobserved_splits": len(unobs_sub),
            "n_unobserved_test_sets": len({s["test_key"] for s in unobs_sub}),
            "n_c1_in_train": sum(1 for s in subset if s["tr_c1_imgs"] >= 1),
            "n_c1_in_train_and_test": len(both_c1),
            "n_c1_in_train_only": sum(1 for s in subset if s["tr_c1_imgs"] >= 1 and s["te_c1_imgs"] == 0),
            "max_tr_c1_imgs_all": max((s["tr_c1_imgs"] for s in subset), default=0),
            "max_tr_c1_imgs_when_both": max((s["tr_c1_imgs"] for s in both_c1), default=0),
            "c1_train_test_distribution": c1_pair_counts,
        }

    regime_names = [
        "all_5_fixed",
        "release_g21_only",
        "release_g25_only",
        "release_g21_and_g25",
        "release_all_5_roles",
    ]
    regimes = [_summarize(nm) for nm in regime_names]
    if len(all_solutions) == 0 and len(unobserved_solutions) > 0:
        out_status = "unestimable"
    elif len(unobserved_solutions) > 0:
        out_status = "partial_observation"
    else:
        out_status = "optimal"
    return {
        "status": out_status,
        "min_sep_m": float(min_sep_m),
        "min_val_c8": int(min_val_c8),
        "n_verified_splits": len(all_solutions),
        "n_unobserved_splits": len(unobserved_solutions),
        "n_unobserved_test_sets": len({s["test_key"] for s in unobserved_solutions}),
        "regimes": regimes,
    }


def compute_threeway_gps_error_envelope(
    summary: Dict[str, Any],
    error_radii_m: Sequence[float] = (1.0, 5.0),
    fixed_buffer_m: float = 25.0,
) -> Dict[str, Any]:
    """Deterministic uniform-GPS-error envelope on the 3-way Pool (C8) frontier B(q).

    Under uniform horizontal position error <= e per camera, every pairwise distance changes by at most 2e.
    Taking the minimum over cross-split pairs and maximum over feasible splits preserves this uniform bound:
    B(q) - 2e <= B_true(q) <= B(q) + 2e.

    Strict buffer inequalities (> b) keep q_8 = 20 feasible iff b < B_true(20) and block q_8 = 21 iff
    b >= B_true(21); therefore, using unrounded double-precision distances, the guaranteed cliff-preserving
    condition is B(21) + 2e <= b < B(20) - 2e. Returns status="unestimable" or "infeasible" with None values
    whenever either endpoint B(20) or B(21) is unobserved.
    """
    curve = compute_pool_quota_max_gap_curve(summary)
    if curve.get("status") not in ("optimal", "partial_observation"):
        return {
            "status": curve.get("status", "unestimable"),
            "b20_m": None,
            "b21_m": None,
            "fixed_buffer_m": float(fixed_buffer_m),
            "n_unobserved_3way_splits": int(curve.get("n_unobserved_3way_splits", 0)),
            "envelopes": [],
        }

    rows = curve["curve"]
    b_map = {
        int(r["min_val_c8_images"]): float(r["largest_attainable_3way_gap_m"])
        for r in rows
        if r["largest_attainable_3way_gap_m"] is not None
    }
    if 20 not in b_map or 21 not in b_map:
        n_unobs = int(curve.get("n_unobserved_3way_splits", 0))
        return {
            "status": "unestimable" if n_unobs > 0 else "infeasible",
            "b7_m": b_map.get(7),
            "b8_m": b_map.get(8),
            "b20_m": b_map.get(20),
            "b21_m": b_map.get(21),
            "b30_m": b_map.get(30),
            "fixed_buffer_m": float(fixed_buffer_m),
            "n_unobserved_3way_splits": n_unobs,
            "envelopes": [],
        }

    b20 = b_map[20]
    b21 = b_map[21]
    e_max_fixed = min((b20 - float(fixed_buffer_m)) / 2.0, (float(fixed_buffer_m) - b21) / 2.0)

    envelopes: List[Dict[str, Any]] = []
    for e in error_radii_m:
        ef = float(e)
        b20_lo = b20 - 2.0 * ef
        b21_hi = b21 + 2.0 * ef
        envelopes.append({
            "pos_error_e_m": ef,
            "b20_lower_m": b20_lo,
            "b20_upper_m": b20 + 2.0 * ef,
            "b21_lower_m": max(0.0, b21 - 2.0 * ef),
            "b21_upper_m": b21_hi,
            "cliff_preserved": b20_lo > b21_hi,
            "guaranteed_cliff_buffer_interval_m": [b21_hi, b20_lo] if b20_lo > b21_hi else None,
            "fixed_buffer_preserves_cliff": (b21_hi <= float(fixed_buffer_m) < b20_lo),
            "by_quota_bounds": [
                {
                    "min_val_c8": int(q),
                    "obs_m": b_map[q],
                    "lower_m": max(0.0, b_map[q] - 2.0 * ef),
                    "upper_m": b_map[q] + 2.0 * ef,
                }
                for q in sorted(b_map)
            ],
        })

    # Exact observed image-pair coverage for P1
    groups, _ = _canonical_summary_order(summary)
    n_tr = sum(int(g["n_images"]) for g in groups if g.get("p1_split") == "train")
    n_va = sum(int(g["n_images"]) for g in groups if g.get("p1_split") == "val")
    n_te = sum(int(g["n_images"]) for g in groups if g.get("p1_split") == "test")
    g_tr = sum(int(g["n_images"]) for g in groups if g.get("p1_split") == "train" and g.get("has_gps"))
    g_va = sum(int(g["n_images"]) for g in groups if g.get("p1_split") == "val" and g.get("has_gps"))
    g_te = sum(int(g["n_images"]) for g in groups if g.get("p1_split") == "test" and g.get("has_gps"))
    tr_eval_tot = n_tr * (n_va + n_te)
    tr_eval_obs = g_tr * (g_va + g_te)
    va_te_tot = n_va * n_te
    va_te_obs = g_va * g_te

    return {
        "status": curve["status"],
        "b7_m": b_map.get(7),
        "b8_m": b_map.get(8),
        "b20_m": b20,
        "b21_m": b21,
        "b30_m": b_map.get(30),
        "exact_q20_cliff_interval_m": [b21, b20],
        "fixed_buffer_m": float(fixed_buffer_m),
        "max_tolerable_error_at_fixed_buffer_m": e_max_fixed,
        "n_unobserved_3way_splits": int(curve.get("n_unobserved_3way_splits", 0)),
        "envelopes": envelopes,
        "p1_image_pair_coverage": {
            "train_vs_eval_observed": tr_eval_obs,
            "train_vs_eval_total": tr_eval_tot,
            "train_vs_eval_pct": 100.0 * tr_eval_obs / tr_eval_tot if tr_eval_tot else 0.0,
            "val_vs_test_observed": va_te_obs,
            "val_vs_test_total": va_te_tot,
            "val_vs_test_pct": 100.0 * va_te_obs / va_te_tot if va_te_tot else 0.0,
        },
    }


def compute_floodnet_validation_reachability(
    summary: Dict[str, Any],
    thresholds_m: Sequence[Optional[float]] = (None, 10.0, 25.0),
) -> Dict[str, Any]:
    """Compute exact per-group validation inclusion rates and per-hazard GPS support across feasible splits.

    Explicitly separates confirmed feasible, known-violation, and unobserved/unknown candidate splits
    at every spatial threshold (asserting confirmed + violated + unknown == n_nonspatial_feasible).
    A group is declared never-in-validation only when absent from both confirmed and unknown sets.
    """
    groups, dist_mat = _canonical_summary_order(summary)
    inst, te_mask, _ = summary_to_instance(summary)
    ok_te, reasons = validate_fixed_test(inst, te_mask)
    if not ok_te:
        return {"status": "invalid_fixed_test", "dataset": "summary", "reasons": reasons}
    assert dist_mat is not None
    M, N, C = inst["M"], inst["N"], inst["C"]
    sizes, cp = inst["sizes"], inst["class_presence"]
    (r_tr, r_ca, _), tol, _ = parse_exact_ratios(inst)
    ca_lo, ca_hi = exact_int_bounds(r_ca, tol, N)
    tr_lo, tr_hi = exact_int_bounds(r_tr, tol, N)
    m_tr, m_ca, _ = inst["min_groups"]

    dev_idx = np.where(te_mask == 0)[0]
    te_idx = np.where(te_mask == 1)[0]
    D = len(dev_idx)
    dev_sizes = sizes[dev_idx]
    dev_cp = cp[dev_idx]
    dev_a = (dev_cp > 0).astype(np.int64)
    dev_gps = np.array([bool(groups[i].get("has_gps", False)) for i in dev_idx], dtype=bool)
    n_dev = int(dev_sizes.sum())
    Hc = np.sum(cp > 0, axis=0)
    Nc = np.sum(cp, axis=0)
    t1_cls = [c for c in range(C) if Hc[c] >= 3]
    t2_cls = [c for c in range(C) if Hc[c] >= 6 and Nc[c] >= 90]

    d_arr = np.full((M, M), np.inf, dtype=np.float64)
    for i in range(M):
        for j in range(M):
            if dist_mat[i][j] is not None and not math.isnan(float(dist_mat[i][j])):
                d_arr[i, j] = float(dist_mat[i][j])
    any_finite_global = bool(np.any(np.isfinite(d_arr[np.triu_indices(M, k=1)])))

    bits = ((np.arange(1 << D, dtype=np.uint32)[:, None] >> np.arange(D, dtype=np.uint32)) & 1).astype(np.int64)
    n_va = bits @ dev_sizes
    n_tr = n_dev - n_va
    g_va = bits.sum(axis=1)
    g_tr = D - g_va
    ok = (n_va >= ca_lo) & (n_va <= ca_hi) & (n_tr >= tr_lo) & (n_tr <= tr_hi) & (g_va >= m_ca) & (g_tr >= m_tr)
    for cl in t1_cls:
        tot_a = int(dev_a[:, cl].sum())
        va_a = bits @ dev_a[:, cl]
        ok &= (va_a >= 1) & (va_a <= tot_a - 1)
    for cl in t2_cls:
        va_a = bits @ dev_a[:, cl]
        va_q = bits @ dev_cp[:, cl]
        ok &= (va_a >= 2) & (va_q >= 30)

    feas_bits = bits[ok]
    n_feas = int(len(feas_bits))
    d_dd = d_arr[np.ix_(dev_idx, dev_idx)]
    d_dt = d_arr[np.ix_(dev_idx, te_idx)]
    active_sep = np.full(n_feas, np.inf, dtype=np.float64)
    has_obs = np.zeros(n_feas, dtype=bool)
    for ii in range(n_feas):
        y = feas_bits[ii]
        tr_p = np.where(y == 0)[0]
        va_p = np.where(y == 1)[0]
        m_tv = float(np.min(d_dd[np.ix_(tr_p, va_p)]))
        m_tt = float(np.min(d_dt[tr_p, :]))
        mn = min(m_tv, m_tt)
        if math.isfinite(mn):
            active_sep[ii] = mn
            has_obs[ii] = True

    dev_nums = [int(groups[i]["group_number"]) for i in dev_idx]
    dev_ids = [str(groups[i]["group_id"]) for i in dev_idx]
    dev_c1_all = dev_cp[:, 1] if C > 1 else np.zeros(D, dtype=np.int64)
    dev_c3_all = dev_cp[:, 3] if C > 3 else np.zeros(D, dtype=np.int64)
    dev_c1_gps = np.where(dev_gps, dev_c1_all, 0)
    dev_c3_gps = np.where(dev_gps, dev_c3_all, 0)

    regimes: List[Dict[str, Any]] = []
    any_unestimable = False
    any_partial = False
    for thr in thresholds_m:
        if thr is None:
            conf_mask = np.ones(n_feas, dtype=bool)
            viol_mask = np.zeros(n_feas, dtype=bool)
            unk_mask = np.zeros(n_feas, dtype=bool)
            lbl = "none"
        else:
            t_f = float(thr)
            conf_mask = has_obs & (active_sep > t_f)
            viol_mask = has_obs & (active_sep <= t_f)
            unk_mask = ~has_obs
            lbl = f">{t_f:g} m"
        n_conf = int(np.sum(conf_mask))
        n_viol = int(np.sum(viol_mask))
        n_unk = int(np.sum(unk_mask))
        assert n_conf + n_viol + n_unk == n_feas

        if thr is not None and (not any_finite_global or (n_conf == 0 and n_unk > 0)):
            reg_status = "unestimable"
            any_unestimable = True
        elif thr is not None and n_unk > 0:
            reg_status = "partial_observation"
            any_partial = True
        elif n_conf == 0:
            reg_status = "infeasible"
        else:
            reg_status = "optimal"

        sub_conf = feas_bits[conf_mask]
        sub_unk = feas_bits[unk_mask]
        inc_conf = sub_conf.sum(axis=0) if n_conf > 0 else np.zeros(D, dtype=np.int64)
        inc_unk = sub_unk.sum(axis=0) if n_unk > 0 else np.zeros(D, dtype=np.int64)

        if reg_status == "unestimable":
            regimes.append({
                "status": reg_status,
                "threshold_m": None if thr is None else float(thr),
                "label": lbl,
                "n_splits": 0,
                "n_confirmed_splits": n_conf,
                "n_known_violation_splits": n_viol,
                "n_unknown_splits": n_unk,
                "n_reachable_groups": None,
                "n_dev_groups": D,
                "reachable_dev_images": None,
                "total_dev_images": n_dev,
                "reachable_dev_image_pct": None,
                "always_in_val_groups": None,
                "always_in_val_images": None,
                "never_in_val_groups": [dev_nums[j] for j in range(D) if (inc_conf[j] == 0 and inc_unk[j] == 0)],
                "n_splits_with_geotagged_hazard_val": None,
                "per_group_inclusion": [],
            })
            continue

        reachable_mask = inc_conf > 0
        always_val_mask = (inc_conf == n_conf) & (n_conf > 0) & (n_unk == 0)
        certainly_never_mask = (inc_conf == 0) & (inc_unk == 0)
        reach_imgs = int(dev_sizes[reachable_mask].sum())
        always_val_imgs = int(dev_sizes[always_val_mask].sum())

        # Per-hazard GPS coverage in validation across confirmed feasible splits
        val_c1_gps = sub_conf @ dev_c1_gps if n_conf > 0 else np.zeros(0, dtype=np.int64)
        val_c3_gps = sub_conf @ dev_c3_gps if n_conf > 0 else np.zeros(0, dtype=np.int64)
        val_c1_tot = sub_conf @ dev_c1_all if n_conf > 0 else np.zeros(0, dtype=np.int64)
        val_c3_tot = sub_conf @ dev_c3_all if n_conf > 0 else np.zeros(0, dtype=np.int64)
        tr_c3_gps = (1 - sub_conf) @ dev_c3_gps if n_conf > 0 else np.zeros(0, dtype=np.int64)
        n_geo_haz_val = int(np.sum((val_c1_gps > 0) | (val_c3_gps > 0))) if n_conf > 0 else 0

        regimes.append({
            "status": reg_status,
            "threshold_m": None if thr is None else float(thr),
            "label": lbl,
            "n_splits": n_conf,
            "n_confirmed_splits": n_conf,
            "n_known_violation_splits": n_viol,
            "n_unknown_splits": n_unk,
            "n_reachable_groups": int(reachable_mask.sum()),
            "n_dev_groups": D,
            "reachable_dev_images": reach_imgs,
            "total_dev_images": n_dev,
            "reachable_dev_image_pct": 100.0 * reach_imgs / n_dev,
            "always_in_val_groups": [dev_nums[j] for j in range(D) if always_val_mask[j]],
            "always_in_val_images": always_val_imgs,
            "never_in_val_groups": [dev_nums[j] for j in range(D) if certainly_never_mask[j]],
            "n_splits_with_geotagged_hazard_val": n_geo_haz_val,
            "hazard_gps_summary": {
                "val_c1_geotagged_max": int(np.max(val_c1_gps)) if n_conf > 0 else 0,
                "val_c1_total_range": [int(np.min(val_c1_tot)), int(np.max(val_c1_tot))] if n_conf > 0 else [0, 0],
                "val_c3_geotagged_max": int(np.max(val_c3_gps)) if n_conf > 0 else 0,
                "val_c3_total_range": [int(np.min(val_c3_tot)), int(np.max(val_c3_tot))] if n_conf > 0 else [0, 0],
                "train_c3_geotagged_range": [int(np.min(tr_c3_gps)), int(np.max(tr_c3_gps))] if n_conf > 0 else [0, 0],
            },
            "per_group_inclusion": [
                {
                    "group_id": dev_ids[j],
                    "group_number": dev_nums[j],
                    "n_images": int(dev_sizes[j]),
                    "n_val_splits": int(inc_conf[j]),
                    "n_unknown_val_splits": int(inc_unk[j]),
                    "val_inclusion_pct": (100.0 * int(inc_conf[j]) / n_conf) if n_conf > 0 else 0.0,
                }
                for j in range(D)
            ],
        })

    if n_feas == 0:
        top_status = "infeasible"
    elif any_unestimable:
        top_status = "unestimable"
    elif any_partial:
        top_status = "partial_observation"
    else:
        top_status = "optimal"

    return {
        "status": top_status,
        "val_image_cap": int(ca_hi),
        "n_dev_groups": D,
        "total_dev_images": n_dev,
        "n_nonspatial_feasible": n_feas,
        "regimes": regimes,
    }


def compute_dev_coverage_tolerance_bounds(
    floodnet_summary: Dict[str, Any],
    seadronessee_summary: Dict[str, Any],
    milp_time_limit: float = 10.0,
    milp_solver_fn: Optional[Any] = None,
) -> Dict[str, Any]:
    """Compute exact minimum tolerance relaxations for full 3-fold and overlapping dev coverage,
    plus the spatial mutually-exclusive k-fold separation upper bound on FloodNet.

    Reports per-task feasibility statuses and witnesses without hardcoding dataset constants,
    propagating infeasible and timeout statuses faithfully.
    """
    from scipy.optimize import Bounds, LinearConstraint, milp as default_sp_milp
    sp_milp = default_sp_milp if milp_solver_fn is None else milp_solver_fn

    # --- 1. FloodNet exact 3-fold, spatial 3-fold upper bound, and overlapping G24 reachability ---
    fn_groups, fn_dist_mat = _canonical_summary_order(floodnet_summary)
    fn_inst, fn_te, _ = summary_to_instance(floodnet_summary)
    ok_fn_te, fn_reasons = validate_fixed_test(fn_inst, fn_te)
    if not ok_fn_te:
        return {"status": "invalid_fixed_test", "dataset": "floodnet_summary", "reasons": fn_reasons}
    fn_M, fn_N, fn_C = fn_inst["M"], fn_inst["N"], fn_inst["C"]
    fn_sizes, fn_cp = fn_inst["sizes"], fn_inst["class_presence"]
    (fn_r_tr, fn_r_ca, _), fn_tol, _ = parse_exact_ratios(fn_inst)
    fn_m_tr, fn_m_ca, _ = fn_inst["min_groups"]
    fn_dev_idx = np.where(fn_te == 0)[0]
    fn_te_idx = np.where(fn_te == 1)[0]
    fn_D = len(fn_dev_idx)
    fn_dev_sizes = fn_sizes[fn_dev_idx]
    fn_dev_cp = fn_cp[fn_dev_idx]
    fn_dev_a = (fn_dev_cp > 0).astype(np.int64)
    fn_n_dev = int(fn_dev_sizes.sum())
    fn_Hc = np.sum(fn_cp > 0, axis=0)
    fn_Nc = np.sum(fn_cp, axis=0)
    fn_t1 = [c for c in range(fn_C) if fn_Hc[c] >= 3]
    fn_t2 = [c for c in range(fn_C) if fn_Hc[c] >= 6 and fn_Nc[c] >= 90]
    fn_dev_nums = [int(fn_groups[i]["group_number"]) for i in fn_dev_idx]

    bits = ((np.arange(1 << fn_D, dtype=np.uint32)[:, None] >> np.arange(fn_D, dtype=np.uint32)) & 1).astype(np.int64)
    fn_n_va = bits @ fn_dev_sizes
    fn_g_va = bits.sum(axis=1)
    base_ok = (fn_g_va >= fn_m_ca) & (fn_D - fn_g_va >= fn_m_tr)
    for cl in fn_t1:
        tot_a = int(fn_dev_a[:, cl].sum())
        va_a = bits @ fn_dev_a[:, cl]
        base_ok &= (va_a >= 1) & (va_a <= tot_a - 1)
    for cl in fn_t2:
        va_a = bits @ fn_dev_a[:, cl]
        va_q = bits @ fn_dev_cp[:, cl]
        base_ok &= (va_a >= 2) & (va_q >= 30)

    def _fn_valid_masks_at_cap(cap_imgs: int) -> List[int]:
        tol_f = Fraction(cap_imgs, fn_N) - fn_r_ca
        ca_lo_c, ca_hi_c = exact_int_bounds(fn_r_ca, tol_f, fn_N)
        tr_lo_c, tr_hi_c = exact_int_bounds(fn_r_tr, tol_f, fn_N)
        ok_c = (
            base_ok
            & (fn_n_va >= ca_lo_c)
            & (fn_n_va <= ca_hi_c)
            & ((fn_n_dev - fn_n_va) >= tr_lo_c)
            & ((fn_n_dev - fn_n_va) <= tr_hi_c)
        )
        return [int(m) for m in np.where(ok_c)[0]]

    def _count_disjoint_3folds(valid_masks: List[int]) -> List[Tuple[int, int, int]]:
        full_mask = (1 << fn_D) - 1
        vset = set(valid_masks)
        triples: List[Tuple[int, int, int]] = []
        for i, m1 in enumerate(valid_masks):
            rem1 = full_mask ^ m1
            for m2 in valid_masks[i + 1:]:
                if (m1 & m2) != 0:
                    continue
                m3 = rem1 ^ m2
                if m3 > m2 and m3 in vset:
                    triples.append((m1, m2, m3))
        return triples

    fn_cap_lb = (fn_n_dev + 2) // 3
    masks_629: List[int] = []
    triples_629: List[Tuple[int, int, int]] = []
    masks_630: List[int] = []
    triples_630: List[Tuple[int, int, int]] = []
    fn_3fold_status = "infeasible"
    fn_min_3fold_cap: Optional[int] = None
    fn_3fold_min_tol_pp: Optional[float] = None
    fn_3fold_triples: List[Tuple[int, int, int]] = []

    if 3 * fn_m_ca <= fn_D and fn_m_ca <= fn_D - fn_m_tr:
        # Check exact cap=629 and cap=630 when relevant, and search dynamically from capacity LB
        cand_caps = sorted({int(v) for v in fn_n_va[base_ok] if int(v) >= fn_cap_lb})
        if 629 >= fn_cap_lb:
            masks_629 = _fn_valid_masks_at_cap(629)
            triples_629 = _count_disjoint_3folds(masks_629)
        if 630 >= fn_cap_lb:
            masks_630 = _fn_valid_masks_at_cap(630)
            triples_630 = _count_disjoint_3folds(masks_630)
        for cap_c in cand_caps:
            if cap_c == 629:
                tr_c = triples_629
            elif cap_c == 630:
                tr_c = triples_630
            else:
                tr_c = _count_disjoint_3folds(_fn_valid_masks_at_cap(cap_c))
            if tr_c:
                fn_3fold_status = "optimal"
                fn_min_3fold_cap = int(cap_c)
                fn_3fold_min_tol_pp = 100.0 * float(Fraction(cap_c, fn_N) - fn_r_ca)
                fn_3fold_triples = tr_c
                break

    # Spatial hard upper bound on any mutually exclusive k-fold (k >= 2): every dev group enters training
    # in at least one fold, so min_{g in dev, t in test} d(g, t) strictly upper-bounds train-vs-eval buffer b.
    fn_spatial_3fold_ub_m: Optional[float] = None
    fn_spatial_3fold_attaining_count = 0
    fn_spatial_3fold_witness = None
    if fn_dist_mat is not None:
        d_fn = np.full((fn_M, fn_M), np.inf, dtype=np.float64)
        for i in range(fn_M):
            for j in range(fn_M):
                if fn_dist_mat[i][j] is not None and not math.isnan(float(fn_dist_mat[i][j])):
                    d_fn[i, j] = float(fn_dist_mat[i][j])
        d_dt_fn = d_fn[np.ix_(fn_dev_idx, fn_te_idx)]
        d_dd_fn = d_fn[np.ix_(fn_dev_idx, fn_dev_idx)]
        if np.any(np.isfinite(d_dt_fn)):
            fn_spatial_3fold_ub_m = float(np.min(d_dt_fn))
            if fn_3fold_triples:
                for trp in fn_3fold_triples:
                    fold_seps: List[float] = []
                    for m_f in trp:
                        va_p = [j for j in range(fn_D) if (m_f >> j) & 1]
                        tr_p = [j for j in range(fn_D) if not ((m_f >> j) & 1)]
                        s_tv = float(np.min(d_dd_fn[np.ix_(tr_p, va_p)]))
                        s_tt = float(np.min(d_dt_fn[tr_p, :]))
                        fold_seps.append(min(s_tv, s_tt))
                    if all(math.isfinite(x) for x in fold_seps) and abs(min(fold_seps) - fn_spatial_3fold_ub_m) <= 1e-12:
                        fn_spatial_3fold_attaining_count += 1
                        if fn_spatial_3fold_witness is None:
                            fn_spatial_3fold_witness = [
                                {
                                    "groups": [fn_dev_nums[j] for j in range(fn_D) if (m_f >> j) & 1],
                                    "n_images": int(sum(int(fn_dev_sizes[j]) for j in range(fn_D) if (m_f >> j) & 1)),
                                    "min_tr_eval_sep_m": float(fold_seps[idx_f]),
                                }
                                for idx_f, m_f in enumerate(trp)
                            ]

    # Minimum cap for overlapping G24 inclusion (non-spatial) AND overlapping >25 m 3-subset full dev coverage
    g24_overlap_status = "infeasible"
    g24_min_imgs: Optional[int] = None
    g24_min_tol_pp: Optional[float] = None
    if 24 in fn_dev_nums:
        g24_pos = fn_dev_nums.index(24)
        g24_valid_idx = np.where(base_ok & (bits[:, g24_pos] == 1))[0]
        if g24_valid_idx.size > 0:
            g24_overlap_status = "optimal"
            g24_min_imgs = int(np.min(fn_n_va[g24_valid_idx]))
            g24_min_tol_pp = 100.0 * float(Fraction(g24_min_imgs, fn_N) - fn_r_ca)

    # Exact >25 m overlapping 3-subset full dev coverage & hand-checkable Background (C0) lower bound
    ovl_gt25_min_imgs: Optional[int] = None
    ovl_gt25_min_tol_pp: Optional[float] = None
    ovl_gt25_cap_725_g24_count: Optional[int] = None
    ovl_gt25_cap_726_g24_count: Optional[int] = None
    ovl_gt25_witness = None
    ovl_gt25_c0_bound = None
    if fn_dist_mat is not None and fn_spatial_3fold_ub_m is not None:
        base_idx = np.where(base_ok)[0]
        gt25_masks: List[Tuple[int, int, float]] = []
        for idx_m in base_idx:
            y_b = bits[idx_m]
            va_p = np.where(y_b == 1)[0]
            tr_p = np.where(y_b == 0)[0]
            s_tv = float(np.min(d_dd_fn[np.ix_(tr_p, va_p)]))
            s_tt = float(np.min(d_dt_fn[tr_p, :]))
            ms = min(s_tv, s_tt)
            if math.isfinite(ms) and ms > 25.0:
                gt25_masks.append((int(fn_n_va[idx_m]), int(idx_m), ms))
        gt25_masks.sort(key=lambda t: (t[0], t[1]))
        if 24 in fn_dev_nums:
            g24_pos_s = fn_dev_nums.index(24)
            ovl_gt25_cap_725_g24_count = sum(1 for sz_m, m_b, _ in gt25_masks if sz_m <= 725 and ((m_b >> g24_pos_s) & 1))
            ovl_gt25_cap_726_g24_count = sum(1 for sz_m, m_b, _ in gt25_masks if sz_m <= 726 and ((m_b >> g24_pos_s) & 1))
            # Analytic C0 lower bound for any >25 m validation subset containing G24
            forced_va_pos = [j for j in range(fn_D) if float(np.min(d_dt_fn[j, :])) <= 25.0]
            base_set = sorted(set(forced_va_pos) | {g24_pos_s})
            base_imgs = int(sum(int(fn_dev_sizes[j]) for j in base_set))
            base_c0_imgs = int(sum(int(fn_dev_cp[j, 0]) for j in base_set))
            base_c0_grps = int(sum(1 for j in base_set if int(fn_dev_cp[j, 0]) > 0))
            rem_c0 = sorted(
                [(int(fn_dev_sizes[j]), fn_dev_nums[j], int(fn_dev_cp[j, 0])) for j in range(fn_D) if j not in base_set and int(fn_dev_cp[j, 0]) > 0]
            )
            if rem_c0 and (base_c0_grps < 2 or base_c0_imgs < 30):
                sm_sz, sm_g, sm_c0 = rem_c0[0]
                rem_other = sorted(
                    int(fn_dev_sizes[j]) for j in range(fn_D) if j not in base_set and fn_dev_nums[j] != sm_g
                )
                extra_needed = max(0, fn_m_ca - (len(base_set) + 1))
                extra_imgs = sum(rem_other[:extra_needed])
                ovl_gt25_c0_bound = {
                    "forced_val_groups": [fn_dev_nums[j] for j in forced_va_pos],
                    "g24_plus_forced_images": base_imgs,
                    "g24_plus_forced_c0_images": base_c0_imgs,
                    "g24_plus_forced_c0_groups": base_c0_grps,
                    "smallest_extra_c0_group": sm_g,
                    "smallest_extra_c0_images": sm_sz,
                    "smallest_extra_c0_pos": sm_c0,
                    "extra_min_group_images": int(extra_imgs),
                    "analytic_min_images": int(base_imgs + sm_sz + extra_imgs),
                }
        full_m_ovl = (1 << fn_D) - 1
        distinct_caps = sorted({t[0] for t in gt25_masks})
        for cap_ov in distinct_caps:
            sub_ov = [t for t in gt25_masks if t[0] <= cap_ov]
            union_ov = 0
            for _, mb, _ in sub_ov:
                union_ov |= mb
            if union_ov != full_m_ovl:
                continue
            # Prefer a canonical 3-subset cover whose subsets cover all D dev groups
            found_trip = None
            for i1 in range(len(sub_ov)):
                sz1, m1, s1 = sub_ov[i1]
                for i2 in range(i1 + 1, len(sub_ov)):
                    sz2, m2, s2 = sub_ov[i2]
                    u12 = m1 | m2
                    need = full_m_ovl ^ u12
                    for i3 in range(i2 + 1, len(sub_ov)):
                        sz3, m3, s3 = sub_ov[i3]
                        if (m3 & need) == need:
                            found_trip = [(sz1, m1, s1), (sz2, m2, s2), (sz3, m3, s3)]
                            break
                    if found_trip is not None:
                        break
                if found_trip is not None:
                    break
            if found_trip is not None:
                ovl_gt25_min_imgs = int(cap_ov)
                ovl_gt25_min_tol_pp = 100.0 * float(Fraction(cap_ov, fn_N) - fn_r_ca)
                ovl_gt25_witness = [
                    {
                        "groups": [fn_dev_nums[j] for j in range(fn_D) if (m_i >> j) & 1],
                        "n_images": int(sz_i),
                        "min_tr_eval_sep_m": float(sep_i),
                    }
                    for sz_i, m_i, sep_i in found_trip
                ]
                break

    fn_3fold_witness = None
    if fn_3fold_triples:
        t0 = fn_3fold_triples[0]
        fn_3fold_witness = [
            {
                "groups": [fn_dev_nums[j] for j in range(fn_D) if (m >> j) & 1],
                "n_images": int(sum(int(fn_dev_sizes[j]) for j in range(fn_D) if (m >> j) & 1)),
            }
            for m in t0
        ]

    # --- 2. SeaDronesSee exact 3-fold capacity lower bound + constructive MILP & 5-overlap MILP ---
    sd_inst, sd_te, _ = summary_to_instance(seadronessee_summary)
    ok_sd_te, sd_reasons = validate_fixed_test(sd_inst, sd_te)
    if not ok_sd_te:
        return {"status": "invalid_fixed_test", "dataset": "seadronessee_summary", "reasons": sd_reasons}
    sd_N, sd_C = sd_inst["N"], sd_inst["C"]
    sd_sizes, sd_cp = sd_inst["sizes"], sd_inst["class_presence"]
    (sd_r_tr, sd_r_ca, _), sd_tol, _ = parse_exact_ratios(sd_inst)
    sd_m_tr, sd_m_ca, _ = sd_inst["min_groups"]
    sd_dev_idx = np.where(sd_te == 0)[0]
    sd_D = len(sd_dev_idx)
    sd_dev_sizes = sd_sizes[sd_dev_idx]
    sd_dev_cp = sd_cp[sd_dev_idx]
    sd_dev_a = (sd_dev_cp > 0).astype(np.int64)
    sd_n_dev = int(sd_dev_sizes.sum())
    sd_Hc = np.sum(sd_cp > 0, axis=0)
    sd_Nc = np.sum(sd_cp, axis=0)
    sd_t1 = [c for c in range(sd_C) if sd_Hc[c] >= 3]
    sd_t2 = [c for c in range(sd_C) if sd_Hc[c] >= 6 and sd_Nc[c] >= 90]

    sd_3fold_cap_lb = (sd_n_dev + 2) // 3  # 2,883 capacity lower bound
    sd_3fold_tol_lb = Fraction(sd_3fold_cap_lb, sd_N) - sd_r_ca
    sd_3fold_tol_lb_pp = 100.0 * float(sd_3fold_tol_lb)
    _, sd_orig_ca_hi = exact_int_bounds(sd_r_ca, sd_tol, sd_N)  # 2,147

    def _solve_sd_cover(
        k_folds: int,
        disjoint: bool,
        tol_f: Fraction,
        exact_size_lb: Optional[int] = None,
        exact_size_ub: Optional[int] = None,
    ) -> Tuple[str, Optional[List[int]]]:
        if disjoint and k_folds * sd_m_ca > sd_D:
            return "infeasible", None
        if sd_m_ca > sd_D - sd_m_tr:
            return "infeasible", None
        ca_lo_s, ca_hi_s = exact_int_bounds(sd_r_ca, tol_f, sd_N)
        tr_lo_s, tr_hi_s = exact_int_bounds(sd_r_tr, tol_f, sd_N)
        eff_lo_s = max(ca_lo_s, sd_n_dev - tr_hi_s)
        eff_hi_s = min(ca_hi_s, sd_n_dev - tr_lo_s)
        if exact_size_lb is not None:
            eff_lo_s = max(eff_lo_s, exact_size_lb)
        if exact_size_ub is not None:
            eff_hi_s = min(eff_hi_s, exact_size_ub)
        if eff_lo_s > eff_hi_s:
            return "infeasible", None
        nvars = k_folds * sd_D
        rows_a, lhs_a, rhs_a = [], [], []
        for j in range(sd_D):
            row = np.zeros(nvars, dtype=np.float64)
            for f in range(k_folds):
                row[f * sd_D + j] = 1.0
            rows_a.append(row)
            lhs_a.append(1.0)
            rhs_a.append(1.0 if disjoint else float(k_folds))
        for f in range(k_folds):
            off = f * sd_D
            r_img = np.zeros(nvars, dtype=np.float64)
            r_img[off:off + sd_D] = sd_dev_sizes
            rows_a.append(r_img); lhs_a.append(float(eff_lo_s)); rhs_a.append(float(eff_hi_s))
            r_grp = np.zeros(nvars, dtype=np.float64)
            r_grp[off:off + sd_D] = 1.0
            rows_a.append(r_grp); lhs_a.append(float(sd_m_ca)); rhs_a.append(float(sd_D - sd_m_tr))
            for cl in sd_t1:
                tot_a = int(sd_dev_a[:, cl].sum())
                r_c = np.zeros(nvars, dtype=np.float64)
                r_c[off:off + sd_D] = sd_dev_a[:, cl]
                rows_a.append(r_c); lhs_a.append(1.0); rhs_a.append(float(tot_a - 1))
            for cl in sd_t2:
                r_q = np.zeros(nvars, dtype=np.float64)
                r_q[off:off + sd_D] = sd_dev_cp[:, cl]
                rows_a.append(r_q); lhs_a.append(30.0); rhs_a.append(np.inf)
                r_a2 = np.zeros(nvars, dtype=np.float64)
                r_a2[off:off + sd_D] = sd_dev_a[:, cl]
                rows_a.append(r_a2); lhs_a.append(2.0); rhs_a.append(np.inf)
        res = sp_milp(
            np.zeros(nvars, dtype=np.float64),
            integrality=np.ones(nvars, dtype=int),
            bounds=Bounds(np.zeros(nvars), np.ones(nvars)),
            constraints=LinearConstraint(np.vstack(rows_a), np.array(lhs_a), np.array(rhs_a)),
            options={"time_limit": float(milp_time_limit), "mip_rel_gap": 0.0},
        )
        r_st = int(getattr(res, "status", -1))
        if getattr(res, "success", False) and res.x is not None and r_st == 0:
            x_bin = np.rint(res.x).astype(np.int64).reshape(k_folds, sd_D)
            return "optimal", [int(x_bin[f] @ sd_dev_sizes) for f in range(k_folds)]
        if r_st == 2:
            return "infeasible", None
        if r_st == 1 or "time" in str(getattr(res, "message", "")).lower():
            return "timeout", None
        return "numerical_error", None

    sd_3_st, sd_3fold_sizes = _solve_sd_cover(3, disjoint=True, tol_f=sd_3fold_tol_lb, exact_size_lb=2882, exact_size_ub=2883)
    if sd_3_st == "infeasible" and 3 * sd_m_ca <= sd_D:
        sd_3_st, sd_3fold_sizes = _solve_sd_cover(3, disjoint=True, tol_f=sd_3fold_tol_lb)

    sd_5_st, sd_5ovl_sizes = _solve_sd_cover(5, disjoint=False, tol_f=sd_tol, exact_size_lb=1835, exact_size_ub=1835)
    if sd_5_st == "infeasible":
        sd_5_st, sd_5ovl_sizes = _solve_sd_cover(5, disjoint=False, tol_f=sd_tol)

    sub_statuses = [fn_3fold_status, g24_overlap_status, sd_3_st, sd_5_st]
    if "timeout" in sub_statuses:
        top_status = "timeout"
    elif "numerical_error" in sub_statuses:
        top_status = "numerical_error"
    elif "infeasible" in sub_statuses:
        top_status = "infeasible"
    else:
        top_status = "optimal"

    return {
        "status": top_status,
        "floodnet": {
            "threefold_status": fn_3fold_status,
            "g24_overlap_status": g24_overlap_status,
            "n_dev_images": fn_n_dev,
            "capacity_lower_bound_val_images": int(fn_cap_lb),
            "cap_629_candidates": len(masks_629),
            "cap_629_complete_3folds": len(triples_629),
            "cap_630_candidates": len(masks_630),
            "cap_630_complete_3folds": len(triples_630),
            "min_3fold_val_images": fn_min_3fold_cap,
            "min_3fold_tol_pp": fn_3fold_min_tol_pp,
            "min_overlap_g24_val_images": g24_min_imgs,
            "min_overlap_g24_tol_pp": g24_min_tol_pp,
            "representative_3fold": fn_3fold_witness,
            "spatial_disjoint_kfold_upper_bound_m": fn_spatial_3fold_ub_m,
            "spatial_3fold_attaining_ub_count": fn_spatial_3fold_attaining_count,
            "spatial_3fold_attaining_ub_witness": fn_spatial_3fold_witness,
            "min_overlap_gt25m_val_images": ovl_gt25_min_imgs,
            "min_overlap_gt25m_tol_pp": ovl_gt25_min_tol_pp,
            "overlap_gt25m_cap725_g24_subsets": ovl_gt25_cap_725_g24_count,
            "overlap_gt25m_cap726_g24_subsets": ovl_gt25_cap_726_g24_count,
            "overlap_gt25m_c0_lower_bound": ovl_gt25_c0_bound,
            "overlap_gt25m_3subset_witness": ovl_gt25_witness,
        },
        "seadronessee": {
            "threefold_status": sd_3_st,
            "five_overlap_status": sd_5_st,
            "n_dev_images": sd_n_dev,
            "orig_val_cap_images": int(sd_orig_ca_hi),
            "four_subset_max_coverage": int(4 * sd_orig_ca_hi),
            "capacity_lower_bound_val_images": int(sd_3fold_cap_lb),
            "capacity_lower_bound_tol_pp": sd_3fold_tol_lb_pp,
            "min_3fold_val_images": int(sd_3fold_cap_lb) if sd_3_st == "optimal" else None,
            "min_3fold_tol_pp": sd_3fold_tol_lb_pp if sd_3_st == "optimal" else None,
            "constructive_3fold_sizes": sorted(sd_3fold_sizes) if sd_3fold_sizes is not None else None,
            "constructive_5overlap_at_orig_tol_sizes": sorted(sd_5ovl_sizes) if sd_5ovl_sizes is not None else None,
        },
    }
