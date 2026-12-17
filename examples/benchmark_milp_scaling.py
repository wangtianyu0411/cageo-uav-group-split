"""Single-entry CPU benchmark for constrained group splitting (Table 6 & Supplementary Table S6).

Measures every baseline and exact solver with the SAME outer ``time.perf_counter()`` timer
after one-time HiGHS warmup, alternating solver execution order across instances, and logging
exact stage breakdowns (build, Stage 1+2, Stage 3, post-solve verification), pre-screening
counts, and adversarial edge-case verifications.

Pre-screening disclosure:
  ``pick_valid_fixed_test()`` solves a full non-spatial 3-way feasibility screen before
  benchmarking, so every accepted synthetic instance admits at least one non-spatial feasible
  split before 2D spatial proximity constraints are added. Exact ``seeds_tried / accepted /
  rejected`` counts are logged for every scale.

Usage:
    python examples/benchmark_milp_scaling.py
    python examples/benchmark_milp_scaling.py --save-json path/to/milp_scaling_authoritative.json
"""
from __future__ import annotations

import argparse
import copy
import json
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
from scipy.optimize import Bounds, LinearConstraint, milp

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from cageo_split.milp_solver import (
    benchmark_repaired_greedy_multiseed,
    build_conflict_instance,
    check_split_feasibility,
    exact_int_bounds,
    find_critical_separation,
    make_synthetic_instance,
    parse_exact_ratios,
    random_sequential_search,
    repaired_greedy_budgeted,
    solve_integerized_3stage_milp,
    solve_scalarized_milp,
    validate_fixed_test,
)
from cageo_split.spatial_audit import enumerate_floodnet_spatial_splits, summary_to_instance


def _timed_call(fn, *args, **kwargs) -> Tuple[Dict[str, Any], float]:
    """Run any solver call under an identical outer wall-clock stopwatch (ms)."""
    t0 = time.perf_counter()
    res = fn(*args, **kwargs)
    return res, (time.perf_counter() - t0) * 1000.0


def pick_valid_fixed_test(inst: Dict[str, Any]) -> Optional[np.ndarray]:
    """Full non-spatial 3-way feasibility screen returning one valid fixed held-out test mask."""
    M, N, C = inst["M"], inst["N"], inst["C"]
    sizes, cp = inst["sizes"], inst["class_presence"]
    (r_tr, r_ca, r_te), tol, _ = parse_exact_ratios(inst)
    m_tr, m_ca, m_te = inst["min_groups"]
    a_all = (cp > 0).astype(np.float64)
    Hc = np.sum(cp > 0, axis=0)
    Nc = np.sum(cp, axis=0)
    n_vars = 2 * M
    rows, lhs, rhs = [], [], []
    for g in range(M):
        r = np.zeros(n_vars); r[g] = 1.0; r[M + g] = 1.0
        rows.append(r); lhs.append(0.0); rhs.append(1.0)
    ca_lo, ca_hi = exact_int_bounds(r_ca, tol, N)
    te_lo, te_hi = exact_int_bounds(r_te, tol, N)
    tr_lo, tr_hi = exact_int_bounds(r_tr, tol, N)
    r_ca_v = np.zeros(n_vars); r_ca_v[:M] = sizes; rows.append(r_ca_v); lhs.append(float(ca_lo)); rhs.append(float(ca_hi))
    r_te_v = np.zeros(n_vars); r_te_v[M:] = sizes; rows.append(r_te_v); lhs.append(float(te_lo)); rhs.append(float(te_hi))
    r_tr_v = np.zeros(n_vars); r_tr_v[:M] = sizes; r_tr_v[M:] = sizes
    rows.append(r_tr_v); lhs.append(float(N - tr_hi)); rhs.append(float(N - tr_lo))
    g_ca = np.zeros(n_vars); g_ca[:M] = 1.0; rows.append(g_ca); lhs.append(float(m_ca)); rhs.append(float(M))
    g_te = np.zeros(n_vars); g_te[M:] = 1.0; rows.append(g_te); lhs.append(float(m_te)); rhs.append(float(M))
    g_tr = np.zeros(n_vars); g_tr[:] = 1.0; rows.append(g_tr); lhs.append(0.0); rhs.append(float(M - m_tr))
    for c in range(C):
        if Hc[c] >= 3:
            for sl in (slice(0, M), slice(M, 2 * M)):
                rc = np.zeros(n_vars); rc[sl] = a_all[:, c]; rows.append(rc); lhs.append(1.0); rhs.append(float(Hc[c]))
            rc = np.zeros(n_vars); rc[:M] = a_all[:, c]; rc[M:] = a_all[:, c]
            rows.append(rc); lhs.append(2.0); rhs.append(float(Hc[c] - 1))
        if Hc[c] >= 6 and Nc[c] >= 90:
            for sl in (slice(0, M), slice(M, 2 * M)):
                rc = np.zeros(n_vars); rc[sl] = a_all[:, c]; rows.append(rc); lhs.append(2.0); rhs.append(float(Hc[c]))
                rq = np.zeros(n_vars); rq[sl] = cp[:, c]; rows.append(rq); lhs.append(30.0); rhs.append(float(Nc[c]))
    res = milp(np.zeros(n_vars), integrality=np.ones(n_vars), bounds=Bounds(0.0, 1.0),
               constraints=LinearConstraint(np.vstack(rows), lhs, rhs), options={"time_limit": 5.0})
    if res.status != 0:
        return None
    te = np.rint(res.x[M:]).astype(np.int64)
    ok, _ = validate_fixed_test(inst, te)
    return te if ok else None


def build_frozen_suite(
    M: int, spatial_radius_m: float, base_seed: int, count: int = 10
) -> Tuple[List[Dict[str, Any]], Dict[str, int]]:
    """Construct exactly ``count`` pre-screened synthetic instances and log exact screening counts."""
    out: List[Dict[str, Any]] = []
    seed_try = base_seed
    tried = 0
    while len(out) < count:
        seed_try += 1
        tried += 1
        inst = make_synthetic_instance(M, seed_try, spatial_radius_m=spatial_radius_m)
        te = pick_valid_fixed_test(inst)
        if te is None:
            continue
        out.append({"seed": seed_try, "inst": inst, "te_mask": te})
    return out, {"seeds_tried": tried, "seeds_accepted": len(out), "seeds_rejected": tried - len(out)}


def run_benchmark(save_json: Optional[Path] = None) -> Dict[str, Any]:
    data_dir = ROOT / "data_metadata"
    sea_sum = json.loads((data_dir / "seadronessee_group_summary.json").read_text(encoding="utf-8"))
    fl_sum = json.loads((data_dir / "floodnet_group_summary.json").read_text(encoding="utf-8"))
    inst_s, te_s, _ = summary_to_instance(sea_sum)
    inst_f, te_f, dmat_f = summary_to_instance(fl_sum)

    # One-time HiGHS / SciPy warmup before timing any benchmark instance
    _ = solve_integerized_3stage_milp(inst_f, te_f)
    _ = solve_scalarized_milp(inst_f, te_f, strong_lex_weight=True)

    results: Dict[str, Any] = {
        "timing_protocol": "Unified outer time.perf_counter() after warmup; interleaved solver order; stage breakdowns logged.",
        "prescreen_protocol": "pick_valid_fixed_test() solves a full non-spatial 3-way feasibility screen before adding 2D spatial constraints.",
        "real": {},
        "real_pareto_gt10m_c1": [],
        "synthetic_conflict": {},
        "edge_cases": {},
        "standard_suite": {},
        "spatial_suite": {},
    }

    print("=== 1. Real Benchmarks & Weight-Conflict Analysis (Unified Outer Timing) ===", flush=True)
    for idx_r, (key, name, inst, te, dm, sep, req, run_rand) in enumerate([
        ("sea", "SeaDronesSee (M=39)", inst_s, te_s, None, None, (), True),
        ("flood", "FloodNet (M=25)", inst_f, te_f, None, None, (), True),
        ("flood_gt10_c1", "FloodNet >10 m + C1", inst_f, te_f, dmat_f, 10.0, (1,), False),
        ("flood_gt25_c1", "FloodNet >25 m + C1", inst_f, te_f, dmat_f, 25.0, (1,), False),
    ]):
        if idx_r % 2 == 0:
            r_lex, t_lex_out = _timed_call(solve_integerized_3stage_milp, inst, te, dist_mat=dm, min_sep_m=sep, require_train_classes=req)
            r_str, t_str_out = _timed_call(solve_scalarized_milp, inst, te, strong_lex_weight=True, dist_mat=dm, min_sep_m=sep, require_train_classes=req)
        else:
            r_str, t_str_out = _timed_call(solve_scalarized_milp, inst, te, strong_lex_weight=True, dist_mat=dm, min_sep_m=sep, require_train_classes=req)
            r_lex, t_lex_out = _timed_call(solve_integerized_3stage_milp, inst, te, dist_mat=dm, min_sep_m=sep, require_train_classes=req)
        opt_pair = (r_lex["d_img_int"], r_lex["d_grp_int"]) if r_lex["status"] == "optimal" else None
        canon_mask = r_lex.get("dev_ca_mask") if r_lex["status"] == "optimal" else None
        rg30 = benchmark_repaired_greedy_multiseed(
            inst, te, opt_pair=opt_pair, canon_mask=canon_mask, seeds=range(30),
            dist_mat=dm, min_sep_m=sep, require_train_classes=req,
        )
        rnd = random_sequential_search(inst, te, n_trials=1000, seed=20260819) if run_rand else None
        rec = {
            "name": name,
            "status": r_lex["status"],
            "n_binary_vars": r_lex.get("n_binary_vars"),
            "n_dev_spatial_comps": r_lex.get("n_dev_spatial_comps"),
            "n_free_spatial_comps": r_lex.get("n_free_spatial_comps"),
            "d_img_dev": r_lex.get("d_img_dev"),
            "d_grp_dev": r_lex.get("d_grp_dev"),
            "ms_build": round(r_lex["ms_build"], 2) if "ms_build" in r_lex else None,
            "ms_s12": round(r_lex["ms_s12"], 2) if "ms_s12" in r_lex else None,
            "ms_s3": round(r_lex["ms_s3"], 2) if "ms_s3" in r_lex else None,
            "ms_verify": round(r_lex["ms_verify"], 2) if "ms_verify" in r_lex else None,
            "ms_full": round(r_lex["ms_full"], 2),
            "ms_outer": round(t_lex_out, 2),
            "s3_queries": r_lex.get("s3_queries"),
            "strong_status": r_str["status"],
            "strong_ms_outer": round(t_str_out, 2),
            "rand_full_pct": rnd["per_draw_full_pct"] if rnd else None,
            "rand_cls_pct": rnd["per_draw_cls_pct"] if rnd else None,
            "rep_greedy_30": rg30,
        }
        results["real"][key] = rec
        print(
            f"  {name:20s}: status={rec['status']:10s} D={rec['n_binary_vars']} comps={rec['n_dev_spatial_comps']}({rec['n_free_spatial_comps']}) "
            f"S1+2={rec['ms_s12']}ms Full={rec['ms_outer']}ms Strong={rec['strong_ms_outer']}ms | "
            f"RG30 feas={rg30['feasible_count']}/30 obj={rg30['exact_opt_count']}/30 canon={rg30['canonical_mask_count']}/30"
            + (f" | Rand={rec['rand_full_pct']}%({rec['rand_cls_pct']}%)" if rnd else ""),
            flush=True,
        )

    for w in (0.5, 0.6, 1.0, 1.3, 2.0, 10.0):
        rw, tw = _timed_call(solve_scalarized_milp, inst_f, te_f, w_grp=w, dist_mat=dmat_f, min_sep_m=10.0, require_train_classes=(1,))
        results["real_pareto_gt10m_c1"].append({
            "w": w, "d_img": rw["d_img_dev"], "d_grp": rw["d_grp_dev"],
            "weighted_obj": round(rw["d_img_dev"] + w * rw["d_grp_dev"], 4), "ms_outer": round(tw, 2),
        })

    ic, tec = build_conflict_instance()
    r_c_lex, t_cl = _timed_call(solve_integerized_3stage_milp, ic, tec)
    r_c_str, t_cs = _timed_call(solve_scalarized_milp, ic, tec, strong_lex_weight=True)
    r_c_w05, t_c05 = _timed_call(solve_scalarized_milp, ic, tec, w_grp=0.5)
    r_c_w10, _ = _timed_call(solve_scalarized_milp, ic, tec, w_grp=1.0)
    r_c_w100, t_c10 = _timed_call(solve_scalarized_milp, ic, tec, w_grp=10.0)
    results["synthetic_conflict"] = {
        "lex": {"d_img": r_c_lex["d_img_dev"], "d_grp": r_c_lex["d_grp_dev"], "ms_outer": round(t_cl, 2)},
        "strong": {"d_img": r_c_str["d_img_dev"], "d_grp": r_c_str["d_grp_dev"], "ms_outer": round(t_cs, 2)},
        "w05": {"d_img": r_c_w05["d_img_dev"], "d_grp": r_c_w05["d_grp_dev"], "ms_outer": round(t_c05, 2)},
        "w1": {"d_img": r_c_w10["d_img_dev"], "d_grp": r_c_w10["d_grp_dev"], "note": "exact tie at weighted cost 2.0"},
        "w10": {"d_img": r_c_w100["d_img_dev"], "d_grp": r_c_w100["d_grp_dev"], "ms_outer": round(t_c10, 2)},
    }

    # Edge-case verification suite:
    #   (1) Conventional 5-group dual-bound witness (N=9,945, L=10,000) under BOTH exact-enum and forced-MILP
    #   (2) Million-scale 5-group tolerance witness (N=5,000,000)
    #   (3) Sparse 1-edge (10 m & 50 m 3-way) and all-missing matrices across ALL entry points
    inst_conv = {
        "M": 5, "N": 9_945, "C": 1,
        "sizes": [1989, 1989, 1990, 1988, 1989],
        "class_presence": [[1], [1], [1], [1], [1]],
        "ratio_nums": (5999, 2000, 2001), "ratio_den": 10000, "tol_num": 3, "tol_den": 100, "min_groups": (1, 1, 1),
    }
    r_conv_enum, t_conv_enum = _timed_call(solve_integerized_3stage_milp, inst_conv, [0, 0, 0, 0, 1])
    r_conv_milp, t_conv_milp = _timed_call(solve_integerized_3stage_milp, inst_conv, [0, 0, 0, 0, 1], _exact_enum_max_d=0)
    r_conv_strong, t_conv_strong = _timed_call(solve_scalarized_milp, inst_conv, [0, 0, 0, 0, 1], strong_lex_weight=True, _exact_enum_max_d=0)

    inst_w10 = {
        "M": 5, "N": 85_535, "C": 1,
        "sizes": [17107, 17107, 17108, 17106, 17107],
        "class_presence": [[1], [1], [1], [1], [1]],
        "ratio_nums": (74999, 25000, 25001), "ratio_den": 125000, "tol_num": 3, "tol_den": 100, "min_groups": (1, 1, 1),
    }
    r_w10_enum, t_w10_enum = _timed_call(solve_scalarized_milp, inst_w10, [0, 0, 0, 0, 1], w_grp=10.0)
    r_w10_milp, t_w10_milp = _timed_call(solve_scalarized_milp, inst_w10, [0, 0, 0, 0, 1], w_grp=10.0, _exact_enum_max_d=0)

    inst_ln = {
        "M": 5, "N": 5_000_000, "C": 1,
        "sizes": [1_000_000, 999_999, 1_000_000, 1_000_001, 1_000_000],
        "class_presence": [[1], [1], [1], [1], [1]],
        "ratio_nums": (3, 1, 1), "ratio_den": 5, "tol_num": 3, "tol_den": 100, "min_groups": (1, 1, 1),
    }
    r_ln, t_ln = _timed_call(solve_integerized_3stage_milp, inst_ln, [0, 0, 0, 0, 1], _exact_enum_max_d=0)
    fl_sp = copy.deepcopy(fl_sum); fl_sp["gps_min_dist_m"] = [[None] * 25 for _ in range(25)]
    fl_sp["gps_min_dist_m"][3][21] = 10.0; fl_sp["gps_min_dist_m"][21][3] = 10.0
    inst_sp, te_sp, dmat_sp = summary_to_instance(fl_sp)
    en_sp = enumerate_floodnet_spatial_splits(fl_sp, thresholds_m=(None, 25.0))
    milp_sp = solve_integerized_3stage_milp(inst_sp, te_sp, dist_mat=dmat_sp, min_sep_m=25.0)
    crit_sp = find_critical_separation(inst_sp, te_sp, dmat_sp)
    fl_un = copy.deepcopy(fl_sum); fl_un["gps_min_dist_m"] = [[None] * 25 for _ in range(25)]
    inst_un, te_un, dmat_un = summary_to_instance(fl_un)
    en_un = enumerate_floodnet_spatial_splits(fl_un, thresholds_m=(None, 25.0))
    milp_un = solve_integerized_3stage_milp(inst_un, te_un, dist_mat=dmat_un, min_sep_m=25.0)
    crit_fl_any = find_critical_separation(inst_f, te_f, dmat_f)
    crit_fl_c1 = find_critical_separation(inst_f, te_f, dmat_f, require_train_classes=(1,))
    results["edge_cases"] = {
        "conventional_5grp_dual_witness": {
            "exact_enum_status": r_conv_enum["status"],
            "exact_enum_obj": [r_conv_enum.get("d_img_int"), r_conv_enum.get("d_grp_int")],
            "exact_enum_mask": [int(x) for x in r_conv_enum["dev_ca_mask"]],
            "exact_enum_ms": round(t_conv_enum, 2),
            "forced_milp_status": r_conv_milp["status"],
            "forced_milp_obj": [r_conv_milp.get("d_img_int"), r_conv_milp.get("d_grp_int")],
            "forced_milp_mask": [int(x) for x in r_conv_milp["dev_ca_mask"]],
            "forced_milp_calls": r_conv_milp.get("n_backend_calls"),
            "forced_milp_ms": round(t_conv_milp, 2),
            "strong_milp_status": r_conv_strong["status"],
            "strong_milp_obj": [r_conv_strong.get("d_img_int"), r_conv_strong.get("d_grp_int")],
            "strong_milp_mask": [int(x) for x in r_conv_strong["dev_ca_mask"]],
            "strong_milp_ms": round(t_conv_strong, 2),
        },
        "weighted_scalar_5grp_witness": {
            "exact_enum_status": r_w10_enum["status"],
            "exact_enum_obj": [r_w10_enum.get("d_img_int"), r_w10_enum.get("d_grp_int")],
            "exact_enum_mask": [int(x) for x in r_w10_enum["dev_ca_mask"]],
            "exact_enum_ms": round(t_w10_enum, 2),
            "forced_milp_status": r_w10_milp["status"],
            "forced_milp_obj": [r_w10_milp.get("d_img_int"), r_w10_milp.get("d_grp_int")],
            "forced_milp_mask": [int(x) for x in r_w10_milp["dev_ca_mask"]],
            "forced_milp_ms": round(t_w10_milp, 2),
        },
        "large_n_stage1_tolerance_witness": {
            "status": r_ln["status"], "verified": r_ln.get("verified"),
            "d_img_int": r_ln.get("d_img_int"), "d_grp_int": r_ln.get("d_grp_int"),
            "dev_ca_mask": [int(x) for x in r_ln["dev_ca_mask"]] if "dev_ca_mask" in r_ln else None,
            "n_backend_calls": r_ln.get("n_backend_calls"),
            "ms_outer": round(t_ln, 2),
        },
        "floodnet_critical_probe_counts": {
            "any_probes": crit_fl_any["n_threshold_probes"],
            "any_backend_calls": crit_fl_any["n_backend_calls"],
            "c1_probes": crit_fl_c1["n_threshold_probes"],
            "c1_backend_calls": crit_fl_c1["n_backend_calls"],
        },
        "sparse_1edge_gt25m": {
            "enum_status": en_sp["status"],
            "enum_n_feasible_gt25m": en_sp["records"][1]["n_feasible"],
            "enum_n_unobserved_cross_split": en_sp["n_unobserved_cross_split"],
            "milp_status": milp_sp["status"],
            "critical_status": crit_sp["status"],
        },
        "all_none_unestimable": {
            "enum_status": en_un["status"],
            "milp_status": milp_un["status"],
            "spatial_estimable": en_un["spatial_estimable"],
        },
    }
    print("  Edge cases:", results["edge_cases"], flush=True)

    print("\n=== 2. Pre-Screened Standard Heavy-Tailed Synthetic Suite (40 instances, 10/scale) ===", flush=True)
    for M in (50, 100, 250, 500):
        suite, screen_stats = build_frozen_suite(M, spatial_radius_m=0.0, base_seed=20260918 + M * 100, count=10)
        d_vars, s12s, fulls, s_builds, s_s3s, s_vers = [], [], [], [], [], []
        strs, r_fulls, r_clss, rg_1st, rg_full = [], [], [], [], []
        status_cnt = {"optimal": 0, "infeasible": 0, "timeout": 0, "numerical_error": 0, "unverified_optimality": 0}
        rg_feas, rg_obj_opt, rg_canon_opt, str_match, str_canon = 0, 0, 0, 0, 0
        rand_any_ok, rand_obj_opt, rand_canon_opt = 0, 0, 0
        seeds_used = []
        for idx_i, item in enumerate(suite):
            sd, inst, te = item["seed"], item["inst"], item["te_mask"]
            seeds_used.append(sd)
            if idx_i % 2 == 0:
                r_m, t_m = _timed_call(solve_integerized_3stage_milp, inst, te)
                r_s, t_s = _timed_call(solve_scalarized_milp, inst, te, strong_lex_weight=True)
            else:
                r_s, t_s = _timed_call(solve_scalarized_milp, inst, te, strong_lex_weight=True)
                r_m, t_m = _timed_call(solve_integerized_3stage_milp, inst, te)
            r_rnd = random_sequential_search(inst, te, n_trials=1000, seed=sd)
            r_g, t_g = _timed_call(repaired_greedy_budgeted, inst, te, seed=sd, max_evals=6000)

            status_cnt[r_m["status"]] = status_cnt.get(r_m["status"], 0) + 1
            d_vars.append(int(r_m["n_binary_vars"]))
            r_fulls.append(float(r_rnd["per_draw_full_pct"]))
            r_clss.append(float(r_rnd["per_draw_cls_pct"]))
            if r_rnd["per_draw_full_pct"] > 0.0:
                rand_any_ok += 1
                if r_m["status"] == "optimal" and (r_rnd["best_d_img_int"], r_rnd["best_d_grp_int"]) == (r_m["d_img_int"], r_m["d_grp_int"]):
                    rand_obj_opt += 1
                    if r_rnd.get("best_dev_ca_mask") is not None and np.array_equal(r_rnd["best_dev_ca_mask"], r_m["dev_ca_mask"]):
                        rand_canon_opt += 1
            if r_m["status"] == "optimal":
                s_builds.append(r_m["ms_build"]); s12s.append(r_m["ms_s12"])
                s_s3s.append(r_m["ms_s3"]); s_vers.append(r_m["ms_verify"])
                fulls.append(t_m); strs.append(t_s)
                if r_s["status"] == "optimal" and (r_s["d_img_int"], r_s["d_grp_int"]) == (r_m["d_img_int"], r_m["d_grp_int"]):
                    str_match += 1
                    if np.array_equal(r_s["dev_ca_mask"], r_m["dev_ca_mask"]):
                        str_canon += 1
            if r_g["repaired_feasible"]:
                rg_feas += 1; rg_1st.append(r_g["first_feasible_ms"]); rg_full.append(t_g)
                if r_m["status"] == "optimal" and (r_g["d_img_int"], r_g["d_grp_int"]) == (r_m["d_img_int"], r_m["d_grp_int"]):
                    rg_obj_opt += 1
                    if np.array_equal(r_g["dev_ca_mask"], r_m["dev_ca_mask"]):
                        rg_canon_opt += 1
        rec = {
            "M": M, "n_instances": 10, "prescreen": screen_stats, "seeds": seeds_used, "status_counts": status_cnt,
            "D_median": float(np.median(d_vars)),
            "rand_full_pct_mean": round(float(np.mean(r_fulls)), 2),
            "rand_cls_pct_mean": round(float(np.mean(r_clss)), 2),
            "rand_any_in_1000": rand_any_ok,
            "rand_obj_opt_in_1000": rand_obj_opt,
            "rand_canon_in_1000": rand_canon_opt,
            "rg_feas": rg_feas, "rg_obj_opt": rg_obj_opt, "rg_canon_opt": rg_canon_opt,
            "rg_1st_median_ms": round(float(np.median(rg_1st)), 2) if rg_1st else None,
            "rg_full_median_ms": round(float(np.median(rg_full)), 2) if rg_full else None,
            "strong_match_s12": str_match,
            "strong_match_canon": str_canon,
            "strong_median_ms_outer": round(float(np.median(strs)), 2) if strs else None,
            "build_median_ms": round(float(np.median(s_builds)), 2) if s_builds else None,
            "s12_median_ms": round(float(np.median(s12s)), 2) if s12s else None,
            "s3_median_ms": round(float(np.median(s_s3s)), 2) if s_s3s else None,
            "verify_median_ms": round(float(np.median(s_vers)), 2) if s_vers else None,
            "full_median_ms_outer": round(float(np.median(fulls)), 2) if fulls else None,
            "full_max_ms_outer": round(float(np.max(fulls)), 2) if fulls else None,
        }
        results["standard_suite"][str(M)] = rec
        print(
            f"  Std M={M:3d}: opt={status_cnt['optimal']}/10 D={rec['D_median']:.1f} "
            f"Rand={rec['rand_full_pct_mean']:.2f}%({rec['rand_cls_pct_mean']:.2f}%, any={rand_any_ok}/10) "
            f"RG={rg_feas}/10(obj={rg_obj_opt},1st={rec['rg_1st_median_ms']}ms,full={rec['rg_full_median_ms']}ms) "
            f"Strong={rec['strong_median_ms_outer']}ms(s12={str_match},can={str_canon}) "
            f"S1+2={rec['s12_median_ms']}ms Full={rec['full_median_ms_outer']}[{rec['full_max_ms_outer']}]ms",
            flush=True,
        )

    print("\n=== 3. Pre-Screened Spatially Clustered 2D Suite (b = 25 m, 40 instances, 10/scale) ===", flush=True)
    for M in (50, 100, 250, 500):
        suite, screen_stats = build_frozen_suite(M, spatial_radius_m=55.0, base_seed=20261214 + M * 100, count=10)
        d_vars, dev_comps, free_comps, s12s, fulls, strs, rg_1st, rg_full = [], [], [], [], [], [], [], []
        s_builds, s_s3s, s_vers = [], [], []
        status_cnt = {"optimal": 0, "infeasible": 0, "timeout": 0, "numerical_error": 0, "unverified_optimality": 0}
        rg_feas, rg_obj_opt, rg_canon_opt, str_match, str_canon = 0, 0, 0, 0, 0
        seeds_used = []
        for idx_i, item in enumerate(suite):
            sd, inst, te = item["seed"], item["inst"], item["te_mask"]
            seeds_used.append(sd)
            dm = inst["dist_mat"]
            if idx_i % 2 == 0:
                r_m, t_m = _timed_call(solve_integerized_3stage_milp, inst, te, dist_mat=dm, min_sep_m=25.0)
                r_s, t_s = _timed_call(solve_scalarized_milp, inst, te, strong_lex_weight=True, dist_mat=dm, min_sep_m=25.0)
            else:
                r_s, t_s = _timed_call(solve_scalarized_milp, inst, te, strong_lex_weight=True, dist_mat=dm, min_sep_m=25.0)
                r_m, t_m = _timed_call(solve_integerized_3stage_milp, inst, te, dist_mat=dm, min_sep_m=25.0)
            r_g, t_g = _timed_call(repaired_greedy_budgeted, inst, te, seed=sd, max_evals=6000, dist_mat=dm, min_sep_m=25.0)

            status_cnt[r_m["status"]] = status_cnt.get(r_m["status"], 0) + 1
            d_vars.append(int(r_m["n_binary_vars"]))
            dev_comps.append(int(r_m["n_dev_spatial_comps"]))
            free_comps.append(int(r_m["n_free_spatial_comps"]))
            if r_m["status"] == "optimal":
                s_builds.append(r_m["ms_build"]); s12s.append(r_m["ms_s12"])
                s_s3s.append(r_m["ms_s3"]); s_vers.append(r_m["ms_verify"])
                fulls.append(t_m); strs.append(t_s)
                if r_s["status"] == "optimal" and (r_s["d_img_int"], r_s["d_grp_int"]) == (r_m["d_img_int"], r_m["d_grp_int"]):
                    str_match += 1
                    if np.array_equal(r_s["dev_ca_mask"], r_m["dev_ca_mask"]):
                        str_canon += 1
            if r_g["repaired_feasible"]:
                rg_feas += 1; rg_1st.append(r_g["first_feasible_ms"]); rg_full.append(t_g)
                if r_m["status"] == "optimal" and (r_g["d_img_int"], r_g["d_grp_int"]) == (r_m["d_img_int"], r_m["d_grp_int"]):
                    rg_obj_opt += 1
                    if np.array_equal(r_g["dev_ca_mask"], r_m["dev_ca_mask"]):
                        rg_canon_opt += 1
        rec = {
            "M": M, "n_instances": 10, "prescreen": screen_stats, "seeds": seeds_used, "status_counts": status_cnt,
            "D_median": float(np.median(d_vars)),
            "dev_comps_median": float(np.median(dev_comps)),
            "free_comps_median": float(np.median(free_comps)),
            "rg_feas": rg_feas, "rg_obj_opt": rg_obj_opt, "rg_canon_opt": rg_canon_opt,
            "rg_1st_median_ms": round(float(np.median(rg_1st)), 2) if rg_1st else None,
            "rg_full_median_ms": round(float(np.median(rg_full)), 2) if rg_full else None,
            "strong_match_s12": str_match,
            "strong_match_canon": str_canon,
            "strong_median_ms_outer": round(float(np.median(strs)), 2) if strs else None,
            "build_median_ms": round(float(np.median(s_builds)), 2) if s_builds else None,
            "s12_median_ms": round(float(np.median(s12s)), 2) if s12s else None,
            "s3_median_ms": round(float(np.median(s_s3s)), 2) if s_s3s else None,
            "verify_median_ms": round(float(np.median(s_vers)), 2) if s_vers else None,
            "full_median_ms_outer": round(float(np.median(fulls)), 2) if fulls else None,
            "full_max_ms_outer": round(float(np.max(fulls)), 2) if fulls else None,
        }
        results["spatial_suite"][str(M)] = rec
        print(
            f"  Spa M={M:3d}: opt={status_cnt['optimal']}/10 D={rec['D_median']:.1f} "
            f"DevC={rec['dev_comps_median']:.1f} FreeC={rec['free_comps_median']:.1f} "
            f"RG={rg_feas}/10(obj={rg_obj_opt},1st={rec['rg_1st_median_ms']}ms,full={rec['rg_full_median_ms']}ms) "
            f"Strong={rec['strong_median_ms_outer']}ms(s12={str_match},can={str_canon}) "
            f"Full={rec['full_median_ms_outer']}[{rec['full_max_ms_outer']}]ms",
            flush=True,
        )

    print("\n=== 4. Reproducible Sparse-Observation Stress Example (M = 500, test GPS missing) ===", flush=True)
    suite_500_std, _ = build_frozen_suite(500, spatial_radius_m=0.0, base_seed=20260918 + 500 * 100, count=1)
    sp_item = suite_500_std[0]
    sp_inst, sp_te = sp_item["inst"], sp_item["te_mask"]
    M_sp = int(sp_inst["M"])
    dev_pos_sp = [i for i in range(M_sp) if int(sp_te[i]) == 0]
    D_sp = len(dev_pos_sp)
    dmat_sparse_500 = [[None] * M_sp for _ in range(M_sp)]
    for idx_a, g_a in enumerate(dev_pos_sp):
        dmat_sparse_500[g_a][g_a] = 0.0
        for g_b in dev_pos_sp[idx_a + 1:]:
            dmat_sparse_500[g_a][g_b] = 30.0
            dmat_sparse_500[g_b][g_a] = 30.0
    r_sp500, t_sp500 = _timed_call(
        solve_integerized_3stage_milp, sp_inst, sp_te, dist_mat=dmat_sparse_500, min_sep_m=25.0, time_limit=30.0
    )
    results["sparse_stress_m500"] = {
        "seed": int(sp_item["seed"]),
        "M": M_sp,
        "D": D_sp,
        "observed_dev_dev_pairs": D_sp * (D_sp - 1) // 2,
        "status": r_sp500["status"],
        "verified": bool(r_sp500.get("verified", False)),
        "n_aux_obs_vars": int(r_sp500.get("n_aux_obs_vars", -1)),
        "n_stage12_cols": int(r_sp500.get("n_stage12_cols", -1)),
        "n_stage3_cols": int(r_sp500.get("n_stage3_cols", -1)),
        "n_template_cols": int(r_sp500.get("n_total_cols", -1)),
        "ms_build": round(float(r_sp500.get("ms_build", 0.0)), 2),
        "ms_s12": round(float(r_sp500.get("ms_s12", 0.0)), 2),
        "ms_s3": round(float(r_sp500.get("ms_s3", 0.0)), 2),
        "ms_verify": round(float(r_sp500.get("ms_verify", 0.0)), 2),
        "ms_outer": round(t_sp500, 2),
    }
    print(f"  Sparse stress M=500: {results['sparse_stress_m500']}", flush=True)

    if save_json is not None:
        save_json.parent.mkdir(parents=True, exist_ok=True)
        save_json.write_text(json.dumps(results, indent=2), encoding="utf-8")
        print(f"\nSaved MILP benchmark results to {save_json}", flush=True)
    return results


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--save-json", type=Path, default=None)
    args = ap.parse_args()
    run_benchmark(save_json=args.save_json)
