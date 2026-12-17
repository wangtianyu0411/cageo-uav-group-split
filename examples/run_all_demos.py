"""End-to-end demonstration reproducing Table 1, Table 2 spatial audits, real Table 6 benchmarks, and EXIF crosswalk verification.

For full evaluation-table and cluster-resampling reproduction from bundled non-image measurements, run:
    python examples/reproduce_evaluation_stats.py
For the full 80-instance MILP scaling benchmark (~30-60 s on desktop CPU), run:
    python examples/benchmark_milp_scaling.py
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from cageo_split.milp_solver import (
    benchmark_repaired_greedy_multiseed,
    build_conflict_instance,
    find_critical_separation,
    solve_integerized_3stage_milp,
    solve_scalarized_milp,
)
from cageo_split.spatial_audit import (
    compute_dev_coverage_tolerance_bounds,
    compute_floodnet_design_counterfactuals,
    compute_floodnet_validation_reachability,
    compute_gps_error_sensitivity_bounds,
    compute_nearest_geotagged_train_distances,
    compute_pool_quota_max_gap_curve,
    compute_role_ablation_threeway_gt25m,
    compute_threeway_gps_error_envelope,
    compute_threeway_pool_sensitivity,
    enumerate_floodnet_candidate_test_sets,
    enumerate_floodnet_spatial_splits,
    summary_to_instance,
)


def main() -> None:
    parser = argparse.ArgumentParser(description="Run cageo_split demonstrations.")
    parser.add_argument("--with-scaling", action="store_true", help="Also run full 80-instance MILP scaling benchmark.")
    args = parser.parse_args()

    data_dir = ROOT / "data_metadata"
    sea_sum = json.loads((data_dir / "seadronessee_group_summary.json").read_text(encoding="utf-8"))
    fl_sum = json.loads((data_dir / "floodnet_group_summary.json").read_text(encoding="utf-8"))

    inst_s, te_s, _ = summary_to_instance(sea_sum)
    inst_f, te_f, dmat_f = summary_to_instance(fl_sum)

    print("=== 1. Real Benchmarks: Spatial-Constrained 3-Stage MILP (Algorithm 1) ===")
    r_sea = solve_integerized_3stage_milp(inst_s, te_s)
    r_fl = solve_integerized_3stage_milp(inst_f, te_f)
    r_fl10 = solve_integerized_3stage_milp(inst_f, te_f, dist_mat=dmat_f, min_sep_m=10.0, require_train_classes=(1,))
    r_fl10_w13 = solve_scalarized_milp(inst_f, te_f, w_grp=1.3, dist_mat=dmat_f, min_sep_m=10.0, require_train_classes=(1,))
    r_fl10_w10 = solve_scalarized_milp(inst_f, te_f, w_grp=10.0, dist_mat=dmat_f, min_sep_m=10.0, require_train_classes=(1,))
    r_fl25 = solve_integerized_3stage_milp(inst_f, te_f, dist_mat=dmat_f, min_sep_m=25.0, require_train_classes=(1,))
    print(f"  SeaDronesSee: status={r_sea['status']}, D={r_sea['n_binary_vars']}, D_I={r_sea['d_img_dev']}, D_G={r_sea['d_grp_dev']}, ms={r_sea['ms_full']:.1f}")
    print(f"  FloodNet    : status={r_fl['status']}, D={r_fl['n_binary_vars']}, D_I={r_fl['d_img_dev']}, D_G={r_fl['d_grp_dev']}, ms={r_fl['ms_full']:.1f}")
    print(
        f"  FloodNet >10 m + C1 (comps {r_fl10['n_dev_spatial_comps']} [{r_fl10['n_free_spatial_comps']} free]): "
        f"Lex=({r_fl10['d_img_dev']}, {r_fl10['d_grp_dev']}) | "
        f"w=1.3=({r_fl10_w13['d_img_dev']}, {r_fl10_w13['d_grp_dev']}) | "
        f"w=10=({r_fl10_w10['d_img_dev']}, {r_fl10_w10['d_grp_dev']})"
    )
    print(
        f"  FloodNet >25 m + C1 (comps {r_fl25['n_dev_spatial_comps']} [{r_fl25['n_free_spatial_comps']} free]): "
        f"status={r_fl25['status']} (certified in {r_fl25['ms_full']:.1f} ms)"
    )

    print("\n=== 2. Real-Data 30-Seed Repaired Greedy Diagnostic (6,000 eval cap) ===")
    rg_f = benchmark_repaired_greedy_multiseed(
        inst_f, te_f, opt_pair=(r_fl["d_img_int"], r_fl["d_grp_int"]),
        canon_mask=r_fl["dev_ca_mask"], seeds=range(30),
    )
    print(
        f"  FloodNet 30-seed repaired greedy: feasible={rg_f['feasible_count']}/30, "
        f"S1+2_opt={rg_f['exact_opt_count']}/30, S1-3_canon={rg_f['canonical_mask_count']}/30"
    )

    print("\n=== 3. Artificial 25-Group Weight-Conflict Example ===")
    ic, tec = build_conflict_instance()
    rc_lex = solve_integerized_3stage_milp(ic, tec)
    rc_str = solve_scalarized_milp(ic, tec, strong_lex_weight=True)
    rc_w05 = solve_scalarized_milp(ic, tec, w_grp=0.5)
    rc_w10 = solve_scalarized_milp(ic, tec, w_grp=10.0)
    print(
        f"  Lex=({rc_lex['d_img_dev']}, {rc_lex['d_grp_dev']}) | "
        f"Strong(2LM+1)=({rc_str['d_img_dev']}, {rc_str['d_grp_dev']}) | "
        f"w=0.5=({rc_w05['d_img_dev']}, {rc_w05['d_grp_dev']}) | "
        f"w=10=({rc_w10['d_img_dev']}, {rc_w10['d_grp_dev']})"
    )

    print("\n=== 4. FloodNet 262,144 Enumeration, Critical-Distance Search, Counterfactuals & GPS Bounds ===")
    enum_res = enumerate_floodnet_spatial_splits(fl_sum)
    c_any = find_critical_separation(inst_f, te_f, dmat_f)
    c_c1 = find_critical_separation(inst_f, te_f, dmat_f, require_train_classes=(1,))
    for rec in enum_res["records"]:
        print(f"  {rec['label']:9s}: all={rec['n_feasible']:4d}, C1_in_train={rec['n_with_c1_in_train']:4d}, max_val_C3_imgs={rec['max_val_c3_when_c1_train']}")
    print(f"  Exact critical separation (any)        : enum={enum_res['max_min_sep_any_m']:.6f} m, MILP={c_any['max_achievable_sep_m']:.6f} m ({c_any['n_threshold_probes']} probes, {c_any['n_backend_calls']} HiGHS calls)")
    print(f"  Exact critical separation (C1 in train): enum={enum_res['max_min_sep_c1_in_train_m']:.6f} m, MILP={c_c1['max_achievable_sep_m']:.6f} m ({c_c1['n_threshold_probes']} probes, {c_c1['n_backend_calls']} HiGHS calls)")
    assert abs(enum_res["max_min_sep_any_m"] - c_any["max_achievable_sep_m"]) < 1e-9
    assert abs(enum_res["max_min_sep_c1_in_train_m"] - c_c1["max_achievable_sep_m"]) < 1e-9

    cf = compute_floodnet_design_counterfactuals(fl_sum)
    print(f"  CF1 Relax C3 val (>25 m)        : {cf['relax_val_c3_gt25m']['n_feasible']} feas ({cf['relax_val_c3_gt25m']['n_with_c1_in_train']} w/ C1)")
    print(f"  CF2 Three-way pairwise (>10 m)  : {cf['three_way_pairwise_gt10m']['n_feasible']} feas")
    print(f"  CF3 Min symmetric tol (>25 m)   : {cf['min_tolerance_gt25m_c1_train']['min_symmetric_tol_pct']:.4f}% (tr-ev {cf['min_tolerance_gt25m_c1_train']['min_sep_m']:.2f} m, val-te {cf['min_tolerance_gt25m_c1_train']['min_val_test_m']:.3f} m)")
    print(f"  CF4 Alt 7-test split (>50 m)    : tr-te {cf['alt_7test_gt50m']['min_train_test_m']:.2f} m, tr-va {cf['alt_7test_gt50m']['min_train_val_m']:.2f} m, val-te {cf['alt_7test_gt50m']['min_val_test_m']:.3f} m")
    print(f"  CF5 Single-group holdout (>25 m): {cf['single_group_holdout_gt25m']}")

    bounds = compute_gps_error_sensitivity_bounds(enum_res["frontier_steps"])
    for b in bounds:
        print(f"  GPS error bound b={b['threshold_m']:5.2f} m, e={b['pos_error_e_m']:.0f} m: all={b['all_feasible_range']}, C1={b['c1_in_train_range']}")

    print("\n=== 5. Alternative 7-Group Candidate Test Sets & Nearest-Training-Camera CDF ===")
    import csv
    cands38 = enumerate_floodnet_candidate_test_sets(fl_sum)
    c_ex = cands38["counts"]["exact_totals"]
    c_t3 = cands38["counts"]["tol_3pp"]
    print(
        f"  {cands38['n_eligible_test_sets']} eligible 7-group test sets "
        f"(from {cands38['n_total_combinations']} combs, {cands38['n_size_468']} size-468): "
        f"exact-total >25 m = {c_ex['>25 m']['test_sets']} sets ({c_ex['>25 m']['splits']} splits), "
        f"+/-3pp >25 m = {c_t3['>25 m']['test_sets']} sets ({c_t3['>25 m']['splits']} splits), "
        f"3-way >25 m = {c_t3['3way >25 m']['test_sets']} "
        f"(max exact tr-ev={cands38['max_exact_totals_tr_ev_m']:.2f} m, 3-way={cands38['max_exact_totals_3way_m']:.2f} m)"
    )
    ps = compute_threeway_pool_sensitivity(fl_sum, min_sep_m=25.0)
    g21 = ps["g21_component"]
    w20 = ps["witness_c8_floor_20_within_3pp"]
    w30 = ps["witness_c8_floor_30_min_tol"]
    print(
        f"  3-way >25 m Pool (C8) proof: G21 comp {g21['groups']}={g21['n_images']} imgs ({g21['n_c8_pool_images']} C8) "
        f"vs cap {g21['val_cap_3pp']} (headroom {g21['max_headroom_3pp']}, upper bound {g21['algebraic_c8_upper_bound_3pp']}<30, "
        f"discrete max {g21['discrete_max_c8_3pp']}); C8>=20 witness: {w20['n_train']}/{w20['n_val']}/{w20['n_test']} "
        f"(tol {w20['sym_tol_pct']:.4f}%); C8>=30 min tol: {w30['sym_tol_pct']:.4f}% ({w30['n_train']}/{w30['n_val']}/{w30['n_test']}, C8={w30['val_c8_images']})"
    )
    pg = compute_pool_quota_max_gap_curve(fl_sum)
    g1 = pg["curve"][0]["largest_attainable_3way_gap_m"]
    g8 = pg["curve"][7]["largest_attainable_3way_gap_m"]
    g21_gap = pg["curve"][20]["largest_attainable_3way_gap_m"]
    print(
        f"  Pool-quota -> max 3-way gap (+/-3 pp, 38 test sets): q8=1..7 -> {g1:.3f} m | q8=8..20 -> {g8:.3f} m | "
        f"q8=21..30 -> {g21_gap:.3f} m (cliff -{g8 - g21_gap:.3f} m; q8=30 >10 m: {pg['q30_gt10m_splits']} splits across {pg['q30_gt10m_test_sets']} test sets)"
    )
    ra = compute_role_ablation_threeway_gt25m(fl_sum)
    print("  Pre-assigned role ablation (3-way >25 m, q8>=30, +/-3 pp, 7 test grps / 468 imgs):")
    for rr in ra["regimes"]:
        print(f"    {rr['regime']:22s}: {rr['n_splits']:3d} splits ({rr['n_test_sets']} test sets; C1 in tr={rr['n_c1_in_train']}, both={rr['n_c1_in_train_and_test']}, tr_only={rr['n_c1_in_train_only']}, max_tr_C1={rr['max_tr_c1_imgs_all']})")

    env = compute_threeway_gps_error_envelope(fl_sum, error_radii_m=(1.0, 5.0), fixed_buffer_m=25.0)
    e5 = [x for x in env["envelopes"] if x["pos_error_e_m"] == 5.0][0]
    import math as _m
    b21_up2 = _m.ceil(e5["b21_upper_m"] * 100.0) / 100.0
    b20_lo2 = _m.floor(e5["b20_lower_m"] * 100.0) / 100.0
    print(
        f"  3-way Pool cliff GPS error envelope: B(20)={env['b20_m']:.6f} m, B(21)={env['b21_m']:.6f} m; "
        f"at e=5 m conservative cliff band=[{b21_up2:.2f}, {b20_lo2:.2f}] m (unrounded guarantee uses a half-open interval); "
        f"at b=25 m max e={env['max_tolerable_error_at_fixed_buffer_m']:.4f} m "
        f"(P1 pair coverage tr-ev={env['p1_image_pair_coverage']['train_vs_eval_pct']:.2f}%, va-te={env['p1_image_pair_coverage']['val_vs_test_pct']:.2f}%)"
    )
    rch = compute_floodnet_validation_reachability(fl_sum)
    print("  FloodNet fixed-test validation reachability:")
    for rr in rch["regimes"]:
        print(
            f"    {rr['label']:6s}: {rr['n_splits']:4d} splits, {rr['n_reachable_groups']:2d}/{rr['n_dev_groups']} groups "
            f"({rr['reachable_dev_images']}/{rr['total_dev_images']} imgs = {rr['reachable_dev_image_pct']:.1f}%), "
            f"geotagged_hazard_val={rr['n_splits_with_geotagged_hazard_val']}/{rr['n_splits']}, "
            f"always_val={rr['always_in_val_groups']}, never_val={rr['never_in_val_groups']}"
        )
    cov_b = compute_dev_coverage_tolerance_bounds(fl_sum, sea_sum)
    import math as _m
    fl_3f_up = _m.ceil(cov_b["floodnet"]["min_3fold_tol_pp"] * 1000.0) / 1000.0
    fl_ov_up = _m.ceil(cov_b["floodnet"]["min_overlap_g24_tol_pp"] * 1000.0) / 1000.0
    fl_ov25_up = _m.ceil(cov_b["floodnet"]["min_overlap_gt25m_tol_pp"] * 1000.0) / 1000.0
    sd_3f_up = _m.ceil(cov_b["seadronessee"]["min_3fold_tol_pp"] * 1000.0) / 1000.0
    c0_lb = cov_b["floodnet"]["overlap_gt25m_c0_lower_bound"]
    print(
        f"  Dev-coverage tolerances: FloodNet 3-fold>={cov_b['floodnet']['min_3fold_val_images']} imgs "
        f"(>={fl_3f_up:.3f} pp, {cov_b['floodnet']['cap_630_complete_3folds']} partitions; "
        f"spatial disjoint k-fold UB={cov_b['floodnet']['spatial_disjoint_kfold_upper_bound_m']:.4f} m, "
        f"{cov_b['floodnet']['spatial_3fold_attaining_ub_count']}/{cov_b['floodnet']['cap_630_complete_3folds']} attain), "
        f"G24 overlap>={cov_b['floodnet']['min_overlap_g24_val_images']} imgs (>={fl_ov_up:.3f} pp), "
        f"overlapping >25 m 3-subset>={cov_b['floodnet']['min_overlap_gt25m_val_images']} imgs (>={fl_ov25_up:.3f} pp; "
        f"C0 analytic LB={c0_lb['analytic_min_images']} = {c0_lb['g24_plus_forced_images']}+{c0_lb['smallest_extra_c0_images']}+{c0_lb['extra_min_group_images']}, "
        f"cap725 G24 subsets={cov_b['floodnet']['overlap_gt25m_cap725_g24_subsets']}, cap726={cov_b['floodnet']['overlap_gt25m_cap726_g24_subsets']}); "
        f"SeaDronesSee 3-fold>={cov_b['seadronessee']['min_3fold_val_images']} imgs (>={sd_3f_up:.3f} pp, "
        f"witness={cov_b['seadronessee']['constructive_3fold_sizes']}), 5-overlap@3pp={cov_b['seadronessee']['constructive_5overlap_at_orig_tol_sizes']}"
    )
    with (data_dir / "floodnet_exif_minimal.csv").open(encoding="utf-8-sig", newline="") as fh:
        exif_rows = list(csv.DictReader(fh))
    with (data_dir / "floodnet_sample_crosswalk.csv").open(encoding="utf-8-sig", newline="") as fh:
        cw_rows = list(csv.DictReader(fh))
    cdf = compute_nearest_geotagged_train_distances(exif_rows, cw_rows)
    for prot in ("P0", "P1", "P1_prime"):
        v = cdf[f"{prot}_val"]
        t = cdf[f"{prot}_test"]
        print(
            f"  Nearest geotagged train camera ({prot:8s}): "
            f"Val <=25 m={v['le_25m_count']}/{v['n_geotagged']} (med {v['median_m']:.2f} m, min {v['min_m']:.2f} m) | "
            f"Test <=25 m={t['le_25m_count']}/{t['n_geotagged']} (med {t['median_m']:.2f} m, min {t['min_m']:.2f} m)"
        )
    c45 = cdf["common_geotagged_val"]
    print(
        f"  Common {c45['n_common']} geotagged val images ({c45['common_group_ids']}): "
        f"P0={c45['P0_all_train']['median_m']:.2f} m ({c45['P0_all_train']['le_25m_count']}/45<=25 m), "
        f"P0_excl_same={c45['P0_excl_same_group']['median_m']:.2f} m ({c45['P0_excl_same_group']['le_25m_count']}/45), "
        f"P1={c45['P1_all_train']['median_m']:.2f} m ({c45['P1_all_train']['le_25m_count']}/45), "
        f"P1'={c45['P1_prime_all_train']['median_m']:.2f} m ({c45['P1_prime_all_train']['le_25m_count']}/45)"
    )

    if args.with_scaling:
        print("\n=== 6. Running Full 80-Instance MILP Scaling Benchmark ===")
        import benchmark_milp_scaling
        benchmark_milp_scaling.run_benchmark()


if __name__ == "__main__":
    main()
