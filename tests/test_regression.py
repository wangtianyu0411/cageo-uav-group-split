"""Comprehensive regression and adversarial edge-case test suite for cageo_split.

Covers:
  - Exact rational Fraction arithmetic (no denominator truncation; exact N=1000/160000 endpoints).
  - Large-coefficient HiGHS Model-error guard (strictly < 10^12; feasible witness must return
    numerical_error, never infeasible) and strict pre-conversion input validation.
  - Simulated timeout propagation inside find_critical_separation (never shrinks upper bound or
    returns optimal on unresolved probe).
  - Coinciding coordinates (d=0 -> strict d > 0 in both solver and enumerator with no duplicate 0.0),
    all-zero distance matrix, all-None distance matrix (unestimable in both solver and enumerator),
    and positive min_sep_m without dist_mat.
  - Explicit matrix-label alignment (independent permutation of groups vs. matrix+labels, rejection
    of contradictory labels) and strict rejection of malformed JSON types.
  - EXIF acquisition-group reconstruction & canonical crosswalk verification (25 member sets
    and 1,406 / 469 / 468 exact partition identity).
  - Spatial-MILP vs. 262,144 enumeration equivalence, input-graph component counts on both feasible
    (10 m: 14/13) and infeasible (25 m: 13/11) calls, real >10 m + C1 3-point Pareto front
    (breakpoints w=0.6 and w=2.0), single-group holdout counterfactuals (G10=36, G12=64),
    38 eligible candidate test sets, per-image nearest training camera distances, and GPS error bounds.
  - Axis-consistent per-seed cm_macro_iou_union_pos, empty-matrix ValueError, and 4D group swaps.
"""
from __future__ import annotations

import copy
import csv
import json
import math
import unittest
from pathlib import Path
import numpy as np

from cageo_split.cluster_stats import (
    bootstrap_two_sided_p,
    cm_macro_iou_union_pos,
    exact_pooled_group_swap_test,
    holm_adjust,
)
from cageo_split.grouping import align_groups_by_membership, build_exif_acquisition_groups
from cageo_split.milp_solver import (
    MAX_SOLVER_SAFE_COEFF,
    build_conflict_instance,
    check_split_feasibility,
    exact_int_bounds,
    find_critical_separation,
    parse_exact_ratios,
    solve_integerized_3stage_milp,
    solve_scalarized_milp,
    verify_full_3way_split,
)
from cageo_split.spatial_audit import (
    compute_dev_coverage_tolerance_bounds,
    compute_floodnet_design_counterfactuals,
    compute_floodnet_validation_reachability,
    compute_gps_error_sensitivity_bounds,
    compute_nearest_geotagged_train_distances,
    compute_pool_quota_max_gap_curve,
    compute_role_ablation_threeway_gt25m,
    compute_single_group_holdout_counterfactuals,
    compute_threeway_gps_error_envelope,
    compute_threeway_pool_sensitivity,
    enumerate_floodnet_candidate_test_sets,
    enumerate_floodnet_spatial_splits,
    summary_to_instance,
)

REPO_ROOT = Path(__file__).resolve().parents[1]
FLOOD_JSON = REPO_ROOT / "data_metadata/floodnet_group_summary.json"
SEA_JSON = REPO_ROOT / "data_metadata/seadronessee_group_summary.json"
EXIF_CSV = REPO_ROOT / "data_metadata/floodnet_exif_minimal.csv"
SAMPLE_CW_CSV = REPO_ROOT / "data_metadata/floodnet_sample_crosswalk.csv"


class TestCageoSplitRegression(unittest.TestCase):
    def test_01_exact_rational_no_truncation_and_endpoint_bounds(self):
        inst = {
            "M": 3, "N": 100, "C": 1, "sizes": [65, 18, 17],
            "class_presence": [[1], [1], [1]],
            "ratios": (0.65000001, 0.17499999, 0.175),
            "tol": 0.03, "min_groups": (1, 1, 1),
        }
        (r_tr, r_ca, r_te), tol, L = parse_exact_ratios(inst)
        self.assertEqual(L, 100_000_000)
        self.assertEqual(r_tr + r_ca + r_te, 1)

        from fractions import Fraction
        self.assertEqual(exact_int_bounds(Fraction(175, 1000), Fraction(3, 100), 1000), (145, 205))
        self.assertEqual(exact_int_bounds(Fraction(65, 100), Fraction(3, 100), 160000), (99200, 108800))

    def test_02_large_coefficient_guard_and_strict_ceiling(self):
        """Feasible instance with large scaled coefficients (and exact 10^12 boundary) returns numerical_error."""
        inst = {
            "M": 3, "N": 200000, "C": 1, "sizes": [120000, 40000, 40000],
            "class_presence": [[1], [1], [1]],
            "ratio_nums": (6_000_000_001, 1_999_999_999, 2_000_000_000),
            "ratio_den": 10_000_000_000,
            "tol_num": 3, "tol_den": 100,
            "min_groups": (1, 1, 1),
        }
        te_mask = [0, 0, 1]
        vchk = verify_full_3way_split(inst, te_mask, [0, 1])
        self.assertTrue(vchk["feasible"])
        res = solve_integerized_3stage_milp(inst, te_mask)
        self.assertEqual(res["status"], "numerical_error")

        # Exact boundary max_abs == MAX_SOLVER_SAFE_COEFF (10^12) must also be rejected (< 10^12)
        inst_exact_ceil = {
            "M": 3, "N": 1000, "C": 1, "sizes": [600, 200, 200],
            "class_presence": [[1], [1], [1]],
            "ratio_nums": (600_000_000, 200_000_000, 200_000_000),
            "ratio_den": 1_000_000_000,  # reduces to 3/5 -> use coprime den=10^9 so L*N = 10^12
            "tol_num": 3, "tol_den": 100,
            "min_groups": (1, 1, 1),
        }
        inst_exact_ceil["ratio_nums"] = (600_000_001, 199_999_999, 200_000_000)
        r_ceil = solve_integerized_3stage_milp(inst_exact_ceil, [0, 0, 1])
        self.assertEqual(r_ceil["status"], "numerical_error")

    def test_03_critical_separation_timeout_propagation(self):
        """Simulated timeout inside find_critical_separation propagates timeout without shrinking bounds."""
        fl_sum = json.loads(FLOOD_JSON.read_text(encoding="utf-8"))
        inst, te, dmat = summary_to_instance(fl_sum)

        def mock_timeout_probe(inst_a, te_a, **kwargs):
            sep = kwargs.get("min_sep_m")
            if sep is not None and abs(float(sep) - 17.240239953631026) < 1e-4:
                return {"status": "timeout", "n_backend_calls": 1, "solver_message": "Simulated timeout"}
            return check_split_feasibility(inst_a, te_a, **kwargs)

        res = find_critical_separation(inst, te, dmat, probe_fn=mock_timeout_probe)
        self.assertEqual(res["status"], "timeout")
        self.assertIsNone(res["max_achievable_sep_m"])
        self.assertIsNotNone(res["last_feasible_witness"])

    def test_04_zero_distance_all_none_and_enumerator_consistency(self):
        inst = {
            "M": 3, "N": 30, "C": 1, "sizes": [10, 10, 10],
            "class_presence": [[1], [1], [1]],
            "ratio_nums": (1, 1, 1), "ratio_den": 3,
            "tol_num": 0, "tol_den": 1, "min_groups": (1, 1, 1),
        }
        te = [0, 0, 1]

        d_zero_pair = [[0.0, 0.0, 10.0], [0.0, 0.0, 10.0], [10.0, 10.0, 0.0]]
        r1 = find_critical_separation(inst, te, d_zero_pair)
        self.assertEqual(r1["status"], "optimal")
        self.assertEqual(r1["max_achievable_sep_m"], 0.0)

        d_all_zero = [[0.0, 0.0, 0.0], [0.0, 0.0, 0.0], [0.0, 0.0, 0.0]]
        r2 = find_critical_separation(inst, te, d_all_zero)
        self.assertEqual(r2["status"], "optimal")
        self.assertEqual(r2["max_achievable_sep_m"], 0.0)

        d_all_none = [[None, None, None], [None, None, None], [None, None, None]]
        r3 = find_critical_separation(inst, te, d_all_none)
        self.assertEqual(r3["status"], "unestimable")
        self.assertIsNone(r3["max_achievable_sep_m"])

        r4 = solve_integerized_3stage_milp(inst, te, dist_mat=None, min_sep_m=5.0)
        self.assertEqual(r4["status"], "invalid_input")

        d_asym = [[0.0, 5.0, 10.0], [6.0, 0.0, 10.0], [10.0, 10.0, 0.0]]
        r5 = solve_integerized_3stage_milp(inst, te, dist_mat=d_asym, min_sep_m=2.0)
        self.assertEqual(r5["status"], "invalid_input")

        # Enumerator consistency on FloodNet with G4-G22 distance set to 0.0 and all-None matrix
        fl_sum = json.loads(FLOOD_JSON.read_text(encoding="utf-8"))
        fl_zero = copy.deepcopy(fl_sum)
        fl_zero["gps_min_dist_m"][3][21] = 0.0
        fl_zero["gps_min_dist_m"][21][3] = 0.0
        en_z = enumerate_floodnet_spatial_splits(fl_zero, thresholds_m=(None, 0.0))
        by_t = {r["threshold_m"]: r for r in en_z["records"]}
        self.assertEqual((by_t[None]["n_feasible"], by_t[None]["n_with_c1_in_train"]), (7873, 5890))
        self.assertEqual((by_t[0.0]["n_feasible"], by_t[0.0]["n_with_c1_in_train"]), (2545, 2202))
        # frontier_steps must never contain duplicate 0.0 entries
        step_thrs = [s["threshold_m"] for s in en_z["frontier_steps"]]
        self.assertEqual(step_thrs.count(0.0), 1)
        self.assertIsNone(step_thrs[0])

        fl_none = copy.deepcopy(fl_sum)
        fl_none["gps_min_dist_m"] = [[None] * 25 for _ in range(25)]
        en_none = enumerate_floodnet_spatial_splits(fl_none, thresholds_m=(None, 0.0))
        self.assertEqual(en_none["status"], "unestimable")
        self.assertIsNone(en_none["max_min_sep_any_m"])

    def test_05_strict_input_preconversion_and_json_type_validation(self):
        fl_sum = json.loads(FLOOD_JSON.read_text(encoding="utf-8"))
        inst, te, _ = summary_to_instance(fl_sum)

        # Boolean test mask explicitly accepted
        self.assertEqual(solve_integerized_3stage_milp(inst, [bool(x) for x in te])["status"], "optimal")

        # Malformed masks, indices, scalar min_groups, empty rows, dict cells, and huge ints
        bad_te = te.copy(); bad_te[0] = 2
        self.assertEqual(solve_integerized_3stage_milp(inst, bad_te)["status"], "invalid_input")
        self.assertEqual(solve_integerized_3stage_milp(inst, ["false"] * inst["M"])["status"], "invalid_input")
        self.assertEqual(solve_integerized_3stage_milp(inst, te, require_train_classes=(-1,))["status"], "invalid_input")
        self.assertEqual(solve_integerized_3stage_milp(inst, te, require_train_classes=(10,))["status"], "invalid_input")

        inst_scalar_mg = copy.deepcopy(inst); inst_scalar_mg["min_groups"] = 5
        self.assertEqual(solve_integerized_3stage_milp(inst_scalar_mg, te)["status"], "invalid_input")

        inst_huge = copy.deepcopy(inst); inst_huge["sizes"] = [10**30] + list(inst["sizes"][1:])
        self.assertEqual(solve_integerized_3stage_milp(inst_huge, te)["status"], "invalid_input")

        bad_dm_empty = [[] for _ in range(inst["M"])]
        self.assertEqual(solve_integerized_3stage_milp(inst, te, dist_mat=bad_dm_empty, min_sep_m=5.0)["status"], "invalid_input")
        bad_dm_dict = [[None] * inst["M"] for _ in range(inst["M"])]
        bad_dm_dict[0][1] = {"d": 5.0}; bad_dm_dict[1][0] = {"d": 5.0}
        self.assertEqual(solve_integerized_3stage_milp(inst, te, dist_mat=bad_dm_dict, min_sep_m=5.0)["status"], "invalid_input")

        for mut_fn in [
            lambda s: s["groups"][0].__setitem__("is_fixed_test", "false"),
            lambda s: s["groups"][0].__setitem__("is_fixed_test", 2),
            lambda s: s["groups"][0].__setitem__("n_images", 4.9),
            lambda s: s.__setitem__("total_images", 9999),
        ]:
            s_bad = copy.deepcopy(fl_sum)
            mut_fn(s_bad)
            with self.assertRaises(ValueError):
                summary_to_instance(s_bad)

        inst_bad_te = copy.deepcopy(inst)
        inst_bad_te["min_groups"] = (6, 5, 8)
        self.assertEqual(solve_integerized_3stage_milp(inst_bad_te, te)["status"], "invalid_fixed_test")

    def test_06_explicit_matrix_label_indexing_and_independent_permutations(self):
        """Independently reversing groups OR matrix+labels must preserve identical distances and critical bounds."""
        fl_sum = json.loads(FLOOD_JSON.read_text(encoding="utf-8"))
        inst_a, te_a, dm_a = summary_to_instance(fl_sum)
        ra = solve_integerized_3stage_milp(inst_a, te_a)
        ca = find_critical_separation(inst_a, te_a, dm_a)

        # Permutation 1: reverse ONLY groups (matrix + matrix_group_numbers/ids unchanged)
        fl_rev_g = copy.deepcopy(fl_sum)
        fl_rev_g["groups"] = list(reversed(fl_rev_g["groups"]))
        inst_1, te_1, dm_1 = summary_to_instance(fl_rev_g)
        c1 = find_critical_separation(inst_1, te_1, dm_1)
        self.assertEqual(dm_a, dm_1)
        self.assertAlmostEqual(c1["max_achievable_sep_m"], ca["max_achievable_sep_m"], places=9)
        self.assertTrue(np.array_equal(ra["dev_ca_mask"], solve_integerized_3stage_milp(inst_1, te_1)["dev_ca_mask"]))

        # Permutation 2: reverse ONLY matrix + matrix labels (groups unchanged)
        fl_rev_m = copy.deepcopy(fl_sum)
        fl_rev_m["gps_min_dist_m"] = [list(reversed(row)) for row in reversed(fl_rev_m["gps_min_dist_m"])]
        fl_rev_m["matrix_group_numbers"] = list(reversed(fl_rev_m["matrix_group_numbers"]))
        fl_rev_m["matrix_group_ids"] = list(reversed(fl_rev_m["matrix_group_ids"]))
        inst_2, te_2, dm_2 = summary_to_instance(fl_rev_m)
        c2 = find_critical_separation(inst_2, te_2, dm_2)
        self.assertEqual(dm_a, dm_2)
        self.assertAlmostEqual(c2["max_achievable_sep_m"], ca["max_achievable_sep_m"], places=9)

        # Contradictory matrix_group_numbers vs matrix_group_ids must be rejected
        fl_bad = copy.deepcopy(fl_sum)
        fl_bad["matrix_group_ids"] = list(reversed(fl_bad["matrix_group_ids"]))
        with self.assertRaises(ValueError):
            summary_to_instance(fl_bad)

    def test_07_exif_reconstruction_matches_canonical_crosswalk_and_splits(self):
        with EXIF_CSV.open("r", encoding="utf-8", newline="") as f:
            exif_rows = list(csv.DictReader(f))
        with SAMPLE_CW_CSV.open("r", encoding="utf-8", newline="") as f:
            cw_rows = list(csv.DictReader(f))
        records = [
            {
                "sample_id": r["sample_id"],
                "camera_signature": r["camera_signature"],
                "timestamp_s": int(r["timestamp_s"]),
                "lat": float(r["lat"]) if r["lat"] else None,
                "lon": float(r["lon"]) if r["lon"] else None,
            }
            for r in exif_rows
        ]
        canonical = {r["sample_id"]: r["group_id"] for r in cw_rows}
        rebuilt = build_exif_acquisition_groups(
            records, tau_gap_s=600, max_dist_m=5000.0, verified_phash_pairs=[("6857", "9726")]
        )
        aligned, lbl_map = align_groups_by_membership(rebuilt, canonical)
        self.assertEqual(len(lbl_map), 25)
        self.assertEqual(aligned, canonical)
        self.assertEqual(aligned["6412"], "G04")
        self.assertEqual(aligned["6700"], "G25")

    def test_08_floodnet_spatial_milp_components_pareto_and_counterfactuals(self):
        fl_sum = json.loads(FLOOD_JSON.read_text(encoding="utf-8"))
        inst, te, dmat = summary_to_instance(fl_sum)
        en = enumerate_floodnet_spatial_splits(fl_sum)
        by_thr = {rec["threshold_m"]: rec for rec in en["records"]}

        self.assertEqual(by_thr[None]["n_feasible"], 7873)
        self.assertEqual(by_thr[10.0]["n_with_c1_in_train"], 111)
        self.assertEqual(by_thr[10.89]["n_with_c1_in_train"], 111)
        self.assertEqual(by_thr[10.90]["n_with_c1_in_train"], 0)
        self.assertEqual(by_thr[25.0]["n_feasible"], 34)
        self.assertEqual(by_thr[25.0]["n_with_c1_in_train"], 0)
        self.assertEqual(by_thr[40.96]["n_feasible"], 34)
        self.assertEqual(by_thr[41.0]["n_feasible"], 0)
        self.assertEqual(by_thr[50.0]["n_feasible"], 0)
        self.assertEqual(en["max_val_c3_all_c1_train_baseline"], 1)

        # Input distance-graph spatial component counts (both feasible 10 m and infeasible 25 m)
        r10 = solve_integerized_3stage_milp(inst, te, dist_mat=dmat, min_sep_m=10.0, require_train_classes=(1,))
        r25 = solve_integerized_3stage_milp(inst, te, dist_mat=dmat, min_sep_m=25.0, require_train_classes=(1,))
        self.assertEqual((r10["n_binary_vars"], r10["n_dev_spatial_comps"], r10["n_free_spatial_comps"]), (18, 14, 13))
        self.assertEqual(r25["status"], "infeasible")
        self.assertEqual((r25["n_binary_vars"], r25["n_dev_spatial_comps"], r25["n_free_spatial_comps"]), (18, 13, 11))

        # Spatial MILP binary search matches exhaustive enumeration
        c_any = find_critical_separation(inst, te, dmat)
        c_c1 = find_critical_separation(inst, te, dmat, require_train_classes=(1,))
        self.assertAlmostEqual(c_any["max_achievable_sep_m"], 40.964724666163846, places=6)
        self.assertAlmostEqual(c_c1["max_achievable_sep_m"], 10.897358619249772, places=6)

        # Real FloodNet >10 m + C1 3-point Pareto front: breakpoints at w=0.6 and w=2.0
        r_w05 = solve_scalarized_milp(inst, te, w_grp=0.5, dist_mat=dmat, min_sep_m=10.0, require_train_classes=(1,))
        r_w13 = solve_scalarized_milp(inst, te, w_grp=1.3, dist_mat=dmat, min_sep_m=10.0, require_train_classes=(1,))
        r_w10 = solve_scalarized_milp(inst, te, w_grp=10.0, dist_mat=dmat, min_sep_m=10.0, require_train_classes=(1,))
        self.assertEqual((r10["d_img_dev"], r10["d_grp_dev"]), (0.6, 6.0))
        self.assertEqual((r_w05["d_img_dev"], r_w05["d_grp_dev"]), (0.6, 6.0))
        self.assertEqual((r_w13["d_img_dev"], r_w13["d_grp_dev"]), (1.8, 4.0))
        self.assertEqual((r_w10["d_img_dev"], r_w10["d_grp_dev"]), (5.8, 2.0))

        # Counterfactuals, single-group holdouts, GPS error bounds
        cf = compute_floodnet_design_counterfactuals(fl_sum)
        self.assertEqual(cf["relax_val_c3_gt25m"]["n_with_c1_in_train"], 28)
        self.assertEqual(cf["three_way_pairwise_gt10m"]["n_feasible"], 0)
        self.assertAlmostEqual(cf["min_tolerance_gt25m_c1_train"]["min_symmetric_tol_pct"], 6.4191, places=3)
        self.assertTrue(cf["alt_7test_gt50m"]["verified"])
        hold = {x["omitted_group"]: x["n_feasible_c1_in_train"] for x in cf["single_group_holdout_gt25m"]["retained_total_quotas"]}
        self.assertEqual(hold, {10: 36, 12: 64})
        g_bounds = compute_gps_error_sensitivity_bounds(en["frontier_steps"], thresholds_m=(25.0,), error_radii_m=(1.0, 5.0))
        self.assertEqual(g_bounds[0]["all_feasible_range"], [34, 34])
        self.assertEqual(g_bounds[0]["c1_in_train_range"], [0, 0])
        self.assertEqual(g_bounds[1]["all_feasible_range"], [34, 71])
        self.assertEqual(g_bounds[1]["c1_in_train_range"], [0, 0])

    def test_09_candidate_test_sets_and_nearest_camera_distances(self):
        fl_sum = json.loads(FLOOD_JSON.read_text(encoding="utf-8"))
        cand = enumerate_floodnet_candidate_test_sets(fl_sum)
        self.assertEqual(cand["n_total_combinations"], 15504)
        self.assertEqual(cand["n_size_468"], 45)
        self.assertEqual(cand["n_eligible_test_sets"], 38)
        self.assertEqual(cand["counts"]["exact_totals"][">25 m"], {"test_sets": 4, "splits": 5, "unobserved_splits": 0})
        self.assertEqual(cand["counts"]["tol_3pp"][">25 m"], {"test_sets": 22, "splits": 1532, "unobserved_splits": 0})
        self.assertEqual(cand["counts"]["tol_3pp"]["3way >25 m"], {"test_sets": 0, "splits": 0, "unobserved_splits": 0})
        self.assertAlmostEqual(cand["max_exact_totals_tr_ev_m"], 63.74268, places=4)
        self.assertAlmostEqual(cand["max_exact_totals_3way_m"], 10.89736, places=4)

        with EXIF_CSV.open("r", encoding="utf-8", newline="") as f:
            exif_rows = list(csv.DictReader(f))
        with SAMPLE_CW_CSV.open("r", encoding="utf-8", newline="") as f:
            cw_rows = list(csv.DictReader(f))
        sp = compute_nearest_geotagged_train_distances(exif_rows, cw_rows)
        self.assertEqual((sp["P0_val"]["le_25m_count"], sp["P0_val"]["n_geotagged"]), (375, 389))
        self.assertEqual((sp["P1_val"]["le_25m_count"], sp["P1_val"]["n_geotagged"]), (51, 194))
        self.assertEqual((sp["P1_prime_val"]["le_25m_count"], sp["P1_prime_val"]["n_geotagged"]), (16, 469))
        self.assertEqual((sp["P1_test"]["le_25m_count"], sp["P1_test"]["n_geotagged"]), (6, 391))
        self.assertEqual((sp["P1_prime_test"]["le_25m_count"], sp["P1_prime_test"]["n_geotagged"]), (2, 391))

    def test_10_conflict_instance_and_strong_scalarization(self):
        ic, tec = build_conflict_instance()
        r_lex = solve_integerized_3stage_milp(ic, tec)
        r_str = solve_scalarized_milp(ic, tec, strong_lex_weight=True)
        r_w05 = solve_scalarized_milp(ic, tec, w_grp=0.5)
        r_w10 = solve_scalarized_milp(ic, tec, w_grp=10.0)
        self.assertEqual((r_lex["d_img_dev"], r_lex["d_grp_dev"]), (0.0, 2.0))
        self.assertEqual((r_str["d_img_dev"], r_str["d_grp_dev"]), (0.0, 2.0))
        self.assertEqual((r_w05["d_img_dev"], r_w05["d_grp_dev"]), (0.0, 2.0))
        self.assertEqual((r_w10["d_img_dev"], r_w10["d_grp_dev"]), (2.0, 0.0))

    def test_11_cluster_stats_axis_safe_empty_rejection_and_4d_swaps(self):
        cm = np.zeros((2, 2, 2), dtype=np.int64)
        cm[0, 0, 0] = 10  # seed 0: class 0 IoU=1.0, class 1 union=0
        cm[1, 0, 1] = 10  # seed 1: class 0 IoU=0.0, class 1 IoU=0.0
        self.assertAlmostEqual(cm_macro_iou_union_pos(cm, [0, 1]), 0.5, places=9)

        # All-empty or single empty replicate must raise ValueError by default
        with self.assertRaises(ValueError):
            cm_macro_iou_union_pos(np.zeros((2, 2), dtype=np.int64), [0, 1])
        cm_one_empty = np.zeros((2, 2, 2), dtype=np.int64)
        cm_one_empty[0, 0, 0] = 10
        with self.assertRaises(ValueError):
            cm_macro_iou_union_pos(cm_one_empty, [0, 1])
        self.assertTrue(math.isnan(cm_macro_iou_union_pos(cm_one_empty, [0, 1], allow_empty=True)))

        self.assertEqual(bootstrap_two_sided_p(np.zeros(5000)), 1.0)
        with self.assertRaises(ValueError):
            bootstrap_two_sided_p(np.array([np.nan, np.nan]))

        rng = np.random.default_rng(7)
        a = rng.integers(1, 20, size=(7, 3, 10, 10))
        b = rng.integers(1, 20, size=(7, 3, 10, 10))
        obs, pval = exact_pooled_group_swap_test(a, b, lambda x: cm_macro_iou_union_pos(x.sum(axis=0), [0, 2, 4, 5, 6, 7, 8, 9]))
        self.assertTrue(math.isfinite(obs) and 0.0 < pval <= 1.0)

    def test_12_large_n_stage2_witness_exact_bounds(self):
        """Feasible large-N instance that previously triggered HiGHS Stage-2 false infeasibility must solve optimally."""
        inst = {
            "M": 5, "N": 5_000_000, "C": 1,
            "sizes": [2_000_001, 19, 999_980, 1_000_000, 1_000_000],
            "class_presence": [[1], [1], [1], [1], [1]],
            "ratio_nums": (3, 1, 1), "ratio_den": 5,
            "tol_num": 3, "tol_den": 100,
            "min_groups": (1, 1, 1),
        }
        te_mask = [0, 0, 0, 0, 1]
        vchk = verify_full_3way_split(inst, te_mask, [0, 0, 0, 1])
        self.assertTrue(vchk["feasible"])
        self.assertEqual((vchk["d_img_int"], vchk["d_grp_int"]), (0, 0))

        res = solve_integerized_3stage_milp(inst, te_mask)
        self.assertEqual(res["status"], "optimal")
        self.assertEqual((res["d_img_int"], res["d_grp_int"]), (0, 0))
        self.assertTrue(np.array_equal(res["dev_ca_mask"], np.array([0, 0, 0, 1], dtype=np.int64)))
        self.assertIn("ms_verify", res)

    def test_13_uint64_0d_none_and_probe_coeff_guards(self):
        """Pre-conversion uint64 overflow, 0D min_groups, None class sequences, and non-epigraph large-coeff guards."""
        fl_sum = json.loads(FLOOD_JSON.read_text(encoding="utf-8"))
        inst, te, _ = summary_to_instance(fl_sum)

        # uint64 exceeding int64 max must never wrap negative
        inst_u64 = copy.deepcopy(inst)
        sz_u64 = np.array(inst["sizes"], dtype=np.uint64)
        sz_u64[0] = np.uint64(2**64 - 1)
        inst_u64["sizes"] = sz_u64
        self.assertEqual(solve_integerized_3stage_milp(inst_u64, te)["status"], "invalid_input")

        # 0D numpy scalar for min_groups must be rejected cleanly
        inst_0d = copy.deepcopy(inst)
        inst_0d["min_groups"] = np.array(1)
        self.assertEqual(solve_integerized_3stage_milp(inst_0d, te)["status"], "invalid_input")

        # None for require_train_classes or relax_val_t1_classes must return invalid_input (never TypeError)
        self.assertEqual(solve_integerized_3stage_milp(inst, te, require_train_classes=None)["status"], "invalid_input")
        self.assertEqual(solve_integerized_3stage_milp(inst, te, relax_val_t1_classes=None)["status"], "invalid_input")

        # Non-epigraph feasibility probe must also reject coefficients >= 10^12
        inst_huge_probe = {
            "M": 3, "N": 3 * 10**12, "C": 1,
            "sizes": [10**12, 10**12, 10**12],
            "class_presence": [[1], [1], [1]],
            "ratio_nums": (1, 1, 1), "ratio_den": 3,
            "tol_num": 1, "tol_den": 100, "min_groups": (1, 1, 1),
        }
        self.assertEqual(check_split_feasibility(inst_huge_probe, [0, 0, 1])["status"], "numerical_error")

    def test_14_sparse_single_edge_unobserved_cross_split(self):
        """Sparse matrix with one observed pair (G4-G22 = 10 m) must NOT count unobserved cross-split pairs as >25 m."""
        fl_sum = json.loads(FLOOD_JSON.read_text(encoding="utf-8"))
        fl_sparse = copy.deepcopy(fl_sum)
        fl_sparse["gps_min_dist_m"] = [[None] * 25 for _ in range(25)]
        # Group numbers 4 (idx 3, fixed test) and 22 (idx 21, dev)
        fl_sparse["gps_min_dist_m"][3][21] = 10.0
        fl_sparse["gps_min_dist_m"][21][3] = 10.0
        en = enumerate_floodnet_spatial_splits(fl_sparse, thresholds_m=(None, 5.0, 25.0))
        self.assertEqual(en["status"], "partial_observation")
        self.assertEqual(en["n_unobserved_cross_split"], 2545)
        by_t = {r["threshold_m"]: r for r in en["records"]}
        self.assertEqual(by_t[None]["n_feasible"], 7873)
        self.assertEqual(by_t[5.0]["n_feasible"], 5328)
        self.assertEqual(by_t[25.0]["n_feasible"], 0)
        self.assertEqual(by_t[25.0]["n_unobserved_cross_split"], 2545)

    def test_15_threeway_pool_c8_sensitivity_proof(self):
        """Verify 3-step Pool (C8) proof and witnesses blocking 3-way >25 m splits across all 38 eligible test sets."""
        fl_sum = json.loads(FLOOD_JSON.read_text(encoding="utf-8"))
        ps = compute_threeway_pool_sensitivity(fl_sum, min_sep_m=25.0)
        self.assertEqual(ps["n_eligible_test_sets"], 38)
        g21 = ps["g21_component"]
        self.assertEqual(g21["groups"], [3, 10, 12, 14, 21])
        self.assertEqual(g21["n_images"], 512)
        self.assertEqual(g21["n_c8_pool_images"], 1)
        self.assertEqual(g21["val_cap_3pp"], 538)
        self.assertEqual(g21["max_headroom_3pp"], 26)
        self.assertEqual(g21["algebraic_c8_upper_bound_3pp"], 27)
        self.assertEqual(g21["discrete_max_c8_3pp"], 20)

        by_q8 = {r["min_val_c8_images"]: r for r in ps["curve"]}
        self.assertEqual(by_q8[20]["n_splits_3pp"], 1)
        self.assertEqual(by_q8[21]["n_splits_3pp"], 0)
        self.assertEqual(by_q8[30]["n_splits_3pp"], 0)
        self.assertAlmostEqual(by_q8[30]["min_sym_tol_pct"], 3.9437, places=4)

        w20 = ps["witness_c8_floor_20_within_3pp"]
        self.assertEqual((w20["n_train"], w20["n_val"], w20["n_test"]), (1337, 538, 468))
        self.assertEqual(w20["val_c8_images"], 20)
        self.assertAlmostEqual(w20["sym_tol_pct"], 2.9620, places=4)

        w30 = ps["witness_c8_floor_30_min_tol"]
        self.assertEqual((w30["n_train"], w30["n_val"], w30["n_test"]), (1314, 561, 468))
        self.assertEqual(w30["val_c8_images"], 32)
        self.assertAlmostEqual(w30["sym_tol_pct"], 3.9437, places=4)

    def test_16_common_geotagged_val_45_control(self):
        """Verify matched-image 45-image common geotagged validation control across P0, P1, and P1'."""
        with EXIF_CSV.open("r", encoding="utf-8", newline="") as f:
            exif_rows = list(csv.DictReader(f))
        with SAMPLE_CW_CSV.open("r", encoding="utf-8", newline="") as f:
            cw_rows = list(csv.DictReader(f))
        sp = compute_nearest_geotagged_train_distances(exif_rows, cw_rows)
        c45 = sp["common_geotagged_val"]
        self.assertEqual(c45["n_common"], 45)
        self.assertEqual(c45["P0_all_train"]["le_25m_count"], 44)
        self.assertAlmostEqual(c45["P0_all_train"]["median_m"], 16.858, places=2)
        self.assertEqual(c45["P0_excl_same_group"]["le_25m_count"], 9)
        self.assertAlmostEqual(c45["P0_excl_same_group"]["median_m"], 76.909, places=2)
        self.assertEqual(c45["P1_all_train"]["le_25m_count"], 11)
        self.assertAlmostEqual(c45["P1_all_train"]["median_m"], 64.452, places=2)
        self.assertEqual(c45["P1_prime_all_train"]["le_25m_count"], 1)
        self.assertAlmostEqual(c45["P1_prime_all_train"]["median_m"], 1079.225, places=2)

    def test_17_stage1_optimality_closure_million_scale_and_perturbations(self):
        """Million-scale 5-group counterexample & perturbations must match exact brute-force optimum (0,0) and reject unclosed bounds."""
        k = 10**6
        cases = [
            ([k, k - 1, k, k + 1, k], [0, 0, 0, 0, 1]),
            ([k - 1, k - 2, k - 1, k, k - 1], [0, 0, 0, 0, 1]),
            ([k + 1, k, k - 1, k, k], [0, 0, 0, 0, 1]),
            ([k, k, k - 1, k, k + 1], [1, 0, 0, 0, 0]),
        ]
        for sizes, te in cases:
            inst = {
                "M": 5, "N": sum(sizes), "C": 1, "sizes": sizes,
                "class_presence": [[1]] * 5,
                "ratio_nums": (3, 1, 1), "ratio_den": 5,
                "tol_num": 3, "tol_den": 100, "min_groups": (1, 1, 1),
            }
            r = solve_integerized_3stage_milp(inst, te)
            rs = solve_scalarized_milp(inst, te, strong_lex_weight=True)
            best = None
            for m in range(16):
                y = np.array([(m >> b) & 1 for b in range(4)], dtype=np.int64)
                v = verify_full_3way_split(inst, te, y)
                if v["feasible"]:
                    key = (v["d_img_int"], v["d_grp_int"], tuple(int(x) for x in y))
                    if best is None or key < best:
                        best = key
            self.assertEqual(r["status"], "optimal")
            self.assertTrue(r["verified"])
            self.assertEqual((r["d_img_int"], r["d_grp_int"], tuple(int(x) for x in r["dev_ca_mask"])), best)
            self.assertEqual(rs["status"], "optimal")
            self.assertEqual((rs["d_img_int"], rs["d_grp_int"]), best[:2])

        # Verify _objective_closed explicitly rejects a contradictory rounded-vs-dual gap (e.g., 10 vs 0.0)
        from types import SimpleNamespace
        from cageo_split.milp_solver import _objective_closed
        fake_bad = SimpleNamespace(fun=0.0, mip_dual_bound=0.0)
        ok_cl, info_cl = _objective_closed(fake_bad, actual_int_obj=10, indep_lb=0)
        self.assertFalse(ok_cl)
        self.assertIn("mismatch", info_cl["closure_reason"])

    def test_18_sparse_distance_consistency_across_all_entrypoints(self):
        """One-edge, 5-group-only, and all-missing matrices must never report verified feasible/optimal >25 m across any API."""
        from cageo_split.spatial_audit import enumerate_floodnet_candidate_test_sets
        base = json.loads(FLOOD_JSON.read_text(encoding="utf-8"))
        for name, within in [("one_edge_10m", {4, 22}), ("masked_locations_25m", {3, 10, 12, 14, 21}), ("all_missing", set())]:
            m = copy.deepcopy(base)
            dt = m["gps_min_dist_m"]
            for j, g in enumerate(m["groups"]):
                g["has_gps"] = g["group_number"] in within
                for k2 in range(25):
                    if j == k2 or (k2 + 1) not in within or (j + 1) not in within:
                        dt[j][k2] = None
                    elif name == "one_edge_10m":
                        dt[j][k2] = 10.0
            m["gps_min_dist_m"] = dt
            inst, te, d = summary_to_instance(m)
            en = enumerate_floodnet_spatial_splits(m, thresholds_m=(25.0,))
            pr = check_split_feasibility(inst, te, dist_mat=d, min_sep_m=25.0)
            sv = solve_integerized_3stage_milp(inst, te, dist_mat=d, min_sep_m=25.0)
            sc = solve_scalarized_milp(inst, te, strong_lex_weight=True, dist_mat=d, min_sep_m=25.0)
            cr = find_critical_separation(inst, te, d)

            self.assertEqual(en["records"][0]["n_feasible"], 0)
            self.assertIn(pr["status"], ("unobserved_cross_split", "unestimable"))
            self.assertFalse(pr.get("verified", False))
            self.assertIn(sv["status"], ("unobserved_cross_split", "unestimable"))
            self.assertFalse(sv.get("verified", False))
            self.assertIn(sc["status"], ("unobserved_cross_split", "unestimable"))
            self.assertFalse(sc.get("verified", False))
            self.assertIn(cr["status"], ("partial_observation", "unestimable"))
            self.assertIsNone(cr["max_achievable_sep_m"])

            if name == "masked_locations_25m":
                ps = compute_threeway_pool_sensitivity(m, c8_floors=(20, 30))
                self.assertEqual(ps["status"], "unestimable")
                self.assertEqual(ps["n_verified_3way_splits"], 0)
                self.assertEqual(ps["curve"][0]["n_splits_3pp"], 0)
            if name == "all_missing":
                cs = enumerate_floodnet_candidate_test_sets(m)
                self.assertEqual(cs["status"], "unestimable")
                self.assertEqual(cs["counts"]["tol_3pp"]["3way >25 m"]["splits"], 0)
                self.assertIsNone(cs["max_exact_totals_3way_m"])

    def test_19_threeway_pool_joint_relaxation_frontier(self):
        """Verify joint relaxation witness (q8=22 at delta=3.5 pp) alongside single-factor boundaries (q8=20 @ 3 pp, q8=30 @ 280/71 pp)."""
        fl_sum = json.loads(FLOOD_JSON.read_text(encoding="utf-8"))
        ps = compute_threeway_pool_sensitivity(fl_sum, min_sep_m=25.0)
        self.assertEqual(ps["status"], "optimal")
        w22 = ps["witness_c8_floor_22_within_3p5pp"]
        self.assertIsNotNone(w22)
        self.assertEqual((w22["n_train"], w22["n_val"], w22["n_test"]), (1326, 549, 468))
        self.assertEqual(w22["val_c8_images"], 22)
        self.assertLess(w22["sym_tol_pct"], 3.5)
        self.assertGreater(w22["min_tr_va_m"], 25.0)
        self.assertGreater(w22["min_tr_te_m"], 25.0)
        self.assertGreater(w22["min_va_te_m"], 25.0)

    def test_20_per_image_role_swap_must_fail(self):
        """Swapping P1 roles of two images while preserving total counts MUST fail verify_crosswalk_per_image_roles."""
        from examples.rebuild_groups_from_metadata import verify_crosswalk_per_image_roles
        with SAMPLE_CW_CSV.open("r", encoding="utf-8", newline="") as f:
            cw_rows = list(csv.DictReader(f))
        with (SAMPLE_CW_CSV.parent / "floodnet_group_crosswalk.csv").open("r", encoding="utf-8", newline="") as f:
            grp_rows = list(csv.DictReader(f))
        aligned = {r["sample_id"]: r["group_id"] for r in cw_rows}
        # Clean table must pass
        verify_crosswalk_per_image_roles(cw_rows, aligned, grp_rows)
        # Swap p1_split of two images with different roles (e.g., 6279 [val] and 6331 [train])
        mut = copy.deepcopy(cw_rows)
        r_a = next(r for r in mut if r["sample_id"] == "6279")
        r_b = next(r for r in mut if r["sample_id"] == "6331")
        self.assertNotEqual(r_a["p1_split"], r_b["p1_split"])
        r_a["p1_split"], r_b["p1_split"] = r_b["p1_split"], r_a["p1_split"]
        with self.assertRaises(AssertionError):
            verify_crosswalk_per_image_roles(mut, aligned, grp_rows)

    def test_21_conventional_scale_closure_forced_milp_and_random_small_d(self):
        """Conventional 5-group witness (N=9945, 5000, 5e10) must reach exact optimum under BOTH exact enum and forced MILP."""
        witnesses = [
            (
                {
                    "M": 5, "N": 9945, "C": 1, "sizes": [1989, 1989, 1990, 1988, 1989],
                    "class_presence": [[1]] * 5,
                    "ratio_nums": (5999, 2000, 2001), "ratio_den": 10000,
                    "tol_num": 3, "tol_den": 100, "min_groups": (1, 1, 1),
                },
                [0, 0, 0, 0, 1],
                (9945, 5, (0, 1, 0, 0)),
            ),
            (
                {
                    "M": 5, "N": 5000, "C": 1, "sizes": [1000, 1000, 1001, 999, 1000],
                    "class_presence": [[1]] * 5,
                    "ratio_nums": (5999, 2000, 2001), "ratio_den": 10000,
                    "tol_num": 3, "tol_den": 100, "min_groups": (1, 1, 1),
                },
                [0, 0, 0, 0, 1],
                (5000, 5, (0, 1, 0, 0)),
            ),
            (
                {
                    "M": 5, "N": 5 * 10**10, "C": 1, "sizes": [10**10, 10**10 - 1, 10**10 + 1, 10**10, 10**10],
                    "class_presence": [[1]] * 5,
                    "ratio_nums": (3, 1, 1), "ratio_den": 5,
                    "tol_num": 3, "tol_den": 100, "min_groups": (1, 1, 1),
                },
                [0, 0, 0, 0, 1],
                (0, 0, (0, 0, 0, 1)),
            ),
        ]
        for inst, te, exp in witnesses:
            for max_d in (10, 0):  # BOTH exact small-D enumeration AND forced MILP + Eq.(6) closure
                r = solve_integerized_3stage_milp(inst, te, _exact_enum_max_d=max_d)
                self.assertEqual(r["status"], "optimal")
                self.assertTrue(r["verified"])
                self.assertTrue(r["optimality_verified"])
                self.assertTrue(r["incumbent_feasible"])
                self.assertEqual((r["d_img_int"], r["d_grp_int"], tuple(int(x) for x in r["dev_ca_mask"])), exp)
                rs = solve_scalarized_milp(inst, te, strong_lex_weight=True, _exact_enum_max_d=max_d)
                # Under tolerance-tightened safe objective bound, all three witnesses sit below 10^12 and solve optimally.
                self.assertEqual(rs["status"], "optimal")
                self.assertTrue(rs["optimality_verified"])
                self.assertEqual((rs["d_img_int"], rs["d_grp_int"]), exp[:2])

        # Conservative safe-objective pre-check witness where 3-stage succeeds (L*N = 5e9 < 10^12)
        # while the continuous-interval pre-check bound for strong scalarization (W_img * bound > 10^12)
        # triggers a defensive numerical_error guard (feasible assignments themselves remain below 10^12):
        inst_ovf = {
            "M": 5, "N": 5_000_000, "C": 1,
            "sizes": [1_000_000, 999_999, 1_000_001, 1_000_000, 1_000_000],
            "class_presence": [[1]] * 5,
            "ratio_nums": (601, 200, 199), "ratio_den": 1000,
            "tol_num": 3, "tol_den": 100, "min_groups": (1, 1, 1),
        }
        r3_ovf = solve_integerized_3stage_milp(inst_ovf, [0, 0, 0, 0, 1], _exact_enum_max_d=0)
        self.assertEqual(r3_ovf["status"], "optimal")
        self.assertTrue(r3_ovf["optimality_verified"])
        rs_ovf = solve_scalarized_milp(inst_ovf, [0, 0, 0, 0, 1], strong_lex_weight=True, _exact_enum_max_d=0)
        self.assertEqual(rs_ovf["status"], "numerical_error")
        self.assertEqual(rs_ovf["reasons"], ["strong_weight_overflow"])

        # Also test strong_lex_weight=True under BOTH exact_enum and forced_milp on safe-weight scale (L=100)
        inst_sc = {
            "M": 5, "N": 9945, "C": 1, "sizes": [1989, 1989, 1990, 1988, 1989],
            "class_presence": [[1]] * 5,
            "ratio_nums": (60, 20, 20), "ratio_den": 100,
            "tol_num": 3, "tol_den": 100, "min_groups": (1, 1, 1),
        }
        for max_d in (10, 0):
            rs_ok = solve_scalarized_milp(inst_sc, [0, 0, 0, 0, 1], strong_lex_weight=True, _exact_enum_max_d=max_d)
            self.assertEqual(rs_ok["status"], "optimal")
            self.assertTrue(rs_ok["optimality_verified"])
            self.assertEqual((rs_ok["d_img_int"], rs_ok["d_grp_int"]), (0, 0))

        # Randomized small-D stress check: forced MILP must match exact brute-force across 15 random instances
        rng = np.random.default_rng(20261217)
        for _ in range(15):
            M = int(rng.integers(5, 8))
            sizes = [int(x) for x in rng.integers(50, 500, size=M)]
            N = sum(sizes)
            te = [0] * (M - 1) + [1]
            r_te = int(round(1000 * sizes[-1] / N))
            r_ca = int(round(0.25 * (1000 - r_te)))
            r_tr = 1000 - r_te - r_ca
            inst_r = {
                "M": M, "N": N, "C": 1, "sizes": sizes, "class_presence": [[1]] * M,
                "ratio_nums": (r_tr, r_ca, r_te), "ratio_den": 1000,
                "tol_num": 15, "tol_den": 100, "min_groups": (1, 1, 1),
            }
            r_ex = solve_integerized_3stage_milp(inst_r, te, _exact_enum_max_d=12)
            r_mi = solve_integerized_3stage_milp(inst_r, te, _exact_enum_max_d=0)
            self.assertEqual(r_mi["status"], r_ex["status"])
            if r_ex["status"] == "optimal":
                self.assertEqual(
                    (r_mi["d_img_int"], r_mi["d_grp_int"], tuple(int(x) for x in r_mi["dev_ca_mask"])),
                    (r_ex["d_img_int"], r_ex["d_grp_int"], tuple(int(x) for x in r_ex["dev_ca_mask"])),
                )

    def test_22_sparse_secondary_spatial_audits_and_strict_json(self):
        """All-missing and 1-edge 50 m matrices must never produce false passes, math.inf, or contradictory extrema."""
        base = json.loads(FLOOD_JSON.read_text(encoding="utf-8"))
        for mode in ("all_missing", "one_edge_50m"):
            m = copy.deepcopy(base)
            m["gps_min_dist_m"] = [[None] * 25 for _ in range(25)]
            for g in m["groups"]:
                g["has_gps"] = False
            if mode == "one_edge_50m":
                m["gps_min_dist_m"][3][21] = 50.0
                m["gps_min_dist_m"][21][3] = 50.0
                m["groups"][3]["has_gps"] = True
                m["groups"][21]["has_gps"] = True

            en = enumerate_floodnet_spatial_splits(m, thresholds_m=(None, 25.0))
            en_3w = enumerate_floodnet_spatial_splits(m, thresholds_m=(None, 25.0), enforce_val_test_sep=True)
            gb = compute_gps_error_sensitivity_bounds(en["frontier_steps"], thresholds_m=(25.0,), error_radii_m=(1.0, 5.0))
            cf = compute_floodnet_design_counterfactuals(m)
            ho = compute_single_group_holdout_counterfactuals(m)

            # Strict RFC 8259 JSON serialization (forbids NaN / Infinity)
            for obj in (en, en_3w, gb, cf, ho):
                json.dumps(obj, allow_nan=False)

            # Three-way check with <=1 edge can NEVER observe all 3 boundaries -> both extrema must be None!
            self.assertEqual(en_3w["status"], "unestimable")
            self.assertIsNone(en_3w["max_min_sep_any_m"])
            self.assertIsNone(en_3w["max_min_sep_c1_in_train_m"])
            self.assertEqual(en_3w["records"][1]["n_feasible"], 0)
            self.assertEqual(cf["three_way_pairwise_gt10m"]["n_feasible"], 0)

            if mode == "all_missing":
                self.assertEqual(en["status"], "unestimable")
                self.assertIsNone(en["max_min_sep_any_m"])
                self.assertIsNone(en["max_min_sep_c1_in_train_m"])
                self.assertEqual(gb[0]["status"], "unestimable")
                self.assertEqual(gb[0]["all_feasible_range"], [None, None])
                self.assertEqual(gb[0]["c1_in_train_range"], [None, None])
                self.assertEqual(cf["relax_val_c3_gt25m"]["n_with_c1_in_train"], 0)
                self.assertIsNone(cf["min_tolerance_gt25m_c1_train"])
                self.assertFalse(cf["alt_7test_gt50m"]["verified"])
                self.assertEqual(ho["status"], "unestimable")
                self.assertEqual(ho["retained_total_quotas"], [])
                self.assertEqual(ho["original_2343_quotas"], [])
            else:
                # 1-edge (G4[te]-G22[dev]=50 m): Train-vs-Eval observes 50 m iff G22 in train (5,328 splits), 2,545 unobserved
                self.assertEqual(en["status"], "partial_observation")
                self.assertEqual(en["max_min_sep_any_m"], 50.0)
                self.assertEqual(en["max_min_sep_c1_in_train_m"], 50.0)
                self.assertEqual(en["n_unobserved_cross_split"], 2545)
                self.assertEqual(en["records"][1]["n_feasible"], 5328)
                self.assertEqual(gb[0]["all_feasible_range"], [5328, 5328])
                self.assertEqual(ho["status"], "partial_observation")

    def test_23_pool_quota_max_gap_curve_and_role_ablation(self):
        """Verify 3-step Pool (C8) max-gap cliff (48.335 -> 40.965 -> 10.897 m) and 5-row role ablation."""
        fl_sum = json.loads(FLOOD_JSON.read_text(encoding="utf-8"))
        curve = compute_pool_quota_max_gap_curve(fl_sum, c8_floors=tuple(range(1, 31)))
        self.assertEqual(curve["status"], "optimal")
        by_q = {r["min_val_c8_images"]: r["largest_attainable_3way_gap_m"] for r in curve["curve"]}
        for q in range(1, 8):
            self.assertAlmostEqual(by_q[q], 48.335228, places=4)
        for q in range(8, 21):
            self.assertAlmostEqual(by_q[q], 40.964725, places=4)
        for q in range(21, 31):
            self.assertAlmostEqual(by_q[q], 10.897359, places=4)
        self.assertAlmostEqual(by_q[21] - by_q[20], -30.067366, places=4)
        self.assertEqual(curve["q30_total_baseline_splits"], 151609)
        self.assertEqual(curve["q30_gt10m_splits"], 2144)
        self.assertEqual(curve["q30_gt10m_test_sets"], 6)
        self.assertEqual(curve["q30_gt15m_splits"], 0)

        abl = compute_role_ablation_threeway_gt25m(fl_sum, min_sep_m=25.0, min_val_c8=30)
        self.assertEqual(abl["status"], "optimal")
        by_id = {r["regime"]: r for r in abl["regimes"]}
        self.assertEqual(by_id["all_5_fixed"]["n_splits"], 0)
        self.assertEqual(by_id["release_g21_only"]["n_splits"], 0)
        self.assertEqual(by_id["release_g25_only"]["n_splits"], 0)
        self.assertEqual(by_id["release_g21_and_g25"]["n_splits"], 99)
        self.assertEqual(by_id["release_g21_and_g25"]["n_test_sets"], 2)
        self.assertEqual(by_id["release_g21_and_g25"]["n_c1_in_train"], 0)
        r_all = by_id["release_all_5_roles"]
        self.assertEqual((r_all["n_splits"], r_all["n_test_sets"]), (539, 9))
        self.assertEqual((r_all["n_c1_in_train"], r_all["n_c1_in_train_and_test"]), (157, 81))
        self.assertEqual(r_all["max_tr_c1_imgs_when_both"], 1)

    def test_24_spanning_forest_sparse_observation_equivalence_and_scaling(self):
        """Spanning-forest observation encoding uses Q <= D - 1 auxiliary vars and matches brute-force exactly."""
        # Small D=7 sparse instance: dev groups 0..6 all mutually > 10 m, test group 7 has NO GPS (all None)
        M = 8
        sizes = [20, 22, 18, 25, 19, 21, 23, 37]
        dmat = [[None] * M for _ in range(M)]
        for i in range(7):
            dmat[i][i] = 0.0
            for j in range(i + 1, 7):
                dmat[i][j] = dmat[j][i] = 30.0
        inst = {
            "M": M, "N": sum(sizes), "C": 1, "sizes": sizes, "class_presence": [[1]] * M,
            "ratio_nums": (3, 1, 1), "ratio_den": 5, "tol_num": 10, "tol_den": 100, "min_groups": (1, 1, 1),
        }
        te = [0, 0, 0, 0, 0, 0, 0, 1]
        r_ex = solve_integerized_3stage_milp(inst, te, dist_mat=dmat, min_sep_m=10.0, _exact_enum_max_d=10)
        r_mi = solve_integerized_3stage_milp(inst, te, dist_mat=dmat, min_sep_m=10.0, _exact_enum_max_d=0)
        self.assertEqual(r_ex["status"], "optimal")
        self.assertEqual(r_mi["status"], "optimal")
        self.assertEqual(r_mi["n_aux_obs_vars"], 6)  # Q = D - 1 = 6 instead of C(7,2) = 21
        self.assertEqual(
            (r_mi["d_img_int"], r_mi["d_grp_int"], tuple(int(x) for x in r_mi["dev_ca_mask"])),
            (r_ex["d_img_int"], r_ex["d_grp_int"], tuple(int(x) for x in r_ex["dev_ca_mask"])),
        )

        # Larger D=60 sparse instance: all dev-dev pairs observed (>10 m), test has NO GPS -> Q <= 59 (not 1,770)
        M2 = 70
        sizes2 = [100] * M2
        te2 = [0] * 60 + [1] * 10
        dmat2 = [[None] * M2 for _ in range(M2)]
        for i in range(60):
            dmat2[i][i] = 0.0
            for j in range(i + 1, 60):
                dmat2[i][j] = dmat2[j][i] = 30.0
        inst2 = {
            "M": M2, "N": sum(sizes2), "C": 1, "sizes": sizes2, "class_presence": [[1]] * M2,
            "ratio_nums": (60, 26, 14), "ratio_den": 100, "tol_num": 5, "tol_den": 100, "min_groups": (5, 5, 5),
        }
        r2 = solve_integerized_3stage_milp(inst2, te2, dist_mat=dmat2, min_sep_m=10.0)
        self.assertEqual(r2["status"], "optimal")
        self.assertTrue(r2["verified"])
        self.assertLessEqual(r2["n_aux_obs_vars"], 59)

    def test_25_synchronized_dual_table_test_swap_must_fail_and_zero_denom(self):
        """Swapping a locked test group in BOTH sample and group crosswalks for s1_split MUST fail against locked manifest."""
        from examples.rebuild_groups_from_metadata import verify_crosswalk_per_image_roles
        fl_sum = json.loads(FLOOD_JSON.read_text(encoding="utf-8"))
        locked_te = [str(g["group_id"]) for g in fl_sum["groups"] if g["is_fixed_test"]]
        with SAMPLE_CW_CSV.open("r", encoding="utf-8", newline="") as f:
            cw_rows = list(csv.DictReader(f))
        with (SAMPLE_CW_CSV.parent / "floodnet_group_crosswalk.csv").open("r", encoding="utf-8", newline="") as f:
            grp_rows = list(csv.DictReader(f))
        aligned = {r["sample_id"]: r["group_id"] for r in cw_rows}
        # Clean check passes
        verify_crosswalk_per_image_roles(cw_rows, aligned, grp_rows, locked_test_groups=locked_te)

        # Synchronized tamper in BOTH tables: swap G04 (test) and G01 (train) in s1_split
        mut_cw = copy.deepcopy(cw_rows)
        mut_grp = copy.deepcopy(grp_rows)
        for r in mut_grp:
            if r["group_id"] == "G04":
                r["s1_split"] = "train"
            elif r["group_id"] == "G01":
                r["s1_split"] = "test"
        for r in mut_cw:
            if r["group_id"] == "G04":
                r["s1_split"] = "train"
            elif r["group_id"] == "G01":
                r["s1_split"] = "test"
        with self.assertRaises(AssertionError):
            verify_crosswalk_per_image_roles(mut_cw, aligned, mut_grp, locked_test_groups=locked_te)

    def test_26_scalarized_tight_bound_and_weighted_exclusion_closure(self):
        """Strong scalarization runs under tolerance-tightened safe bound; ordinary weighted w_grp never mis-certifies."""
        # Part A: N=9,945, L=10,000, M=5 strong scalarization must succeed (not spuriously overflow) even at _exact_enum_max_d=0
        inst_conv = {
            "M": 5, "N": 9_945, "C": 1,
            "sizes": [1989, 1989, 1990, 1988, 1989],
            "class_presence": [[1]] * 5,
            "ratio_nums": (5999, 2000, 2001), "ratio_den": 10000,
            "tol_num": 3, "tol_den": 100, "min_groups": (1, 1, 1),
        }
        te = [0, 0, 0, 0, 1]
        r_str = solve_scalarized_milp(inst_conv, te, strong_lex_weight=True, _exact_enum_max_d=0)
        self.assertEqual(r_str["status"], "optimal")
        self.assertTrue(r_str["verified"])
        self.assertEqual((r_str["d_img_int"], r_str["d_grp_int"]), (9945, 5))

        # Part B: N=85,535, L=125,000, w_grp=10.0 witness where raw HiGHS mis-certified [0,0,1,0] (164,515) vs true opt 85,585
        inst_w10 = {
            "M": 5, "N": 85_535, "C": 1,
            "sizes": [17107, 17107, 17108, 17106, 17107],
            "class_presence": [[1]] * 5,
            "ratio_nums": (74999, 25000, 25001), "ratio_den": 125000,
            "tol_num": 3, "tol_den": 100, "min_groups": (1, 1, 1),
        }
        for max_d in (10, 0):
            rw = solve_scalarized_milp(inst_w10, te, w_grp=10.0, _exact_enum_max_d=max_d)
            self.assertEqual(rw["status"], "optimal")
            self.assertTrue(rw["verified"])
            self.assertEqual((rw["d_img_int"], rw["d_grp_int"]), (85535, 5))
            self.assertEqual(rw["d_img_int"] + 10 * rw["d_grp_int"], 85585)

        # Negative w_grp rejected cleanly
        r_neg = solve_scalarized_milp(inst_w10, te, w_grp=-1.0)
        self.assertEqual(r_neg["status"], "invalid_input")

    def test_27_missing_and_zero_distance_boundary_states(self):
        """All-missing returns unestimable in MILP/probe/scalar; all-zero enforces strict >0; 5-group ablation flags unobserved."""
        fl_sum = json.loads(FLOOD_JSON.read_text(encoding="utf-8"))

        # 3a. All-missing matrix -> unestimable across ALL entry points (never unobserved_cross_split)
        fl_none = copy.deepcopy(fl_sum)
        fl_none["gps_min_dist_m"] = [[None] * 25 for _ in range(25)]
        inst_n, te_n, dmat_n = summary_to_instance(fl_none)
        self.assertEqual(enumerate_floodnet_spatial_splits(fl_none, thresholds_m=(None, 25.0))["status"], "unestimable")
        self.assertEqual(check_split_feasibility(inst_n, te_n, dist_mat=dmat_n, min_sep_m=25.0)["status"], "unestimable")
        self.assertEqual(solve_integerized_3stage_milp(inst_n, te_n, dist_mat=dmat_n, min_sep_m=25.0)["status"], "unestimable")
        self.assertEqual(solve_scalarized_milp(inst_n, te_n, dist_mat=dmat_n, min_sep_m=25.0, strong_lex_weight=True)["status"], "unestimable")
        self.assertEqual(find_critical_separation(inst_n, te_n, dmat_n)["status"], "unestimable")

        # 3b. All-zero distance matrix -> strict >0 gives [0, 0] at (b=0,e=0) and (b=10,e=5), [0, 7873] at (b=0,e=1)
        fl_zero = copy.deepcopy(fl_sum)
        fl_zero["gps_min_dist_m"] = [[0.0] * 25 for _ in range(25)]
        en_z = enumerate_floodnet_spatial_splits(fl_zero, thresholds_m=(None, 0.0, 10.0))
        self.assertEqual(en_z["records"][1]["n_feasible"], 0)
        self.assertEqual(en_z["records"][2]["n_feasible"], 0)
        bnds_z = compute_gps_error_sensitivity_bounds(en_z["frontier_steps"], thresholds_m=(0.0, 10.0), error_radii_m=(0.0, 1.0, 5.0))
        bmap = {(r["threshold_m"], r["pos_error_e_m"]): r["all_feasible_range"] for r in bnds_z}
        self.assertEqual(bmap[(0.0, 0.0)], [0, 0])
        self.assertEqual(bmap[(10.0, 5.0)], [0, 0])
        self.assertEqual(bmap[(0.0, 1.0)], [0, 7873])

        # 3c. Role ablation on 5-group-only GPS {3, 10, 12, 14, 21} -> unestimable with unobserved splits tracked (not optimal with 0)
        fl_5 = copy.deepcopy(fl_sum)
        keep_nums = {3, 10, 12, 14, 21}
        keep_idx = {i for i, n in enumerate(fl_5["matrix_group_numbers"]) if n in keep_nums}
        orig_dm = fl_5["gps_min_dist_m"]
        fl_5["gps_min_dist_m"] = [
            [orig_dm[i][j] if (i in keep_idx and j in keep_idx) else None for j in range(25)]
            for i in range(25)
        ]
        abl_5 = compute_role_ablation_threeway_gt25m(fl_5, min_sep_m=25.0, min_val_c8=30)
        self.assertEqual(abl_5["status"], "unestimable")
        self.assertEqual(abl_5["n_verified_splits"], 0)
        self.assertEqual(abl_5["n_unobserved_splits"], 9871)
        self.assertEqual(abl_5["n_unobserved_test_sets"], 31)

        # Also verify real FloodNet 539-split C1 breakdown includes the 76 (1,0) splits
        abl_real = compute_role_ablation_threeway_gt25m(fl_sum, min_sep_m=25.0, min_val_c8=30)
        self.assertEqual(abl_real["status"], "optimal")
        self.assertEqual(abl_real["n_unobserved_splits"], 0)
        r_all = {r["regime"]: r for r in abl_real["regimes"]}["release_all_5_roles"]
        self.assertEqual(r_all["n_c1_in_train_only"], 76)
        self.assertEqual(r_all["max_tr_c1_imgs_all"], 1)
        self.assertEqual(r_all["c1_train_test_distribution"], {"(0,244)": 204, "(0,1)": 99, "(0,0)": 79, "(1,0)": 76, "(1,244)": 81})

    def test_28_threeway_gps_envelope_reachability_and_fold_tolerances(self):
        """Verify deterministic 3-way GPS envelope, validation reachability, and fold/overlap tolerances."""
        fl_sum = json.loads(FLOOD_JSON.read_text(encoding="utf-8"))
        sd_sum = json.loads(SEA_JSON.read_text(encoding="utf-8"))

        # 3-way Pool cliff GPS error envelope
        env = compute_threeway_gps_error_envelope(fl_sum, error_radii_m=(1.0, 5.0), fixed_buffer_m=25.0)
        self.assertEqual(env["status"], "optimal")
        self.assertAlmostEqual(env["b7_m"], 48.335228, places=4)
        self.assertAlmostEqual(env["b20_m"], 40.964725, places=4)
        self.assertAlmostEqual(env["b21_m"], 10.897359, places=4)
        self.assertAlmostEqual(env["max_tolerable_error_at_fixed_buffer_m"], 7.051320, places=4)
        e5 = [x for x in env["envelopes"] if x["pos_error_e_m"] == 5.0][0]
        self.assertTrue(e5["cliff_preserved"])
        self.assertTrue(e5["fixed_buffer_preserves_cliff"])
        self.assertAlmostEqual(e5["b20_lower_m"], 30.964725, places=4)
        self.assertAlmostEqual(e5["b21_upper_m"], 20.897359, places=4)
        self.assertAlmostEqual(env["p1_image_pair_coverage"]["train_vs_eval_pct"], 62.43, places=2)
        self.assertAlmostEqual(env["p1_image_pair_coverage"]["val_vs_test_pct"], 34.56, places=2)

        # FloodNet validation reachability
        rch = compute_floodnet_validation_reachability(fl_sum, thresholds_m=(None, 10.0, 25.0))
        by_lbl = {r["label"]: r for r in rch["regimes"]}
        self.assertEqual((by_lbl["none"]["n_splits"], by_lbl["none"]["n_reachable_groups"], by_lbl["none"]["reachable_dev_images"]), (7873, 17, 1331))
        self.assertEqual(by_lbl["none"]["never_in_val_groups"], [24])
        self.assertEqual((by_lbl[">10 m"]["n_splits"], by_lbl[">10 m"]["n_reachable_groups"], by_lbl[">10 m"]["reachable_dev_images"]), (182, 15, 1126))
        self.assertEqual(by_lbl[">10 m"]["never_in_val_groups"], [3, 10, 24])
        self.assertEqual((by_lbl[">25 m"]["n_splits"], by_lbl[">25 m"]["n_reachable_groups"], by_lbl[">25 m"]["reachable_dev_images"]), (34, 10, 690))
        self.assertEqual(by_lbl[">25 m"]["always_in_val_groups"], [6, 22, 25])
        self.assertEqual(by_lbl[">25 m"]["always_in_val_images"], 382)
        self.assertEqual(by_lbl[">25 m"]["never_in_val_groups"], [3, 9, 10, 11, 12, 14, 21, 24])

        # 3-fold and overlapping dev coverage minimum tolerances
        cov_b = compute_dev_coverage_tolerance_bounds(fl_sum, sd_sum)
        self.assertEqual(cov_b["status"], "optimal")
        self.assertEqual(cov_b["floodnet"]["cap_629_complete_3folds"], 0)
        self.assertEqual(cov_b["floodnet"]["cap_630_complete_3folds"], 41)
        self.assertAlmostEqual(cov_b["floodnet"]["min_3fold_tol_pp"], 6.888604, places=5)
        self.assertEqual(cov_b["floodnet"]["min_overlap_g24_val_images"], 625)
        self.assertAlmostEqual(cov_b["floodnet"]["min_overlap_g24_tol_pp"], 6.675203, places=5)
        self.assertEqual(cov_b["seadronessee"]["min_3fold_val_images"], 2883)
        self.assertAlmostEqual(cov_b["seadronessee"]["min_3fold_tol_pp"], 10.017419, places=5)
        self.assertEqual(cov_b["seadronessee"]["constructive_3fold_sizes"], [2882, 2882, 2883])
        self.assertEqual(cov_b["seadronessee"]["constructive_5overlap_at_orig_tol_sizes"], [1835, 1835, 1835, 1835, 1835])

    def test_29_spatial_audit_sparse_timeout_endpoints_and_hazard_gps(self):
        """Sparse matrices, exact unrounded endpoints, infeasible/timeout propagation, hazard GPS, and spatial 3-fold UB."""
        from types import SimpleNamespace
        fl_sum = json.loads(FLOOD_JSON.read_text(encoding="utf-8"))
        sd_sum = json.loads(SEA_JSON.read_text(encoding="utf-8"))

        # 1. Per-hazard GPS coverage in fixed-test FloodNet splits and spatial 3-fold upper bound
        rch_real = compute_floodnet_validation_reachability(fl_sum, thresholds_m=(None, 10.0, 25.0))
        by_lbl = {r["label"]: r for r in rch_real["regimes"]}
        self.assertEqual(by_lbl["none"]["n_splits_with_geotagged_hazard_val"], 6924)
        self.assertEqual(by_lbl[">10 m"]["n_splits_with_geotagged_hazard_val"], 111)
        self.assertEqual(by_lbl[">25 m"]["n_splits_with_geotagged_hazard_val"], 0)
        self.assertEqual(by_lbl[">25 m"]["n_unknown_splits"], 0)
        self.assertEqual(by_lbl[">25 m"]["hazard_gps_summary"]["val_c1_geotagged_max"], 0)
        self.assertEqual(by_lbl[">25 m"]["hazard_gps_summary"]["val_c3_geotagged_max"], 0)
        self.assertEqual(by_lbl[">25 m"]["hazard_gps_summary"]["val_c1_total_range"], [244, 244])
        self.assertEqual(by_lbl[">25 m"]["hazard_gps_summary"]["val_c3_total_range"], [255, 255])
        self.assertEqual(by_lbl[">25 m"]["hazard_gps_summary"]["train_c3_geotagged_range"], [2, 2])

        cov_real = compute_dev_coverage_tolerance_bounds(fl_sum, sd_sum)
        self.assertAlmostEqual(cov_real["floodnet"]["spatial_disjoint_kfold_upper_bound_m"], 8.474795818820686, places=6)
        self.assertEqual(cov_real["floodnet"]["spatial_3fold_attaining_ub_count"], 4)

        # 2. All-missing & 1-edge matrices in reachability and 3-way GPS envelope (never KeyError or false 0-reachable)
        for mode in ("all_missing", "one_edge_50m"):
            m = copy.deepcopy(fl_sum)
            m["gps_min_dist_m"] = [[None] * 25 for _ in range(25)]
            for g in m["groups"]:
                g["has_gps"] = False
            if mode == "one_edge_50m":
                m["gps_min_dist_m"][3][21] = 50.0
                m["gps_min_dist_m"][21][3] = 50.0
                m["groups"][3]["has_gps"] = True
                m["groups"][21]["has_gps"] = True
            rch_s = compute_floodnet_validation_reachability(m, thresholds_m=(None, 25.0))
            r25 = [r for r in rch_s["regimes"] if r["label"] == ">25 m"][0]
            self.assertEqual(
                r25["n_confirmed_splits"] + r25["n_known_violation_splits"] + r25["n_unknown_splits"],
                7873,
            )
            if mode == "all_missing":
                self.assertEqual(r25["status"], "unestimable")
                self.assertIsNone(r25["n_reachable_groups"])
                self.assertEqual(r25["never_in_val_groups"], [24])
            else:
                self.assertEqual(r25["status"], "partial_observation")
                self.assertEqual(r25["n_splits"], 5328)
                self.assertEqual(r25["n_unknown_splits"], 2545)

            env_s = compute_threeway_gps_error_envelope(m, error_radii_m=(1.0, 5.0), fixed_buffer_m=25.0)
            self.assertEqual(env_s["status"], "unestimable")
            self.assertIsNone(env_s["b20_m"])
            self.assertIsNone(env_s["b21_m"])
            json.dumps(env_s, allow_nan=False)

        # 3. Exact unrounded half-open endpoint test: b21_hi <= fixed_buffer < b20_lo
        env0 = compute_threeway_gps_error_envelope(fl_sum, error_radii_m=(0.0,), fixed_buffer_m=10.897358619249772)
        self.assertTrue(env0["envelopes"][0]["fixed_buffer_preserves_cliff"])
        env_at_b20 = compute_threeway_gps_error_envelope(fl_sum, error_radii_m=(0.0,), fixed_buffer_m=env0["b20_m"])
        self.assertFalse(env_at_b20["envelopes"][0]["fixed_buffer_preserves_cliff"])
        env_above_b20 = compute_threeway_gps_error_envelope(fl_sum, error_radii_m=(0.0,), fixed_buffer_m=40.9647249)
        self.assertFalse(env_above_b20["envelopes"][0]["fixed_buffer_preserves_cliff"])

        # 4. Infeasible min_groups (3 * m_ca > D) & simulated MILP backend timeout propagation
        fl_imp = copy.deepcopy(fl_sum)
        fl_imp["min_groups"] = [6, 7, 7]  # 3*7 = 21 > 18 dev groups
        sd_imp = copy.deepcopy(sd_sum)
        sd_imp["min_groups"] = [10, 11, 8]  # 3*11 = 33 > 31 dev groups
        cov_imp = compute_dev_coverage_tolerance_bounds(fl_imp, sd_imp)
        self.assertEqual(cov_imp["status"], "infeasible")
        self.assertEqual(cov_imp["floodnet"]["threefold_status"], "infeasible")
        self.assertIsNone(cov_imp["floodnet"]["min_3fold_tol_pp"])
        self.assertEqual(cov_imp["seadronessee"]["threefold_status"], "infeasible")
        self.assertIsNone(cov_imp["seadronessee"]["min_3fold_tol_pp"])

        def _fake_timeout_milp(*args, **kwargs):
            return SimpleNamespace(status=1, x=None, fun=None, message="Simulated time limit")

        cov_to = compute_dev_coverage_tolerance_bounds(fl_sum, sd_sum, milp_solver_fn=_fake_timeout_milp)
        self.assertEqual(cov_to["status"], "timeout")
        self.assertEqual(cov_to["seadronessee"]["threefold_status"], "timeout")
        self.assertIsNone(cov_to["seadronessee"]["min_3fold_tol_pp"])

    def test_30_validation_lr_screening_and_shared389_contrasts(self):
        """Verify Supplementary Table S3D (6-model first-seed LR stability) and Table S3E (389-frame matched contrast)."""
        from examples.reproduce_evaluation_stats import (
            recompute_seadronessee_shared389_contrast,
            recompute_validation_lr_screening,
        )
        data_dir = REPO_ROOT / "data_metadata"
        lr6 = recompute_validation_lr_screening(data_dir)
        self.assertEqual(len(lr6), 6)
        self.assertEqual((lr6["DeepLabV3_R50"]["flip_ordered"], lr6["DeepLabV3_R50"]["loco_flips"], lr6["DeepLabV3_R50"]["flips_without_G25"]), (31, 0, 31))
        self.assertAlmostEqual(lr6["DeepLabV3_R50"]["advantage"], 0.010250, places=5)
        self.assertEqual((lr6["UNet_R34"]["flip_ordered"], lr6["UNet_R34"]["loco_flips"], lr6["UNet_R34"]["flips_without_G25"]), (151, 0, 151))
        self.assertAlmostEqual(lr6["UNet_R34"]["advantage"], 0.006169, places=5)
        self.assertEqual((lr6["SegFormer_B1"]["flip_ordered"], lr6["SegFormer_B1"]["loco_flips"], lr6["SegFormer_B1"]["flips_without_G25"]), (31, 0, 31))
        self.assertAlmostEqual(lr6["SegFormer_B1"]["advantage"], 0.044548, places=5)
        self.assertEqual((lr6["FasterRCNN_R50_FPN"]["flip_ordered"], lr6["FasterRCNN_R50_FPN"]["loco_flips"], lr6["FasterRCNN_R50_FPN"]["flips_triples_complete"]), (6232, 0, 4))
        self.assertAlmostEqual(lr6["FasterRCNN_R50_FPN"]["advantage"], 0.011014, places=5)
        self.assertEqual((lr6["FCOS_R50_FPN"]["flip_ordered"], lr6["FCOS_R50_FPN"]["loco_flips"], lr6["FCOS_R50_FPN"]["flips_triples_complete"]), (19841, 2, 9))
        self.assertAlmostEqual(lr6["FCOS_R50_FPN"]["advantage"], 0.001572, places=5)
        self.assertEqual((lr6["DeformableDETR_R50"]["flip_ordered"], lr6["DeformableDETR_R50"]["loco_flips"], lr6["DeformableDETR_R50"]["flips_triples_complete"]), (2395, 0, 1))
        self.assertAlmostEqual(lr6["DeformableDETR_R50"]["advantage"], 0.027259, places=5)

        sh = recompute_seadronessee_shared389_contrast(data_dir)
        self.assertEqual(sh["n_shared_frames"], 389)
        self.assertEqual(sh["p0_train_frames_in_val_videos_total"], 1447)
        self.assertAlmostEqual(sh["p0_nearest_same_video_train_median_s"], 0.5005, places=4)
        self.assertEqual(sh["p0_nearest_same_video_train_le_1s_count"], 363)
        expected_sh = {
            "FasterRCNN_R50_FPN": (0.651725, 0.398035, 0.253690, [0.1383, 0.2862]),
            "FCOS_R50_FPN": (0.630153, 0.368965, 0.261188, [0.1428, 0.3031]),
            "DeformableDETR_R50": (0.462674, 0.305551, 0.157123, [0.0814, 0.1875]),
        }
        for mod, (p0_e, p1_e, d_e, ci_e) in expected_sh.items():
            rm = sh["models"][mod]
            self.assertAlmostEqual(rm["val_shared_P0"], p0_e, places=5)
            self.assertAlmostEqual(rm["val_shared_P1"], p1_e, places=5)
            self.assertAlmostEqual(rm["shared_gap_P0_minus_P1"], d_e, places=5)
            self.assertEqual(rm["loco_positive"], 6)
            self.assertEqual(rm["boot_nonpositive_mass"], 0.0)
            self.assertEqual(rm["bonferroni_sim_ci"], ci_e)

    def test_31_two_sample_support_sign_change_diagnostics(self):
        """Available-vs-shared sign reversal counts strict A*C < 0 only (same-sign negatives and zeros excluded) and reports incomparable mass."""
        from examples.reproduce_evaluation_stats import _two_sample_support_diagnostics

        # 2 val states x 2 test states, 1 seed, 2 classes:
        # (v0=[0.4, nan], t0=[0.6, 0.1]): avail = 0.4 - 0.35 = +0.05, shared = 0.4 - 0.6 = -0.20 -> REVERSAL (A*C < 0)
        # (v0=[0.4, nan], t1=[0.5, 0.9]): avail = 0.4 - 0.70 = -0.30, shared = 0.4 - 0.5 = -0.10 -> SAME SIGN NEG (NOT reversal!)
        # (v1=[nan, 0.5], t0=[0.6, 0.1]): avail = 0.5 - 0.35 = +0.15, shared = 0.5 - 0.1 = +0.40 -> SAME SIGN POS (NOT reversal!)
        # (v1=[nan, 0.5], t1=[0.5, 0.9]): avail = 0.5 - 0.70 = -0.20, shared = 0.5 - 0.9 = -0.40 -> SAME SIGN NEG
        val_ap = np.array([[[0.4, np.nan]], [[np.nan, 0.5]]], dtype=np.float64)
        te_ap = np.array([[[0.6, 0.1]], [[0.5, 0.9]]], dtype=np.float64)
        vp = np.array([0.5, 0.5], dtype=np.float64)
        tp = np.array([0.5, 0.5], dtype=np.float64)
        diag = _two_sample_support_diagnostics(val_ap, te_ap, vp, tp, np.array([0, 0, 1, 1]), np.array([0, 1, 0, 1]))
        self.assertEqual(diag["exact_states"], 4)
        self.assertAlmostEqual(diag["exact_sign_change_prob"], 0.25, places=9)
        self.assertAlmostEqual(diag["exact_mismatch_prob"], 1.0, places=9)
        self.assertAlmostEqual(diag["exact_incomparable_prob"], 0.0, places=9)
        self.assertEqual(diag["mc_sign_change_count"], 1)

        # Empty shared class intersection must be counted cleanly without raising
        te_disjoint = np.array([[[np.nan, 0.2]]], dtype=np.float64)
        val_single = np.array([[[0.4, np.nan]]], dtype=np.float64)
        diag_inc = _two_sample_support_diagnostics(val_single, te_disjoint, np.array([1.0]), np.array([1.0]), np.array([0]), np.array([0]))
        self.assertAlmostEqual(diag_inc["exact_incomparable_prob"], 1.0, places=9)
        self.assertAlmostEqual(diag_inc["exact_sign_change_prob"], 0.0, places=9)

    def test_32_invalid_fixed_test_gate_across_all_spatial_audits(self):
        """All 7 illegal size-468 five-role candidate test sets must be rejected with invalid_fixed_test across every fixed-test audit."""
        import itertools
        from cageo_split.milp_solver import validate_fixed_test

        fl_sum = json.loads(FLOOD_JSON.read_text(encoding="utf-8"))
        sd_sum = json.loads(SEA_JSON.read_text(encoding="utf-8"))
        by_g = {int(g["group_number"]): g for g in fl_sum["groups"]}
        free20 = [gn for gn in sorted(by_g) if gn not in (2, 4, 21, 24, 25)]
        illegal_sets = []
        for comb in itertools.combinations(free20, 5):
            te_set = {2, 4} | set(comb)
            if sum(by_g[gn]["n_images"] for gn in te_set) != 468:
                continue
            cand = copy.deepcopy(fl_sum)
            for g in cand["groups"]:
                g["is_fixed_test"] = int(g["group_number"]) in te_set
            inst_c, te_c, _ = summary_to_instance(cand)
            ok_te, _ = validate_fixed_test(inst_c, te_c)
            if not ok_te:
                illegal_sets.append((sorted(te_set), cand))
        self.assertEqual(len(illegal_sets), 7)

        for _, bad_fl in illegal_sets:
            self.assertEqual(enumerate_floodnet_spatial_splits(bad_fl, thresholds_m=(None, 25.0))["status"], "invalid_fixed_test")
            self.assertEqual(compute_floodnet_validation_reachability(bad_fl, thresholds_m=(None, 25.0))["status"], "invalid_fixed_test")
            self.assertEqual(compute_dev_coverage_tolerance_bounds(bad_fl, sd_sum)["status"], "invalid_fixed_test")
            self.assertEqual(compute_single_group_holdout_counterfactuals(bad_fl)["status"], "invalid_fixed_test")
            self.assertEqual(compute_floodnet_design_counterfactuals(bad_fl)["status"], "invalid_fixed_test")

        # Also verify illegal SeaDronesSee fixed test is rejected by compute_dev_coverage_tolerance_bounds
        bad_sd = copy.deepcopy(sd_sum)
        for g in bad_sd["groups"]:
            g["is_fixed_test"] = (int(g["group_number"]) == 1)
        res_bad_sd = compute_dev_coverage_tolerance_bounds(fl_sum, bad_sd)
        self.assertEqual(res_bad_sd["status"], "invalid_fixed_test")
        self.assertEqual(res_bad_sd["dataset"], "seadronessee_summary")

    def test_33_floodnet_overlapping_gt25m_c0_726_lower_bound(self):
        """Verify hand-checkable Background (C0) 726-image lower bound and exact 3-subset >25 m cover on FloodNet."""
        fl_sum = json.loads(FLOOD_JSON.read_text(encoding="utf-8"))
        sd_sum = json.loads(SEA_JSON.read_text(encoding="utf-8"))
        cov = compute_dev_coverage_tolerance_bounds(fl_sum, sd_sum)
        fn = cov["floodnet"]
        self.assertEqual(fn["min_overlap_gt25m_val_images"], 726)
        self.assertAlmostEqual(fn["min_overlap_gt25m_tol_pp"], 780.0 / 71.0, places=6)
        self.assertEqual(fn["overlap_gt25m_cap725_g24_subsets"], 0)
        self.assertEqual(fn["overlap_gt25m_cap726_g24_subsets"], 1)
        lb = fn["overlap_gt25m_c0_lower_bound"]
        self.assertEqual(lb["forced_val_groups"], [6, 22])
        self.assertEqual(lb["g24_plus_forced_images"], 651)
        self.assertEqual(lb["g24_plus_forced_c0_images"], 28)
        self.assertEqual(lb["smallest_extra_c0_group"], 17)
        self.assertEqual(lb["smallest_extra_c0_images"], 74)
        self.assertEqual(lb["extra_min_group_images"], 1)
        self.assertEqual(lb["analytic_min_images"], 726)
        wit = fn["overlap_gt25m_3subset_witness"]
        self.assertEqual(len(wit), 3)
        covered = set().union(*(set(w["groups"]) for w in wit))
        dev_all = {int(g["group_number"]) for g in fl_sum["groups"] if not g["is_fixed_test"]}
        self.assertEqual(covered, dev_all)
        self.assertEqual(max(w["n_images"] for w in wit), 726)
        self.assertTrue(all(w["min_tr_eval_sep_m"] > 25.0 for w in wit))

    def test_34_fully_observed_forced_val_zero_aux_q_and_order_dependence(self):
        """Fully observed 15-group instance with forced-val groups yields Q=0; reversed SeaDronesSee order preserves (D_I, D_G)."""
        M15 = 15
        d15 = [
            [0.0 if i == j else (10.0 if ((i in (0, 1, 2) and j == 14) or (j in (0, 1, 2) and i == 14)) else 30.0) for j in range(M15)]
            for i in range(M15)
        ]
        inst15 = {
            "M": M15, "N": 1500, "C": 1, "sizes": [100] * M15, "class_presence": [[1]] * M15,
            "ratio_nums": (3, 1, 1), "ratio_den": 5, "tol_num": 3, "tol_den": 100, "min_groups": (1, 1, 1),
        }
        r15 = solve_integerized_3stage_milp(inst15, [0] * 12 + [1] * 3, dist_mat=d15, min_sep_m=25.0)
        self.assertEqual(r15["status"], "optimal")
        self.assertTrue(r15["verified"])
        self.assertEqual(r15["n_aux_obs_vars"], 0)
        self.assertEqual(r15["n_stage12_cols"], 14)
        self.assertEqual(r15["n_stage3_cols"], 12)

        # Reversed SeaDronesSee group ordering gives same Stage 1+2 objective (3.475, 1.175) with distinct Stage-3 tie-break
        sd_sum = json.loads(SEA_JSON.read_text(encoding="utf-8"))
        inst_f, te_f, _ = summary_to_instance(sd_sum)
        r_fwd = solve_integerized_3stage_milp(inst_f, te_f)
        perm = list(range(inst_f["M"] - 1, -1, -1))
        inst_r = copy.deepcopy(inst_f)
        inst_r["sizes"] = inst_f["sizes"][perm]
        inst_r["class_presence"] = inst_f["class_presence"][perm]
        r_rev = solve_integerized_3stage_milp(inst_r, te_f[perm])
        self.assertEqual((r_fwd["d_img_dev"], r_fwd["d_grp_dev"]), (r_rev["d_img_dev"], r_rev["d_grp_dev"]))
        self.assertEqual((r_fwd["d_img_dev"], r_fwd["d_grp_dev"]), (3.475, 1.175))


if __name__ == "__main__":
    unittest.main()
