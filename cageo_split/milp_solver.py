"""Exact integer-fraction and spatial-constrained three-stage lexicographic MILP.

Single authoritative solver shared by the manuscript evaluation pipeline and
standalone release package accompanying:
    "Spatial Separation and Rare-Class Coverage in Grouped Validation
     of Aerial Flood Maps"

Key guarantees and engineering guards:
  - Exact rational Fraction arithmetic (no silent denominator truncation or float drift).
  - Strict input/type validation rejecting non-binary masks, string booleans, non-integer
    counts, out-of-range class indices, and malformed or missing distance matrices.
  - Explicit separation between disabled spatial constraints (``min_sep_m=None``),
    active zero-distance separation (``min_sep_m=0.0`` enforcing ``d > 0``), and
    unobserved distance entries (``None``/``NaN``).
  - Explicit solver coefficient guard and HiGHS status-message disambiguation so
    solver ``Model error`` or ``timeout`` never masquerades as certified ``infeasible``.
  - Pure feasibility probe for critical-distance binary search with full status propagation.
"""
from __future__ import annotations

import math
import time
import warnings
from collections import deque
from fractions import Fraction
from typing import Any, Dict, List, Optional, Sequence, Tuple, Union

import numpy as np
from scipy import sparse
from scipy.optimize import Bounds, LinearConstraint, milp

MAX_SAFE_INT = (1 << 53) - 1  # IEEE-754 float64 exact integer ceiling
# HiGHS rejects models with very large matrix coefficients (~1e15) with Status 2: Model error.
# Keep a conservative exact-integer ceiling well below both HiGHS model limits and 2^53 - 1.
MAX_SOLVER_SAFE_COEFF = 10**12


def _is_strict_int(val: Any) -> bool:
    if isinstance(val, bool):
        return False
    if isinstance(val, (int, np.integer)):
        return True
    return False


def _parse_strict_int(val: Any, name: str) -> int:
    if not _is_strict_int(val):
        raise ValueError(f"{name}_must_be_strict_integer:got_{type(val).__name__}({val!r})")
    return int(val)


def to_exact_fraction(val: Union[int, float, str, Fraction]) -> Fraction:
    """Convert numeric input to an exact Fraction without silent denominator truncation."""
    if isinstance(val, bool):
        raise TypeError("Boolean is not a valid rational input")
    if isinstance(val, Fraction):
        return val
    if isinstance(val, (int, np.integer)):
        return Fraction(int(val), 1)
    if isinstance(val, (float, np.floating)):
        if not math.isfinite(float(val)):
            raise ValueError(f"Non-finite rational value: {val}")
        return Fraction(str(float(val)))
    if isinstance(val, str):
        s = val.strip()
        if not s:
            raise ValueError("Empty rational string")
        return Fraction(s)
    raise TypeError(f"Unsupported rational input type: {type(val)}")


def parse_exact_ratios(
    inst: Dict[str, Any],
) -> Tuple[Tuple[Fraction, Fraction, Fraction], Fraction, int]:
    """Extract exact Fraction ratios (r_tr, r_ca, r_te), tolerance, and common denominator L."""
    if "ratio_nums" in inst and "ratio_den" in inst:
        den = _parse_strict_int(inst["ratio_den"], "ratio_den")
        if den <= 0:
            raise ValueError("ratio_den must be a positive integer")
        raw_nums = inst["ratio_nums"]
        if len(raw_nums) != 3:
            raise ValueError("ratio_nums must have length 3")
        nums = [_parse_strict_int(x, f"ratio_nums[{i}]") for i, x in enumerate(raw_nums)]
        r_tr, r_ca, r_te = (Fraction(nums[0], den), Fraction(nums[1], den), Fraction(nums[2], den))
    else:
        raw = inst.get("ratios")
        if raw is None or len(raw) != 3:
            raise ValueError("Instance must specify 3 ratios")
        r_tr, r_ca, r_te = (to_exact_fraction(raw[0]), to_exact_fraction(raw[1]), to_exact_fraction(raw[2]))

    if "tol_num" in inst and "tol_den" in inst:
        tden = _parse_strict_int(inst["tol_den"], "tol_den")
        if tden <= 0:
            raise ValueError("tol_den must be a positive integer")
        tnum = _parse_strict_int(inst["tol_num"], "tol_num")
        tol = Fraction(tnum, tden)
    else:
        tol = to_exact_fraction(inst.get("tol", 0))

    if r_tr <= 0 or r_ca <= 0 or r_te <= 0 or (r_tr + r_ca + r_te) != 1:
        raise ValueError(f"Ratios must be strictly positive and sum to 1; got {(r_tr, r_ca, r_te)}")
    if tol < 0:
        raise ValueError(f"Tolerance must be non-negative; got {tol}")

    L = math.lcm(r_tr.denominator, math.lcm(r_ca.denominator, r_te.denominator))
    return (r_tr, r_ca, r_te), tol, L


def exact_int_bounds(r: Fraction, tol: Fraction, N: int) -> Tuple[int, int]:
    """Compute exact integer bounds [ceil((r - tol)*N), floor((r + tol)*N)] via Fraction arithmetic."""
    lo_f = (r - tol) * N
    hi_f = (r + tol) * N
    lo = math.ceil(lo_f)
    hi = math.floor(hi_f)
    return max(0, lo), min(N, hi)


def _check_binary_vector(vec: Any, expected_len: int, name: str) -> Tuple[Optional[np.ndarray], List[str]]:
    if vec is None or isinstance(vec, (str, bytes, dict)):
        return None, [f"{name}_invalid_container"]
    try:
        seq = list(vec) if not isinstance(vec, np.ndarray) else vec
    except Exception:
        return None, [f"{name}_not_iterable"]
    if isinstance(seq, np.ndarray):
        if seq.ndim != 1 or seq.shape[0] != expected_len:
            return None, [f"{name}_invalid_shape:{seq.shape}_expected:({expected_len},)"]
        if seq.dtype.kind in ("U", "S", "O"):
            items = seq.tolist()
        elif seq.dtype == np.bool_:
            return seq.astype(np.int64), []
        elif np.issubdtype(seq.dtype, np.integer):
            if not np.all((seq == 0) | (seq == 1)):
                bad_vals = sorted({int(x) for x in seq if x not in (0, 1)})[:5]
                return None, [f"{name}_non_binary_values:{bad_vals}"]
            return seq.astype(np.int64), []
        elif np.issubdtype(seq.dtype, np.floating):
            if not np.all(np.isfinite(seq)) or not np.all((seq == 0.0) | (seq == 1.0)):
                return None, [f"{name}_non_binary_float_values"]
            return seq.astype(np.int64), []
        else:
            return None, [f"{name}_unsupported_dtype:{seq.dtype}"]
    else:
        if len(seq) != expected_len:
            return None, [f"{name}_invalid_length:{len(seq)}_expected:{expected_len}"]
        items = seq

    out = np.empty(expected_len, dtype=np.int64)
    for i, x in enumerate(items):
        if isinstance(x, (str, bytes)) or x is None:
            return None, [f"{name}_non_numeric_element_at_{i}:{x!r}"]
        if isinstance(x, bool):
            out[i] = 1 if x else 0
        elif isinstance(x, (int, np.integer)):
            if int(x) not in (0, 1):
                return None, [f"{name}_non_binary_value_at_{i}:{int(x)}"]
            out[i] = int(x)
        elif isinstance(x, (float, np.floating)):
            xf = float(x)
            if not math.isfinite(xf) or xf not in (0.0, 1.0):
                return None, [f"{name}_non_binary_float_at_{i}:{xf}"]
            out[i] = int(xf)
        else:
            return None, [f"{name}_unsupported_element_at_{i}:{type(x).__name__}"]
    return out, []


def _parse_strict_int_1d(vec: Any, expected_len: int, name: str) -> Tuple[Optional[np.ndarray], List[str]]:
    if vec is None or isinstance(vec, (str, bytes, dict)):
        return None, [f"{name}_invalid_container"]
    if isinstance(vec, np.ndarray):
        if vec.ndim != 1 or vec.shape[0] != expected_len:
            return None, [f"{name}_invalid_shape:{vec.shape}"]
        if vec.dtype == np.bool_ or not np.issubdtype(vec.dtype, np.integer):
            return None, [f"{name}_must_be_strict_integers:dtype={vec.dtype}"]
        if vec.size > 0:
            if np.issubdtype(vec.dtype, np.signedinteger) and np.any(vec < 0):
                return None, [f"{name}_must_be_nonnegative"]
            if int(vec.max()) > MAX_SAFE_INT:
                return None, [f"{name}_exceeds_safe_int:{int(vec.max())}"]
        return vec.astype(np.int64), []
    try:
        items = list(vec)
    except Exception:
        return None, [f"{name}_not_iterable"]
    if len(items) != expected_len:
        return None, [f"{name}_invalid_length:{len(items)}_expected:{expected_len}"]
    out = np.empty(expected_len, dtype=np.int64)
    for i, x in enumerate(items):
        if not _is_strict_int(x) or int(x) < 0:
            return None, [f"{name}_invalid_integer_at_{i}:{x!r}"]
        xi = int(x)
        if xi > MAX_SAFE_INT:
            return None, [f"{name}_exceeds_safe_int_at_{i}:{xi}"]
        out[i] = xi
    return out, []


def _parse_strict_int_2d(mat: Any, rows: int, cols: int, name: str) -> Tuple[Optional[np.ndarray], List[str]]:
    if mat is None or isinstance(mat, (str, bytes, dict)):
        return None, [f"{name}_invalid_container"]
    if isinstance(mat, np.ndarray):
        if mat.ndim != 2 or mat.shape != (rows, cols):
            return None, [f"{name}_invalid_shape:{mat.shape}_expected:({rows},{cols})"]
        if mat.dtype == np.bool_ or not np.issubdtype(mat.dtype, np.integer):
            return None, [f"{name}_must_be_strict_integers:dtype={mat.dtype}"]
        if mat.size > 0:
            if np.issubdtype(mat.dtype, np.signedinteger) and np.any(mat < 0):
                return None, [f"{name}_must_be_nonnegative"]
            if int(mat.max()) > MAX_SAFE_INT:
                return None, [f"{name}_exceeds_safe_int:{int(mat.max())}"]
        return mat.astype(np.int64), []
    try:
        row_list = list(mat)
    except Exception:
        return None, [f"{name}_not_iterable"]
    if len(row_list) != rows:
        return None, [f"{name}_invalid_rows:{len(row_list)}_expected:{rows}"]
    out = np.empty((rows, cols), dtype=np.int64)
    for r_i, row in enumerate(row_list):
        if isinstance(row, (str, bytes, dict)):
            return None, [f"{name}_invalid_row_{r_i}"]
        try:
            c_list = list(row)
        except Exception:
            return None, [f"{name}_row_{r_i}_not_iterable"]
        if len(c_list) != cols:
            return None, [f"{name}_row_{r_i}_len_{len(c_list)}_expected_{cols}"]
        for c_i, x in enumerate(c_list):
            if not _is_strict_int(x) or int(x) < 0:
                return None, [f"{name}_invalid_integer_at_({r_i},{c_i}):{x!r}"]
            xi = int(x)
            if xi > MAX_SAFE_INT:
                return None, [f"{name}_exceeds_safe_int_at_({r_i},{c_i}):{xi}"]
            out[r_i, c_i] = xi
    return out, []


def _validate_class_index_seq(seq: Any, C: int, name: str) -> Tuple[Tuple[int, ...], List[str]]:
    if seq is None or isinstance(seq, (str, bytes, dict)):
        return (), [f"{name}_invalid_container"]
    if isinstance(seq, np.ndarray) and seq.ndim == 0:
        return (), [f"{name}_scalar_array_not_iterable"]
    try:
        items = list(seq)
    except Exception:
        return (), [f"{name}_not_iterable"]
    out: List[int] = []
    for i, x in enumerate(items):
        if not _is_strict_int(x):
            return (), [f"{name}_non_integer_at_{i}:{x!r}"]
        ci = int(x)
        if ci < 0 or ci >= C:
            return (), [f"{name}_out_of_range_at_{i}:{ci}_not_in_[0,{C - 1}]"]
        out.append(ci)
    return tuple(sorted(set(out))), []


def _validate_dist_matrix(
    dist_mat: Optional[Sequence[Sequence[Optional[float]]]],
    M: int,
    min_sep_m: Optional[float],
) -> Tuple[Optional[np.ndarray], Dict[str, Any], List[str]]:
    """Validate optional spatial distance matrix and min_sep_m switch strictly."""
    if min_sep_m is not None:
        if isinstance(min_sep_m, bool) or not isinstance(min_sep_m, (int, float, np.integer, np.floating)):
            return None, {}, [f"invalid_min_sep_m_type:{type(min_sep_m).__name__}"]
        ms_f = float(min_sep_m)
        if not math.isfinite(ms_f) or ms_f < 0.0:
            return None, {}, [f"invalid_min_sep_m_value:{min_sep_m}"]
        if dist_mat is None:
            return None, {}, ["min_sep_m_set_without_dist_mat"]

    if dist_mat is None:
        return None, {"observed_pairs": 0, "total_pairs": M * (M - 1) // 2, "coverage_ratio": 0.0}, []

    if isinstance(dist_mat, (str, bytes, dict)) or not hasattr(dist_mat, "__len__"):
        return None, {}, ["dist_mat_invalid_container"]
    if len(dist_mat) != M:
        return None, {}, [f"dist_mat_invalid_rows:{len(dist_mat)}_expected:{M}"]

    mat = np.full((M, M), np.nan, dtype=np.float64)
    for i in range(M):
        row = dist_mat[i]
        if isinstance(row, (str, bytes, dict)) or not hasattr(row, "__len__") or len(row) != M:
            return None, {}, [f"dist_mat_row_{i}_invalid_length"]
        for j in range(M):
            v = row[j]
            if v is None:
                continue
            if isinstance(v, bool) or not isinstance(v, (int, float, np.integer, np.floating)):
                return None, {}, [f"dist_mat_invalid_type_at_({i},{j}):{v!r}"]
            vf = float(v)
            if math.isnan(vf):
                continue
            if not math.isfinite(vf) or vf < 0.0:
                return None, {}, [f"dist_mat_invalid_value_at_({i},{j}):{vf}"]
            mat[i, j] = vf

    obs_pairs = 0
    for i in range(M):
        if math.isfinite(mat[i, i]) and mat[i, i] > 1e-9:
            return None, {}, [f"dist_mat_nonzero_diagonal_at_{i}:{mat[i, i]}"]
        for j in range(i + 1, M):
            a_fin = math.isfinite(mat[i, j])
            b_fin = math.isfinite(mat[j, i])
            if a_fin != b_fin:
                return None, {}, [f"dist_mat_asymmetric_missingness_at_({i},{j})"]
            if a_fin:
                if abs(mat[i, j] - mat[j, i]) > 1e-9:
                    return None, {}, [f"dist_mat_asymmetric_value_at_({i},{j}):{mat[i, j]}_vs_{mat[j, i]}"]
                obs_pairs += 1

    tot_pairs = M * (M - 1) // 2
    cov = {
        "observed_pairs": obs_pairs,
        "total_pairs": tot_pairs,
        "coverage_ratio": round(obs_pairs / tot_pairs, 6) if tot_pairs > 0 else 0.0,
    }
    return mat, cov, []


def _validate_instance_schema(inst: Dict[str, Any]) -> Tuple[Optional[Dict[str, Any]], List[str]]:
    if not isinstance(inst, dict):
        return None, ["instance_must_be_dict"]
    try:
        M = _parse_strict_int(inst["M"], "M")
        C = _parse_strict_int(inst["C"], "C")
    except Exception as exc:
        return None, [f"missing_or_invalid_M_or_C:{exc}"]
    if M <= 0 or C < 0:
        return None, [f"invalid_dimensions:M={M},C={C}"]

    if "sizes" not in inst:
        return None, ["missing_sizes"]
    sizes, s_err = _parse_strict_int_1d(inst["sizes"], M, "sizes")
    if s_err or sizes is None:
        return None, s_err
    N = int(sizes.sum())
    if "N" in inst:
        try:
            N_decl = _parse_strict_int(inst["N"], "N")
        except Exception as exc:
            return None, [f"invalid_N:{exc}"]
        if N_decl != N:
            return None, [f"N_mismatch:declared={N_decl}_sum={N}"]
    if N <= 0:
        return None, ["total_images_must_be_positive"]

    if "class_presence" not in inst:
        return None, ["missing_class_presence"]
    cp, cp_err = _parse_strict_int_2d(inst["class_presence"], M, C, "class_presence")
    if cp_err or cp is None:
        return None, cp_err
    if C > 0 and np.any(cp > sizes[:, None]):
        return None, ["class_presence_exceeds_group_size"]

    min_groups = inst.get("min_groups")
    if isinstance(min_groups, np.ndarray):
        if min_groups.ndim != 1 or min_groups.shape[0] != 3:
            return None, ["min_groups_must_be_1d_length_3"]
    elif not isinstance(min_groups, (list, tuple)) or len(min_groups) != 3:
        return None, ["min_groups_must_have_length_3"]
    try:
        m_tr = _parse_strict_int(min_groups[0], "min_groups[0]")
        m_ca = _parse_strict_int(min_groups[1], "min_groups[1]")
        m_te = _parse_strict_int(min_groups[2], "min_groups[2]")
    except Exception as exc:
        return None, [f"invalid_min_groups:{exc}"]
    if m_tr < 0 or m_ca < 0 or m_te < 0:
        return None, ["min_groups_must_be_nonnegative"]

    try:
        ratios, tol, L = parse_exact_ratios(inst)
    except Exception as exc:
        return None, [f"invalid_ratios_or_tol:{exc}"]

    return {
        "M": M,
        "N": N,
        "C": C,
        "sizes": sizes,
        "class_presence": cp,
        "ratios": ratios,
        "tol": tol,
        "L": L,
        "min_groups": (m_tr, m_ca, m_te),
    }, []


def _spatial_components_from_mat(
    M: int,
    mat: Optional[np.ndarray],
    min_sep_m: Optional[float],
) -> List[List[int]]:
    """Connected components of groups linked whenever finite d(g, h) <= min_sep_m.

    Note: ``min_sep_m=None`` disables spatial coupling, whereas ``min_sep_m=0.0``
    activates strict ``d > 0.0`` coupling (merging coinciding points with ``d == 0.0``).
    """
    if mat is None or min_sep_m is None:
        return [[i] for i in range(M)]
    adj: List[List[int]] = [[] for _ in range(M)]
    for i in range(M):
        for j in range(i + 1, M):
            d = mat[i, j]
            if math.isfinite(d) and d <= min_sep_m:
                adj[i].append(j)
                adj[j].append(i)
    vis = [False] * M
    comps: List[List[int]] = []
    for i in range(M):
        if vis[i]:
            continue
        q = deque([i])
        vis[i] = True
        comp = []
        while q:
            u = q.popleft()
            comp.append(u)
            for v in adj[u]:
                if not vis[v]:
                    vis[v] = True
                    q.append(v)
        comps.append(sorted(comp))
    return comps


def validate_fixed_test(
    inst: Dict[str, Any],
    te_mask: Any,
    relax_val_t1_classes: Sequence[int] = (),
) -> Tuple[bool, List[str]]:
    """Validate instance schema and fixed held-out test groups before optimization."""
    parsed, schema_err = _validate_instance_schema(inst)
    if schema_err or parsed is None:
        return False, schema_err

    M, N, C = parsed["M"], parsed["N"], parsed["C"]
    sizes, cp = parsed["sizes"], parsed["class_presence"]
    _, _, r_te = parsed["ratios"]
    tol = parsed["tol"]
    m_tr, m_ca, m_te = parsed["min_groups"]

    relax_cls, r_err = _validate_class_index_seq(relax_val_t1_classes, C, "relax_val_t1_classes")
    if r_err:
        return False, r_err

    te_arr, mask_err = _check_binary_vector(te_mask, M, "te_mask")
    if mask_err or te_arr is None:
        return False, mask_err

    reasons: List[str] = []
    n_te = int(np.sum(sizes[te_arr == 1]))
    g_te = int(np.sum(te_arr))
    te_lo, te_hi = exact_int_bounds(r_te, tol, N)
    if not (te_lo <= n_te <= te_hi):
        reasons.append(f"test_image_count_out_of_bounds:{n_te}_not_in_[{te_lo},{te_hi}]")
    if g_te < m_te:
        reasons.append(f"test_group_count_below_min:{g_te}<{m_te}")
    if M - g_te < m_tr + m_ca:
        reasons.append(f"insufficient_dev_groups:{M - g_te}<{m_tr + m_ca}")

    relax_set = set(relax_cls)
    for c in range(C):
        a = (cp[:, c] > 0).astype(np.int64)
        q = cp[:, c]
        Hc, Nc = int(a.sum()), int(q.sum())
        if Hc >= 3:
            if int(np.sum(a[te_arr == 1])) < 1:
                reasons.append(f"class_{c}_tier1_missing_in_test")
            req_dev = 1 if c in relax_set else 2
            if int(np.sum(a[te_arr == 0])) < req_dev:
                reasons.append(f"class_{c}_tier1_insufficient_in_dev")
        if Hc >= 6 and Nc >= 90:
            if int(np.sum(a[te_arr == 1])) < 2:
                reasons.append(f"class_{c}_tier2_test_groups_below_2")
            if int(np.sum(q[te_arr == 1])) < 30:
                reasons.append(f"class_{c}_tier2_test_images_below_30")
            if int(np.sum(a[te_arr == 0])) < 3:
                reasons.append(f"class_{c}_tier2_dev_groups_below_3")
    return len(reasons) == 0, reasons


def verify_full_3way_split(
    inst: Dict[str, Any],
    te_mask: Any,
    dev_ca_mask: Any,
    dist_mat: Optional[Sequence[Sequence[Optional[float]]]] = None,
    min_sep_m: Optional[float] = None,
    require_train_classes: Sequence[int] = (),
    relax_val_t1_classes: Sequence[int] = (),
) -> Dict[str, Any]:
    """Independent full three-way verifier checking partition conservation, ratios, classes,
    spatial separation, and exact Fraction-computed (D_I, D_G) objectives."""
    parsed, schema_err = _validate_instance_schema(inst)
    if schema_err or parsed is None:
        return {"feasible": False, "reasons": schema_err}

    M, N, C = parsed["M"], parsed["N"], parsed["C"]
    sizes, cp = parsed["sizes"], parsed["class_presence"]
    r_tr, r_ca, r_te = parsed["ratios"]
    tol, L = parsed["tol"], parsed["L"]
    m_tr, m_ca, m_te = parsed["min_groups"]

    req_cls, e_req = _validate_class_index_seq(require_train_classes, C, "require_train_classes")
    rel_cls, e_rel = _validate_class_index_seq(relax_val_t1_classes, C, "relax_val_t1_classes")
    if e_req or e_rel:
        return {"feasible": False, "reasons": e_req + e_rel}

    mat, cov, d_err = _validate_dist_matrix(dist_mat, M, min_sep_m)
    if d_err:
        return {"feasible": False, "reasons": d_err}

    te_arr, e1 = _check_binary_vector(te_mask, M, "te_mask")
    if e1 or te_arr is None:
        return {"feasible": False, "reasons": e1}
    dev_idx = np.where(te_arr == 0)[0]
    dev_ca_arr, e2 = _check_binary_vector(dev_ca_mask, len(dev_idx), "dev_ca_mask")
    if e2 or dev_ca_arr is None:
        return {"feasible": False, "reasons": e2}

    ca_arr = np.zeros(M, dtype=np.int64)
    ca_arr[dev_idx] = dev_ca_arr
    tr_arr = 1 - te_arr - ca_arr

    if not (
        np.all((tr_arr == 0) | (tr_arr == 1))
        and np.all(tr_arr + ca_arr + te_arr == 1)
        and int(sizes[tr_arr == 1].sum() + sizes[ca_arr == 1].sum() + sizes[te_arr == 1].sum()) == N
    ):
        return {"feasible": False, "reasons": ["partition_conservation_failed"]}

    ok_ratio = True
    ok_min_grp = True
    ok_class = True
    ok_spatial = True
    reasons: List[str] = []

    for sp_name, mk, rs, ms in [
        ("train", tr_arr, r_tr, m_tr),
        ("val", ca_arr, r_ca, m_ca),
        ("test", te_arr, r_te, m_te),
    ]:
        n_s = int(np.sum(sizes[mk == 1]))
        g_s = int(np.sum(mk))
        lo, hi = exact_int_bounds(rs, tol, N)
        if not (lo <= n_s <= hi):
            ok_ratio = False
            reasons.append(f"{sp_name}_images_{n_s}_not_in_[{lo},{hi}]")
        if g_s < ms:
            ok_min_grp = False
            reasons.append(f"{sp_name}_groups_{g_s}_lt_{ms}")

    relax_set = set(rel_cls)
    req_tr_set = set(req_cls)
    for c in range(C):
        a = (cp[:, c] > 0).astype(np.int64)
        q = cp[:, c]
        Hc, Nc = int(a.sum()), int(q.sum())
        if Hc >= 3:
            if int(np.sum(a[tr_arr == 1])) < 1 or int(np.sum(a[te_arr == 1])) < 1:
                ok_class = False
                reasons.append(f"class_{c}_tier1_tr_or_te_missing")
            if c not in relax_set and int(np.sum(a[ca_arr == 1])) < 1:
                ok_class = False
                reasons.append(f"class_{c}_tier1_val_missing")
        if Hc >= 6 and Nc >= 90:
            for mk_nm, mk in (("val", ca_arr), ("test", te_arr)):
                if int(np.sum(a[mk == 1])) < 2 or int(np.sum(q[mk == 1])) < 30:
                    ok_class = False
                    reasons.append(f"class_{c}_tier2_{mk_nm}_failed")
        if c in req_tr_set and int(np.sum(a[tr_arr == 1])) < 1:
            ok_class = False
            reasons.append(f"class_{c}_required_in_train_missing")

    actual_min_sep = math.inf
    n_obs_tr_va = 0
    n_obs_tr_te = 0
    n_obs_va_te = 0
    if mat is not None:
        tr_ids = np.where(tr_arr == 1)[0]
        va_ids = np.where(ca_arr == 1)[0]
        te_ids = np.where(te_arr == 1)[0]
        if tr_ids.size > 0 and va_ids.size > 0:
            sub_tv = mat[np.ix_(tr_ids, va_ids)]
            fin_tv = sub_tv[np.isfinite(sub_tv)]
            n_obs_tr_va = int(fin_tv.size)
            if n_obs_tr_va > 0:
                actual_min_sep = min(actual_min_sep, float(np.min(fin_tv)))
        if tr_ids.size > 0 and te_ids.size > 0:
            sub_tt = mat[np.ix_(tr_ids, te_ids)]
            fin_tt = sub_tt[np.isfinite(sub_tt)]
            n_obs_tr_te = int(fin_tt.size)
            if n_obs_tr_te > 0:
                actual_min_sep = min(actual_min_sep, float(np.min(fin_tt)))
        if va_ids.size > 0 and te_ids.size > 0:
            sub_vt = mat[np.ix_(va_ids, te_ids)]
            n_obs_va_te = int(np.sum(np.isfinite(sub_vt)))
        n_obs_tr_ev = n_obs_tr_va + n_obs_tr_te
        if min_sep_m is not None:
            if n_obs_tr_ev == 0:
                ok_spatial = False
                reasons.append("no_observed_cross_split_pairs")
            elif actual_min_sep <= float(min_sep_m):
                ok_spatial = False
                reasons.append(f"spatial_sep_{actual_min_sep:.6f}_le_{min_sep_m}")
    else:
        n_obs_tr_ev = 0

    n_tr, n_ca = int(np.sum(sizes[tr_arr == 1])), int(np.sum(sizes[ca_arr == 1]))
    g_tr, g_ca = int(np.sum(tr_arr)), int(np.sum(ca_arr))
    rtr_num = int(r_tr * L)
    rca_num = int(r_ca * L)
    di_int = abs(L * n_tr - rtr_num * N) + abs(L * n_ca - rca_num * N)
    dg_int = abs(L * g_tr - rtr_num * M) + abs(L * g_ca - rca_num * M)
    di_frac = Fraction(di_int, L)
    dg_frac = Fraction(dg_int, L)

    return {
        "feasible": bool(ok_ratio and ok_min_grp and ok_class and ok_spatial),
        "ok_ratio": bool(ok_ratio),
        "ok_min_grp": bool(ok_min_grp),
        "ok_class": bool(ok_class),
        "ok_spatial": bool(ok_spatial),
        "reasons": reasons,
        "L": int(L),
        "d_img_int": int(di_int),
        "d_grp_int": int(dg_int),
        "d_img_frac": di_frac,
        "d_grp_frac": dg_frac,
        "d_img_dev": float(di_frac),
        "d_grp_dev": float(dg_frac),
        "min_sep_m": None if math.isinf(actual_min_sep) else actual_min_sep,
        "n_observed_cross_split_pairs": int(n_obs_tr_ev),
        "n_obs_tr_va": int(n_obs_tr_va),
        "n_obs_tr_te": int(n_obs_tr_te),
        "n_obs_va_te": int(n_obs_va_te),
        "observed_pair_coverage": cov,
    }


def _map_highs_status(res: Any) -> Tuple[str, Dict[str, Any]]:
    """Disambiguate SciPy/HiGHS status codes using both status integer and message.

    In SciPy 1.15.3, ``res.status == 2`` covers BOTH certified infeasibility
    (HiGHS Status 8: model_status is Infeasible) AND ``HiGHS Status 2: Model error``
    (e.g., excessive constraint coefficients). Only genuine infeasibility maps to
    ``"infeasible"``; model errors map strictly to ``"numerical_error"``.
    """
    st = int(getattr(res, "status", -1))
    msg = str(getattr(res, "message", ""))
    meta = {"solver_status": st, "solver_message": msg}
    if st == 0:
        return "optimal", meta
    if st == 1:
        return "timeout", meta
    if st == 2:
        ml = msg.lower()
        if "infeasible" in ml and "model error" not in ml:
            return "infeasible", meta
        return "numerical_error", meta
    return "numerical_error", meta


def _exact_l1_indep_lb(L: int, a_val: int, b_val: int, lo_x: int, hi_x: int) -> int:
    """Exact solver-independent integer lower bound for min_{x in [lo_x, hi_x]} (|L*x - a| + |L*x - b|)."""
    cands = [lo_x, hi_x]
    for target in (a_val, b_val):
        q = target // L
        for x in (q, q + 1):
            if lo_x <= x <= hi_x:
                cands.append(x)
    return int(min(abs(L * x - a_val) + abs(L * x - b_val) for x in cands))


def _objective_closed(res: Any, actual_int_obj: int, indep_lb: int) -> Tuple[bool, Dict[str, Any]]:
    """Verify exact integer objective closure strictly against solver-independent lower bound.

    Because floating-point presolve/scaling inside a MIP backend can occasionally return
    a matching suboptimal objective and dual bound (e.g. when L*n_g ~ 1e7), closure is
    granted without a pure-binary strictly-better exclusion check ONLY when the verified
    exact integer objective attains the solver-independent analytical lower bound.
    """
    fun = getattr(res, "fun", None)
    dual = getattr(res, "mip_dual_bound", None)
    fun_f = float(fun) if (fun is not None and math.isfinite(float(fun))) else None
    dual_f = float(dual) if (dual is not None and math.isfinite(float(dual))) else None
    info = {
        "actual_int_obj": int(actual_int_obj),
        "indep_int_lb": int(indep_lb),
        "solver_fun": fun_f,
        "solver_dual_bound": dual_f,
    }
    if int(actual_int_obj) < int(indep_lb):
        return False, {**info, "closure_reason": "below_independent_lower_bound"}
    if int(actual_int_obj) == int(indep_lb):
        return True, {**info, "closure_reason": "attained_independent_lower_bound"}
    if fun_f is None or abs(float(actual_int_obj) - fun_f) >= 0.5:
        return False, {**info, "closure_reason": "rounded_vs_solver_fun_mismatch"}
    if dual_f is None or (float(actual_int_obj) - dual_f) >= 0.5:
        return False, {**info, "closure_reason": "rounded_vs_dual_bound_gap"}
    return False, {**info, "closure_reason": "above_independent_lower_bound_requires_exclusion"}


def _build_dev_polytope(
    parsed: Dict[str, Any],
    te_arr: np.ndarray,
    mat: Optional[np.ndarray] = None,
    min_sep_m: Optional[float] = None,
    require_train_classes: Sequence[int] = (),
    relax_val_t1_classes: Sequence[int] = (),
    include_epigraphs: bool = True,
    require_observed_cross_split: bool = True,
) -> Tuple[Optional[Dict[str, Any]], Optional[str], List[str]]:
    """Build the sparse MILP polytope over all D original development binary variables.

    Same-component groups under ``d(g, h) <= min_sep_m`` are coupled via linear
    equality constraints (``y_root - y_other = 0``) and test-linked lower bounds
    (``y_g = 1``), retaining all D binary decision variables explicitly. When
    ``min_sep_m is not None`` and ``require_observed_cross_split=True``, ensures
    every feasible split has at least one finite observed cross-split pair ``> min_sep_m``
    using an equivalent spanning-forest constraint over free spatial components
    (at most Q <= D - 1 auxiliary binary variables, assembled as a CSC sparse matrix).
    """
    M, N, C = parsed["M"], parsed["N"], parsed["C"]
    sizes, cp_all = parsed["sizes"], parsed["class_presence"]
    r_tr, r_ca, _ = parsed["ratios"]
    tol, L = parsed["tol"], parsed["L"]
    m_tr, m_ca, _ = parsed["min_groups"]

    dev_idx = np.where(te_arr == 0)[0]
    te_idx = np.where(te_arr == 1)[0]
    dev_pos = {int(g): idx for idx, g in enumerate(dev_idx)}
    D = len(dev_idx)
    n_vec = sizes[dev_idx]
    N_dev = int(n_vec.sum())
    cp_dev = cp_all[dev_idx]

    rtr_num = int(r_tr * L)
    rca_num = int(r_ca * L)

    # Check exact solver coefficient and RHS safety on ALL paths BEFORE constructing HiGHS matrices
    max_n = int(n_vec.max()) if D > 0 else 0
    max_cp = int(cp_dev.max()) if cp_dev.size > 0 else 0
    cand_vals = [abs(max_n), abs(N), abs(N_dev), abs(max_cp), abs(M)]
    if include_epigraphs:
        cand_vals.extend([
            abs(int(L) * max_n),
            abs(int(L) * N),
            abs(int(L) * M),
            abs(rtr_num * N - int(L) * N_dev),
            abs(rca_num * N),
            abs(rtr_num * M - int(L) * D),
            abs(rca_num * M),
        ])
    max_abs = max(cand_vals) if cand_vals else 0
    if max_abs >= MAX_SOLVER_SAFE_COEFF or max_abs > MAX_SAFE_INT:
        return None, "numerical_error", [
            f"coefficient_exceeds_solver_safe_range:max_abs={max_abs}_limit={MAX_SOLVER_SAFE_COEFF}"
        ]

    # Pre-compute spatial components & sparse cross-split observation requirements
    n_dev_spatial_comps = D
    n_free_spatial_comps = D
    n_forced_val = 0
    forced_val_pos: set[int] = set()
    comp_eq_pairs: List[Tuple[int, int]] = []
    obs_linear_tr_pos: List[int] = []
    obs_free_comp_pairs: List[Tuple[int, int]] = []
    need_obs_row = False

    if mat is not None and min_sep_m is not None:
        # Count finite comparable pairs (dev-dev + dev-test) via vectorized checks
        n_obs_comp = 0
        if D > 1:
            sub_dd = mat[np.ix_(dev_idx, dev_idx)]
            n_obs_comp += int(np.sum(np.triu(np.isfinite(sub_dd), k=1)))
        if D > 0 and te_idx.size > 0:
            sub_dt = mat[np.ix_(dev_idx, te_idx)]
            n_obs_comp += int(np.sum(np.isfinite(sub_dt)))
        if require_observed_cross_split and n_obs_comp == 0:
            return None, "unestimable", ["no_observed_comparable_pairs"]

        comps = _spatial_components_from_mat(M, mat, min_sep_m)
        n_dev_spatial_comps = 0
        n_free_spatial_comps = 0
        dev_comp_list: List[Tuple[List[int], bool, int]] = []  # (dev_members, is_forced_val, root_pos)
        for comp in comps:
            has_test = any(te_arr[g] == 1 for g in comp)
            dev_members = [dev_pos[g] for g in comp if g in dev_pos]
            if not dev_members:
                continue
            n_dev_spatial_comps += 1
            root = dev_members[0]
            if has_test:
                for idx in dev_members:
                    forced_val_pos.add(idx)
                    n_forced_val += 1
                dev_comp_list.append((dev_members, True, root))
            else:
                n_free_spatial_comps += 1
                for other in dev_members[1:]:
                    comp_eq_pairs.append((root, other))
                dev_comp_list.append((dev_members, False, root))

        if require_observed_cross_split:
            # Dev groups that can be in train (not forced to val) and have a finite > min_sep_m edge to test
            obs_tr_te_set: set[int] = set()
            if D > 0 and te_idx.size > 0:
                sub_dt = mat[np.ix_(dev_idx, te_idx)]
                has_gt_te = np.any(np.isfinite(sub_dt) & (sub_dt > float(min_sep_m)), axis=1)
                for ii in np.where(has_gt_te)[0]:
                    ii_i = int(ii)
                    if ii_i not in forced_val_pos:
                        obs_tr_te_set.add(ii_i)

            # Fast Pigeonhole guarantee: among the F = (D - n_forced_val) free dev groups, at least m_tr
            # must enter training. If more than (F - m_tr) free dev groups have a finite > min_sep_m
            # edge to test, EVERY valid split (g_tr >= m_tr) automatically has >=1 observed tr-te pair.
            if len(obs_tr_te_set) <= D - n_forced_val - m_tr:
                need_obs_row = True
                obs_tr_pos_set = set(obs_tr_te_set)
                # Spanning forest over free spatial components connected by observed > min_sep_m edges:
                # y cuts >=1 observed edge among free components <=> y cuts >=1 edge of any spanning forest
                # (bounds auxiliary binary variables to Q <= n_free_spatial_comps - 1 <= D - 1).
                uf_parent: Dict[int, int] = {r: r for _, is_f, r in dev_comp_list if not is_f}

                def _uf_find(x: int) -> int:
                    while uf_parent[x] != x:
                        uf_parent[x] = uf_parent[uf_parent[x]]
                        x = uf_parent[x]
                    return x

                def _uf_union(a: int, b: int) -> bool:
                    ra, rb = _uf_find(a), _uf_find(b)
                    if ra == rb:
                        return False
                    uf_parent[ra] = rb
                    return True

                for ci in range(len(dev_comp_list)):
                    m1, f1, r1 = dev_comp_list[ci]
                    g1_arr = dev_idx[m1]
                    for cj in range(ci + 1, len(dev_comp_list)):
                        m2, f2, r2 = dev_comp_list[cj]
                        if f1 and f2:
                            continue  # both forced to val -> never cross-split
                        if (not f1) and (not f2) and (_uf_find(r1) == _uf_find(r2)):
                            continue  # already connected in spanning forest
                        g2_arr = dev_idx[m2]
                        sub = mat[np.ix_(g1_arr, g2_arr)]
                        if np.any(np.isfinite(sub) & (sub > float(min_sep_m))):
                            if f1 and not f2:
                                obs_tr_pos_set.add(r2)  # cross-split iff r2 in train (y_r2 == 0)
                            elif f2 and not f1:
                                obs_tr_pos_set.add(r1)  # cross-split iff r1 in train (y_r1 == 0)
                            else:
                                if _uf_union(r1, r2):
                                    obs_free_comp_pairs.append((r1, r2))
                obs_linear_tr_pos = sorted(obs_tr_pos_set)
                if not obs_linear_tr_pos and not obs_free_comp_pairs:
                    return None, "unobserved_cross_split", ["no_observed_cross_split_pair_exceeding_threshold"]

    n_aux_obs = len(obs_free_comp_pairs)
    base_cols = D + n_aux_obs
    n_vars = base_cols + 4 if include_epigraphs else base_cols
    integ = np.zeros(n_vars, dtype=int)
    integ[:base_cols] = 1
    lb = np.zeros(n_vars, dtype=np.float64)
    ub = np.full(n_vars, np.inf, dtype=np.float64)
    ub[:base_cols] = 1.0
    for idx in forced_val_pos:
        lb[idx] = 1.0

    # Assemble base constraints directly in sparse COO lists -> CSC (O(D) memory even for sparse large D)
    b_rows: List[int] = []
    b_cols: List[int] = []
    b_vals: List[float] = []
    lhs: List[float] = []
    rhs: List[float] = []
    row_counter = 0

    def add_sparse_base(cols_seq: Sequence[int], vals_seq: Sequence[float], lo: float, hi: float) -> None:
        nonlocal row_counter
        for c_i, v_i in zip(cols_seq, vals_seq):
            if v_i != 0.0:
                b_rows.append(row_counter)
                b_cols.append(int(c_i))
                b_vals.append(float(v_i))
        lhs.append(float(lo))
        rhs.append(float(hi))
        row_counter += 1

    ca_lo, ca_hi = exact_int_bounds(r_ca, tol, N)
    tr_lo, tr_hi = exact_int_bounds(r_tr, tol, N)
    eff_lo = max(ca_lo, N_dev - tr_hi)
    eff_hi = min(ca_hi, N_dev - tr_lo)
    if eff_lo > eff_hi:
        return None, "infeasible", [f"empty_image_bound_interval:[{eff_lo},{eff_hi}]"]

    # Row 0: image count sum(n_g y_g)
    add_sparse_base(range(D), n_vec.astype(np.float64), float(eff_lo), float(eff_hi))
    # Row 1: group count sum(y_g)
    add_sparse_base(range(D), np.ones(D, dtype=np.float64), float(m_ca), float(D - m_tr))

    relax_set = set(relax_val_t1_classes)
    req_tr_set = set(require_train_classes)
    for c in range(C):
        Hc = int(np.sum(cp_all[:, c] > 0))
        Nc = int(np.sum(cp_all[:, c]))
        a_dev = (cp_dev[:, c] > 0).astype(np.float64)
        q_dev = cp_dev[:, c].astype(np.float64)
        nz_a = np.where(a_dev > 0)[0]
        tot_a_dev = float(a_dev.sum())
        if Hc >= 3:
            lo_c = 0.0 if c in relax_set else 1.0
            if lo_c > tot_a_dev - 1.0:
                return None, "infeasible", [f"class_{c}_tier1_infeasible_in_dev"]
            add_sparse_base(nz_a, np.ones(len(nz_a), dtype=np.float64), lo_c, tot_a_dev - 1.0)
        if Hc >= 6 and Nc >= 90:
            if tot_a_dev < 2.0 or float(q_dev.sum()) < 30.0:
                return None, "infeasible", [f"class_{c}_tier2_infeasible_in_dev"]
            add_sparse_base(nz_a, np.ones(len(nz_a), dtype=np.float64), 2.0, tot_a_dev)
            add_sparse_base(nz_a, q_dev[nz_a], 30.0, float(q_dev.sum()))
        if c in req_tr_set:
            if tot_a_dev < 1.0:
                return None, "infeasible", [f"class_{c}_absent_in_dev"]
            add_sparse_base(nz_a, np.ones(len(nz_a), dtype=np.float64), 0.0, tot_a_dev - 1.0)

    for root, other in comp_eq_pairs:
        add_sparse_base((root, other), (1.0, -1.0), 0.0, 0.0)

    if need_obs_row:
        # Spanning-forest XOR auxiliary indicator z_k <= y_r1 + y_r2 and z_k <= 2 - y_r1 - y_r2
        for k_aux, (r1, r2) in enumerate(obs_free_comp_pairs):
            zk = D + k_aux
            add_sparse_base((zk, r1, r2), (1.0, -1.0, -1.0), -np.inf, 0.0)
            add_sparse_base((zk, r1, r2), (1.0, 1.0, 1.0), -np.inf, 2.0)
        # sum_{i in obs_linear_tr_pos} (1 - y_i) + sum_k z_k >= 1
        c_cols = list(obs_linear_tr_pos) + [D + k_aux for k_aux in range(n_aux_obs)]
        c_vals = [-1.0] * len(obs_linear_tr_pos) + [1.0] * n_aux_obs
        add_sparse_base(c_cols, c_vals, float(1 - len(obs_linear_tr_pos)), np.inf)

    n_base_rows = row_counter
    base_A = sparse.csc_matrix((b_vals, (b_rows, b_cols)), shape=(n_base_rows, base_cols), dtype=np.float64)

    ep_img_A = None
    ep_img_lhs: List[float] = []
    ep_img_rhs: List[float] = []
    ep_grp_A = None
    ep_grp_lhs: List[float] = []
    ep_grp_rhs: List[float] = []
    full_A = base_A
    full_lhs = list(lhs)
    full_rhs = list(rhs)

    if include_epigraphs:
        Ln = (int(L) * n_vec).astype(np.float64)
        L1 = np.full(D, float(L), dtype=np.float64)
        # Stage-1 image epigraph rows (4 rows over base_cols + 2)
        ei_r, ei_c, ei_v = [], [], []
        for r_i, (sign, rhs_v, col_off) in enumerate([
            (-1.0, float(rtr_num * N - int(L) * N_dev), 0),
            (1.0, float(int(L) * N_dev - rtr_num * N), 0),
            (1.0, float(rca_num * N), 1),
            (-1.0, float(-rca_num * N), 1),
        ]):
            ei_r.extend([r_i] * (D + 1))
            ei_c.extend(list(range(D)) + [base_cols + col_off])
            ei_v.extend((sign * Ln).tolist() + [-1.0])
            ep_img_lhs.append(-np.inf)
            ep_img_rhs.append(rhs_v)
        ep_img_A = sparse.csc_matrix((ei_v, (ei_r, ei_c)), shape=(4, base_cols + 2), dtype=np.float64)

        # Stage-2 group epigraph rows (4 rows over base_cols + 2)
        eg_r, eg_c, eg_v = [], [], []
        for r_i, (sign, rhs_v, col_off) in enumerate([
            (-1.0, float(rtr_num * M - int(L) * D), 0),
            (1.0, float(int(L) * D - rtr_num * M), 0),
            (1.0, float(rca_num * M), 1),
            (-1.0, float(-rca_num * M), 1),
        ]):
            eg_r.extend([r_i] * (D + 1))
            eg_c.extend(list(range(D)) + [base_cols + col_off])
            eg_v.extend((sign * L1).tolist() + [-1.0])
            ep_grp_lhs.append(-np.inf)
            ep_grp_rhs.append(rhs_v)
        ep_grp_A = sparse.csc_matrix((eg_v, (eg_r, eg_c)), shape=(4, base_cols + 2), dtype=np.float64)

        # Full template matrix over base_cols + 4 (for scalarized MILP)
        pad4 = sparse.csc_matrix((n_base_rows, 4), dtype=np.float64)
        base_pad4 = sparse.hstack([base_A, pad4], format="csc")
        ei_pad = sparse.hstack([ep_img_A, sparse.csc_matrix((4, 2), dtype=np.float64)], format="csc")
        # Shift group epigraph columns from [base_cols, base_cols+1] to [base_cols+2, base_cols+3]
        eg_shift_c = [c_i + 2 if c_i >= base_cols else c_i for c_i in eg_c]
        eg_full = sparse.csc_matrix((eg_v, (eg_r, eg_shift_c)), shape=(4, base_cols + 4), dtype=np.float64)
        full_A = sparse.vstack([base_pad4, ei_pad, eg_full], format="csc")
        full_lhs = list(lhs) + ep_img_lhs + ep_grp_lhs
        full_rhs = list(rhs) + ep_img_rhs + ep_grp_rhs

    return {
        "D": D,
        "base_cols": base_cols,
        "n_aux_obs": n_aux_obs,
        "L": int(L),
        "M": M,
        "N": N,
        "N_dev": N_dev,
        "max_abs": int(max_abs),
        "n_vec": n_vec,
        "rtr_num": rtr_num,
        "rca_num": rca_num,
        "a_img": int(L) * N_dev - rtr_num * N,
        "b_img": rca_num * N,
        "a_grp": int(L) * D - rtr_num * M,
        "b_grp": rca_num * M,
        "eff_lo": int(eff_lo),
        "eff_hi": int(eff_hi),
        "m_ca": int(m_ca),
        "m_tr": int(m_tr),
        "n_base_rows": n_base_rows,
        "n_vars": n_vars,
        "n_binary_vars": D,
        "n_aux_obs_vars": n_aux_obs,
        "n_stage12_cols": base_cols + 2,
        "n_stage3_cols": base_cols,
        "n_dev_spatial_comps": n_dev_spatial_comps,
        "n_free_spatial_comps": n_free_spatial_comps,
        "n_forced_val": n_forced_val,
        "integ": integ,
        "lb": lb,
        "ub": ub,
        "base_A": base_A,
        "base_lhs": lhs,
        "base_rhs": rhs,
        "ep_img_A": ep_img_A,
        "ep_img_lhs": ep_img_lhs,
        "ep_img_rhs": ep_img_rhs,
        "ep_grp_A": ep_grp_A,
        "ep_grp_lhs": ep_grp_lhs,
        "ep_grp_rhs": ep_grp_rhs,
        "full_A": full_A,
        "full_lhs": full_lhs,
        "full_rhs": full_rhs,
    }, None, []


def _disambiguate_sparse_infeasible(
    parsed: Dict[str, Any],
    te_arr: np.ndarray,
    mat: Optional[np.ndarray],
    min_sep_m: Optional[float],
    req_cls: Sequence[int],
    rel_cls: Sequence[int],
    time_limit: float,
) -> Tuple[str, List[str], int]:
    """Distinguish certified spatial infeasibility from unobserved_cross_split on sparse matrices."""
    if mat is None or min_sep_m is None:
        return "infeasible", [], 0
    poly_no_obs, err_no, _ = _build_dev_polytope(
        parsed, te_arr, mat=mat, min_sep_m=min_sep_m,
        require_train_classes=req_cls, relax_val_t1_classes=rel_cls,
        include_epigraphs=False, require_observed_cross_split=False,
    )
    if err_no or poly_no_obs is None:
        return (err_no or "infeasible"), [], 0
    c0 = np.zeros(poly_no_obs["base_cols"], dtype=np.float64)
    res_no = milp(
        c0, integrality=poly_no_obs["integ"],
        bounds=Bounds(poly_no_obs["lb"], poly_no_obs["ub"]),
        constraints=LinearConstraint(poly_no_obs["base_A"], poly_no_obs["base_lhs"], poly_no_obs["base_rhs"]),
        options={"mip_rel_gap": 0.0, "time_limit": time_limit},
    )
    st_no, _ = _map_highs_status(res_no)
    if st_no == "optimal":
        return "unobserved_cross_split", ["no_observed_cross_split_pair_exceeding_threshold"], 1
    if st_no == "infeasible":
        return "infeasible", ["no_violation_free_split_exists"], 1
    return st_no, ["sparse_disambiguation_inconclusive"], 1


def check_split_feasibility(
    inst: Dict[str, Any],
    te_mask: Any,
    time_limit: float = 15.0,
    dist_mat: Optional[Sequence[Sequence[Optional[float]]]] = None,
    min_sep_m: Optional[float] = None,
    require_train_classes: Sequence[int] = (),
    relax_val_t1_classes: Sequence[int] = (),
) -> Dict[str, Any]:
    """Pure single-call MILP feasibility probe (zero objective, no Stage-2/3 tie-breaking).

    Returns status in ``{"feasible", "infeasible", "unestimable", "unobserved_cross_split",
    "invalid_input", "invalid_fixed_test", "timeout", "numerical_error"}`` along with raw
    solver diagnostics and a verified witness ``dev_ca_mask`` when feasible.
    """
    t0 = time.perf_counter()
    parsed, schema_err = _validate_instance_schema(inst)
    if schema_err or parsed is None:
        return {"status": "invalid_input", "reasons": schema_err, "n_backend_calls": 0, "ms": (time.perf_counter() - t0) * 1000.0}

    C, M = parsed["C"], parsed["M"]
    req_cls, e_req = _validate_class_index_seq(require_train_classes, C, "require_train_classes")
    rel_cls, e_rel = _validate_class_index_seq(relax_val_t1_classes, C, "relax_val_t1_classes")
    if e_req or e_rel:
        return {"status": "invalid_input", "reasons": e_req + e_rel, "n_backend_calls": 0, "ms": (time.perf_counter() - t0) * 1000.0}

    mat, cov, d_err = _validate_dist_matrix(dist_mat, M, min_sep_m)
    if d_err:
        return {"status": "invalid_input", "reasons": d_err, "n_backend_calls": 0, "ms": (time.perf_counter() - t0) * 1000.0}

    te_arr, mask_err = _check_binary_vector(te_mask, M, "te_mask")
    if mask_err or te_arr is None:
        return {"status": "invalid_input", "reasons": mask_err, "n_backend_calls": 0, "ms": (time.perf_counter() - t0) * 1000.0}

    ok_te, reasons = validate_fixed_test(inst, te_arr, relax_val_t1_classes=rel_cls)
    if not ok_te:
        return {"status": "invalid_fixed_test", "reasons": reasons, "n_backend_calls": 0, "ms": (time.perf_counter() - t0) * 1000.0}

    poly, p_err, p_reasons = _build_dev_polytope(
        parsed, te_arr, mat=mat, min_sep_m=min_sep_m,
        require_train_classes=req_cls, relax_val_t1_classes=rel_cls,
        include_epigraphs=False, require_observed_cross_split=True,
    )
    if p_err or poly is None:
        if p_err == "unobserved_cross_split":
            dis_st, dis_r, extra_calls = _disambiguate_sparse_infeasible(
                parsed, te_arr, mat, min_sep_m, req_cls, rel_cls, time_limit
            )
            return {
                "status": dis_st,
                "verified": False,
                "min_sep_m": None,
                "reasons": dis_r or p_reasons,
                "n_backend_calls": extra_calls,
                "observed_pair_coverage": cov,
                "ms": (time.perf_counter() - t0) * 1000.0,
            }
        return {
            "status": p_err or "infeasible",
            "verified": False,
            "min_sep_m": None,
            "reasons": p_reasons,
            "n_backend_calls": 0,
            "observed_pair_coverage": cov,
            "ms": (time.perf_counter() - t0) * 1000.0,
        }

    D = poly["D"]
    base_cols = poly["base_cols"]
    c0 = np.zeros(base_cols, dtype=np.float64)
    opts: Dict[str, Any] = {"mip_rel_gap": 0.0, "time_limit": time_limit}
    if poly["max_abs"] >= 100000:
        opts.update({"mip_abs_gap": 0.0, "mip_feasibility_tolerance": 1e-9, "primal_feasibility_tolerance": 1e-9, "dual_feasibility_tolerance": 1e-9})
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", message="Unrecognized options detected", category=RuntimeWarning)
        res = milp(
            c0,
            integrality=poly["integ"],
            bounds=Bounds(poly["lb"], poly["ub"]),
            constraints=LinearConstraint(poly["base_A"], poly["base_lhs"], poly["base_rhs"]),
            options=opts,
        )
    n_calls = 1
    st, smeta = _map_highs_status(res)
    if st != "optimal":
        if st == "infeasible" and mat is not None and min_sep_m is not None and cov.get("coverage_ratio", 1.0) < 1.0:
            dis_st, dis_r, extra_calls = _disambiguate_sparse_infeasible(
                parsed, te_arr, mat, min_sep_m, req_cls, rel_cls, time_limit
            )
            n_calls += extra_calls
            return {
                "status": dis_st,
                "verified": False,
                "min_sep_m": None,
                "reasons": dis_r,
                "n_binary_vars": D,
                "n_total_cols": poly["n_vars"],
                "n_dev_spatial_comps": poly["n_dev_spatial_comps"],
                "n_free_spatial_comps": poly["n_free_spatial_comps"],
                "n_forced_val": poly["n_forced_val"],
                "n_backend_calls": n_calls,
                "observed_pair_coverage": cov,
                **smeta,
                "ms": (time.perf_counter() - t0) * 1000.0,
            }
        return {
            "status": st,
            "verified": False,
            "min_sep_m": None,
            "n_binary_vars": D,
            "n_total_cols": poly["n_vars"],
            "n_dev_spatial_comps": poly["n_dev_spatial_comps"],
            "n_free_spatial_comps": poly["n_free_spatial_comps"],
            "n_forced_val": poly["n_forced_val"],
            "n_backend_calls": n_calls,
            "observed_pair_coverage": cov,
            **smeta,
            "ms": (time.perf_counter() - t0) * 1000.0,
        }

    y = np.rint(res.x[:D]).astype(np.int64)
    vchk = verify_full_3way_split(
        inst, te_arr, y, dist_mat=dist_mat, min_sep_m=min_sep_m,
        require_train_classes=req_cls, relax_val_t1_classes=rel_cls,
    )
    if not vchk["feasible"]:
        # Retry once with tight tolerances + presolve=False
        opts_t = {
            "mip_rel_gap": 0.0, "time_limit": time_limit, "presolve": False,
            "mip_feasibility_tolerance": 1e-9, "primal_feasibility_tolerance": 1e-9, "dual_feasibility_tolerance": 1e-9,
        }
        with warnings.catch_warnings():
            warnings.filterwarnings("ignore", message="Unrecognized options detected", category=RuntimeWarning)
            res_t = milp(
                c0, integrality=poly["integ"], bounds=Bounds(poly["lb"], poly["ub"]),
                constraints=LinearConstraint(poly["base_A"], poly["base_lhs"], poly["base_rhs"]),
                options=opts_t,
            )
        n_calls += 1
        st_t, smeta_t = _map_highs_status(res_t)
        if st_t == "optimal":
            y_t = np.rint(res_t.x[:D]).astype(np.int64)
            vchk_t = verify_full_3way_split(
                inst, te_arr, y_t, dist_mat=dist_mat, min_sep_m=min_sep_m,
                require_train_classes=req_cls, relax_val_t1_classes=rel_cls,
            )
            if vchk_t["feasible"]:
                y, vchk, smeta = y_t, vchk_t, smeta_t
        if not vchk["feasible"]:
            return {
                "status": "numerical_error",
                "verified": False,
                "min_sep_m": None,
                "reasons": vchk["reasons"],
                "n_backend_calls": n_calls,
                "observed_pair_coverage": cov,
                **smeta,
                "ms": (time.perf_counter() - t0) * 1000.0,
            }
    return {
        "status": "feasible",
        "verified": True,
        "dev_ca_mask": y,
        "min_sep_m": vchk["min_sep_m"],
        "n_observed_cross_split_pairs": vchk["n_observed_cross_split_pairs"],
        "n_backend_calls": n_calls,
        "n_binary_vars": D,
        "n_dev_spatial_comps": poly["n_dev_spatial_comps"],
        "n_free_spatial_comps": poly["n_free_spatial_comps"],
        "observed_pair_coverage": cov,
        **smeta,
        "ms": (time.perf_counter() - t0) * 1000.0,
    }


def solve_integerized_3stage_milp(
    inst: Dict[str, Any],
    te_mask: Any,
    time_limit: float = 15.0,
    dist_mat: Optional[Sequence[Sequence[Optional[float]]]] = None,
    min_sep_m: Optional[float] = None,
    require_train_classes: Sequence[int] = (),
    relax_val_t1_classes: Sequence[int] = (),
    _exact_enum_max_d: int = 10,
) -> Dict[str, Any]:
    """Solve the rational-integerized spatial-constrained 3-stage lexicographic MILP (Algorithm 1)."""
    t0 = time.perf_counter()
    parsed, schema_err = _validate_instance_schema(inst)
    if schema_err or parsed is None:
        return {"status": "invalid_input", "reasons": schema_err, "n_backend_calls": 0, "ms_full": (time.perf_counter() - t0) * 1000.0}

    C, M = parsed["C"], parsed["M"]
    req_cls, e_req = _validate_class_index_seq(require_train_classes, C, "require_train_classes")
    rel_cls, e_rel = _validate_class_index_seq(relax_val_t1_classes, C, "relax_val_t1_classes")
    if e_req or e_rel:
        return {"status": "invalid_input", "reasons": e_req + e_rel, "n_backend_calls": 0, "ms_full": (time.perf_counter() - t0) * 1000.0}

    mat, cov, d_err = _validate_dist_matrix(dist_mat, M, min_sep_m)
    if d_err:
        return {"status": "invalid_input", "reasons": d_err, "n_backend_calls": 0, "ms_full": (time.perf_counter() - t0) * 1000.0}

    te_arr, mask_err = _check_binary_vector(te_mask, M, "te_mask")
    if mask_err or te_arr is None:
        return {"status": "invalid_input", "reasons": mask_err, "n_backend_calls": 0, "ms_full": (time.perf_counter() - t0) * 1000.0}

    ok_te, reasons = validate_fixed_test(inst, te_arr, relax_val_t1_classes=rel_cls)
    if not ok_te:
        return {"status": "invalid_fixed_test", "reasons": reasons, "n_backend_calls": 0, "ms_full": (time.perf_counter() - t0) * 1000.0}

    poly, p_err, p_reasons = _build_dev_polytope(
        parsed, te_arr, mat=mat, min_sep_m=min_sep_m,
        require_train_classes=req_cls, relax_val_t1_classes=rel_cls,
        include_epigraphs=True, require_observed_cross_split=True,
    )
    if p_err or poly is None:
        if p_err == "unobserved_cross_split":
            dis_st, dis_r, extra_calls = _disambiguate_sparse_infeasible(
                parsed, te_arr, mat, min_sep_m, req_cls, rel_cls, time_limit
            )
            return {
                "status": dis_st,
                "verified": False,
                "min_sep_m": None,
                "reasons": dis_r or p_reasons,
                "n_backend_calls": extra_calls,
                "observed_pair_coverage": cov,
                "ms_full": (time.perf_counter() - t0) * 1000.0,
            }
        return {
            "status": p_err or "infeasible",
            "verified": False,
            "min_sep_m": None,
            "reasons": p_reasons,
            "n_backend_calls": 0,
            "observed_pair_coverage": cov,
            "ms_full": (time.perf_counter() - t0) * 1000.0,
        }

    D, base_cols, L, n_vars = poly["D"], poly["base_cols"], poly["L"], poly["n_vars"]
    max_abs = int(poly["max_abs"])
    graph_stats = {
        "n_binary_vars": D,
        "n_aux_obs_vars": int(poly["n_aux_obs_vars"]),
        "n_stage12_cols": int(poly["n_stage12_cols"]),
        "n_stage3_cols": int(poly["n_stage3_cols"]),
        "n_total_cols": n_vars,
        "n_dev_spatial_comps": poly["n_dev_spatial_comps"],
        "n_free_spatial_comps": poly["n_free_spatial_comps"],
        "n_forced_val": poly["n_forced_val"],
    }
    lb, ub = poly["lb"], poly["ub"]
    base_A = poly["base_A"]
    base_lhs, base_rhs = poly["base_lhs"], poly["base_rhs"]
    n_base = poly["n_base_rows"]
    t_build = (time.perf_counter() - t0) * 1000.0
    backend_calls = 0

    def _exact_l1_int_bounds(a_val: int, b_val: int, z_val: int) -> Tuple[int, int]:
        """Exact integer bounds on x satisfying |L*x - a| + |L*x - b| <= z."""
        den = 2 * L
        lo_x = (a_val + b_val - z_val + den - 1) // den
        hi_x = (a_val + b_val + z_val) // den
        return int(lo_x), int(hi_x)

    def _run_milp(c_vec, integ_v, lb_v, ub_v, A_mat, lhs_v, rhs_v, presolve: bool = True, tight_tol: bool = False):
        nonlocal backend_calls
        opts: Dict[str, Any] = {"mip_rel_gap": 0.0, "time_limit": time_limit}
        if not presolve:
            opts["presolve"] = False
        if tight_tol:
            opts["mip_abs_gap"] = 0.0
            opts["mip_feasibility_tolerance"] = 1e-9
            opts["primal_feasibility_tolerance"] = 1e-9
            opts["dual_feasibility_tolerance"] = 1e-9
        backend_calls += 1
        with warnings.catch_warnings():
            warnings.filterwarnings("ignore", message="Unrecognized options detected", category=RuntimeWarning)
            r = milp(c_vec, integrality=integ_v, bounds=Bounds(lb_v, ub_v),
                     constraints=LinearConstraint(A_mat, lhs_v, rhs_v), options=opts)
        st, sm = _map_highs_status(r)
        return r, st, sm

    # Fast exact pre-parsed candidate verifier (avoids O(M^2) Python dist_mat re-parsing on every Stage-3 query;
    # full independent verify_full_3way_split is still executed on the final solution).
    dev_idx_arr = np.where(te_arr == 0)[0]
    te_idx_arr = np.where(te_arr == 1)[0]
    cp_all_v = parsed["class_presence"]
    cp_dev_v = cp_all_v[dev_idx_arr]
    a_dev_v = (cp_dev_v > 0).astype(np.int64)
    Hc_v = np.sum(cp_all_v > 0, axis=0)
    Nc_v = np.sum(cp_all_v, axis=0)
    t1_v = [c for c in range(C) if Hc_v[c] >= 3]
    t2_v = [c for c in range(C) if Hc_v[c] >= 6 and Nc_v[c] >= 90]
    tot_a_dev_v = a_dev_v.sum(axis=0)
    rel_set_v = set(rel_cls)
    req_set_v = set(req_cls)
    n_vec_v = poly["n_vec"]
    a_img_v, b_img_v = int(poly["a_img"]), int(poly["b_img"])
    a_grp_v, b_grp_v = int(poly["a_grp"]), int(poly["b_grp"])
    eff_lo_v, eff_hi_v = int(poly["eff_lo"]), int(poly["eff_hi"])
    m_ca_v, m_tr_v = int(poly["m_ca"]), int(poly["m_tr"])

    def _fast_verify_y(y_cand: np.ndarray) -> Dict[str, Any]:
        if y_cand.shape != (D,) or np.any((y_cand != 0) & (y_cand != 1)):
            return {"feasible": False, "reasons": ["non_binary_candidate"]}
        n_ca_v = int(n_vec_v @ y_cand)
        g_ca_v = int(y_cand.sum())
        if not (eff_lo_v <= n_ca_v <= eff_hi_v):
            return {"feasible": False, "reasons": ["image_bound_violation"]}
        if not (m_ca_v <= g_ca_v <= D - m_tr_v):
            return {"feasible": False, "reasons": ["group_bound_violation"]}
        va_a_v = y_cand @ a_dev_v
        va_q_v = y_cand @ cp_dev_v
        for c in t1_v:
            lo_c = 0 if c in rel_set_v else 1
            if not (lo_c <= int(va_a_v[c]) <= int(tot_a_dev_v[c]) - 1):
                return {"feasible": False, "reasons": [f"tier1_violation_{c}"]}
        for c in t2_v:
            if int(va_a_v[c]) < 2 or int(va_q_v[c]) < 30:
                return {"feasible": False, "reasons": [f"tier2_violation_{c}"]}
        for c in req_set_v:
            if int(va_a_v[c]) > int(tot_a_dev_v[c]) - 1:
                return {"feasible": False, "reasons": [f"req_train_violation_{c}"]}
        if mat is not None and min_sep_m is not None:
            tr_g = dev_idx_arr[y_cand == 0]
            va_g = dev_idx_arr[y_cand == 1]
            has_obs = False
            if tr_g.size > 0 and te_idx_arr.size > 0:
                sub_tt = mat[np.ix_(tr_g, te_idx_arr)]
                if np.any(sub_tt <= min_sep_m):
                    return {"feasible": False, "reasons": ["spatial_tr_te_violation"]}
                if np.any(np.isfinite(sub_tt)):
                    has_obs = True
            if tr_g.size > 0 and va_g.size > 0:
                sub_tv = mat[np.ix_(tr_g, va_g)]
                if np.any(sub_tv <= min_sep_m):
                    return {"feasible": False, "reasons": ["spatial_tr_va_violation"]}
                if np.any(np.isfinite(sub_tv)):
                    has_obs = True
            if not has_obs:
                return {"feasible": False, "reasons": ["no_observed_cross_split_pairs"]}
        di_v = abs(L * n_ca_v - a_img_v) + abs(L * n_ca_v - b_img_v)
        dg_v = abs(L * g_ca_v - a_grp_v) + abs(L * g_ca_v - b_grp_v)
        return {"feasible": True, "d_img_int": int(di_v), "d_grp_int": int(dg_v), "reasons": []}

    # Exact backend-independent enumeration for tiny D <= _exact_enum_max_d (<= 1,024 states)
    if D <= _exact_enum_max_d:
        best_tuple = None
        best_y_enum = None
        any_unobs_spatial = False
        for mask_int in range(1 << D):
            y_e = np.array([(mask_int >> j) & 1 for j in range(D)], dtype=np.int64)
            ck_e = _fast_verify_y(y_e)
            if ck_e["feasible"]:
                key_e = (int(ck_e["d_img_int"]), int(ck_e["d_grp_int"]), tuple(int(v) for v in y_e))
                if best_tuple is None or key_e < best_tuple:
                    best_tuple = key_e
                    best_y_enum = y_e
            elif ck_e.get("reasons") == ["no_observed_cross_split_pairs"]:
                any_unobs_spatial = True
        if best_y_enum is None:
            st_e = "unobserved_cross_split" if any_unobs_spatial else "infeasible"
            r_e = ["no_observed_cross_split_pair_exceeding_threshold"] if any_unobs_spatial else ["exact_enumeration_infeasible"]
            return {
                "status": st_e, "verified": False, "optimality_verified": False, "incumbent_feasible": False,
                "min_sep_m": None, "reasons": r_e, "n_backend_calls": 0, **graph_stats,
                "observed_pair_coverage": cov, "ms_full": (time.perf_counter() - t0) * 1000.0,
            }
        t_before_v = (time.perf_counter() - t0) * 1000.0
        vchk_e = verify_full_3way_split(
            inst, te_arr, best_y_enum, dist_mat=dist_mat, min_sep_m=min_sep_m,
            require_train_classes=req_cls, relax_val_t1_classes=rel_cls,
        )
        t_full_e = (time.perf_counter() - t0) * 1000.0
        if not vchk_e["feasible"]:
            return {
                "status": "numerical_error", "verified": False, "optimality_verified": False,
                "reasons": vchk_e["reasons"], "n_backend_calls": 0, **graph_stats,
                "observed_pair_coverage": cov, "ms_full": t_full_e,
            }
        return {
            "status": "optimal",
            "dev_ca_mask": best_y_enum,
            "L": L,
            **graph_stats,
            "d_img_int": vchk_e["d_img_int"],
            "d_grp_int": vchk_e["d_grp_int"],
            "d_img_dev": vchk_e["d_img_dev"],
            "d_grp_dev": vchk_e["d_grp_dev"],
            "ms_build": t_build,
            "ms_s12": t_before_v,
            "ms_s3": 0.0,
            "ms_verify": t_full_e - t_before_v,
            "ms_full": t_full_e,
            "s3_queries": 0,
            "n_backend_calls": 0,
            "verified": True,
            "optimality_verified": True,
            "incumbent_feasible": True,
            "closure_mode": "exact_small_enumeration",
            "min_sep_m": vchk_e["min_sep_m"],
            "n_observed_cross_split_pairs": vchk_e["n_observed_cross_split_pairs"],
            "observed_pair_coverage": cov,
        }

    # Independent exact integer lower bounds over the valid scalar domains
    di_lb_indep = _exact_l1_indep_lb(L, a_img_v, b_img_v, eff_lo_v, eff_hi_v)
    dg_lb_indep = _exact_l1_indep_lb(L, a_grp_v, b_grp_v, m_ca_v, D - m_tr_v)

    # Stage 1: minimize L * D_I over [base_cols binary, u_tr, u_va] using sparse CSC matrices
    s1_nvars = base_cols + 2
    s1_integ = np.zeros(s1_nvars, dtype=int); s1_integ[:base_cols] = 1
    s1_lb = np.zeros(s1_nvars, dtype=np.float64); s1_lb[:base_cols] = lb[:base_cols]
    s1_ub = np.full(s1_nvars, np.inf, dtype=np.float64); s1_ub[:base_cols] = ub[:base_cols]
    base_A_pad2 = sparse.hstack([base_A, sparse.csc_matrix((n_base, 2), dtype=np.float64)], format="csc")
    A_s1 = sparse.vstack([base_A_pad2, poly["ep_img_A"]], format="csc")
    s1_lhs = list(base_lhs) + list(poly["ep_img_lhs"])
    s1_rhs = list(base_rhs) + list(poly["ep_img_rhs"])
    c1 = np.zeros(s1_nvars); c1[base_cols] = 1.0; c1[base_cols + 1] = 1.0

    def _strict_better_exclusion_check(
        row_idx: int, a_val: int, b_val: int, target_upper_obj: int, base_lo: int, base_hi: int,
        lhs_tmpl: List[float], rhs_tmpl: List[float], extra_filter_fn,
    ) -> Tuple[str, Optional[np.ndarray], Optional[Dict[str, Any]]]:
        """Pure-binary probe testing whether any integer solution attains objective <= target_upper_obj.

        Uses Eq. (6) to divide out L in exact integer arithmetic, leaving only raw small coefficients.
        """
        lo_b, hi_b = _exact_l1_int_bounds(a_val, b_val, target_upper_obj)
        lo_eff = max(base_lo, lo_b)
        hi_eff = min(base_hi, hi_b)
        if lo_eff > hi_eff:
            return "excluded", None, None
        lhs_ex = list(lhs_tmpl)
        rhs_ex = list(rhs_tmpl)
        lhs_ex[row_idx] = float(lo_eff)
        rhs_ex[row_idx] = float(hi_eff)
        c_zero = np.zeros(base_cols, dtype=np.float64)
        res_ex, st_ex, _ = _run_milp(
            c_zero, np.ones(base_cols, dtype=int), lb[:base_cols], ub[:base_cols],
            base_A, lhs_ex, rhs_ex, presolve=False, tight_tol=True,
        )
        if st_ex == "infeasible":
            return "excluded", None, None
        if st_ex == "optimal":
            y_b = np.rint(res_ex.x[:D]).astype(np.int64)
            chk_b = _fast_verify_y(y_b)
            if chk_b["feasible"] and extra_filter_fn(chk_b):
                return "improved", y_b, chk_b
            return "unverified", None, None
        return st_ex, None, None

    def _certify_by_binary_exclusion(
        row_idx: int, a_val: int, b_val: int, indep_lb: int, base_lo: int, base_hi: int,
        lhs_tmpl: List[float], rhs_tmpl: List[float],
        best_y: np.ndarray, best_chk: Dict[str, Any], obj_key: str,
        extra_match_fn,
    ) -> Tuple[bool, str, np.ndarray, Dict[str, Any], str]:
        """Certify integer optimality via pure-binary strictly-better exclusion + binary tightening."""
        cur_y, cur_chk = best_y, best_chk
        cur_obj = int(cur_chk[obj_key])
        if cur_obj <= indep_lb:
            return True, "attained_independent_lower_bound", cur_y, cur_chk, "optimal"

        # Step 1: check cur_obj - 1 directly (handles normal optimal cases in exactly 1 probe!)
        ex_st, y_imp, chk_imp = _strict_better_exclusion_check(
            row_idx, a_val, b_val, cur_obj - 1, base_lo, base_hi, lhs_tmpl, rhs_tmpl,
            lambda ck, cur=cur_obj: extra_match_fn(ck) and int(ck[obj_key]) < cur,
        )
        if ex_st == "excluded":
            return True, "pure_binary_exclusion_certified", cur_y, cur_chk, "optimal"
        if ex_st != "improved" or y_imp is None or chk_imp is None:
            return False, f"exclusion_check_{ex_st}", cur_y, cur_chk, ("timeout" if ex_st == "timeout" else "unverified_optimality")

        # Improved witness found! Tighten via exact binary search between indep_lb and cur_obj - 1
        cur_y, cur_chk = y_imp, chk_imp
        cur_obj = int(cur_chk[obj_key])
        if cur_obj <= indep_lb:
            return True, "attained_independent_lower_bound", cur_y, cur_chk, "optimal"

        lo_o = indep_lb
        hi_o = cur_obj - 1
        for _ in range(32):
            if lo_o > hi_o:
                return True, "pure_binary_exclusion_certified", cur_y, cur_chk, "optimal"
            # Probe midpoint; if lo_o == hi_o this directly certifies cur_obj - 1 infeasible or improves
            mid_o = (lo_o + hi_o) // 2
            ex_m, y_m, chk_m = _strict_better_exclusion_check(
                row_idx, a_val, b_val, mid_o, base_lo, base_hi, lhs_tmpl, rhs_tmpl,
                lambda ck, cap=mid_o: extra_match_fn(ck) and int(ck[obj_key]) <= cap,
            )
            if ex_m == "improved" and y_m is not None and chk_m is not None:
                cur_y, cur_chk = y_m, chk_m
                cur_obj = int(cur_chk[obj_key])
                if cur_obj <= indep_lb:
                    return True, "attained_independent_lower_bound", cur_y, cur_chk, "optimal"
                hi_o = min(hi_o, cur_obj - 1)
            elif ex_m == "excluded":
                lo_o = mid_o + 1
            else:
                return False, f"exclusion_binary_search_{ex_m}", cur_y, cur_chk, ("timeout" if ex_m == "timeout" else "unverified_optimality")
        return False, "exclusion_iteration_limit", cur_y, cur_chk, "unverified_optimality"

    # Solve Stage 1 with strict independent lower-bound / pure-binary exclusion closure
    s1_best_y: Optional[np.ndarray] = None
    s1_best_chk: Optional[Dict[str, Any]] = None
    s1_closed = False
    s1_closure_info: Dict[str, Any] = {}
    st1 = "numerical_error"
    sm1: Dict[str, Any] = {}
    s1_attempts = [(True, max_abs >= 100000), (False, True)]
    used_attempts = []
    for pr_flag, tt_flag in s1_attempts:
        if (pr_flag, tt_flag) in used_attempts:
            continue
        used_attempts.append((pr_flag, tt_flag))
        res_t, st_t, sm_t = _run_milp(c1, s1_integ, s1_lb, s1_ub, A_s1, s1_lhs, s1_rhs, presolve=pr_flag, tight_tol=tt_flag)
        st1, sm1 = st_t, sm_t
        if st_t == "optimal":
            y_t = np.rint(res_t.x[:D]).astype(np.int64)
            chk_t = _fast_verify_y(y_t)
            if chk_t["feasible"]:
                if s1_best_chk is None or int(chk_t["d_img_int"]) < int(s1_best_chk["d_img_int"]):
                    s1_best_y, s1_best_chk = y_t, chk_t
                closed_t, cinfo_t = _objective_closed(res_t, int(chk_t["d_img_int"]), di_lb_indep)
                s1_closure_info = cinfo_t
                if closed_t:
                    s1_best_y, s1_best_chk = y_t, chk_t
                    s1_closed = True
                    break
                # Stop retrying epigraph if we already got a clean verified incumbent (exclusion handles closure!)
                if cinfo_t.get("closure_reason") == "above_independent_lower_bound_requires_exclusion":
                    break
        elif st_t == "infeasible":
            if max_abs < 100000 and s1_best_chk is None:
                break
        elif st_t == "timeout":
            break

    # Whenever verified Stage-1 objective exceeds independent lower bound, ALWAYS run pure-binary exclusion!
    s1_fail_status = "unverified_optimality"
    if s1_best_y is not None and s1_best_chk is not None and not s1_closed:
        s1_closed, s1_reason, s1_best_y, s1_best_chk, s1_fail_status = _certify_by_binary_exclusion(
            0, a_img_v, b_img_v, di_lb_indep, eff_lo_v, eff_hi_v,
            base_lhs, base_rhs, s1_best_y, s1_best_chk, "d_img_int",
            lambda _ck: True,
        )
        s1_closure_info["closure_reason"] = s1_reason

    if s1_best_y is None or s1_best_chk is None:
        if st1 == "infeasible" and mat is not None and min_sep_m is not None and cov.get("coverage_ratio", 1.0) < 1.0:
            dis_st, dis_r, extra_calls = _disambiguate_sparse_infeasible(
                parsed, te_arr, mat, min_sep_m, req_cls, rel_cls, time_limit
            )
            backend_calls += extra_calls
            return {
                "status": dis_st, "verified": False, "optimality_verified": False, "incumbent_feasible": False,
                "min_sep_m": None, "stage_failed": 1, "reasons": dis_r, "n_backend_calls": backend_calls,
                **graph_stats, "observed_pair_coverage": cov, **sm1,
                "ms_full": (time.perf_counter() - t0) * 1000.0,
            }
        return {
            "status": st1 if st1 != "optimal" else "numerical_error",
            "verified": False, "optimality_verified": False, "incumbent_feasible": False,
            "min_sep_m": None, "stage_failed": 1, "n_backend_calls": backend_calls,
            **graph_stats, "observed_pair_coverage": cov, **sm1,
            "ms_full": (time.perf_counter() - t0) * 1000.0,
        }

    if not s1_closed:
        return {
            "status": s1_fail_status,
            "verified": False,
            "optimality_verified": False,
            "incumbent_feasible": True,
            "stage_failed": 1,
            "reasons": [s1_closure_info.get("closure_reason", "stage1_optimality_unverified")],
            "incumbent_dev_ca_mask": s1_best_y,
            "incumbent_d_img_int": int(s1_best_chk["d_img_int"]),
            "incumbent_d_grp_int": int(s1_best_chk["d_grp_int"]),
            "stage1_closure": s1_closure_info,
            "n_backend_calls": backend_calls, **graph_stats,
            "observed_pair_coverage": cov, **sm1,
            "ms_full": (time.perf_counter() - t0) * 1000.0,
        }

    y_w1 = s1_best_y
    chk1 = s1_best_chk
    di_int_star = int(chk1["d_img_int"])
    dg_w1 = int(chk1["d_grp_int"])

    # Stage 2: exact equivalent integer bounds on sum(n_g y_g) replace image epigraph constraints completely!
    img_lo_s2, img_hi_s2 = _exact_l1_int_bounds(poly["a_img"], poly["b_img"], di_int_star)
    tight_img_lo = max(poly["eff_lo"], img_lo_s2)
    tight_img_hi = min(poly["eff_hi"], img_hi_s2)

    s2_nvars = base_cols + 2
    s2_integ = np.zeros(s2_nvars, dtype=int); s2_integ[:base_cols] = 1
    s2_lb = np.zeros(s2_nvars, dtype=np.float64); s2_lb[:base_cols] = lb[:base_cols]
    s2_ub = np.full(s2_nvars, np.inf, dtype=np.float64); s2_ub[:base_cols] = ub[:base_cols]
    s2_base_lhs = list(base_lhs); s2_base_rhs = list(base_rhs)
    s2_base_lhs[0] = float(tight_img_lo); s2_base_rhs[0] = float(tight_img_hi)
    A_s2 = sparse.vstack([base_A_pad2, poly["ep_grp_A"]], format="csc")
    s2_lhs = s2_base_lhs + list(poly["ep_grp_lhs"])
    s2_rhs = s2_base_rhs + list(poly["ep_grp_rhs"])
    c2 = np.zeros(s2_nvars); c2[base_cols] = 1.0; c2[base_cols + 1] = 1.0

    y_inc: Optional[np.ndarray] = y_w1
    chk2: Optional[Dict[str, Any]] = chk1
    s2_closed = (dg_w1 == dg_lb_indep)
    s2_closure_info: Dict[str, Any] = {"closure_reason": "attained_independent_lower_bound"} if s2_closed else {}
    st2 = "optimal" if s2_closed else "numerical_error"
    s2_fail_status = "unverified_optimality"
    sm2: Dict[str, Any] = {}

    if not s2_closed:
        s2_attempts = [(True, max_abs >= 100000), (False, True)]
        used_s2 = []
        for pr_flag, tt_flag in s2_attempts:
            if (pr_flag, tt_flag) in used_s2:
                continue
            used_s2.append((pr_flag, tt_flag))
            res_t, st_t, sm_t = _run_milp(c2, s2_integ, s2_lb, s2_ub, A_s2, s2_lhs, s2_rhs, presolve=pr_flag, tight_tol=tt_flag)
            st2, sm2 = st_t, sm_t
            if st_t == "optimal":
                y_try = np.rint(res_t.x[:D]).astype(np.int64)
                chk_try = _fast_verify_y(y_try)
                if chk_try["feasible"] and int(chk_try["d_img_int"]) == di_int_star and int(chk_try["d_grp_int"]) <= int(chk2["d_grp_int"]):
                    y_inc, chk2 = y_try, chk_try
                    closed_t, cinfo_t = _objective_closed(res_t, int(chk_try["d_grp_int"]), dg_lb_indep)
                    s2_closure_info = cinfo_t
                    if closed_t:
                        s2_closed = True
                        break
                    if cinfo_t.get("closure_reason") == "above_independent_lower_bound_requires_exclusion":
                        break
            elif st_t == "timeout":
                s2_fail_status = "timeout"
                break

        if not s2_closed and st2 != "timeout":
            s2_closed, s2_reason, y_inc, chk2, s2_fail_status = _certify_by_binary_exclusion(
                1, a_grp_v, b_grp_v, dg_lb_indep, m_ca_v, D - m_tr_v,
                s2_base_lhs, s2_base_rhs, y_inc, chk2, "d_grp_int",
                lambda ck: int(ck["d_img_int"]) == di_int_star,
            )
            s2_closure_info["closure_reason"] = s2_reason

    if not s2_closed or y_inc is None or chk2 is None:
        fail_status = "timeout" if (st2 == "timeout" or s2_fail_status == "timeout") else "unverified_optimality"
        return {
            "status": fail_status,
            "verified": False,
            "optimality_verified": False,
            "incumbent_feasible": True,
            "stage_failed": 2,
            "reasons": [s2_closure_info.get("closure_reason", "stage2_optimality_unverified")],
            "stage1_witness_d_img_int": di_int_star,
            "stage1_witness_d_grp_int": dg_w1,
            "incumbent_dev_ca_mask": y_inc,
            "n_backend_calls": backend_calls, **graph_stats,
            "observed_pair_coverage": cov, **sm2,
            "ms_full": (time.perf_counter() - t0) * 1000.0,
        }

    dg_int_star = int(chk2["d_grp_int"])
    t_s12 = (time.perf_counter() - t0) * 1000.0

    # Stage 3: pure binary feasibility polytope with exact integer image AND group bounds!
    grp_lo_s3, grp_hi_s3 = _exact_l1_int_bounds(poly["a_grp"], poly["b_grp"], dg_int_star)
    tight_grp_lo = max(poly["m_ca"], grp_lo_s3)
    tight_grp_hi = min(D - poly["m_tr"], grp_hi_s3)

    s3_integ = np.ones(base_cols, dtype=int)
    s3_lhs = list(base_lhs)
    s3_rhs = list(base_rhs)
    s3_lhs[0] = float(tight_img_lo)
    s3_rhs[0] = float(tight_img_hi)
    s3_lhs[1] = float(tight_grp_lo)
    s3_rhs[1] = float(tight_grp_hi)
    c0 = np.zeros(base_cols, dtype=np.float64)
    lb3, ub3 = lb[:base_cols].copy(), ub[:base_cols].copy()
    s3_queries = 0
    s3_tight = (max_abs >= 100000)
    for g in range(D):
        if y_inc[g] == 0:
            ub3[g] = 0.0
            continue
        if lb3[g] >= 0.5:
            continue
        ub_try = ub3.copy()
        ub_try[g] = 0.0
        s3_queries += 1
        res_q, stq, smq = _run_milp(c0, s3_integ, lb3, ub_try, base_A, s3_lhs, s3_rhs, presolve=True, tight_tol=s3_tight)
        if stq == "optimal":
            y_try = np.rint(res_q.x[:D]).astype(np.int64)
            chk_q = _fast_verify_y(y_try)
            if chk_q["feasible"] and int(chk_q["d_img_int"]) == di_int_star and int(chk_q["d_grp_int"]) == dg_int_star:
                y_inc = y_try
                ub3[g] = 0.0
            else:
                res_q2, stq2, smq2 = _run_milp(c0, s3_integ, lb3, ub_try, base_A, s3_lhs, s3_rhs, presolve=False, tight_tol=True)
                if stq2 == "optimal":
                    y_try2 = np.rint(res_q2.x[:D]).astype(np.int64)
                    chk_q2 = _fast_verify_y(y_try2)
                    if chk_q2["feasible"] and int(chk_q2["d_img_int"]) == di_int_star and int(chk_q2["d_grp_int"]) == dg_int_star:
                        y_inc = y_try2
                        ub3[g] = 0.0
                        continue
                elif stq2 == "infeasible":
                    lb3[g] = 1.0
                    continue
                return {
                    "status": "unverified_optimality" if stq2 == "optimal" else stq2,
                    "verified": False, "optimality_verified": False, "incumbent_feasible": True,
                    "stage_failed": 3,
                    "reasons": ["stage3_probe_verification_failed"],
                    "incumbent_dev_ca_mask": y_inc,
                    "n_backend_calls": backend_calls, "s3_queries": s3_queries,
                    **graph_stats, "observed_pair_coverage": cov, **smq2,
                    "ms_full": (time.perf_counter() - t0) * 1000.0,
                }
        elif stq == "infeasible":
            if max_abs >= 100000:
                res_q2, stq2, smq2 = _run_milp(c0, s3_integ, lb3, ub_try, base_A, s3_lhs, s3_rhs, presolve=False, tight_tol=True)
                if stq2 == "optimal":
                    y_try2 = np.rint(res_q2.x[:D]).astype(np.int64)
                    chk_q2 = _fast_verify_y(y_try2)
                    if chk_q2["feasible"] and int(chk_q2["d_img_int"]) == di_int_star and int(chk_q2["d_grp_int"]) == dg_int_star:
                        y_inc = y_try2
                        ub3[g] = 0.0
                        continue
                    return {
                        "status": "unverified_optimality",
                        "verified": False, "optimality_verified": False, "incumbent_feasible": True,
                        "stage_failed": 3,
                        "reasons": ["stage3_presolve_inconsistency"],
                        "incumbent_dev_ca_mask": y_inc,
                        "n_backend_calls": backend_calls, "s3_queries": s3_queries,
                        **graph_stats, "observed_pair_coverage": cov, **smq2,
                        "ms_full": (time.perf_counter() - t0) * 1000.0,
                    }
                elif stq2 != "infeasible":
                    return {
                        "status": stq2, "verified": False, "optimality_verified": False, "incumbent_feasible": True,
                        "stage_failed": 3, "incumbent_dev_ca_mask": y_inc,
                        "n_backend_calls": backend_calls,
                        "s3_queries": s3_queries, **graph_stats, "observed_pair_coverage": cov, **smq2,
                        "ms_full": (time.perf_counter() - t0) * 1000.0,
                    }
            lb3[g] = 1.0
        else:
            return {
                "status": stq, "verified": False, "optimality_verified": False, "incumbent_feasible": True,
                "stage_failed": 3, "incumbent_dev_ca_mask": y_inc,
                "n_backend_calls": backend_calls,
                "s3_queries": s3_queries, **graph_stats, "observed_pair_coverage": cov, **smq,
                "ms_full": (time.perf_counter() - t0) * 1000.0,
            }

    t_before_verify = (time.perf_counter() - t0) * 1000.0
    vchk = verify_full_3way_split(
        inst, te_arr, y_inc,
        dist_mat=dist_mat, min_sep_m=min_sep_m,
        require_train_classes=req_cls,
        relax_val_t1_classes=rel_cls,
    )
    t_full = (time.perf_counter() - t0) * 1000.0
    if not vchk["feasible"] or vchk["d_img_int"] != di_int_star or vchk["d_grp_int"] != dg_int_star:
        return {
            "status": "numerical_error",
            "verified": False, "optimality_verified": False,
            "reasons": vchk["reasons"] or ["post_solve_objective_mismatch"],
            "n_backend_calls": backend_calls,
            **graph_stats,
            "ms_full": t_full,
        }

    return {
        "status": "optimal",
        "dev_ca_mask": y_inc,
        "L": L,
        **graph_stats,
        "d_img_int": vchk["d_img_int"],
        "d_grp_int": vchk["d_grp_int"],
        "d_img_dev": vchk["d_img_dev"],
        "d_grp_dev": vchk["d_grp_dev"],
        "ms_build": t_build,
        "ms_s12": t_s12,
        "ms_s3": t_before_verify - t_s12,
        "ms_verify": t_full - t_before_verify,
        "ms_full": t_full,
        "s3_queries": s3_queries,
        "n_backend_calls": backend_calls,
        "verified": True,
        "optimality_verified": True,
        "incumbent_feasible": True,
        "stage1_closure": s1_closure_info.get("closure_reason", ""),
        "stage2_closure": s2_closure_info.get("closure_reason", ""),
        "min_sep_m": vchk["min_sep_m"],
        "n_observed_cross_split_pairs": vchk["n_observed_cross_split_pairs"],
        "observed_pair_coverage": cov,
    }


def solve_scalarized_milp(
    inst: Dict[str, Any],
    te_mask: Any,
    w_grp: float = 10.0,
    strong_lex_weight: bool = False,
    time_limit: float = 15.0,
    dist_mat: Optional[Sequence[Sequence[Optional[float]]]] = None,
    min_sep_m: Optional[float] = None,
    require_train_classes: Sequence[int] = (),
    relax_val_t1_classes: Sequence[int] = (),
    _exact_enum_max_d: int = 10,
) -> Dict[str, Any]:
    """Single-solve scalarized MILP comparator.

    When ``strong_lex_weight=True``, sets ``W_img = 2*L*M + 1`` and ``W_grp = 1``,
    guaranteeing exact image-first lexicographic objectives whenever scaled objectives
    fit safely within ``MAX_SOLVER_SAFE_COEFF`` (without deterministic Stage-3 tie-breaking).
    """
    t0 = time.perf_counter()
    parsed, schema_err = _validate_instance_schema(inst)
    if schema_err or parsed is None:
        return {"status": "invalid_input", "reasons": schema_err, "ms": (time.perf_counter() - t0) * 1000.0}

    C, M = parsed["C"], parsed["M"]
    if not strong_lex_weight:
        try:
            w_val_chk = float(w_grp)
        except (TypeError, ValueError):
            return {"status": "invalid_input", "reasons": ["invalid_w_grp"], "ms": (time.perf_counter() - t0) * 1000.0}
        if not math.isfinite(w_val_chk) or w_val_chk < 0.0:
            return {"status": "invalid_input", "reasons": ["negative_or_nonfinite_w_grp"], "ms": (time.perf_counter() - t0) * 1000.0}
    req_cls, e_req = _validate_class_index_seq(require_train_classes, C, "require_train_classes")
    rel_cls, e_rel = _validate_class_index_seq(relax_val_t1_classes, C, "relax_val_t1_classes")
    if e_req or e_rel:
        return {"status": "invalid_input", "reasons": e_req + e_rel, "ms": (time.perf_counter() - t0) * 1000.0}

    mat, cov, d_err = _validate_dist_matrix(dist_mat, M, min_sep_m)
    if d_err:
        return {"status": "invalid_input", "reasons": d_err, "ms": (time.perf_counter() - t0) * 1000.0}

    te_arr, mask_err = _check_binary_vector(te_mask, M, "te_mask")
    if mask_err or te_arr is None:
        return {"status": "invalid_input", "reasons": mask_err, "ms": (time.perf_counter() - t0) * 1000.0}

    ok_te, reasons = validate_fixed_test(inst, te_arr, relax_val_t1_classes=rel_cls)
    if not ok_te:
        return {"status": "invalid_fixed_test", "reasons": reasons, "ms": (time.perf_counter() - t0) * 1000.0}

    poly, p_err, p_reasons = _build_dev_polytope(
        parsed, te_arr, mat=mat, min_sep_m=min_sep_m,
        require_train_classes=req_cls, relax_val_t1_classes=rel_cls,
        include_epigraphs=True, require_observed_cross_split=True,
    )
    if p_err or poly is None:
        if p_err == "unobserved_cross_split":
            dis_st, dis_r, _ = _disambiguate_sparse_infeasible(
                parsed, te_arr, mat, min_sep_m, req_cls, rel_cls, time_limit
            )
            return {"status": dis_st, "verified": False, "min_sep_m": None, "reasons": dis_r or p_reasons, "ms": (time.perf_counter() - t0) * 1000.0}
        return {"status": p_err or "infeasible", "verified": False, "min_sep_m": None, "reasons": p_reasons, "ms": (time.perf_counter() - t0) * 1000.0}

    D, base_cols, L, n_vars = poly["D"], poly["base_cols"], poly["L"], poly["n_vars"]
    max_abs = int(poly["max_abs"])
    c = np.zeros(n_vars)
    W_img = 1
    w_frac = Fraction(0, 1)
    if strong_lex_weight:
        W_img = 2 * L * M + 1
        max_d_img = max(
            abs(poly["a_img"] - poly["b_img"]),
            abs(2 * L * poly["eff_lo"] - poly["a_img"] - poly["b_img"]),
            abs(2 * L * poly["eff_hi"] - poly["a_img"] - poly["b_img"]),
        )
        max_d_grp = max(
            abs(poly["a_grp"] - poly["b_grp"]),
            abs(2 * L * poly["m_ca"] - poly["a_grp"] - poly["b_grp"]),
            abs(2 * L * (D - poly["m_tr"]) - poly["a_grp"] - poly["b_grp"]),
        )
        max_obj = W_img * max_d_img + max_d_grp
        if max_obj > MAX_SOLVER_SAFE_COEFF or max_obj > MAX_SAFE_INT:
            return {"status": "numerical_error", "verified": False, "optimality_verified": False, "incumbent_feasible": False, "reasons": ["strong_weight_overflow"], "ms": (time.perf_counter() - t0) * 1000.0}
        c[base_cols] = float(W_img)
        c[base_cols + 1] = float(W_img)
        c[base_cols + 2] = 1.0
        c[base_cols + 3] = 1.0
    else:
        w_frac = Fraction(str(float(w_grp)))
        c[base_cols] = 1.0
        c[base_cols + 1] = 1.0
        c[base_cols + 2] = float(w_grp)
        c[base_cols + 3] = float(w_grp)

    # Exact backend-independent enumeration for tiny D <= _exact_enum_max_d (both strong & weighted)
    if _exact_enum_max_d > 0 and D <= _exact_enum_max_d:
        if strong_lex_weight:
            r_ex = solve_integerized_3stage_milp(
                inst, te_arr, time_limit=time_limit, dist_mat=dist_mat, min_sep_m=min_sep_m,
                require_train_classes=req_cls, relax_val_t1_classes=rel_cls,
                _exact_enum_max_d=_exact_enum_max_d,
            )
            r_ex["ms"] = (time.perf_counter() - t0) * 1000.0
            return r_ex
        best_key = None
        best_y_ex = None
        best_vchk_ex = None
        any_unobs_ex = False
        for mask_int in range(1 << D):
            y_e = np.array([(mask_int >> j) & 1 for j in range(D)], dtype=np.int64)
            v_e = verify_full_3way_split(
                inst, te_arr, y_e, dist_mat=dist_mat, min_sep_m=min_sep_m,
                require_train_classes=req_cls, relax_val_t1_classes=rel_cls,
            )
            if v_e["feasible"]:
                obj_e = Fraction(int(v_e["d_img_int"])) + w_frac * int(v_e["d_grp_int"])
                key_e = (obj_e, int(v_e["d_img_int"]), int(v_e["d_grp_int"]), tuple(int(x) for x in y_e))
                if best_key is None or key_e < best_key:
                    best_key = key_e
                    best_y_ex = y_e
                    best_vchk_ex = v_e
            elif v_e.get("reasons") == ["no_observed_cross_split_pairs"]:
                any_unobs_ex = True
        t_ex = (time.perf_counter() - t0) * 1000.0
        if best_y_ex is None or best_vchk_ex is None:
            st_e = "unobserved_cross_split" if any_unobs_ex else "infeasible"
            r_e = ["no_observed_cross_split_pair_exceeding_threshold"] if any_unobs_ex else ["exact_enumeration_infeasible"]
            return {
                "status": st_e, "verified": False, "optimality_verified": False, "incumbent_feasible": False,
                "min_sep_m": None, "reasons": r_e, "observed_pair_coverage": cov, "ms": t_ex,
            }
        return {
            "status": "optimal",
            "dev_ca_mask": best_y_ex,
            "d_img_int": best_vchk_ex["d_img_int"],
            "d_grp_int": best_vchk_ex["d_grp_int"],
            "d_img_dev": best_vchk_ex["d_img_dev"],
            "d_grp_dev": best_vchk_ex["d_grp_dev"],
            "min_sep_m": best_vchk_ex["min_sep_m"],
            "n_observed_cross_split_pairs": best_vchk_ex["n_observed_cross_split_pairs"],
            "ms_build": 0.0,
            "ms": t_ex,
            "verified": True,
            "optimality_verified": True,
            "incumbent_feasible": True,
            "observed_pair_coverage": cov,
        }

    t_build = (time.perf_counter() - t0) * 1000.0
    A_sc = poly["full_A"]
    sc_lhs, sc_rhs = poly["full_lhs"], poly["full_rhs"]
    di_lb_indep = _exact_l1_indep_lb(L, poly["a_img"], poly["b_img"], poly["eff_lo"], poly["eff_hi"])
    dg_lb_indep = _exact_l1_indep_lb(L, poly["a_grp"], poly["b_grp"], poly["m_ca"], D - poly["m_tr"])
    sc_lb_indep = (W_img * di_lb_indep + dg_lb_indep) if strong_lex_weight else None

    attempts = [(True, max_abs >= 100000), (False, True)]
    used_sc = []
    res = None
    st = "numerical_error"
    smeta: Dict[str, Any] = {}
    vchk = None
    y = None
    sc_closed = False

    for pr_flag, tt_flag in attempts:
        if (pr_flag, tt_flag) in used_sc:
            continue
        used_sc.append((pr_flag, tt_flag))
        opts_sc: Dict[str, Any] = {"mip_rel_gap": 0.0, "time_limit": time_limit}
        if not pr_flag:
            opts_sc["presolve"] = False
        if tt_flag:
            opts_sc.update({"mip_abs_gap": 0.0, "mip_feasibility_tolerance": 1e-9, "primal_feasibility_tolerance": 1e-9, "dual_feasibility_tolerance": 1e-9})
        with warnings.catch_warnings():
            warnings.filterwarnings("ignore", message="Unrecognized options detected", category=RuntimeWarning)
            res_t = milp(
                c, integrality=poly["integ"], bounds=Bounds(poly["lb"], poly["ub"]),
                constraints=LinearConstraint(A_sc, sc_lhs, sc_rhs),
                options=opts_sc,
            )
        st_t, sm_t = _map_highs_status(res_t)
        res, st, smeta = res_t, st_t, sm_t
        if st_t == "optimal":
            y_t = np.rint(res_t.x[:D]).astype(np.int64)
            vchk_t = verify_full_3way_split(
                inst, te_arr, y_t, dist_mat=dist_mat, min_sep_m=min_sep_m,
                require_train_classes=req_cls, relax_val_t1_classes=rel_cls,
            )
            if vchk_t["feasible"]:
                y, vchk = y_t, vchk_t
                if strong_lex_weight and sc_lb_indep is not None:
                    act_sc = W_img * int(vchk_t["d_img_int"]) + int(vchk_t["d_grp_int"])
                    ok_cl, cinfo_sc = _objective_closed(res_t, act_sc, sc_lb_indep)
                    if ok_cl:
                        sc_closed = True
                        break
                    # Whenever incumbent exceeds independent LB (even if HiGHS epigraph fun/dual drifted),
                    # certify or tighten directly via pure-binary exclusion without continuous epigraph vars.
                    if act_sc > sc_lb_indep:
                        den = 2 * L
                        cur_y, cur_vchk = y_t, vchk_t

                        def _probe_pure_bin(lo0, hi0, lo1, hi1):
                            if lo0 > hi0 or lo1 > hi1:
                                return "infeasible", None, None
                            lp = list(poly["base_lhs"]); rp = list(poly["base_rhs"])
                            lp[0] = float(lo0); rp[0] = float(hi0)
                            lp[1] = float(lo1); rp[1] = float(hi1)
                            with warnings.catch_warnings():
                                warnings.filterwarnings("ignore", message="Unrecognized options detected", category=RuntimeWarning)
                                re_p = milp(
                                    np.zeros(base_cols), integrality=np.ones(base_cols, dtype=int),
                                    bounds=Bounds(poly["lb"][:base_cols], poly["ub"][:base_cols]),
                                    constraints=LinearConstraint(poly["base_A"], lp, rp),
                                    options={"mip_rel_gap": 0.0, "time_limit": time_limit, "presolve": False,
                                             "mip_abs_gap": 0.0, "mip_feasibility_tolerance": 1e-9,
                                             "primal_feasibility_tolerance": 1e-9, "dual_feasibility_tolerance": 1e-9},
                                )
                            st_p, _ = _map_highs_status(re_p)
                            if st_p == "infeasible":
                                return "infeasible", None, None
                            if st_p == "optimal":
                                yp = np.rint(re_p.x[:D]).astype(np.int64)
                                vp = verify_full_3way_split(
                                    inst, te_arr, yp, dist_mat=dist_mat, min_sep_m=min_sep_m,
                                    require_train_classes=req_cls, relax_val_t1_classes=rel_cls,
                                )
                                if vp["feasible"]:
                                    return "optimal", yp, vp
                            return "failed", None, None

                        # Step A: certify / tighten Stage-1 image deviation
                        ok_s1 = (int(cur_vchk["d_img_int"]) <= di_lb_indep)
                        if not ok_s1:
                            lo_o, hi_o = di_lb_indep, int(cur_vchk["d_img_int"]) - 1
                            st_1, yp1, vp1 = _probe_pure_bin(
                                max(poly["eff_lo"], (poly["a_img"] + poly["b_img"] - hi_o + den - 1) // den),
                                min(poly["eff_hi"], (poly["a_img"] + poly["b_img"] + hi_o) // den),
                                poly["m_ca"], D - poly["m_tr"],
                            )
                            if st_1 == "infeasible":
                                ok_s1 = True
                            elif st_1 == "optimal" and vp1 is not None and int(vp1["d_img_int"]) <= hi_o:
                                cur_y, cur_vchk = yp1, vp1
                                hi_o = int(cur_vchk["d_img_int"]) - 1
                                for _ in range(32):
                                    if int(cur_vchk["d_img_int"]) <= di_lb_indep or lo_o > hi_o:
                                        ok_s1 = True
                                        break
                                    mid_o = (lo_o + hi_o) // 2
                                    stm, ypm, vpm = _probe_pure_bin(
                                        max(poly["eff_lo"], (poly["a_img"] + poly["b_img"] - mid_o + den - 1) // den),
                                        min(poly["eff_hi"], (poly["a_img"] + poly["b_img"] + mid_o) // den),
                                        poly["m_ca"], D - poly["m_tr"],
                                    )
                                    if stm == "infeasible":
                                        lo_o = mid_o + 1
                                    elif stm == "optimal" and vpm is not None and int(vpm["d_img_int"]) <= mid_o:
                                        cur_y, cur_vchk = ypm, vpm
                                        hi_o = min(hi_o, int(cur_vchk["d_img_int"]) - 1)
                                    else:
                                        break
                                if int(cur_vchk["d_img_int"]) <= di_lb_indep or lo_o > hi_o:
                                    ok_s1 = True

                        # Step B: certify / tighten Stage-2 group deviation at optimal Stage-1 image deviation
                        ok_s2 = False
                        if ok_s1:
                            di_cur = int(cur_vchk["d_img_int"])
                            lo_i = max(poly["eff_lo"], (poly["a_img"] + poly["b_img"] - di_cur + den - 1) // den)
                            hi_i = min(poly["eff_hi"], (poly["a_img"] + poly["b_img"] + di_cur) // den)
                            if int(cur_vchk["d_grp_int"]) <= dg_lb_indep:
                                ok_s2 = True
                            else:
                                lo_g, hi_g = dg_lb_indep, int(cur_vchk["d_grp_int"]) - 1
                                st_2, yp2, vp2 = _probe_pure_bin(
                                    lo_i, hi_i,
                                    max(poly["m_ca"], (poly["a_grp"] + poly["b_grp"] - hi_g + den - 1) // den),
                                    min(D - poly["m_tr"], (poly["a_grp"] + poly["b_grp"] + hi_g) // den),
                                )
                                if st_2 == "infeasible":
                                    ok_s2 = True
                                elif st_2 == "optimal" and vp2 is not None and int(vp2["d_img_int"]) == di_cur and int(vp2["d_grp_int"]) <= hi_g:
                                    cur_y, cur_vchk = yp2, vp2
                                    hi_g = int(cur_vchk["d_grp_int"]) - 1
                                    for _ in range(32):
                                        if int(cur_vchk["d_grp_int"]) <= dg_lb_indep or lo_g > hi_g:
                                            ok_s2 = True
                                            break
                                        mid_g = (lo_g + hi_g) // 2
                                        stm, ypm, vpm = _probe_pure_bin(
                                            lo_i, hi_i,
                                            max(poly["m_ca"], (poly["a_grp"] + poly["b_grp"] - mid_g + den - 1) // den),
                                            min(D - poly["m_tr"], (poly["a_grp"] + poly["b_grp"] + mid_g) // den),
                                        )
                                        if stm == "infeasible":
                                            lo_g = mid_g + 1
                                        elif stm == "optimal" and vpm is not None and int(vpm["d_img_int"]) == di_cur and int(vpm["d_grp_int"]) <= mid_g:
                                            cur_y, cur_vchk = ypm, vpm
                                            hi_g = min(hi_g, int(cur_vchk["d_grp_int"]) - 1)
                                        else:
                                            break
                                    if int(cur_vchk["d_grp_int"]) <= dg_lb_indep or lo_g > hi_g:
                                        ok_s2 = True

                        y, vchk = cur_y, cur_vchk
                        if ok_s1 and ok_s2:
                            sc_closed = True
                            break
                else:
                    # Ordinary weighted scalarization: certify via independent analytical lower bound,
                    # and when above LB, certify / tighten via pure-binary union-of-boxes exclusion
                    # (never trusting HiGHS epigraph dual bounds alone on ill-conditioned scales).
                    act_frac = Fraction(int(vchk_t["d_img_int"])) + w_frac * int(vchk_t["d_grp_int"])
                    w_lb_indep = Fraction(di_lb_indep) + w_frac * dg_lb_indep
                    if act_frac <= w_lb_indep:
                        sc_closed = True
                        break

                    den = 2 * L
                    cur_y, cur_vchk, cur_act = y_t, vchk_t, act_frac

                    def _probe_pure_bin_w(lo0: int, hi0: int, lo1: int, hi1: int):
                        if lo0 > hi0 or lo1 > hi1:
                            return "infeasible", None, None
                        lp = list(poly["base_lhs"]); rp = list(poly["base_rhs"])
                        lp[0] = float(lo0); rp[0] = float(hi0)
                        lp[1] = float(lo1); rp[1] = float(hi1)
                        with warnings.catch_warnings():
                            warnings.filterwarnings("ignore", message="Unrecognized options detected", category=RuntimeWarning)
                            re_p = milp(
                                np.zeros(base_cols), integrality=np.ones(base_cols, dtype=int),
                                bounds=Bounds(poly["lb"][:base_cols], poly["ub"][:base_cols]),
                                constraints=LinearConstraint(poly["base_A"], lp, rp),
                                options={"mip_rel_gap": 0.0, "time_limit": time_limit, "presolve": False,
                                         "mip_abs_gap": 0.0, "mip_feasibility_tolerance": 1e-9,
                                         "primal_feasibility_tolerance": 1e-9, "dual_feasibility_tolerance": 1e-9},
                            )
                        st_p, _ = _map_highs_status(re_p)
                        if st_p == "infeasible":
                            return "infeasible", None, None
                        if st_p == "optimal":
                            yp = np.rint(re_p.x[:D]).astype(np.int64)
                            vp = verify_full_3way_split(
                                inst, te_arr, yp, dist_mat=dist_mat, min_sep_m=min_sep_m,
                                require_train_classes=req_cls, relax_val_t1_classes=rel_cls,
                            )
                            if vp["feasible"]:
                                return "optimal", yp, vp
                        return "failed", None, None

                    # Achievable integer d_grp_int levels across k in [m_ca, D - m_tr]
                    if w_frac == 0:
                        g_levels = [max(
                            abs(poly["a_grp"] - poly["b_grp"]),
                            abs(2 * L * poly["m_ca"] - poly["a_grp"] - poly["b_grp"]),
                            abs(2 * L * (D - poly["m_tr"]) - poly["a_grp"] - poly["b_grp"]),
                        )]
                    else:
                        g_levels = sorted({
                            abs(L * k - poly["a_grp"]) + abs(L * k - poly["b_grp"])
                            for k in range(poly["m_ca"], D - poly["m_tr"] + 1)
                        })

                    all_excl_ok = True
                    n_box_probes = 0
                    max_box_probes = 128
                    for g_val in g_levels:
                        if cur_act <= w_lb_indep:
                            break
                        if w_frac * g_val + di_lb_indep >= cur_act:
                            break
                        while True:
                            if w_frac * g_val + di_lb_indep >= cur_act:
                                break
                            rem_f = cur_act - w_frac * g_val
                            rem_max = (rem_f.numerator - 1) // rem_f.denominator
                            if rem_max < di_lb_indep:
                                break
                            lo_i = max(poly["eff_lo"], (poly["a_img"] + poly["b_img"] - rem_max + den - 1) // den)
                            hi_i = min(poly["eff_hi"], (poly["a_img"] + poly["b_img"] + rem_max) // den)
                            lo_g = max(poly["m_ca"], (poly["a_grp"] + poly["b_grp"] - g_val + den - 1) // den)
                            hi_g = min(D - poly["m_tr"], (poly["a_grp"] + poly["b_grp"] + g_val) // den)
                            if lo_i > hi_i or lo_g > hi_g:
                                break
                            n_box_probes += 1
                            if n_box_probes > max_box_probes or (time.perf_counter() - t0) > time_limit:
                                all_excl_ok = False
                                break
                            stp, ypp, vpp = _probe_pure_bin_w(lo_i, hi_i, lo_g, hi_g)
                            if stp == "infeasible":
                                break
                            if stp == "optimal" and vpp is not None:
                                new_act = Fraction(int(vpp["d_img_int"])) + w_frac * int(vpp["d_grp_int"])
                                if new_act < cur_act:
                                    cur_y, cur_vchk, cur_act = ypp, vpp, new_act
                                    # Binary-search d_img inside [lo_g, hi_g] to jump quickly to slice optimum
                                    lo_o = di_lb_indep
                                    rem_f2 = cur_act - w_frac * g_val
                                    hi_o = (rem_f2.numerator - 1) // rem_f2.denominator
                                    for _ in range(32):
                                        if lo_o > hi_o or (time.perf_counter() - t0) > time_limit:
                                            break
                                        mid_o = (lo_o + hi_o) // 2
                                        lo_im = max(poly["eff_lo"], (poly["a_img"] + poly["b_img"] - mid_o + den - 1) // den)
                                        hi_im = min(poly["eff_hi"], (poly["a_img"] + poly["b_img"] + mid_o) // den)
                                        stm, ypm, vpm = _probe_pure_bin_w(lo_im, hi_im, lo_g, hi_g)
                                        if stm == "infeasible":
                                            lo_o = mid_o + 1
                                        elif stm == "optimal" and vpm is not None:
                                            act_m = Fraction(int(vpm["d_img_int"])) + w_frac * int(vpm["d_grp_int"])
                                            if act_m < cur_act:
                                                cur_y, cur_vchk, cur_act = ypm, vpm, act_m
                                            hi_o = min(mid_o - 1, int(vpm["d_img_int"]) - 1)
                                        else:
                                            all_excl_ok = False
                                            break
                                    if not all_excl_ok:
                                        break
                                    continue
                                all_excl_ok = False
                                break
                            all_excl_ok = False
                            break
                        if not all_excl_ok:
                            break

                    y, vchk = cur_y, cur_vchk
                    if all_excl_ok:
                        sc_closed = True
                        break
        elif st_t == "infeasible":
            if max_abs < 100000:
                break
        elif st_t == "timeout":
            break

    t_full = (time.perf_counter() - t0) * 1000.0
    if st != "optimal" or y is None or vchk is None:
        if st == "infeasible" and mat is not None and min_sep_m is not None and cov.get("coverage_ratio", 1.0) < 1.0:
            dis_st, dis_r, _ = _disambiguate_sparse_infeasible(
                parsed, te_arr, mat, min_sep_m, req_cls, rel_cls, time_limit
            )
            return {"status": dis_st, "verified": False, "min_sep_m": None, "reasons": dis_r, **smeta, "ms": t_full}
        return {"status": st if st != "optimal" else "numerical_error", "verified": False, "min_sep_m": None, **smeta, "ms": t_full}
    if not sc_closed:
        return {
            "status": "unverified_optimality",
            "verified": False,
            "optimality_verified": False,
            "incumbent_feasible": True,
            "reasons": ["scalarized_objective_dual_mismatch"],
            "incumbent_dev_ca_mask": y,
            "d_img_int": vchk["d_img_int"],
            "d_grp_int": vchk["d_grp_int"],
            "ms": t_full,
        }
    return {
        "status": "optimal",
        "dev_ca_mask": y,
        "d_img_int": vchk["d_img_int"],
        "d_grp_int": vchk["d_grp_int"],
        "d_img_dev": vchk["d_img_dev"],
        "d_grp_dev": vchk["d_grp_dev"],
        "min_sep_m": vchk["min_sep_m"],
        "n_observed_cross_split_pairs": vchk["n_observed_cross_split_pairs"],
        "ms_build": t_build,
        "ms": t_full,
        "verified": True,
        "optimality_verified": True,
        "incumbent_feasible": True,
        "observed_pair_coverage": cov,
    }


def find_critical_separation(
    inst: Dict[str, Any],
    te_mask: Any,
    dist_mat: Sequence[Sequence[Optional[float]]],
    require_train_classes: Sequence[int] = (),
    relax_val_t1_classes: Sequence[int] = (),
    time_limit: float = 15.0,
    probe_fn: Optional[Any] = None,
) -> Dict[str, Any]:
    """Binary-search exact maximum achievable minimum camera separation b* via pure feasibility probes.

    Guarantees:
      - Includes ``d == 0.0`` edges so coinciding coordinates yield ``b* = 0.0`` instead of
        being silently skipped.
      - Returns ``status="unestimable"`` when no observed comparable pairs exist (never ``inf``).
      - Updates the infeasible upper bound *only* on certified ``status == "infeasible"``.
        Any ``timeout``, ``numerical_error``, or ``invalid_input`` is propagated immediately
        together with known lower/upper bounds and the last feasible witness.
    """
    t0 = time.perf_counter()
    parsed, schema_err = _validate_instance_schema(inst)
    if schema_err or parsed is None:
        return {"status": "invalid_input", "reasons": schema_err, "max_achievable_sep_m": None, "ms": (time.perf_counter() - t0) * 1000.0}

    M, C = parsed["M"], parsed["C"]
    req_cls, e_req = _validate_class_index_seq(require_train_classes, C, "require_train_classes")
    rel_cls, e_rel = _validate_class_index_seq(relax_val_t1_classes, C, "relax_val_t1_classes")
    if e_req or e_rel:
        return {"status": "invalid_input", "reasons": e_req + e_rel, "max_achievable_sep_m": None, "ms": (time.perf_counter() - t0) * 1000.0}

    mat, cov, d_err = _validate_dist_matrix(dist_mat, M, 0.0)
    if d_err or mat is None:
        return {"status": "invalid_input", "reasons": d_err, "max_achievable_sep_m": None, "ms": (time.perf_counter() - t0) * 1000.0}

    te_arr, mask_err = _check_binary_vector(te_mask, M, "te_mask")
    if mask_err or te_arr is None:
        return {"status": "invalid_input", "reasons": mask_err, "max_achievable_sep_m": None, "ms": (time.perf_counter() - t0) * 1000.0}

    ok_te, reasons = validate_fixed_test(inst, te_arr, relax_val_t1_classes=rel_cls)
    if not ok_te:
        return {"status": "invalid_fixed_test", "reasons": reasons, "max_achievable_sep_m": None, "ms": (time.perf_counter() - t0) * 1000.0}

    # Comparable pairs: off-diagonal pairs with at least one development group (dev-dev or dev-test)
    edges = sorted({
        float(mat[i, j])
        for i in range(M)
        for j in range(i + 1, M)
        if math.isfinite(mat[i, j]) and (te_arr[i] == 0 or te_arr[j] == 0)
    })
    if not edges:
        return {
            "status": "unestimable",
            "reasons": ["no_observed_comparable_pairs"],
            "max_achievable_sep_m": None,
            "observed_pair_coverage": cov,
            "n_threshold_probes": 0,
            "n_backend_calls": 0,
            "ms": (time.perf_counter() - t0) * 1000.0,
        }

    runner = probe_fn if probe_fn is not None else check_split_feasibility

    # Baseline check (unconstrained spatially, min_sep_m=None)
    base = runner(
        inst, te_arr, time_limit=time_limit, dist_mat=dist_mat, min_sep_m=None,
        require_train_classes=req_cls, relax_val_t1_classes=rel_cls,
    )
    n_probes = 1
    n_backend = int(base.get("n_backend_calls", 1))
    if base.get("status") not in ("feasible", "optimal"):
        return {
            "status": base.get("status", "numerical_error"),
            "reasons": base.get("reasons", []),
            "solver_message": base.get("solver_message", ""),
            "max_achievable_sep_m": None,
            "known_lower_bound_m": None,
            "known_upper_bound_m": None,
            "observed_pair_coverage": cov,
            "n_threshold_probes": n_probes,
            "n_backend_calls": n_backend,
            "ms": (time.perf_counter() - t0) * 1000.0,
        }

    lo, hi = 0, len(edges) - 1
    first_infeas_idx: Optional[int] = None
    last_feas_res = base
    known_lb: Optional[float] = None
    known_ub: Optional[float] = None

    while lo <= hi:
        mid = (lo + hi) // 2
        thr = edges[mid]
        n_probes += 1
        r = runner(
            inst, te_arr, time_limit=time_limit, dist_mat=dist_mat, min_sep_m=thr,
            require_train_classes=req_cls, relax_val_t1_classes=rel_cls,
        )
        n_backend += int(r.get("n_backend_calls", 1))
        rst = r.get("status")
        if rst in ("feasible", "optimal"):
            last_feas_res = r
            known_lb = thr
            lo = mid + 1
        elif rst == "infeasible":
            first_infeas_idx = mid
            known_ub = thr
            hi = mid - 1
        elif rst == "unobserved_cross_split":
            # No observed cross-split pair exceeds thr; cannot certify unboundedness or an exact upper bound
            return {
                "status": "partial_observation",
                "reasons": r.get("reasons", []) or ["unobserved_cross_split_at_threshold"],
                "max_achievable_sep_m": None,
                "failed_threshold_m": thr,
                "known_lower_bound_m": known_lb,
                "known_upper_bound_m": known_ub,
                "last_feasible_witness": last_feas_res if known_lb is not None else None,
                "observed_pair_coverage": cov,
                "n_threshold_probes": n_probes,
                "n_backend_calls": n_backend,
                "ms": (time.perf_counter() - t0) * 1000.0,
            }
        else:
            # Propagate timeout / numerical_error / invalid_input immediately; NEVER shrink upper bound!
            return {
                "status": rst or "numerical_error",
                "reasons": r.get("reasons", []),
                "solver_message": r.get("solver_message", ""),
                "max_achievable_sep_m": None,
                "failed_threshold_m": thr,
                "known_lower_bound_m": known_lb,
                "known_upper_bound_m": known_ub,
                "last_feasible_witness": last_feas_res,
                "observed_pair_coverage": cov,
                "n_threshold_probes": n_probes,
                "n_backend_calls": n_backend,
                "ms": (time.perf_counter() - t0) * 1000.0,
            }

    if first_infeas_idx is None:
        return {
            "status": "unbounded_on_observed_pairs",
            "max_achievable_sep_m": None,
            "known_lower_bound_m": edges[-1],
            "known_upper_bound_m": None,
            "last_feasible_witness": last_feas_res,
            "observed_pair_coverage": cov,
            "n_threshold_probes": n_probes,
            "n_backend_calls": n_backend,
            "ms": (time.perf_counter() - t0) * 1000.0,
        }

    return {
        "status": "optimal",
        "max_achievable_sep_m": edges[first_infeas_idx],
        "known_lower_bound_m": known_lb,
        "known_upper_bound_m": edges[first_infeas_idx],
        "last_feasible_witness": last_feas_res,
        "observed_pair_coverage": cov,
        "n_threshold_probes": n_probes,
        "n_backend_calls": n_backend,
        "ms": (time.perf_counter() - t0) * 1000.0,
    }


def repaired_greedy_budgeted(
    inst: Dict[str, Any],
    te_mask: Any,
    seed: int = 0,
    max_evals: int = 6000,
    dist_mat: Optional[Sequence[Sequence[Optional[float]]]] = None,
    min_sep_m: Optional[float] = None,
    require_train_classes: Sequence[int] = (),
) -> Dict[str, Any]:
    """Stratified greedy + multi-start randomized local-search repair heuristic (fixed evaluation cap).

    Does not guarantee global optimality, deterministic optimality across seeds, or
    infeasibility certificates.
    """
    t0 = time.perf_counter()
    parsed, schema_err = _validate_instance_schema(inst)
    if schema_err or parsed is None:
        return {"naive_feasible": False, "repaired_feasible": False, "stop_reason": "invalid_input"}
    C, M = parsed["C"], parsed["M"]
    req_cls, e_req = _validate_class_index_seq(require_train_classes, C, "require_train_classes")
    if e_req:
        return {"naive_feasible": False, "repaired_feasible": False, "stop_reason": "invalid_input"}
    mat, _, d_err = _validate_dist_matrix(dist_mat, M, min_sep_m)
    if d_err:
        return {"naive_feasible": False, "repaired_feasible": False, "stop_reason": "invalid_input"}
    te_arr, mask_err = _check_binary_vector(te_mask, M, "te_mask")
    if mask_err or te_arr is None:
        return {"naive_feasible": False, "repaired_feasible": False, "stop_reason": "invalid_input"}
    ok_te, _ = validate_fixed_test(inst, te_arr)
    if not ok_te:
        return {"naive_feasible": False, "repaired_feasible": False, "stop_reason": "invalid_fixed_test"}

    N = parsed["N"]
    sizes, cp_all = parsed["sizes"], parsed["class_presence"]
    r_tr, r_ca, _ = parsed["ratios"]
    tol = parsed["tol"]
    m_tr, m_ca, _ = parsed["min_groups"]
    dev_idx = np.where(te_arr == 0)[0]
    D = len(dev_idx)
    n_dev = sizes[dev_idx]
    N_dev = int(n_dev.sum())
    cp_dev = cp_all[dev_idx]
    a_dev = (cp_dev > 0).astype(np.int64)
    Hc = np.sum(cp_all > 0, axis=0)
    Nc = np.sum(cp_all, axis=0)
    t1_cls = np.where(Hc >= 3)[0]
    t2_cls = np.where((Hc >= 6) & (Nc >= 90))[0]
    dev_tot_a = a_dev.sum(axis=0)
    ca_lo, ca_hi = exact_int_bounds(r_ca, tol, N)
    tr_lo, tr_hi = exact_int_bounds(r_tr, tol, N)
    lo_n = max(ca_lo, N_dev - tr_hi)
    hi_n = min(ca_hi, N_dev - tr_lo)

    dev_pos = {int(g): idx for idx, g in enumerate(dev_idx)}
    comps = _spatial_components_from_mat(M, mat, min_sep_m)
    forced_val: List[int] = []
    free_units: List[List[int]] = []
    for comp in comps:
        members = [dev_pos[g] for g in comp if g in dev_pos]
        if not members:
            continue
        if any(te_arr[g] == 1 for g in comp):
            forced_val.extend(members)
        else:
            free_units.append(members)
    U = len(free_units)
    unit_sizes = np.array([int(n_dev[u].sum()) for u in free_units], dtype=np.int64)

    def expand(u_mask: np.ndarray) -> np.ndarray:
        y = np.zeros(D, dtype=np.int64)
        for idx in forced_val:
            y[idx] = 1
        for ui, flag in enumerate(u_mask):
            if flag == 1:
                y[free_units[ui]] = 1
        return y

    def penalty(y: np.ndarray) -> float:
        n_ca = int(n_dev[y == 1].sum())
        g_ca = int(y.sum())
        pen = 0.0
        if n_ca < lo_n:
            pen += 50.0 * (lo_n - n_ca)
        elif n_ca > hi_n:
            pen += 50.0 * (n_ca - hi_n)
        if g_ca < m_ca:
            pen += 500.0 * (m_ca - g_ca)
        elif g_ca > D - m_tr:
            pen += 500.0 * (g_ca - (D - m_tr))
        ca_a = a_dev[y == 1].sum(axis=0) if g_ca > 0 else np.zeros(C, dtype=np.int64)
        ca_q = cp_dev[y == 1].sum(axis=0) if g_ca > 0 else np.zeros(C, dtype=np.int64)
        for c in t1_cls:
            if ca_a[c] < 1:
                pen += 2000.0 * (1 - ca_a[c])
            if ca_a[c] > dev_tot_a[c] - 1:
                pen += 2000.0 * (ca_a[c] - (dev_tot_a[c] - 1))
        for c in t2_cls:
            if ca_a[c] < 2:
                pen += 2000.0 * (2 - ca_a[c])
            if ca_q[c] < 30:
                pen += 100.0 * (30 - ca_q[c])
        for c in req_cls:
            if ca_a[c] > dev_tot_a[c] - 1:
                pen += 3000.0
        return pen

    tgt_ca = float(r_ca * N)
    u_naive = np.zeros(U, dtype=np.int64)
    cur_n = int(n_dev[forced_val].sum()) if forced_val else 0
    for ui in np.argsort(-unit_sizes):
        if abs((cur_n + int(unit_sizes[ui])) - tgt_ca) <= abs(cur_n - tgt_ca):
            u_naive[ui] = 1
            cur_n += int(unit_sizes[ui])
    y_naive = expand(u_naive)
    chk_naive = verify_full_3way_split(
        inst, te_arr, y_naive, dist_mat=dist_mat, min_sep_m=min_sep_m, require_train_classes=req_cls
    )
    ms_naive = (time.perf_counter() - t0) * 1000.0

    rng = np.random.default_rng(seed)
    evals = 0
    first_feas_ms = None
    first_feas_evals = None
    best_chk = None
    best_y = None
    if chk_naive["feasible"]:
        first_feas_ms = ms_naive
        first_feas_evals = 1
        best_chk = chk_naive
        best_y = y_naive

    while evals < max_evals and U > 0:
        u = np.zeros(U, dtype=np.int64)
        cur_n = int(n_dev[forced_val].sum()) if forced_val else 0
        for ui in rng.permutation(U):
            if abs((cur_n + int(unit_sizes[ui])) - tgt_ca) <= abs(cur_n - tgt_ca):
                u[ui] = 1
                cur_n += int(unit_sizes[ui])
        y = expand(u)
        cur_p = penalty(y)
        evals += 1

        for _ in range(250):
            if evals >= max_evals or cur_p == 0.0:
                break
            cand_u = u.copy()
            if rng.random() < 0.65:
                idx = int(rng.integers(0, U))
                cand_u[idx] = 1 - cand_u[idx]
            else:
                ones = np.where(u == 1)[0]
                zeros = np.where(u == 0)[0]
                if len(ones) > 0 and len(zeros) > 0:
                    cand_u[int(rng.choice(ones))] = 0
                    cand_u[int(rng.choice(zeros))] = 1
            cand_y = expand(cand_u)
            p_new = penalty(cand_y)
            evals += 1
            if p_new <= cur_p:
                u, y, cur_p = cand_u, cand_y, p_new

        if cur_p == 0.0:
            chk = verify_full_3way_split(
                inst, te_arr, y, dist_mat=dist_mat, min_sep_m=min_sep_m, require_train_classes=req_cls
            )
            if chk["feasible"]:
                if first_feas_ms is None:
                    first_feas_ms = (time.perf_counter() - t0) * 1000.0
                    first_feas_evals = evals
                if best_chk is None or (chk["d_img_int"], chk["d_grp_int"]) < (best_chk["d_img_int"], best_chk["d_grp_int"]):
                    best_chk = chk
                    best_y = y.copy()

    return {
        "naive_feasible": bool(chk_naive["feasible"]),
        "naive_ms": ms_naive,
        "repaired_feasible": best_chk is not None,
        "repaired_ms": (time.perf_counter() - t0) * 1000.0,
        "first_feasible_ms": first_feas_ms,
        "first_feasible_evals": first_feas_evals,
        "evals_used": evals,
        "max_evals": max_evals,
        "stop_reason": "budget_exhausted" if evals >= max_evals else "no_free_units",
        "d_img_int": best_chk["d_img_int"] if best_chk else None,
        "d_grp_int": best_chk["d_grp_int"] if best_chk else None,
        "d_img_dev": best_chk["d_img_dev"] if best_chk else None,
        "d_grp_dev": best_chk["d_grp_dev"] if best_chk else None,
        "dev_ca_mask": best_y,
    }


def benchmark_repaired_greedy_multiseed(
    inst: Dict[str, Any],
    te_mask: Any,
    opt_pair: Optional[Tuple[int, int]] = None,
    canon_mask: Optional[Sequence[int]] = None,
    seeds: Sequence[int] = tuple(range(30)),
    max_evals: int = 6000,
    dist_mat: Optional[Sequence[Sequence[Optional[float]]]] = None,
    min_sep_m: Optional[float] = None,
    require_train_classes: Sequence[int] = (),
) -> Dict[str, Any]:
    """Run repaired greedy across multiple independent seeds, separating Stage 1+2 hits from Stage 1-3 mask hits."""
    feas_cnt = 0
    opt_cnt = 0
    canon_cnt = 0
    canon_arr = np.asarray(canon_mask, dtype=np.int64) if canon_mask is not None else None
    first_ms_list, full_ms_list = [], []
    di_list, dg_list = [], []
    for sd in seeds:
        r = repaired_greedy_budgeted(
            inst, te_mask, seed=int(sd), max_evals=max_evals,
            dist_mat=dist_mat, min_sep_m=min_sep_m, require_train_classes=require_train_classes,
        )
        full_ms_list.append(float(r["repaired_ms"]))
        if r["repaired_feasible"]:
            feas_cnt += 1
            first_ms_list.append(float(r["first_feasible_ms"]))
            di_list.append(float(r["d_img_dev"]))
            dg_list.append(float(r["d_grp_dev"]))
            if opt_pair is not None and (int(r["d_img_int"]), int(r["d_grp_int"])) == opt_pair:
                opt_cnt += 1
            if canon_arr is not None and r["dev_ca_mask"] is not None and np.array_equal(np.asarray(r["dev_ca_mask"], dtype=np.int64), canon_arr):
                canon_cnt += 1
    return {
        "n_seeds": len(seeds),
        "feasible_count": feas_cnt,
        "exact_opt_count": opt_cnt if opt_pair is not None else None,
        "canonical_mask_count": canon_cnt if canon_arr is not None else None,
        "first_feas_median_ms": round(float(np.median(first_ms_list)), 2) if first_ms_list else None,
        "full_budget_median_ms": round(float(np.median(full_ms_list)), 2) if full_ms_list else None,
        "d_img_median": round(float(np.median(di_list)), 4) if di_list else None,
        "d_grp_median": round(float(np.median(dg_list)), 4) if dg_list else None,
    }


def random_sequential_search(
    inst: Dict[str, Any],
    te_mask: Any,
    n_trials: int = 1000,
    seed: int = 0,
    dist_mat: Optional[Sequence[Sequence[Optional[float]]]] = None,
    min_sep_m: Optional[float] = None,
) -> Dict[str, Any]:
    """Evaluate random-order greedy-quota draws (not uniform 2^D sampling), reporting pass rates."""
    t0 = time.perf_counter()
    parsed, schema_err = _validate_instance_schema(inst)
    if schema_err or parsed is None:
        return {"status": "invalid_input", "reasons": schema_err}
    te_arr, mask_err = _check_binary_vector(te_mask, parsed["M"], "te_mask")
    if mask_err or te_arr is None:
        return {"status": "invalid_input", "reasons": mask_err}
    dev_idx = np.where(te_arr == 0)[0]
    D = len(dev_idx)
    sizes = parsed["sizes"][dev_idx]
    tgt = float(parsed["ratios"][1] * parsed["N"])
    rng = np.random.default_rng(seed)

    n_full, n_cls = 0, 0
    best_chk = None
    best_mask = None
    first_feas_ms = None
    for _ in range(n_trials):
        perm = rng.permutation(D)
        mk = np.zeros(D, dtype=np.int64)
        cur = 0
        for idx in perm:
            if abs((cur + int(sizes[idx])) - tgt) <= abs(cur - tgt):
                mk[idx] = 1
                cur += int(sizes[idx])
        chk = verify_full_3way_split(inst, te_arr, mk, dist_mat=dist_mat, min_sep_m=min_sep_m)
        if chk["ok_class"]:
            n_cls += 1
        if chk["feasible"]:
            n_full += 1
            if first_feas_ms is None:
                first_feas_ms = (time.perf_counter() - t0) * 1000.0
            if best_chk is None or (chk["d_img_int"], chk["d_grp_int"]) < (best_chk["d_img_int"], best_chk["d_grp_int"]):
                best_chk = chk
                best_mask = mk.copy()

    return {
        "n_trials": n_trials,
        "per_draw_full_pct": round(100.0 * n_full / n_trials, 2),
        "per_draw_cls_pct": round(100.0 * n_cls / n_trials, 2),
        "any_feasible": n_full > 0,
        "first_feasible_ms": first_feas_ms,
        "total_ms": (time.perf_counter() - t0) * 1000.0,
        "best_d_img_int": best_chk["d_img_int"] if best_chk else None,
        "best_d_grp_int": best_chk["d_grp_int"] if best_chk else None,
        "best_dev_ca_mask": best_mask,
    }


def build_conflict_instance() -> Tuple[Dict[str, Any], np.ndarray]:
    """Canonical 25-group objective-conflict instance (shared identically by paper & repo)."""
    sizes = np.array([7] * 5 + [11] * 15 + [10] * 5, dtype=np.int64)
    inst = {
        "M": 25,
        "N": int(sizes.sum()),
        "C": 1,
        "sizes": sizes,
        "class_presence": sizes.reshape(-1, 1),
        "ratio_nums": (3, 1, 1),
        "ratio_den": 5,
        "tol_num": 3,
        "tol_den": 100,
        "min_groups": (6, 5, 5),
    }
    te_mask = np.array([0] * 20 + [1] * 5, dtype=np.int64)
    return inst, te_mask


def make_synthetic_instance(M: int, seed: int, spatial_radius_m: float = 0.0) -> Dict[str, Any]:
    """Generate a heavy-tailed synthetic multi-group campaign (with optional 2D coordinates)."""
    rng = np.random.default_rng(seed)
    C = 12
    raw_sizes = np.round(np.exp(rng.normal(3.6, 0.85, size=M))).astype(np.int64)
    sizes = np.clip(raw_sizes, 5, max(180, int(0.10 * M * 55)))
    N = int(sizes.sum())
    cp = np.zeros((M, C), dtype=np.int64)
    for c in range(C):
        if c < 6:
            p_grp, p_img = rng.uniform(0.65, 0.92), rng.uniform(0.35, 0.70)
            for g in range(M):
                if rng.random() < p_grp:
                    cp[g, c] = max(1, int(rng.binomial(int(sizes[g]), p_img)))
        elif c < 9:
            p_grp, p_img = rng.uniform(0.32, 0.55), rng.uniform(0.25, 0.55)
            for g in range(M):
                if rng.random() < p_grp:
                    cp[g, c] = max(1, int(rng.binomial(int(sizes[g]), p_img)))
        else:
            target_h = int(rng.integers(5, 11)) if c < C - 1 else int(rng.integers(2, 9))
            chosen = rng.choice(M, size=min(M, target_h), replace=False)
            p_img = rng.uniform(0.45, 0.80)
            for g in chosen:
                cp[g, c] = max(1, int(rng.binomial(int(sizes[g]), p_img)))
    inst: Dict[str, Any] = {
        "M": M,
        "N": N,
        "C": C,
        "seed": seed,
        "sizes": sizes,
        "class_presence": cp,
        "ratio_nums": (3, 1, 1),
        "ratio_den": 5,
        "tol_num": 1,
        "tol_den": 40,  # exact 0.025
        "min_groups": (max(6, int(round(0.35 * M))), max(5, int(round(0.12 * M))), max(5, int(round(0.12 * M)))),
    }
    if spatial_radius_m > 0.0:
        n_sites = max(4, M // 5)
        centers = rng.uniform(0.0, 2000.0, size=(n_sites, 2))
        site_ids = rng.integers(0, n_sites, size=M)
        coords = centers[site_ids] + rng.normal(0.0, spatial_radius_m, size=(M, 2))
        diff = coords[:, None, :] - coords[None, :, :]
        dmat = np.sqrt(np.sum(diff * diff, axis=-1))
        inst["dist_mat"] = [[round(float(dmat[i, j]), 4) for j in range(M)] for i in range(M)]
    return inst
