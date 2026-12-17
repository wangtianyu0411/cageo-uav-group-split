"""Reconstruct FloodNet acquisition groups from bundled EXIF metadata and verify per-image role identity.

Demonstrates:
  - Within-window pairwise EXIF clustering (tau_gap = 600 s, max_dist = 5 km) + verified pHash (6857, 9726).
  - Exact member-set alignment to canonical manuscript group IDs (G01..G25).
  - Row-by-row per-image role verification against the independent group-role table
    (floodnet_group_crosswalk.csv), ensuring every group maps to a single role under
    every grouped split (P1, P1', S1-S3) and that swapping any two images' roles fails.
"""
from __future__ import annotations

import csv
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path
from typing import Dict, List, Optional, Sequence

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from cageo_split.grouping import align_groups_by_membership, build_exif_acquisition_groups


def verify_crosswalk_per_image_roles(
    cw_rows: Sequence[Dict[str, str]],
    aligned_groups: Dict[str, str],
    group_cw_rows: Sequence[Dict[str, str]],
    locked_test_groups: Optional[Sequence[str]] = None,
) -> Dict[str, Dict[str, int]]:
    """Verify exact per-image group membership and per-image role consistency across all six splits.

    Raises AssertionError if:
      - Any image's aligned group disagrees with ``floodnet_sample_crosswalk.csv``.
      - Any image's grouped split role (P1, P1', S1, S2, S3) disagrees with its group's role in
        ``floodnet_group_crosswalk.csv``.
      - Any group spans more than one role under any grouped split.
      - Held-out test membership differs across ANY of the six splits (P0, P1, P1', S1, S2, S3)
        or disagrees with the independent ``locked_test_groups`` list from ``floodnet_group_summary.json``.
    """
    if len(cw_rows) != len(aligned_groups):
        raise AssertionError(f"Row count mismatch: {len(cw_rows)} vs {len(aligned_groups)}")

    grp_role_table: Dict[str, Dict[str, str]] = {r["group_id"]: r for r in group_cw_rows}
    grouped_cols = ("p1_split", "p1_prime_split", "s1_split", "s2_split", "s3_split")
    all_split_cols = ("p0_split",) + grouped_cols
    locked_te_set = set(locked_test_groups) if locked_test_groups is not None else None
    seen_ids = set()
    grp_observed_roles: Dict[str, Dict[str, set[str]]] = {
        col: defaultdict(set) for col in grouped_cols
    }
    split_counts: Dict[str, Counter[str]] = {
        col: Counter() for col in all_split_cols
    }

    for row in cw_rows:
        sid = str(row["sample_id"])
        if sid in seen_ids:
            raise AssertionError(f"Duplicate sample_id in crosswalk: {sid}")
        seen_ids.add(sid)

        if sid not in aligned_groups:
            raise AssertionError(f"Sample {sid} missing from EXIF-reconstructed groups")
        gid = aligned_groups[sid]
        if row["group_id"] != gid:
            raise AssertionError(f"Sample {sid} group mismatch: crosswalk={row['group_id']} vs rebuilt={gid}")
        if gid not in grp_role_table:
            raise AssertionError(f"Group {gid} missing from group role table")

        expected_grp_row = grp_role_table[gid]
        for col in grouped_cols:
            role_val = row[col]
            exp_role = expected_grp_row[col]
            if role_val != exp_role:
                raise AssertionError(
                    f"Per-image role mismatch for sample {sid} ({gid}) in {col}: "
                    f"got {role_val!r}, expected group role {exp_role!r}"
                )
            grp_observed_roles[col][gid].add(role_val)
            split_counts[col][role_val] += 1

        p0_role = row["p0_split"]
        split_counts["p0_split"][p0_role] += 1

        # Common held-out test set must be identical image-for-image across ALL SIX protocols
        expected_is_test = (gid in locked_te_set) if locked_te_set is not None else (row["p1_split"] == "test")
        for col in all_split_cols:
            if (row[col] == "test") != expected_is_test:
                raise AssertionError(
                    f"Held-out test mismatch for sample {sid} ({gid}) in {col}: "
                    f"role={row[col]!r}, expected_is_test={expected_is_test}"
                )

    for col in grouped_cols:
        for gid, rset in grp_observed_roles[col].items():
            if len(rset) != 1:
                raise AssertionError(f"Group {gid} spans multiple roles in {col}: {sorted(rset)}")

    p1c = split_counts["p1_split"]
    if (p1c["train"], p1c["val"], p1c["test"]) != (1406, 469, 468):
        raise AssertionError(f"Unexpected P1 split totals: {dict(p1c)}")

    return {k: dict(v) for k, v in split_counts.items()}


def main() -> None:
    data_dir = ROOT / "data_metadata"
    with (data_dir / "floodnet_exif_minimal.csv").open("r", encoding="utf-8", newline="") as f:
        exif_rows = list(csv.DictReader(f))
    with (data_dir / "floodnet_sample_crosswalk.csv").open("r", encoding="utf-8", newline="") as f:
        cw_rows = list(csv.DictReader(f))
    with (data_dir / "floodnet_group_crosswalk.csv").open("r", encoding="utf-8", newline="") as f:
        group_cw_rows = list(csv.DictReader(f))
    fl_summary = json.loads((data_dir / "floodnet_group_summary.json").read_text(encoding="utf-8"))
    locked_te_groups = [str(g["group_id"]) for g in fl_summary["groups"] if g["is_fixed_test"]]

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
    canonical_map = {r["sample_id"]: r["group_id"] for r in cw_rows}

    print("=== FloodNet EXIF Window Sensitivity (tau_gap in {5, 10, 15, 30, 60} min) ===")
    for mins in (5, 10, 15, 30, 60):
        pre = build_exif_acquisition_groups(records, tau_gap_s=mins * 60, max_dist_m=5000.0)
        post = build_exif_acquisition_groups(
            records, tau_gap_s=mins * 60, max_dist_m=5000.0, verified_phash_pairs=[("6857", "9726")]
        )
        print(f"  {mins:2d} min: before pHash = {len(set(pre.values())):2d}, after verified pHash = {len(set(post.values())):2d}")

    rebuilt_raw = build_exif_acquisition_groups(
        records, tau_gap_s=600, max_dist_m=5000.0, verified_phash_pairs=[("6857", "9726")]
    )
    aligned, lbl_map = align_groups_by_membership(rebuilt_raw, canonical_map)
    assert aligned == canonical_map, "Aligned group mapping mismatch!"

    counts = verify_crosswalk_per_image_roles(cw_rows, aligned, group_cw_rows, locked_test_groups=locked_te_groups)
    print("\n=== Canonical Crosswalk & Per-Image Role Verification (All 6 Splits vs Locked Manifest) ===")
    print(f"  Total samples verified: {len(aligned)} / 2,343 across {len(lbl_map)} identical member sets")
    for label, col in (
        ("P1 ", "p1_split"), ("P1'", "p1_prime_split"), ("P0 ", "p0_split"),
        ("A  ", "s1_split"), ("B  ", "s2_split"), ("C  ", "s3_split"),
    ):
        c = counts[col]
        print(f"  {label} image totals: train={c['train']}, val={c['val']}, test={c['test']}")
    print("OK: 100% member-set, per-image role, and 6-protocol locked-test identity verified.")


if __name__ == "__main__":
    main()
