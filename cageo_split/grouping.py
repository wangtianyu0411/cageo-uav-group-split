"""Metadata-driven acquisition-group graph construction utilities.

Reconstructs disjoint acquisition groups from:
  1. FloodNet EXIF metadata (full camera signature including make, model, software,
     available serial number, and image dimensions; within-window pairwise timestamp gap
     dt <= tau_gap and Haversine camera distance <= max_dist_m when both carry GPS),
     plus visually verified perceptual-hash links, with canonical crosswalk alignment.
  2. SeaDronesSee official COCO-format source annotations (video or directory provenance).
"""
from __future__ import annotations

import math
from collections import defaultdict
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple


def haversine_m(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
    """Great-circle distance in meters between two WGS84 latitude/longitude points."""
    la1, lo1, la2, lo2 = map(math.radians, [lat1, lon1, lat2, lon2])
    s = math.sin((la2 - la1) / 2.0) ** 2 + math.cos(la1) * math.cos(la2) * math.sin((lo2 - lo1) / 2.0) ** 2
    return 12742000.0 * math.asin(min(1.0, math.sqrt(s)))


def build_exif_acquisition_groups(
    records: Sequence[Dict[str, Any]],
    tau_gap_s: int = 600,
    max_dist_m: float = 5000.0,
    verified_phash_pairs: Sequence[Tuple[str, str]] = (),
    canonical_sample_to_group: Optional[Dict[str, str]] = None,
) -> Dict[str, str]:
    """Group images into connected components using within-window pairwise EXIF rules.

    Each record requires keys: ``sample_id``, ``camera_signature``, ``timestamp_s``,
    and optional ``lat`` / ``lon`` (None if GPS unavailable).
    All pairs sharing the same ``camera_signature`` within ``tau_gap_s`` seconds are
    checked; when both carry GPS coordinates, an edge is added iff ``haversine_m <= max_dist_m``.

    If ``canonical_sample_to_group`` is provided (e.g., from ``floodnet_sample_crosswalk.csv``),
    every reconstructed connected component is matched by exact member-set identity to its
    canonical manuscript group identifier (``G01``..``G25``); a ``ValueError`` is raised if
    any member set differs. Otherwise components are ordered deterministically by
    ``(min_timestamp_s, min_numeric_or_lex_sample_id)``.
    """
    parent: Dict[str, str] = {str(r["sample_id"]): str(r["sample_id"]) for r in records}
    ts_by_sid: Dict[str, int] = {str(r["sample_id"]): int(r["timestamp_s"]) for r in records}

    def find(x: str) -> str:
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    def union(a: str, b: str) -> None:
        ra, rb = find(a), find(b)
        if ra != rb:
            parent[ra] = rb

    by_sig: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
    for r in records:
        by_sig[str(r["camera_signature"])].append(r)

    for items in by_sig.values():
        items.sort(key=lambda r: (int(r["timestamp_s"]), str(r["sample_id"])))
        n = len(items)
        for i in range(n):
            ti = int(items[i]["timestamp_s"])
            li, gi = items[i].get("lat"), items[i].get("lon")
            sid_i = str(items[i]["sample_id"])
            for j in range(i + 1, n):
                if int(items[j]["timestamp_s"]) - ti > tau_gap_s:
                    break
                lj, gj = items[j].get("lat"), items[j].get("lon")
                if li is not None and gi is not None and lj is not None and gj is not None:
                    if haversine_m(float(li), float(gi), float(lj), float(gj)) > max_dist_m:
                        continue
                union(sid_i, str(items[j]["sample_id"]))

    for a_id, b_id in verified_phash_pairs:
        a_s, b_s = str(a_id), str(b_id)
        if a_s in parent and b_s in parent:
            union(a_s, b_s)

    comps: Dict[str, List[str]] = defaultdict(list)
    for sid in parent:
        comps[find(sid)].append(sid)

    if canonical_sample_to_group is not None:
        ref_by_grp: Dict[str, set] = defaultdict(set)
        for sid, glbl in canonical_sample_to_group.items():
            ref_by_grp[str(glbl)].add(str(sid))
        ref_set_to_label = {frozenset(members): glbl for glbl, members in ref_by_grp.items()}
        mapping: Dict[str, str] = {}
        if len(comps) != len(ref_set_to_label):
            raise ValueError(
                f"Reconstructed {len(comps)} groups != canonical {len(ref_set_to_label)} groups"
            )
        for grp_members in comps.values():
            key = frozenset(grp_members)
            if key not in ref_set_to_label:
                raise ValueError(
                    f"Reconstructed component (size {len(grp_members)}, sample {sorted(grp_members)[0]}) "
                    "does not match any canonical group member set"
                )
            label = ref_set_to_label[key]
            for sid in grp_members:
                mapping[sid] = label
        return mapping

    def _sid_sort_key(sid: str) -> Tuple[int, str]:
        return (int(sid), sid) if sid.isdigit() else (10**18, sid)

    ordered = sorted(
        comps.values(),
        key=lambda grp: (min(ts_by_sid[s] for s in grp), min(_sid_sort_key(s) for s in grp)),
    )
    mapping = {}
    for idx, grp in enumerate(ordered, 1):
        label = f"G{idx:02d}"
        for sid in grp:
            mapping[sid] = label
    return mapping


def align_groups_by_membership(
    reconstructed_sample_to_group: Dict[str, str],
    canonical_sample_to_group: Dict[str, str],
) -> Tuple[Dict[str, str], Dict[str, str]]:
    """Map arbitrary reconstructed group labels to canonical manuscript group labels by exact member sets.

    Returns ``(aligned_sample_to_canonical_group, reconstructed_label_to_canonical_label)``.
    Raises ``ValueError`` if sample universes or partition member sets differ.
    """
    if set(reconstructed_sample_to_group.keys()) != set(canonical_sample_to_group.keys()):
        raise ValueError("Sample ID universes differ between reconstructed and canonical mappings")

    rec_members: Dict[str, set] = defaultdict(set)
    for sid, lbl in reconstructed_sample_to_group.items():
        rec_members[str(lbl)].add(str(sid))

    can_members: Dict[str, set] = defaultdict(set)
    for sid, lbl in canonical_sample_to_group.items():
        can_members[str(lbl)].add(str(sid))

    can_by_set = {frozenset(m): lbl for lbl, m in can_members.items()}
    if len(rec_members) != len(can_by_set):
        raise ValueError(f"Group count mismatch: {len(rec_members)} vs {len(can_by_set)}")

    lbl_map: Dict[str, str] = {}
    aligned: Dict[str, str] = {}
    for rec_lbl, members in rec_members.items():
        fs = frozenset(members)
        if fs not in can_by_set:
            raise ValueError(f"Reconstructed group {rec_lbl} member set not found in canonical partition")
        can_lbl = can_by_set[fs]
        lbl_map[rec_lbl] = can_lbl
        for sid in members:
            aligned[sid] = can_lbl
    return aligned, lbl_map


def build_seadronessee_source_groups(coco_images: Iterable[Dict[str, Any]]) -> Dict[int, str]:
    """Map SeaDronesSee COCO image records to their source group (video or folder provenance)."""
    out: Dict[int, str] = {}
    for im in coco_images:
        src = im.get("source") or {}
        if src.get("video"):
            key = f"video:{src['video']}"
        elif src.get("folder_name"):
            key = f"dir:{src['folder_name']}"
        else:
            key = f"unknown:{im['id']}"
        out[int(im["id"])] = key
    return out
