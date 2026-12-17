# cageo-uav-group-split

Open-source, CPU-only Python package accompanying:

> **Spatial Separation and Rare-Class Coverage in Grouped Validation of Aerial Flood Maps**  
> Tianyu Wang\*, Dong Li, Changqing Xia\*  
> State Key Laboratory of Robotics and Intelligent Systems, Shenyang Institute of Automation, Chinese Academy of Sciences, Shenyang 110016, China  
> \*Corresponding authors (primary Editorial Manager handling contact: Tianyu Wang, `wangtianyu@sia.cn`; `xiachangqing@sia.cn`)  
> Companion materials for the manuscript above.

## Data sources and first use

The [data notice](DATA_SOURCES.md) identifies upstream providers and the terms for their data. The metadata tables contain transformed fields from the source datasets. The camera signature in the FloodNet EXIF table uses a surrogate for the populated device identifier. Image memberships, timestamps, coordinates and signature equality are preserved.

For a worked example on a new survey, see [Allocating a new aerial survey](SURVEY_EXAMPLE.md). It explains the input arrays, expected allocations and how to interpret a failed separation check.

## Overview

`cageo-uav-group-split` implements a deterministic, weight-free, rational-integerized three-stage mixed-integer linear programming (MILP) workflow and geospatial audit suite for leakage-aware grouped validation on small aerial remote-sensing campaigns:

1. **EXIF Acquisition Clustering (`cageo_split/grouping.py`)**: Within-window pairwise temporal and Haversine spatial clustering (`tau_gap = 600 s`, `max_dist = 5 km`) plus verified perceptual-hash consolidation and exact member-set canonical alignment.
2. **Spatial-Constrained 3-Stage Integer MILP (`cageo_split/milp_solver.py`)**: Exact `Fraction` arithmetic, embedded hard spatial-separation coupling (`d(g, h) <= b`), spanning-forest linear-size sparse observation constraints (`Q <= D - 1` auxiliary variables via `scipy.sparse.csc_matrix`), exact single-variable integer bounds for Stages 2 and 3, exact small-`D` enumeration (`D <= 10`) paired with independent feasibility verification, analytical lower-bound checks, and pure-binary solver exclusion (for both 3-stage and strong/weighted scalarized solvers), strict missing-distance handling (`optimal` / `infeasible` / `unobserved_cross_split` / `unestimable`), and exact binary critical-distance search (`find_critical_separation`).
3. **Geospatial Feasibility Auditing (`cageo_split/spatial_audit.py`)**: Complete 262,144-split fixed-test enumeration, triangle-inequality GPS position-error bounds (fixed-test counts and three-way Pool cliff envelope), fixed-test validation reachability analysis, minimum tolerance bounds for 3-fold and overlapping dev coverage, all 38 eligible 7-group candidate test-set enumeration, three-way Pool (C8) sensitivity, inverted Pool (C8) quota-to-maximum-gap curve, pre-assigned role ablation, matched 45-image common geotagged validation controls, and nearest-training-camera ECDF analysis.
4. **Cluster-Aware Statistical Evaluation (`cageo_split/cluster_stats.py`)**: Exact multinomial cluster resampling (6,435-state test and 2,972,970-state two-sample on SeaDronesSee; 216,216-state two-sample on FloodNet separating unweighted state counts from bootstrap probability mass), paired and two-sample cluster bootstrap, Bonferroni simultaneous confidence intervals, Holm-adjusted tail frequencies, and exact pooled group-swap randomization tests.

## Requirements & Installation

- **Hardware**: Standard desktop CPU (no GPU required).
- **Software**: Python 3.11+, `numpy`, and `scipy >= 1.15` (HiGHS MILP backend).

```bash
pip install -r requirements.txt
```

## Quick Start & Reproducible Scripts

Run the commands below from the repository root. Timings depend on CPU load and software versions.

```bash
# 1. Run all 34 automated regression tests (~50 s)
python -W error -m unittest discover -s tests -v

# 2. Rebuild FloodNet groups from EXIF metadata and verify per-image & 6-split locked-test identity (~1 s)
python examples/rebuild_groups_from_metadata.py

# 3. Reproduce Table 1, Table 2 spatial audits, Pool (C8) max-gap curve & GPS envelope, role ablation, validation reachability, fold tolerances, and real Table 6 runs (~23 s)
python examples/run_all_demos.py

# 4. Reproduce Tables 3-5 and Supplementary Tables S1, S3 (including S3D 6-model LR stability & S3E 389-frame matched SeaDronesSee contrast), and S5 from bundled non-image measurements
#    (includes exact 216,216-state FloodNet two-sample resampling, 2x2 factorial gap decomposition,
#     per-image positive-union ICC(1) & SE ratios, exact 6,435-state & 2,972,970-state SeaDronesSee resampling)
python examples/reproduce_evaluation_stats.py          # full exact resampling (~2.5 min)
python examples/reproduce_evaluation_stats.py --fast   # skip 6,435-state SeaDronesSee sweep (~15 s)

# 5. Reproduce full Table 6 & Supplementary Table S6 CPU scaling benchmark across 80 synthetic + real + M=500 sparse stress instances (~2.5 min)
python examples/benchmark_milp_scaling.py
```

## Reproducing the paper

| Tier | Manuscript Elements | Data Source & Script |
|---|---|---|
| **Tier 1: Recomputed directly from bundled non-image files (CPU-only, no raw imagery)** | Table 1; Table 2 (262,144 enumeration, MILP critical search, 38 candidate test sets, Pool C8 frontier, max-gap curve & `e=5 m` GPS envelope, validation reachability including per-hazard geotagged counts, 3-fold/overlap tolerances, spatial disjoint `k`-fold bound & overlapping `>25 m` Background C0 726-image lower bound, role ablation, nearest-camera ECDFs, matched 45-image control, fixed-test GPS bounds); FloodNet rows of Table 3 (33 FloodNet runs: 9 image-level `P0` + 18 primary grouped `P1`/`P1'` val/test CMs + 6 supplementary Split A–C [crosswalk `s1_split`–`s3_split`] CMs; Dice8), Table 4 (paired `P0-P1`, `P1-P1'`, fixed-val, exact 216,216 & MC two-sample), Table 5 (10-class IoU, C1/C3, Split A–C, `P1` vs. Split C shared-391), Tables S4A–C (FloodNet spatial counterfactuals, Pool C8 max-gap, reachability, fold tolerances & role ablation), Table S5 (2x2 factorial with omit-G25 increments, image 6412, U-Net C7/C8 audit, 10-class zero-union), per-image ICC(1) & image-vs-group SE ratios (bundled per-image 8-class arrays for all 9 `P1` primary runs); SeaDronesSee test rows of Table 3 (18 test runs + 9 `P1` val runs; aggregate test `mAP50-95` and `AP50` match original `pycocotools` logs within `<2.4e-6`), Table 4 (exact 6,435-state paired/fixed-val, exact 2,972,970-state & 5,000-draw two-sample including available-vs-shared support diagnostics, 256/128 swaps), Table S1 (pre/post-0.20 interactions), Table S3 (all 7 support regimes, 6-pair inter-model contrasts, 6-choose-3 validation subsets, Table S3D 6-model first-seed LR stability from `validation_lr_screening_cache.npz`, and Table S3E 389-frame matched SeaDronesSee validation contrast from `seadronessee_shared389_val_cache.npz`); Table 6 & Table S6 (all real + 80 synthetic [40 non-spatial + 40 full 2D] + `M=500` sparse stress [875/873 solver columns] MILP timings & adversarial checks). | `data_metadata/` + `examples/rebuild_groups_from_metadata.py`, `examples/run_all_demos.py`, `examples/reproduce_evaluation_stats.py`, `examples/benchmark_milp_scaling.py`, `tests/test_regression.py` |
| **Tier 2: Read from bundled archived evaluation summaries** | SeaDronesSee `P0` validation `mAP50-95` scalars in Table 3 (`seadronessee_eval_summary.json.gz`) and archived per-class detection APs: 4 of 90 class-specific AP entries (all for `boat`) differ from the match-cache recomputation by up to `1.19e-5` due to two separable numerical factors—score-tie ordering across image IDs (resolving 3 Faster R-CNN entries) and `float32`/`float64` box-endpoint precision crossing the `0.85` IoU threshold on image 469 (resolving the 4th entry, Deformable DETR `P0` seed 1; adjusting both restores all 90 entries within `2.22e-16`), while aggregate `mAP50-95` and `AP50` remain within `<2.4e-6`. | `data_metadata/seadronessee_eval_summary.json.gz` |
| **Tier 3: Requires original licensed raw imagery / full upstream training logs** | End-to-end GPU training of the 57 segmentation/detection runs, raw-pixel perceptual hashing (`dHash`/`pHash`), FloodNet per-group pixel totals used in the Step-1 pre-lock balance objective (Note S2), SeaDronesSee frame-level timestamp/GPS proximity audits across the 87 tied optima (Table S4D; requires official frame timestamp/GPS metadata and source-group mapping), and visual overlay rendering in Figure 2. | Original FloodNet v1.0 (Rahnemoonfar et al., 2021) and SeaDronesSee ODv2 (Varga et al., 2022) datasets |

## Repository Layout

```text
cageo_split/
  __init__.py
  grouping.py          # EXIF clustering, pHash consolidation, member-set alignment
  milp_solver.py       # Rational-integerized 3-stage MILP, closure checks, sparse guards, critical search
  spatial_audit.py     # 262,144 enumeration, 38 candidate test sets, Pool C8 sensitivity, ECDF/GPS bounds
  cluster_stats.py     # Cluster bootstrap, simultaneous Bonferroni CIs, Holm adjustment, exact swaps
data_metadata/
  floodnet_exif_minimal.csv
  floodnet_group_crosswalk.csv
  floodnet_sample_crosswalk.csv
  floodnet_group_summary.json
  floodnet_group_confusion_matrices.json.gz
  seadronessee_group_summary.json
  seadronessee_eval_summary.json.gz
  seadronessee_coco_match_cache.npz
  validation_lr_screening_cache.npz
  seadronessee_shared389_val_cache.npz
examples/
  rebuild_groups_from_metadata.py
  run_all_demos.py
  reproduce_evaluation_stats.py
  benchmark_milp_scaling.py
tests/
  test_regression.py   # 34 automated regression suites
LICENSE                # MIT
requirements.txt
```

## License

The software is provided under the [MIT License](LICENSE). See [DATA_SOURCES.md](DATA_SOURCES.md) for the provenance and terms of the dataset files.
