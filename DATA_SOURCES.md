# Data provenance and terms

The MIT license in this repository covers the software. This repository contains metadata and evaluation outputs for the manuscript. It contains no original images, segmentation masks, detector weights or raw bounding-box predictions. Use the providers' releases for image-level checks or model training.

## FloodNet v1.0

Source: Rahnemoonfar et al. (2021), [FloodNet](https://github.com/BinaLab/FloodNet-Supervised_v1.0), [paper](https://doi.org/10.1109/ACCESS.2021.3090981). The provider releases the dataset under the [Community Data License Agreement – Permissive 1.0](https://cdla.io/permissive-1-0/). The [license text](https://spdx.org/licenses/CDLA-Permissive-1.0.html) includes publication conditions for data in section 3.

**Changes to the data.** The FloodNet CSV and JSON files in `data_metadata/` are transformed files prepared for this study. The EXIF table retains a subset of metadata. Timestamps are expressed in seconds and camera coordinates in decimal degrees. The populated device identifier in the camera signature has been replaced by the stable token `device-A`. Empty fields remain empty. The grouping rule compares signatures for equality. The group and sample tables assign study-specific groups and partitions. Summary files contain aggregated class counts and observed camera distances. Confusion matrices and screening caches contain computed evaluation results.

## SeaDronesSee Object Detection v2

Source: Varga et al. (2022), [SeaDronesSee](https://seadronessee.cs.uni-tuebingen.de/dataset), [provider's repository and license](https://github.com/Ben93kie/SeaDronesSee#license). The project identifies the dataset as [CC0 1.0](https://creativecommons.org/publicdomain/zero/1.0/) and its software as MIT. This work uses the labeled training and validation sets of Object Detection v2. Study partitions differ from official challenge splits. Files include source-level counts and derived match, validation and evaluation summaries.

## Interpretation

Coordinates describe recorded camera positions. An empty coordinate is missing information. The worked example uses synthetic positions. Follow the input notes in the README for analyses that require the providers' files or original training outputs.
