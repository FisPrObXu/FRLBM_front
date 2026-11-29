# Validation

## Dragonfly native workflow on 60R

The v1.5.0 release record describes a 4,140,000,000-byte `uint16` source with shape `[2300, 1800, 500]` in ZYX order and spacing `9.31149e-06 m`. A `300³` region was taken from `[1000:1300, 750:1050, 100:400]` in source coordinates without resampling.

| Check | Observed result |
| --- | ---: |
| Native threshold with inclusive upper bound 13,312 | 494,020 voxels |
| Standalone half-open threshold `[0, 13312)` | 493,799 voxels |
| Voxels equal to 13,312 | 221 |
| 3D connected components | 2,509 |
| Largest component, MultiROI label 435 | 54,101 voxels |
| Exported `300³` MultiROI label RAW | 108,000,000 bytes |
| Single Otsu threshold on the cropped ROI | 13,455 |
| Voxels reported for the single Otsu threshold | 531,757 |

The full-project structure export recorded phase 5 at **439,919** voxels and phase 6 at **54,101**, with phase 6 taking precedence for their overlap. Phase 1 had zero final voxels after the spatial overlay. The structure exporter reported `verification_all_ok=true`, and FRLBM's read-only inspection reported `all_ok=true`. A separate GUI record showed MultiROI label 435 imported as 6,148 runs before assignment to phase 6.

The release evidence distinguishes opening the native interactive tools from completing their workflows. Histographic segmentation, Random Forest training, and Segmentation Wizard results from operator actions remain unverified. Watershed was detected at the API level, and wiring remained pending. The release record does not establish a solver run or a physical-property calibration.

The [data notes](../DATA_NOTES.md) identify the source required to reproduce the run. See the [phase-6 receipt](../artifacts/frlbm_native/phase6_package_verification.json) and the [native-tool record](../artifacts/frlbm_native/native_tool_preparation.json) for the original counts and statuses.

![A 60R CT slice beside its native threshold, Otsu, and component outlines](../artifacts/frlbm_native/overlay_xy.png)

The left panel shows the raw CT slice at source Z = 1150. The right panel shows the inclusive native threshold, the single Otsu result, and the selected component. The [XZ](../artifacts/frlbm_native/overlay_xz.png) and [YZ](../artifacts/frlbm_native/overlay_yz.png) views show other slices through the same ROI.

## Earlier checks

See the [validation history](history.md) for synthetic regressions, the controlled 55R checks, and the full-volume Dragonfly import. The [development guide](development.md) describes how to run the current test suite.
