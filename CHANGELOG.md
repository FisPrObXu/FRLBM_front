# Changelog

## FRLBM_front 1.0.0

- First tagged distribution of the FRLBM_front repository.
- Added step-by-step illustrations for installation, project setup, Dragonfly, segmentation, export, and verification.
- Packaged the workbench, bridge, synthetic demo generator, and archived pilot exports in a named source ZIP.

## Workbench 1.5.0

- Renamed the workbench and Dragonfly plugin to FRLBM and FRLBM Native Bridge. The Python module name remains `ctpro_workbench`.
- Added native capability detection, ROI and MultiROI read-back, and spatial phase overlays. Native interactive workflows retain their own operator steps.
- Deferred 3D preview, hydraulic analysis, and native capability queries until their tabs are opened. Optimized orthogonal slice queries on run-length encoded ROIs.
- Recorded real-data validation for the 60R native threshold, connected components, MultiROI transfer, and structure-package verification. See [Validation](docs/validation.md).

## 1.4.0

- Added 4D channel time-point selection, configurable stream chunk sizes, progress and cancellation, and support for volumes exceeding the signed 32-bit byte range.
- The supplied validation checked a 4,140,000,000-byte channel against the source hash.

## 1.3.2

- Added multi-ROI deletion with cleanup and replay of hydraulic mappings, annotation sources, and dependent exports. Legacy assignments without attributable sources retain their provenance status.

## 1.3.1

- Unified the downstream export action, added hydraulic assignment clearing, and corrected handling of the maximum uint16 intensity.
- Recorded separate checks for the controlled 55R project and synthetic regression fixtures.

## 1.3.0

- Added attenuation-class and connected-component selection, brush refinement, and voxel-level hydraulic domain mapping and provenance.

## 1.2.1

- Extended ROI drawing to XY, XZ, and YZ; added sparse annotation strokes and strict integer-threshold histograms.

## 1.2.0

- Added streamed and linked Dragonfly channels, custom 3D ROIs, chunked segmentation and structure export, and resumable jobs.

## 1.1.x

- Established standalone volume inspection, project persistence, Dragonfly channel and ROI exchange, and structure delivery.
