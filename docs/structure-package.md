# Structure package format

A structure package transfers a voxel grid, its classifications, and their evidence from the workbench to a downstream consumer. In historical CTPro documentation the workbench is called **A** and the consumer **B**.

## Geometry and arrays

The manifest and verification files identify the package members and record checksums. Use the associated `geometry_contract.json` when available. Arrays are written in C order with **ZYX** indexing and half-open ROI bounds. Parse dtype, byte order, shape, and source index offsets from the package. Physical spacing and origin are given in **XYZ** order in meters. The export-local origin is the center of the first voxel in the ROI bounding box. For each axis with *n* voxels and spacing *s*, the span between the end voxel centers is *(n − 1)s* and the full voxel support is *ns*.

Files vary by exporter and package version. Use its manifest to locate grayscale, envelope, ROI mask, structure phase labels, pore-candidate labels, and evidence. Metadata records include ROI geometry, segmentation, connectivity and uncertainty. Keep voxels outside the ROI separate from structures inside its bounding box. The [repository schemas](../ctpro_workbench/schemas) document project and legacy export fields. The [source reader](../ctpro_workbench/core/frlbm_reader.py) implements read-only package verification.

Spatially defined classes can override grayscale-only classes. Check the conflict and coverage counts before interpreting the final label array. Retain the original RAW, the approved thresholds, and the resulting masks as distinct inputs.

## Hydraulic domains

| Value | Domain |
| --- | --- |
| 0 | `OUTSIDE_OR_UNASSIGNED` |
| 1 | `RESOLVED_VOID` |
| 2 | `HIGH_K_POROUS` |
| 3 | `LOW_K_POROUS` |
| 4 | `IMPERMEABLE_SOLID` |
| 5 | `UNCERTAIN` |

When present, `hydraulic_domain_labels.uint8.raw` contains those codes and `hydraulic_domain_provenance.uint8.raw` records provenance on the same grid: `0` unassigned, `1` manual confirmation, `2` threshold pseudolabel, and `3` Random Forest prediction. Use `hydraulic_domain_mapping.json` to review assignment history, evidence, domain counts, and the underlying geometry. Unassigned and uncertain material require explicit treatment in the downstream model.

## Verify before consuming

### 1. Check the recorded hashes

Compare file sizes, hashes, and voxel counts with the manifest and verification report. If a ZIP sidecar was supplied, verify that digest before extracting the archive.

![Check that package files arrived intact](assets/steps/review-sha.svg)

### 2. Match the array conventions

Use the shape, dtype, byte order, index offsets, and provenance recorded by the package. Legacy OpenLB exchange artifacts use their own contract.

![Confirm coordinate and array conventions](assets/steps/review-geometry.svg)

### 3. Record the downstream model inputs

Document material mapping, property calibration, and boundary conditions in the downstream model. A verified structure export establishes file and geometry consistency.

![Document downstream inputs](assets/steps/review-downstream.svg)
