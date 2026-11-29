# User guide

## Inspect and define an ROI

Browse the XY, XZ, and YZ slices before switching to 3D. Keep the full-resolution voxel coordinates when you crop. The 3D preview may use a sampled grid for display. Review the sampling step and opacity before using the preview to make a selection.

Draw an ROI in the active plane and set its extent along the perpendicular axis. The current toolbar offers cube and cuboid drawing. Older projects can also contain other saved shapes. An XY shape can be extruded over a half-open Z interval. Use a custom 3D ROI when its section changes across slices. Imported 3D masks are stored as run-length encoded voxel spans. Save and reopen the project to confirm the ROI and its coordinates.

Sparse brush strokes are stored by plane and slice as training annotations. Choose a class, set the radius in voxels, and draw or erase strokes in XY, XZ, or YZ. Review the selected ROI and annotation counts before training. To select by structure, select a whole attenuation class, pick a 3D connected component using a 6-, 18-, or 26-neighbor rule, or refine the selection with a brush.

## Define phases

1. Open the ROI histogram and choose the bin count and requested number of classes.
2. Use the Otsu or Multi-Otsu suggestions as starting points. Adjust and record the thresholds after inspecting slices. The standalone integer intervals are half-open, with a terminal boundary that includes the largest representable value.
3. Add spatial classes from 3D masks when one intensity range contains several structures. Inspect their overlaps and final voxel counts. In the documented 60R case, the more specific spatial component took precedence where two spatial classes overlapped.
4. Save the threshold method, evidence, and confidence with the class. Use attenuation-based names when mineral identity is unresolved.

## Interactive segmentation

The standalone workflow can compute multiscale 3D intensity, Gaussian, Laplacian-of-Gaussian, gradient, and local-statistics features. A Random Forest uses labeled samples selected by the operator. Training and evaluation use spatial blocks. CPU is supported and CUDA features are optional. Chunked prediction can resume from task progress. Inspect entropy or margin as model uncertainty and prioritize uncertain regions for annotation. See [Development](development.md) for the CLI entry points.

## Map hydraulic domains

Map the selected voxels to a [hydraulic domain](structure-package.md#hydraulic-domains). Assignments are voxel-level, so voxels in one attenuation class can map to different domains. Confirm resolved void manually, and record evidence and scale for high- and low-permeability candidates. These labels do not supply numerical permeability.

Use the clear-assignment action to remove mappings from a selection. Deleting an ROI recomputes dependent mappings and removes annotations or derived products that have lost their source. Review the deletion preview, especially for overlapping ROIs and legacy assignments with limited provenance. After an edit, reopen the project and verify the remaining selection, phase counts, and package revision.

## Export and review

Use the structure export action to create a directory or ZIP for the downstream team. Check the source identity, ROI bounds, classification method, orthogonal overlays, and verification report. Review hashes before transfer. Use the [package specification](structure-package.md) to interpret arrays, coordinate transforms, and hydraulic provenance.
