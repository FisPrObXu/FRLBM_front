# User guide

Start with an open project. The [quick start](quick-start.md) covers installation and a small synthetic example.

## Inspect and define an ROI

### 1. Inspect orthogonal slices

Browse the XY, XZ, and YZ views before creating a region. Compare structures across planes and confirm orientation against the source geometry.

![Inspect the source in three planes](assets/steps/views.svg)

### 2. Draw the region

Use **Draw Cube** or **Draw Cuboid** in the active plane. Set the start and exclusive end on the perpendicular axis. Use a custom 3D ROI when its section changes across slices. Imported 3D masks store run-length encoded voxel spans. Older projects can also contain other saved shapes.

![Draw and save a volumetric region](assets/steps/roi.svg)

### 3. Set the 3D preview

Open **3D Preview** and review sampling step, opacity, and display crop. Use the full-resolution voxel coordinates for analysis and export.

![Set the 3D preview](assets/steps/crop.svg)

### 4. Save and reopen

Save the project, reopen it, and confirm the ROI and its bounds in all three views.

![Test project persistence](assets/steps/save-reopen.svg)

## Define phases

### 1. Inspect the histogram

Open the ROI histogram and choose the number of bins and classes. Start from the Otsu or Multi-Otsu suggestions and compare them with the source slices.

![Review the intensity distribution](assets/steps/histogram.svg)

### 2. Apply thresholds and save their evidence

Adjust and record the boundaries, method, evidence, and confidence. Standalone integer intervals are half-open. The terminal boundary includes the largest representable value. Use attenuation-based phase names when mineral identity is unresolved.

![Apply and review phase boundaries](assets/steps/thresholds.svg)

### 3. Add a spatial class when needed

Use a 3D mask to distinguish structures that share an intensity range. Check overlaps and final counts. In the documented 60R case, the more specific component took precedence where the two spatial classes overlapped.

![Review overlapping phase labels](assets/steps/spatial.svg)

## Interactive segmentation

### 1. Label training examples

Choose the annotation class and brush size in voxels. Paint and erase strokes in XY, XZ, or YZ. Check the label sources and sample counts before training.

![Add foreground and background examples](assets/steps/brush.svg)

### 2. Train, predict, and review

Train a Random Forest from the selected samples. Standalone features include intensity, Gaussian, LoG, gradient, and local statistics across scales. Training and evaluation use spatial blocks. The CPU path is supported, and CUDA features are optional. Chunked prediction can resume from task progress. Use entropy or margin to prioritize uncertain regions for annotation. The [development guide](development.md) lists the CLI commands.

![Train and review a segmentation model](assets/steps/ase.svg)

## Map hydraulic domains

### 1. Select and map voxels

Select an attenuation class, pick a 3D connected component with the 6-, 18-, or 26-neighbor rule, or refine a selection with a brush. Assign a [hydraulic domain](structure-package.md#hydraulic-domains). Voxels in one attenuation class can map to different domains. Confirm resolved void manually, and record evidence and scale for high- and low-permeability candidates.

![Map a selected structure to a domain](assets/steps/domains.svg)

### 2. Clear or revise a mapping

Choose the scope before clearing assignments. Deleting an ROI recomputes dependent mappings and removes annotations or derived products that have lost their source. Inspect the preview for overlapping ROIs and legacy assignments with limited provenance. Reopen the project to confirm surviving mappings, phase counts, and package revision.

![Clear assignments and check survivors](assets/steps/clear-domains.svg)

## Export and review

### 1. Export the selected structure

Use **Export Structure Package**. Select a single ROI, the union of multiple ROIs, or separate packages. Check source identity, ROI bounds, classification method, and the orthogonal overlays before delivery.

![Produce a verified structure package](assets/steps/export.svg)

### 2. Verify the package before transfer

Review the verification report, member hashes, and archive hash when supplied. Use the [structure-package specification](structure-package.md) to interpret arrays, coordinates, and hydraulic provenance.

![Check that package files arrived intact](assets/steps/review-sha.svg)
