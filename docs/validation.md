# Review the included examples

## 1. Open a project

Open `examples/example1` in FRReact. Inspect the three orthogonal slices and select **Volume ROI**. The volume and the ROI are both 128 × 128 × 128 voxels.

![Open the included project and select the saved ROI](assets/steps/open-example.svg)

## 2. Review the structure package

Open the [example2 structure export](../examples/example2/structure_export/). Compare the [CT slice](../examples/example2/structure_export/preview/xy_gray_064.png) with the [phase labels](../examples/example2/structure_export/preview/xy_zones_064.png). The export contains 2,097,152 ROI voxels and 280,747 pore candidates.

![Review the exported files and their verification report](assets/steps/review-package.svg)

The [structure-package guide](structure-package.md) describes how to read the arrays and interpret their geometry.
