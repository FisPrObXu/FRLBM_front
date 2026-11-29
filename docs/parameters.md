# Parameter reference

## Data and selection

| Setting | Default or range | How it is used |
| --- | --- | --- |
| Local source | RAW, uint16, little-endian, header 0 B | Enter the actual ZYX shape and match the file's dtype and byte order. |
| Spacing | 1.0 mm in the GUI | Supply the spacing for the scan. Values are stored in meters. |
| Spacing evidence | `inferred` | Set to `measured`, `inferred`, `assumed`, or `unknown`. |
| Dragonfly scope | Centered cube, whole channel, or ROI bounds | Confirm the source GUID and the actual bounds returned by the bridge. |
| Center cube side | 256 voxels, range 32–512 | Each axis is clipped to the available source size. |
| Time index | 0 through `t_size - 1` | A multiframe selection imports one 3D time point. |
| Streaming chunk | AUTO or 1/4/8/16/32/64 Mvoxels | A transfer setting. The source resolution stays the same. |
| ROI plane | XY, XZ, or YZ | The start and exclusive end apply to the perpendicular axis. |
| ROI toolbar | Selection, cube, cuboid | A cube uses equal edge lengths. A cuboid permits independent axis lengths. |
| Analysis ROI | Up to 64 million voxels | This is separate from whole-channel import. |
| 3D display step | 2, range 1–16 | Affects preview resolution. |
| 3D display opacity | 35%, range 5–100% | Affects volume rendering. |
| 3D preview limit | 60 million voxels | Reduce the displayed region or raise the preview step if necessary. |

## Segmentation and export

| Setting | Default or range | How it is used |
| --- | --- | --- |
| Standalone phase model | `multi_otsu` or `gmm` | Review suggested boundaries against the source slices. |
| Standalone classes | 3, range 2–6 | One attenuation label is assigned where a phase applies. |
| Standalone histogram bins | 4,096 | Review interval and boundary inclusion for nonstandard data. |
| Native Local Otsu | Bounds 0–65,535, 256 bins (range 2–4,096) | Select the darker or brighter side within the requested intensity range. |
| Native connectivity | 6 or 26 | The supported Dragonfly method exposes diagonal inclusion as a Boolean. |
| Standalone connectivity | 6, 18, or 26 | Applies to connected-component selection inside the workbench. |
| MultiROI label list | Up to 512 labels by voxel count | Choose a label to import as a project ROI. |
| Hydraulic clear scope | Selection, one domain within an ROI, or all assignments within an ROI | Selection scope is available only while a selection exists. |
| Export ROI scope | Single, union, or separate packages | Visibility in the viewport does not change the selected export scope. |
| Geometry VTI | Off | When enabled, adds one binary VTI alongside the arrays. |
| Delivery | ZIP and SHA-256 sidecar | The unpacked directory is optional. The content signature and ZIP hash serve different purposes. |

Native operations and optional features depend on the active Dragonfly connection. See the [integration guide](dragonfly.md) for capability status meanings.
