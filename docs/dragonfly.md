# Dragonfly integration

FRLBM Native Bridge connects the workbench to a running copy of Dragonfly. Dragonfly 2025.1 was used in the supplied validation. Available features depend on the installed Dragonfly version and license.

## Install and connect

1. Start Dragonfly once to create its Windows user profile, then close it.
2. Run `Install_FRLBM_Plugin.cmd` from the repository root. The installer copies the plugin into each matching `%LOCALAPPDATA%\Comet\Dragonfly*\pythonUserExtensions\Plugins\FRLBMBridge` directory and records the bridge location.
3. In Dragonfly, open **Utilities → FRLBM Native Bridge**. The **FRLBM** tab should report **Bridge started**.
4. Select a Channel or ROI in Dragonfly. Open the workbench's Dragonfly tab, check native capabilities, and confirm the session and selected object. Bridge requests and responses use files in [the exchange directory](../exports/dragonfly_bridge/README.txt).

If you move the checkout, rerun the plugin installer to update its recorded location. For a manual connection, `python -m ctpro_workbench.cli dragonfly-bridge-info` prints the loading command and session status.

## Choose how to access a channel

| Mode | Use it for | Behavior |
| --- | --- | --- |
| `STREAMED_IMPORT` | A local copy of a channel or selected region | Reads chunks, writes RAW incrementally, and records import progress and provenance. |
| `LINKED_CHANNEL` | Viewing a large source without copying the entire channel | Stores a descriptor and requests chunks from the live session as needed. |
| `CUSTOM_ROI` | A 3D selection shaped differently in successive slices | Preserves the 3D mask and its source bounding box. |

Confirm the channel GUID, XYZ spacing, dtype, shape, time point for a 4D source, and ROI bounds. The 1–64 Mvoxel setting is a chunk target. Total size depends on resources and source access. For a linked project, restart the bridge and reselect the same source if the session expires.

## Native segmentation and read-back

FRLBM queries Dragonfly for threshold, Local Otsu, ROI union/intersection/difference/complement, 3D connected components, ROI-to-MultiROI, and MultiROI label export. A native ROI is read back as 3D runs and can be added to the workbench as a spatial class. For a MultiROI, export its labels, select the label to import, then check the bounding box and voxel count before creating the class. The source Channel is read-only in this workflow.

Capability statuses include `available`, `interactive_required`, and `api_available_not_wired`. Interactive tools such as Histographic Segmentation, Machine Learning Trainer, Segmentation Wizard, and Segment with AI run in Dragonfly. Save their output there and import the resulting ROI or label. See [Validation](validation.md) for the operations actually exercised on the 60R project.
