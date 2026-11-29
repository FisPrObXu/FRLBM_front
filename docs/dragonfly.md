# Dragonfly integration

FRLBM Native Bridge connects the workbench to a running copy of Dragonfly. The recorded validation used Dragonfly 2025.1. Available features depend on the installed version and license.

## Install and connect

### 1. Prepare the user profile

Start Dragonfly once under the Windows user that will run the plugin. Close it before installing.

![Prepare the Dragonfly profile](assets/steps/df-profile.svg)

### 2. Install FRLBM Native Bridge

Run `Install_FRLBM_Plugin.cmd` from the extracted package or repository. It copies the plugin into matching `%LOCALAPPDATA%\Comet\Dragonfly*\pythonUserExtensions\Plugins\FRLBMBridge` folders and records the source location. Rerun the installer if you move the checkout.

![Install the bridge files](assets/steps/df-install.svg)

### 3. Start the bridge

Restart Dragonfly. Open **Utilities → FRLBM Native Bridge** and check the **FRLBM** tab for **Bridge started**.

![Start the native bridge](assets/steps/df-open.svg)

### 4. Confirm the live connection

Select the source Channel or ROI in Dragonfly. Switch to **Dragonfly Native** in the workbench, choose **Check Native Capabilities**, and confirm the session and selected object. Requests and responses use the [local exchange directory](../exports/dragonfly_bridge/README.txt). For command-line diagnostics, run `python -m ctpro_workbench.cli dragonfly-bridge-info`.

![Confirm the selected Channel or ROI](assets/steps/df-connect.svg)

## Import a channel

### 1. Choose how to access the source

Use `STREAMED_IMPORT` to create a local RAW copy with progress and provenance, or `LINKED_CHANNEL` to fetch chunks from the live session on demand. A `CUSTOM_ROI` preserves a true 3D mask and its original bounding box. For a linked project, restart the bridge and reselect the same Channel if the session expires.

![Choose how to read a Channel](assets/steps/df-modes.svg)

### 2. Verify identities, geometry, and scope

Use **Import from Dragonfly**. Confirm the Channel GUID, XYZ spacing, dtype, ZYX shape, and ROI bounds. A 4D source requires the intended time point. Choose a transfer chunk size of 1–64 Mvoxels or AUTO. Total volume size depends on source access and local resources.

![Review and run the import](assets/steps/df-import.svg)

## Run a native action and read back the result

### 1. Run a supported operation

Use `available` capabilities for supported operations such as native threshold, Local Otsu, ROI Boolean operations, connected components, ROI-to-MultiROI, and label export. Tools marked `interactive_required` open in Dragonfly for operator input. `api_available_not_wired` identifies an API with no connected workbench action. Histographic Segmentation, Machine Learning Trainer, Segmentation Wizard, and Segment with AI keep their own interactive steps.

![Run a supported native action](assets/steps/df-run.svg)

### 2. Read the result into the project

Read a native ROI as 3D runs or choose one exported MultiROI label. Check its bounding box and voxel count before using **Create Spatial Class from Current Result**. Review overlaps and final labels. The source Channel is used in read-only mode. See the [60R validation](validation.md) for the operations verified on measured data.

![Make a spatial class from the result](assets/steps/df-readback.svg)
