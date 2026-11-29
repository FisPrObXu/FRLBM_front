# Quick start

Run the Windows workbench on a small synthetic volume, then repeat the workflow with your own micro-CT scan. The demo works independently of Dragonfly.

## Install on Windows

### 1. Download and extract FRLBM_front

Download **FRLBM_front-v1.0.0.zip** from the [v1.0.0 release](https://github.com/FisPrObXu/FRLBM_front/releases/tag/v1.0.0). Extract it to a writable folder and open PowerShell where `README.md` and `requirements.txt` are located.

![Open the release asset](assets/steps/download.svg)

### 2. Create a Python environment

Use 64-bit Python 3.10 with the Windows Python launcher.

```powershell
py -3.10 -m venv .venv
```

![Create a private Python environment](assets/steps/environment.svg)

### 3. Install dependencies

```powershell
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

The CUDA wheels enable optional GPU feature extraction. For a CPU-only installation that omits those wheels, remove the `cupy-cuda12x`, `nvidia-cuda-runtime-cu12`, and `nvidia-cuda-nvrtc-cu12` entries from a local copy of the requirements file and install from that copy. See [Development](development.md) for GPU selection.

![Install the pinned dependencies](assets/steps/dependencies.svg)

## Open the synthetic example

### 4. Create a demo project

Choose a new directory for the generated files. The command creates a small synthetic RAW, its manifest, a saved cuboid ROI, and an initial phase model.

```powershell
.\.venv\Scripts\python.exe -m examples.make_demo generated/demo
```

![Create a self-contained demo](assets/steps/make-demo.svg)

### 5. Launch the workbench

```powershell
.\.venv\Scripts\python.exe -m ctpro_workbench --project generated/demo
```

Select the saved **Demo cuboid** and inspect the XY, XZ, and YZ views. Open the histogram to compare intensity bands. The Windows launcher `Start_CTPro.cmd` also works with the local `.venv` or a compatible existing runtime.

![Open the project in FRLBM](assets/steps/open-demo.svg)

![The synthetic project open in the workbench with orthogonal slice tabs, the saved ROI, and phase controls](assets/demo-workbench.png)

### 6. Check the project from the CLI

Use the read-only project summary to check the array size, spacing, saved ROI, and phase labels.

```powershell
.\.venv\Scripts\python.exe -m ctpro_workbench.cli inspect --project generated/demo
```

![Inspect the demo on the command line](assets/steps/cli-inspect.svg)

## Open your own volume

### 1. Record the source geometry

Use **File → New Project** or generate a dataset manifest from the CLI. Enter the array dimensions in ZYX order, the actual data type and endianness, the header length, and the XYZ voxel spacing. Use the original acquisition information to record spacing, origin, and direction evidence. Substitute your file and measurements in the example.

```powershell
.\.venv\Scripts\python.exe -m ctpro_workbench.cli init-dataset --raw 'D:\scans\volume.raw' --shape 64 128 128 --dtype uint16 --endian little --header 0 --spacing-mm 0.01 0.01 0.01 --spacing-evidence measured --out generated/dataset.json
```

![Describe a local RAW scan](assets/steps/raw-geometry.svg)

### 2. Create the project folder

For the CLI route, initialize the project from the manifest. The GUI creates the project folder as part of the new-project dialog.

```powershell
.\.venv\Scripts\python.exe -m ctpro_workbench.cli init-project --manifest generated/dataset.json --out generated/my-project
```

![Link a manifest to a project](assets/steps/init-project.svg)

### 3. Open and verify the scan

Open the new folder with **File → Open Project** or the command below. Compare shape, spacing, and slice orientation with the acquisition record. Keep the source volume at the path recorded in the project.

```powershell
.\.venv\Scripts\python.exe -m ctpro_workbench --project generated/my-project
```

![Review a scan or demo before analysis](assets/steps/source-identity.svg)

Continue with the [illustrated user guide](user-guide.md) or connect to [Dragonfly](dragonfly.md).
