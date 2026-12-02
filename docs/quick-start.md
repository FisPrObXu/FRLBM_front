# Quick start

Open an included CT project first, then apply the workflow to your own scan. The included projects work independently of Dragonfly.

## Install on Windows

### 1. Download and extract FRReact_front

Download **FRReact_front-v1.0.2.zip** from the [v1.0.2 release](https://github.com/FisPrObXu/FRReact_front/releases/tag/v1.0.2). Extract it to a writable folder and open PowerShell where `README.md` and `requirements.txt` are located.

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

## Open an included example

### 4. Locate the project folder

Open the `examples` directory inside the extracted package. Each project includes its own volume, manifest, and saved ROI.

![Locate the included example projects](assets/steps/find-example.svg)

### 5. Launch the workbench

```powershell
.\.venv\Scripts\python.exe -m frreact_workbench --project examples/example1
```

Select **Volume ROI** and inspect the XY, XZ, and YZ views. To use the launcher, run `Start_FRReact.cmd` and select the project from the **File** menu.

![Open an included project and select the saved ROI](assets/steps/open-example.svg)

![Grayscale slice from the CT crop shipped with the examples](../examples/example2/structure_export/preview/xy_gray_064.png)

### 6. Check the project from the CLI

Review the volume dimensions, spacing, and ROI without editing the project.

```powershell
.\.venv\Scripts\python.exe -m frreact_workbench.cli inspect --project examples/example1
```

![Inspect the example project on the command line](assets/steps/cli-inspect.svg)

## Open your own volume

### 1. Record the source geometry

Use **File → New Project** or generate a dataset manifest from the CLI. Enter the array dimensions in ZYX order, the actual data type and endianness, the header length, and the XYZ voxel spacing. Use the original acquisition information to record spacing, origin, and direction evidence. Substitute your file and measurements in the example.

```powershell
.\.venv\Scripts\python.exe -m frreact_workbench.cli init-dataset --raw 'D:\scans\volume.raw' --shape 64 128 128 --dtype uint16 --endian little --header 0 --spacing-mm 0.01 0.01 0.01 --spacing-evidence measured --out generated/dataset.json
```

![Describe a local RAW scan](assets/steps/raw-geometry.svg)

### 2. Create the project folder

For the CLI route, initialize the project from the manifest. The GUI creates the project folder as part of the new-project dialog.

```powershell
.\.venv\Scripts\python.exe -m frreact_workbench.cli init-project --manifest generated/dataset.json --out generated/my-project
```

![Link a manifest to a project](assets/steps/init-project.svg)

### 3. Open and verify the scan

Open the new folder with **File → Open Project** or the command below. Compare shape, spacing, and slice orientation with the acquisition record. Keep the source volume at the path recorded in the project.

```powershell
.\.venv\Scripts\python.exe -m frreact_workbench --project generated/my-project
```

![Review a scan or demo before analysis](assets/steps/source-identity.svg)

Continue with the [illustrated user guide](user-guide.md) or connect to [Dragonfly](dragonfly.md).
