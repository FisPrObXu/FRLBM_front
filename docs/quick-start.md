# Quick start

## Install on Windows

Use 64-bit Python 3.10. Run the following commands in PowerShell from the repository directory.

```powershell
py -3.10 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

The CUDA wheels in `requirements.txt` support optional GPU feature extraction. On a CPU-only installation, install the other pinned dependencies and omit the three CUDA-related wheel lines. See [Development](development.md) for GPU selection and diagnostic commands.

Start the GUI with `Start_CTPro.cmd` or `.\.venv\Scripts\python.exe -m ctpro_workbench`. If you already have a compatible portable installation, the batch launcher also recognizes `runtime\python.exe`.

## Open the synthetic example

```powershell
.\.venv\Scripts\python.exe -m examples.make_demo generated/demo
.\.venv\Scripts\python.exe -m ctpro_workbench --project generated/demo
```

Open the saved ROI, inspect its XY, XZ, and YZ slices, and compare the three synthetic intensity bands in the histogram. The demo geometry and thresholds are for software practice.

## Open your own volume

Use the new RAW project dialog to specify shape in **Z, Y, X** order, dtype, byte order, header length, spacing, and intensity range. Retain the provenance of spacing, origin, and direction. An identity direction or an assumed spacing should be recorded as such.

For a reproducible CLI setup, substitute your file path, voxel dimensions, and spacing.

```powershell
.\.venv\Scripts\python.exe -m ctpro_workbench.cli init-dataset --raw D:\scans\volume.raw --shape 64 128 128 --dtype uint16 --endian little --header 0 --spacing-mm 0.01 0.01 0.01 --spacing-evidence measured --out generated/dataset.json
.\.venv\Scripts\python.exe -m ctpro_workbench.cli init-project --manifest generated/dataset.json --out generated/my-project
.\.venv\Scripts\python.exe -m ctpro_workbench --project generated/my-project
```

The source volume is opened for reading. Keep it available at the path recorded in the project. For Dragonfly channels, use the [bridge installation and import guide](dragonfly.md).
