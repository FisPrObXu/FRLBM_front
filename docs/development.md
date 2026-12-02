# Development

Run commands from the repository root with the environment set up in the [quick start](quick-start.md).

### 1. Check the CLI help

```powershell
.\.venv\Scripts\python.exe -m frreact_workbench.cli --help
```

![Find the CLI entry points](assets/steps/cli-help.svg)

### 2. Run the regression suite

```powershell
.\.venv\Scripts\python.exe -m pytest
```

![Run the regression suite](assets/steps/pytest.svg)


The tests cover raw and linked volumes, region geometry, annotation, hydraulic mapping, bridge behavior, and package verification. The suite uses an offscreen Qt platform by default. Live Dragonfly validation requires a separate Dragonfly installation and the relevant data.

| Area | Location |
| --- | --- |
| Desktop window, dialogs, and viewers | [`frreact_workbench/gui/`](../frreact_workbench/gui) |
| Volume, ROI, hydraulic, and export logic | [`frreact_workbench/core/`](../frreact_workbench/core) |
| Interactive segmentation | [`frreact_workbench/ase/`](../frreact_workbench/ase) |
| Dragonfly plugin and host | [`frreact_workbench/dragonfly/`](../frreact_workbench/dragonfly) |
| Validation scripts | [`scripts/`](../scripts) |
| Regression tests | [`tests/`](../tests) |

Use `ase-train`, `ase-predict`, `ase-query`, and `ase-status` to train, predict, select uncertain locations, and inspect the current model. Use `export-structure` for the normal structure export and `export-structure-stream` for the resumable path. Each subcommand has its own `--help`.

Optional CUDA features use CuPy. Set `FRREACT_GPU_PREFERRED_NAME` to the exact name of a supported device if it differs from the reference RTX 4070 Ti. Use the application's backend diagnostics to confirm the selected device or CPU fallback. Windows graphics preferences can control which adapter Qt/VTK uses independently of CUDA.

![Check the selected compute backend](assets/steps/gpu-choice.svg)

Run regression tests after editing schemas, array serialization, or bridge messages. Preserve the on-disk fields and protocol values that existing projects and clients use.
