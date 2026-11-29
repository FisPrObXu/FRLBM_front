# FRLBM_front

FRLBM is a Windows desktop workbench for preparing micro-CT volumes and delivering voxel-scale structure data to downstream models. It supports orthogonal slice inspection, 3D regions of interest, attenuation-based segmentation, and export of geometry, phase labels, and provenance.

You can use FRLBM on local volumes or connect it to **Dragonfly** through the FRLBM Native Bridge. The Python module is still named `ctpro_workbench` for compatibility with earlier CTPro projects and scripts.

## Get started

[Download FRLBM_front v1.0.0](https://github.com/FisPrObXu/FRLBM_front/releases/tag/v1.0.0) and follow the [illustrated setup](docs/quick-start.md). The release ZIP contains the source, examples, and documentation and uses a local Python 3.10 environment.

From the repository directory, create a Python 3.10 environment and install the dependencies.

```powershell
py -3.10 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m examples.make_demo generated/demo
.\.venv\Scripts\python.exe -m ctpro_workbench --project generated/demo
```

The demo uses a small synthetic volume and runs independently of Dragonfly.

![Generate a small synthetic volume, its project manifest, and the saved ROI](docs/assets/steps/make-demo.svg)

## Documentation

| I want to… | Start here |
| --- | --- |
| Install the workbench, run the demo, or import a RAW volume | [Quick start](docs/quick-start.md) |
| Work with regions of interest, segmentation, and phase labels | [User guide](docs/user-guide.md) |
| Look up defaults and limits or check a workflow manually | [Parameters](docs/parameters.md) · [Checklist](docs/checklist.md) |
| Install the plugin or use Dragonfly's native tools | [Dragonfly integration](docs/dragonfly.md) |
| Read a structure package or build a downstream importer | [Structure package format](docs/structure-package.md) |
| Reproduce the 60R checks or assess what was verified | [Validation](docs/validation.md) |
| Run tests or work on the source | [Development](docs/development.md) |

## Interpreting results

The workbench records attenuation and structure at the voxel scale. Mineral identification requires independent evidence such as SEM–EDS. A pore candidate or a mapped hydraulic domain also requires review before it can support a physical interpretation. Solver materials, constitutive parameters, and boundary conditions belong to the downstream model.

See the [release notes](RELEASE_NOTES.md) and [data notes](DATA_NOTES.md) for the version history and input-data requirements.
