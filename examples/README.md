# Synthetic demo

From the repository root, run `python -m examples.make_demo generated/demo` and then `python -m ctpro_workbench --project generated/demo`. The generator writes a small little-endian RAW volume, its geometry and intensity ranges, a project, and a saved ROI. All intensities are synthetic.

## Recorded 27C18R pilot

`27C18R_pilot_128/` and `27C18R_pilot_128_v112/` contain the historical project manifests and derived exports. The source paths were made repository-relative. To open either historical project interactively, place the corresponding full input volume at the relative path recorded in that project's dataset manifest. The source shape is `[2000, 1800, 1200]` ZYX and the format is little-endian uint16 with a zero-byte header. The project manifests retain the original ROI and spacing evidence.

The [v1.1.2 structure export](27C18R_pilot_128_v112/structure_export/manifest.json) contains a ready-made 128-cubed crop, label arrays, and preview images. Its byte-level verifications for binary members carry over. English metadata has publication-specific hashes in the checksum sidecars and manifest. See the [validation history](../docs/history.md) for interpretation.
