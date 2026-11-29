# Validation history

The historical releases were published under the CTPro name. The entries below record the scope of the supplied checks. For the current native workflow, see [60R validation](validation.md).

| Version | Checks recorded | Scope |
| --- | --- | --- |
| 1.2 | 161 tests passed after workspace migration, with offscreen Qt. The release also benchmarked multiscale features and Random Forest prediction on synthetic volumes. | Software and performance checks, with independent physical interpretation still required. |
| 1.2.1 | Verified orthogonal ROI planes, cube and cuboid constraints, sparse brushes, integer thresholds, and project reload. The recorded suite had 197 passing tests. | Synthetic cases and selected GUI runs. |
| 1.3 | Added whole-class and connected-component selection, voxel-level hydraulic domains, and a structure-package contract for downstream consumers. | Segmentation and hydraulic labels were tracked separately. |
| 1.3.1 | Checked mapping, assignment clearing, reload, and handoff in a controlled copy of the 55R project. The terminal uint16 class used the interval `[65535,65536)`. | The 55R handoff record concerns workbench outputs. Solver and M1 status remained open. |
| 1.3.2 | Tested ROI deletion across hydraulic ownership, annotation sources, and derived exports, including overlaps and legacy data. | Legacies without attributable sources retained their legacy status. |
| 1.4.0 | Streamed a 4,140,000,000-byte Dragonfly time point and verified the local RAW against its source hash. The recorded client RSS increase was about 24.4 MB. | One import configuration, including later ROI and export checks. |
| 1.5.0 | Checked native thresholds, connected components, MultiROI read-back, an independent phase-6 voxel count, and structure export. | Native 60R checks, with interactive-result status documented separately. |

## Historical pilot packages

The supplied 27C18R examples use a native-resolution `128 × 128 × 128` ROI with source bounds `[936:1064, 1015:1143, 428:556]` in ZYX order. Spacing was recorded as inferred at `1.15081e-05 m`. The stored structure package contains 2,097,152 ROI voxels and 280,747 pore candidates. Its legacy OpenLB-format export is an exchange artifact whose existence does not establish successful solver import.

The [pilot examples](../examples/README.md) describe how to read the archived exports. Future deliveries should use the [structure-package format](structure-package.md).
