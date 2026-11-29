"""Full-resolution ROI analysis and A->B package on the imported 60R project."""
from __future__ import annotations

import json
import os
import sys
import time

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from ctpro_workbench.core.dataset import Volume
from ctpro_workbench.core.flow import default_regions
from ctpro_workbench.core.pipeline import (build_model_from_histogram,
                                           compute_region, roi_histogram)
from ctpro_workbench.core.project import Project
from ctpro_workbench.core.roi import ROI
from ctpro_workbench.core.structure_export import export_structure_package


def main() -> int:
    project = Project.load(os.path.abspath(sys.argv[1]))
    side = int(sys.argv[2]) if len(sys.argv) > 2 else 300
    volume = Volume(project.dataset_manifest)
    nz, ny, nx = volume.shape
    z0 = max(0, (nz - side) // 2)
    y0 = max(0, (ny - side) // 2)
    x0 = max(0, (nx - side) // 2)
    roi = ROI(roi_id="roi_60R_center", name="ROI_60R_center_%d" % side,
              shape_kind="rectangle",
              params={"x0": x0, "y0": y0, "x1": min(nx, x0 + side),
                      "y1": min(ny, y0 + side)},
              z_start=z0, z_end=min(nz, z0 + side),
              notes="Cube ROI; unresetd.")
    existing = [r for r in project.rois.rois if r.roi_id == roi.roi_id]
    if existing:
        # Idempotent acceptance rerun: never add a second overlapping ROI.
        roi = existing[0]
    else:
        project.rois.add(roi)
    t0 = time.perf_counter()
    hist = roi_histogram(volume, project.rois, bins=4096, chunk_z=16)
    model, rec = build_model_from_histogram(hist, classes=4, method="multi_otsu")
    project.model = model
    project.flow = default_regions(model, source="algorithm_default")
    region = compute_region(volume, project.rois, project.model, project.flow)
    project.save_rock_model_arrays({
        "rock_phase_labels": region["rock_labels"],
        "flow_model_labels": region["flow_labels"],
        "porosity_map": region["porosity"],
        "permeability_map": np.stack([region["kxx"], region["kyy"],
                                      region["kzz"]], axis=-1),
    })
    project.save()
    package_dir = os.path.join(project.root_dir, "structure_export_v140_%s"
                               % time.strftime("%Y%m%d_%H%M%S"))
    export = export_structure_package(package_dir, project)
    metrics = {
        "project": project.root_dir,
        "shape_zyx": list(volume.shape),
        "roi": roi.to_dict(), "roi_voxels": int(roi.voxel_count(volume.shape)),
        "thresholds": [p.gray_min for p in model.sorted_phases()][1:],
        "phase_ranges": [[p.phase_id, p.gray_min, p.gray_max]
                         for p in model.sorted_phases()],
        "phase_counts": {str(k): int(v) for k, v in
                         zip(*np.unique(region["rock_labels"], return_counts=True))},
        "pore_candidate_voxels": int(np.count_nonzero(
            region["rock_labels"] == model.sorted_phases()[0].phase_id)),
        "package_dir": package_dir,
        "package_counts": export["counts"],
        "verification_all_ok": export["verification"]["all_ok"],
        "verification_errors": export["verification"]["errors"],
        "elapsed_s": time.perf_counter() - t0,
    }
    with open(os.path.join(project.root_dir, "analysis_metrics.json"), "w",
              encoding="utf-8") as handle:
        json.dump(metrics, handle, ensure_ascii=False, indent=2, default=str)
        handle.write("\n")
    print(json.dumps(metrics, ensure_ascii=False, indent=2, default=str))
    return 0 if export["verification"]["all_ok"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
