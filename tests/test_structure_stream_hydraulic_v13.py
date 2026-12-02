"""v1.3 streamed structure package carries independent hydraulic layers."""
import json

import numpy as np

from frreact_workbench.core.project import create_project
from frreact_workbench.core.roi import ROI
from frreact_workbench.core.structure_stream import export_structure_stream


def test_stream_hydraulic_arrays_and_mapping(tmp_path, synthetic_volume):
    project = create_project(str(tmp_path / "proj"), "stream_hyd",
                             synthetic_volume["manifest"])
    project.rois.add(ROI(roi_id="", name="offset", shape_kind="rectangle",
                         params={"x0": 2, "y0": 3, "x1": 12, "y1": 15},
                         z_start=3, z_end=9))
    project.model.add_phase("low", 0.0, 2000.0, algorithm="manual")
    project.model.add_phase("high", 2000.0, 65536.0, algorithm="manual")
    project.save()
    bbox = (3, 9, 3, 15, 2, 12)
    mask = np.zeros((6, 12, 10), dtype=bool)
    mask[0, 0, 0] = True
    project.hydraulic_map().set_mask(
        mask, bbox, 2, provenance="manual_confirmed",
        evidence_type="pore_fraction", evidence_source="synthetic",
        spatial_scale="voxel")
    out = tmp_path / "stream_hyd"
    summary = export_structure_stream(str(out), project)
    assert summary["verification"]["all_ok"], summary["verification"]["errors"]
    meta = json.loads((out / "manifest.json").read_text(encoding="utf-8"))
    assert meta["hydraulic_domain_status"] == "provided"
    assert "arrays/hydraulic_domain_labels.uint8.raw" in meta["arrays"]
    mapping = json.loads((out / "hydraulic_domain_mapping.json")
                         .read_text(encoding="utf-8"))
    assert mapping["domains"][2]["voxel_count"] == 1
    assert mapping["domains"][2]["source_attenuation_classes"]
    labels = np.fromfile(out / "arrays" / "hydraulic_domain_labels.uint8.raw",
                         dtype=np.uint8).reshape(meta["shape_zyx"])
    assert int(labels.sum()) == 2
    prov = np.fromfile(out / "arrays" / "hydraulic_domain_provenance.uint8.raw",
                       dtype=np.uint8).reshape(meta["shape_zyx"])
    assert int(prov.max()) == 1
