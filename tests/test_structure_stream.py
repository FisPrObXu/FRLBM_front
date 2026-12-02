import json
import os

import numpy as np

from frreact_workbench.core.labels import RockModel
from frreact_workbench.core.project import create_project
from frreact_workbench.core.roi import ROI
from frreact_workbench.core.structure_stream import export_structure_stream


def test_stream_export_preserves_roi_coordinates(tmp_path, synthetic_volume):
    manifest = synthetic_volume["manifest"]
    project = create_project(str(tmp_path / "proj"), "stream", manifest)
    project.rois.add(ROI(roi_id="", name="offset", shape_kind="rectangle",
                         params={"x0": 2, "y0": 3, "x1": 12, "y1": 15},
                         z_start=3, z_end=9))
    project.model = RockModel(phases=[])
    project.model.add_phase("low", 0.0, 2000.0, algorithm="manual")
    project.model.add_phase("high", 2000.0, 65536.0, algorithm="manual")
    project.save()
    out = tmp_path / "stream_pkg"
    summary = export_structure_stream(str(out), project)
    assert summary["streamed"] is True
    assert summary["verification"]["all_ok"] is True
    meta = json.loads((out / "manifest.json").read_text(encoding="utf-8"))
    assert meta["roi_bbox_in_source_zyx_half_open"] == [[3, 9], [3, 15], [2, 12]]
    assert meta["shape_zyx"] == [6, 12, 10]
    assert meta["origin_m_xyz"][0] == synthetic_volume["manifest"].origin_m_xyz[0] + 2 * 1.15e-5
    gray = np.fromfile(out / "arrays" / "roi_gray.uint16.raw", dtype="<u2").reshape(6, 12, 10)
    expected = synthetic_volume["array"][3:9, 3:15, 2:12]
    assert np.array_equal(gray, expected)
    mask = np.fromfile(out / "arrays" / "roi_mask.uint8.raw", dtype=np.uint8).reshape(6, 12, 10)
    assert mask.sum() == 6 * 12 * 10
    assert meta["counts"]["roi_voxels"] == int(mask.sum())
    # Completed streamed package can be reopened with resume=True without
    # rewriting arrays; counts are reconstructed from the completed arrays.
    second = export_structure_stream(str(out), project, resume=True)
    assert second["verification"]["all_ok"] is True
    assert second["counts"]["roi_voxels"] == int(mask.sum())
