"""Tests for FRReact native capability plumbing and spatial native classes.

These tests do not claim a live Dragonfly connection.  The live capability
probe and native operations are tested separately.
"""
import json
import os

import numpy as np

from frreact_workbench.core.frreact_reader import read_structure_package
from frreact_workbench.core.labels import (RockModel, RockPhase, build_rock_labels)
from frreact_workbench.core.pipeline import compute_structure_region
from frreact_workbench.core.roi import ROI
from frreact_workbench.core.structure_export import export_structure_package


def test_native_spatial_phase_overrides_only_inside_roi(demo_project):
    vol_manifest = demo_project.dataset_manifest
    from frreact_workbench.core.dataset import Volume
    volume = Volume(vol_manifest)
    demo_project.model.phases = [
        RockPhase(1, "class_1", 0, 2000, algorithm="multi_otsu"),
        RockPhase(2, "class_2", 2000, 65536, algorithm="multi_otsu"),
    ]
    native_roi = ROI(roi_id="", name="native_candidate", shape_kind="rectangle",
                     params={"x0": 2, "y0": 3, "x1": 5, "y1": 6},
                     z_start=2, z_end=5, dragonfly_roi_guid="guid-test")
    demo_project.rois.add(native_roi)
    demo_project.model.phases.append(
        RockPhase(3, "native_candidate_class", 0, 1, algorithm="imported",
                  spatial_roi_ids=[native_roi.roi_id], spatial_only=True))
    demo_project.model.validate()
    region = compute_structure_region(volume, demo_project.rois,
                                      demo_project.model)
    labels = region["rock_labels"]
    assert labels.shape == tuple(region["shape_zyx"])
    # Native class is spatial, not a global gray threshold.
    assert int((labels == 3).sum()) == 27
    assert int(((labels == 3) & ~region["roi_mask"]).sum()) == 0
    # Gray classes still classify the remaining ROI voxels.
    assert int(((labels == 1) | (labels == 2)).sum()) > 0


def test_spatial_phase_requires_existing_roi_reference(demo_project):
    from frreact_workbench.core.dataset import Volume
    volume = Volume(demo_project.dataset_manifest)
    demo_project.model.phases = [
        RockPhase(1, "class_1", 0, 65536, spatial_only=True,
                  spatial_roi_ids=["missing-roi"]),
    ]
    demo_project.model.validate()
    try:
        compute_structure_region(volume, demo_project.rois, demo_project.model)
    except Exception as exc:  # noqa: BLE001
        assert "does not exist" in str(exc) or "References" in str(exc)
    else:
        raise AssertionError("spatial phase without ROI should fail region build")


def test_structure_package_origin_is_bbox_local(demo_project, tmp_path):
    demo_project.model.phases = [
        RockPhase(1, "class_1", 0, 2000, algorithm="multi_otsu"),
        RockPhase(2, "class_2", 2000, 65536, algorithm="multi_otsu"),
    ]
    demo_project.model.validate()
    out = tmp_path / "package"
    summary = export_structure_package(str(out), demo_project)
    manifest = json.load(open(out / "manifest.json", encoding="utf-8"))
    origin = manifest["physical_coordinates"]["origin_m_xyz"]
    source = demo_project.dataset_manifest.origin_m_xyz
    spacing = demo_project.dataset_manifest.spacing_m_xyz
    # demo ROI bbox starts at z=1,y=3,x=2 in the synthetic volume.
    expected = [source[0] + 2 * spacing[0],
                source[1] + 3 * spacing[1],
                source[2] + 1 * spacing[2]]
    assert np.allclose(origin, expected)
    readback = read_structure_package(str(out))
    assert readback["all_ok"] is True
    assert readback["hashes_verified"] is True
    assert readback["shape_zyx"] == [9, 12, 10]
