"""ROI deletion must remove every dependent state, not only the ROI box."""
import json
import os

import numpy as np
import pytest

from frreact_workbench.ase.annotations import AnnotationRegion, AnnotationStore
from frreact_workbench.core.dataset import Volume
from frreact_workbench.core.flow import default_regions
from frreact_workbench.core.hydraulic import flatten_bbox_zyx
from frreact_workbench.core.labels import RockModel, RockPhase
from frreact_workbench.core.pipeline import compute_structure_region
from frreact_workbench.core.project import Project
from frreact_workbench.core.roi import ROI
from frreact_workbench.core.roi_lifecycle import (audit_hydraulic_residuals,
                                                cleanup_outside_roi_codes,
                                                delete_rois)
from frreact_workbench.core.structure_export import export_structure_package


def _model():
    phases = [
        RockPhase(phase_id=1, candidate_name="Attenuation A", gray_min=0,
                  gray_max=30000, algorithm="manual"),
        RockPhase(phase_id=2, candidate_name="Attenuation B", gray_min=30000,
                  gray_max=65536, algorithm="manual"),
    ]
    model = RockModel(phases=phases)
    model.validate()
    return model


def _add_overlap_project(project):
    project.model = _model()
    project.flow = default_regions(project.model, source="manual")
    # The fixture creates its first ROI with a generated ID; make the test IDs
    # explicit so assertions address stable source objects.
    project.rois.rois[0].roi_id = "r1"
    project.rois.add(ROI(roi_id="r2", name="ROI_B", shape_kind="rectangle",
                         params={"x0": 5, "y0": 5, "x1": 15, "y1": 17},
                         z_start=3, z_end=12))
    project.save()
    return project


def _region(project):
    volume = Volume(project.dataset_manifest)
    return compute_structure_region(volume, project.rois, project.model)


def _assign(project, mask, bbox, domain_id, sources, provenance="manual_confirmed"):
    return project.hydraulic_map().set_mask(
        mask, bbox, domain_id, provenance=provenance,
        evidence_type="synthetic_test", evidence_source="test_roi_lifecycle",
        spatial_scale="voxel", source_roi_ids=sources,
        selection_kind="test")


def test_delete_overlap_rebuilds_from_remaining_source_and_survives_reopen(
        demo_project, tmp_path):
    project = _add_overlap_project(demo_project)
    region = _region(project)
    bbox = flatten_bbox_zyx(region["bbox_zyx_half_open"])
    masks = region["roi_union"]
    m1 = np.asarray(masks["r1"], dtype=bool)
    m2 = np.asarray(masks["r2"], dtype=bool)
    assert (m1 & m2).any(), "fixture must overlap"
    _assign(project, m1, bbox, 2, ["r1"])
    _assign(project, m2, bbox, 3, ["r2"])
    project.save()
    hm = project.hydraulic_map()
    before = hm.labels_for_bbox(bbox).copy()
    result = delete_rois(project, ["r1"], save=True)
    assert result["deleted_roi_ids"] == ["r1"]
    assert result["hydraulic_mode"] == "rebuilt"
    assert [r.roi_id for r in project.rois] == ["r2"]
    reopened = Project.load(project.root_dir)
    assert [r.roi_id for r in reopened.rois] == ["r2"]
    labels = reopened.hydraulic_map().labels_for_bbox(bbox)
    assert np.all(labels[m2 & ~m1] == 3)
    assert np.all(labels[m1 & ~m2] == 0)
    # Shared voxels keep the surviving source, never a 5/UNCERTAIN placeholder.
    assert not np.any(labels == 5)
    assert len(reopened.hydraulic_map().assignments) == 1
    rec = reopened.hydraulic_map().assignments[0]
    assert rec["source_roi_ids"] == ["r2"]
    assert np.any(before[m1 & ~m2] == 2), "test setup should have deleted data"
    package = export_structure_package(str(tmp_path / "package"), reopened)
    assert package["counts"]["roi_voxels"] == int(m2.sum())
    exported = np.fromfile(
        os.path.join(tmp_path, "package", "arrays",
                     "hydraulic_domain_labels.uint8.raw"), dtype=np.uint8)
    assert not np.any(exported == 5)
    assert int(np.count_nonzero(exported == 3)) == int(np.count_nonzero(m2))


def test_repeated_delete_is_safe_and_does_not_touch_remaining(demo_project):
    project = _add_overlap_project(demo_project)
    region = _region(project)
    bbox = flatten_bbox_zyx(region["bbox_zyx_half_open"])
    m2 = np.asarray(region["roi_union"]["r2"], dtype=bool)
    _assign(project, m2, bbox, 3, ["r2"])
    project.save()
    first = delete_rois(project, ["r1"], save=True)
    labels_after_first = project.hydraulic_map().labels_for_bbox(bbox).copy()
    second = delete_rois(project, ["r1"], save=True)
    assert first["deleted_roi_ids"] == ["r1"]
    assert second["deleted_roi_ids"] == []
    assert second["hydraulic_mode"] == "no_op"
    assert np.array_equal(labels_after_first,
                          project.hydraulic_map().labels_for_bbox(bbox))


def test_delete_all_rois_clears_exclusive_codes_and_annotation_training_source(demo_project):
    project = _add_overlap_project(demo_project)
    region = _region(project)
    bbox = flatten_bbox_zyx(region["bbox_zyx_half_open"])
    m1 = np.asarray(region["roi_union"]["r1"], dtype=bool)
    _assign(project, m1, bbox, 4, ["r1"])
    codes = project.hydraulic_map().ensure_codes()
    codes[0, 0, 0] = 4  # deliberately outside every ROI / assignment bbox
    codes.flush()
    store = AnnotationStore(project.annotations_file, project.dataset_manifest.shape)
    store.add_region(AnnotationRegion(
        region_id="reg_r1", label="manual", plane="XY", bbox_zyx=list(bbox),
        runs=[[0, 0, 0, 1]], class_id=1, source_roi_ids=["r1"]))
    project.save()
    result = delete_rois(project, ["r1", "r2"], save=True)
    assert result["deleted_roi_ids"] == ["r1", "r2"]
    assert len(project.rois) == 0
    labels = project.hydraulic_map().labels_for_bbox(bbox)
    assert not np.any(labels != 0)
    assert project.hydraulic_map().ensure_codes()[0, 0, 0] == 0
    reopened = Project.load(project.root_dir)
    assert len(reopened.rois) == 0
    assert reopened.annotation_store().regions == []
    assert not os.path.isfile(os.path.join(project.roi_dir, "r1.json"))
    assert not os.path.isfile(os.path.join(project.roi_dir, "r2.json"))


def test_cleanup_clears_only_voxels_outside_all_current_rois(demo_project):
    project = _add_overlap_project(demo_project)
    region = _region(project)
    bbox = flatten_bbox_zyx(region["bbox_zyx_half_open"])
    rim = np.asarray(region["roi_union"]["r1"], dtype=bool)
    local = tuple(int(v) for v in np.argwhere(rim)[0])
    inside = (bbox[0] + local[0], bbox[2] + local[1], bbox[4] + local[2])
    codes = project.hydraulic_map().ensure_codes()
    codes[0, 0, 0] = 2
    codes[inside] = 3
    codes.flush()
    project.save()
    before = audit_hydraulic_residuals(project)
    assert before["outside_roi_nonzero_voxels"] >= 1
    result = cleanup_outside_roi_codes(project)
    assert result["cleared_voxels"] >= 1
    after = audit_hydraulic_residuals(project)
    assert after["outside_roi_nonzero_voxels"] == 0
    labels = project.hydraulic_map().labels_for_bbox(bbox)
    assert labels[local] == 3
    assert not np.any(labels == 5)


def test_legacy_assignment_is_reported_not_guessed(demo_project):
    project = _add_overlap_project(demo_project)
    region = _region(project)
    bbox = flatten_bbox_zyx(region["bbox_zyx_half_open"])
    m1 = np.asarray(region["roi_union"]["r1"], dtype=bool)
    # No source IDs/target provenance: simulates an old project.
    project.hydraulic_map().set_mask(
        m1, bbox, 2, provenance="manual_confirmed",
        evidence_type="legacy", evidence_source="legacy", spatial_scale="voxel")
    project.save()
    result = delete_rois(project, ["r1"], save=True)
    assert result["hydraulic_mode"] == "legacy_exclusive_clear"
    assert result["unresolved_assignments"]
    assert result["warnings"]
    labels = project.hydraulic_map().labels_for_bbox(bbox)
    assert not np.any(labels == 5)
