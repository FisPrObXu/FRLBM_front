"""v1.3 A-side: hydraulic domains, provenance precedence and package round-trip."""
import json
import os

import numpy as np
import pytest

from frreact_workbench.core.flow import default_regions
from frreact_workbench.core.hydraulic import (DOMAIN_IDS, HYDRAULIC_DOMAINS,
                                            PROVENANCE_NAMES, HydraulicDomainMap,
                                            HydraulicError, flatten_bbox_zyx)
from frreact_workbench.core.labels import RockModel, RockPhase
from frreact_workbench.core.pipeline import compute_structure_region
from frreact_workbench.core.project import Project
from frreact_workbench.core.selection import component_at, select_attenuation_class
from frreact_workbench.core.structure_export import export_structure_package


def _model():
    phases = [
        RockPhase(phase_id=1, candidate_name="Attenuation A", gray_min=0,
                  gray_max=3000, algorithm="manual"),
        RockPhase(phase_id=2, candidate_name="Attenuation B", gray_min=3000,
                  gray_max=65536, algorithm="manual"),
    ]
    model = RockModel(phases=phases)
    model.validate()
    return model


def _prepare(project):
    project.model = _model()
    project.flow = default_regions(project.model, source="manual")
    project.save()
    return project


def _region(project):
    from frreact_workbench.core.dataset import Volume
    volume = Volume(project.dataset_manifest)
    return compute_structure_region(volume, project.rois, project.model)


def test_flatten_bbox_accepts_pipeline_and_flat_forms():
    expected = (1, 5, 2, 6, 3, 7)
    assert flatten_bbox_zyx(expected) == expected
    assert flatten_bbox_zyx([[1, 5], [2, 6], [3, 7]]) == expected
    with pytest.raises(HydraulicError):
        flatten_bbox_zyx([1, 2])


def test_all_domains_and_resolved_void_confirmation(demo_project):
    _prepare(demo_project)
    region = _region(demo_project)
    bbox = region["bbox_zyx_half_open"]
    roi = np.asarray(region["roi_mask"], dtype=bool)
    hm = demo_project.hydraulic_map()
    for domain_id in (2, 3, 4, 5):
        mask = np.zeros(roi.shape, dtype=bool)
        mask[0, 0, 0] = True
        if not roi[0, 0, 0]:
            # select the first ROI voxel in this bbox
            coords = np.argwhere(roi)
            z, y, x = coords[0]
            mask[z, y, x] = True
        record = hm.set_mask(mask, flatten_bbox_zyx(bbox), domain_id,
                             provenance="manual_confirmed",
                             evidence_type="synthetic_test" if domain_id in (2, 3) else "unknown",
                             evidence_source="unit_test" if domain_id in (2, 3) else "unspecified",
                             spatial_scale="voxel" if domain_id in (2, 3) else "unresolved")
        assert record["domain_id"] == domain_id
        assert record["voxel_count"] >= 1
    # Domain 1 requires explicit confirmation and manual provenance.
    mask = np.zeros(roi.shape, dtype=bool)
    coords = np.argwhere(roi)
    z, y, x = coords[-1]
    mask[z, y, x] = True
    with pytest.raises(HydraulicError):
        hm.set_mask(mask, flatten_bbox_zyx(bbox), 1, provenance="manual_confirmed")
    with pytest.raises(HydraulicError):
        hm.set_mask(mask, flatten_bbox_zyx(bbox), 1, provenance="rf_predicted",
                    confirm_resolved_void=True)
    record = hm.set_mask(mask, flatten_bbox_zyx(bbox), 1,
                         provenance="manual_confirmed", confirm_resolved_void=True,
                         evidence_type="visual_confirmation",
                         evidence_source="unit_test", spatial_scale="voxel")
    assert record["domain_name"] == "RESOLVED_VOID"
    payload = hm.mapping_payload(bbox, roi, np.asarray(region["rock_labels"]),
                                 demo_project.model)
    assert [r["hydraulic_domain_id"] for r in payload["domains"]] == list(DOMAIN_IDS)
    assert {r["domain_name"] for r in payload["domains"]} == set(HYDRAULIC_DOMAINS.values())
    assert payload["domains"][0]["mapping_status"] == "outside_or_unassigned"
    assert payload["domains"][1]["label_provenance"] == "manual_confirmed"


def test_manual_precedence_and_split_same_attenuation_class(demo_project):
    _prepare(demo_project)
    region = _region(demo_project)
    bbox = flatten_bbox_zyx(region["bbox_zyx_half_open"])
    roi = np.asarray(region["roi_mask"], dtype=bool)
    phase = select_attenuation_class(region["rock_labels"], roi, 1)
    assert phase.any()
    coords = np.argwhere(phase)
    seed = tuple(int(v) for v in coords[0])
    component = component_at(phase, seed, connectivity=26)
    assert component.any()

    hm = demo_project.hydraulic_map()
    weak = hm.set_mask(component, bbox, 2,
                       provenance="threshold_pseudolabel",
                       evidence_type="threshold", evidence_source="test",
                       spatial_scale="voxel")
    assert weak["voxel_count"] == int(component.sum())
    # A weak label must not overwrite the manual label.
    manual = hm.set_mask(component, bbox, 3, provenance="manual_confirmed",
                         evidence_type="manual", evidence_source="test",
                         spatial_scale="voxel")
    assert manual["voxel_count"] == int(component.sum())
    before = hm.labels_for_bbox(bbox)
    with pytest.raises(HydraulicError):
        hm.set_mask(component, bbox, 4, provenance="rf_predicted",
                    evidence_type="rf", evidence_source="test",
                    spatial_scale="voxel")
    after = hm.labels_for_bbox(bbox)
    assert np.array_equal(before, after), "rf_predicted shall not overwrite manual_confirmed"

    # Split one attenuation class into two hydraulic domains by spatial subset.
    half = len(coords) // 2
    assert half >= 1
    part_a = np.zeros_like(component)
    part_b = np.zeros_like(component)
    for z, y, x in coords[:half]:
        part_a[z, y, x] = True
    for z, y, x in coords[half:]:
        part_b[z, y, x] = True
    if part_b.any():
        hm.set_mask(part_a, bbox, 2, provenance="manual_confirmed",
                    evidence_type="pore_fraction", evidence_source="test",
                    spatial_scale="voxel")
        hm.set_mask(part_b, bbox, 5, provenance="manual_confirmed",
                    evidence_type="unresolved", evidence_source="test",
                    spatial_scale="voxel")
        labels = hm.labels_for_bbox(bbox)
        sel = labels[phase]
        assert set(np.unique(sel).tolist()).issuperset({2, 5})


def test_five_hydraulic_domains_coexist_and_counts(demo_project):
    _prepare(demo_project)
    region = _region(demo_project)
    bbox = flatten_bbox_zyx(region["bbox_zyx_half_open"])
    roi = np.asarray(region["roi_mask"], dtype=bool)
    coords = np.argwhere(roi)
    assert len(coords) >= 5
    hm = demo_project.hydraulic_map()
    for domain_id, (z, y, x) in zip((1, 2, 3, 4, 5), coords[:5]):
        mask = np.zeros(roi.shape, dtype=bool)
        mask[z, y, x] = True
        hm.set_mask(mask, bbox, domain_id,
                    provenance="manual_confirmed",
                    evidence_type="test_evidence" if domain_id in (2, 3) else "unknown",
                    evidence_source="unit_test" if domain_id in (2, 3) else "unspecified",
                    spatial_scale="voxel" if domain_id in (2, 3) else "unresolved",
                    confirm_resolved_void=(domain_id == 1))
    payload = hm.mapping_payload(bbox, roi, np.asarray(region["rock_labels"]),
                                 demo_project.model)
    counts = {r["hydraulic_domain_id"]: r["voxel_count"] for r in payload["domains"]}
    for domain_id in (1, 2, 3, 4, 5):
        assert counts[domain_id] == 1
    assert payload["domains"][1]["mapping_status"] == "assigned"
    assert payload["domains"][2]["mapping_status"] == "assigned"
    assert payload["domains"][3]["mapping_status"] == "assigned"


def test_hydraulic_map_save_reopen(tmp_path, demo_project):
    _prepare(demo_project)
    region = _region(demo_project)
    bbox = flatten_bbox_zyx(region["bbox_zyx_half_open"])
    roi = np.asarray(region["roi_mask"], dtype=bool)
    mask = np.zeros(roi.shape, dtype=bool)
    z, y, x = np.argwhere(roi)[0]
    mask[z, y, x] = True
    demo_project.hydraulic_map().set_mask(
        mask, bbox, 4, provenance="manual_confirmed",
        evidence_type="impermeable_test", evidence_source="unit_test",
        spatial_scale="voxel")
    demo_project.save()
    reopened = Project.load(demo_project.root_dir)
    assert reopened.hydraulic is not None
    assert os.path.isfile(reopened.hydraulic_codes_file)
    assert os.path.isfile(reopened.hydraulic_mapping_file)
    assert int(reopened.hydraulic_map().labels_for_bbox(bbox)[mask].max()) == 4
    payload = reopened.hydraulic_map().mapping_payload(
        bbox, roi, np.asarray(region["rock_labels"]), reopened.model)
    assert payload["domains"][4]["voxel_count"] == 1


def test_reading_mapping_does_not_create_full_volume_file(demo_project):
    _prepare(demo_project)
    region = _region(demo_project)
    bbox = flatten_bbox_zyx(region["bbox_zyx_half_open"])
    hm = demo_project.hydraulic_map()
    payload = hm.mapping_payload(bbox, np.asarray(region["roi_mask"], dtype=bool),
                                 np.asarray(region["rock_labels"]),
                                 demo_project.model)
    assert payload["domains"][0]["voxel_count"] > 0
    assert not os.path.isfile(demo_project.hydraulic_codes_file), (
        "Read-only statistics/open pagemarks should not create full volumes hydraulic codes File")


def test_clear_selection_undo_redo_and_reopen(demo_project):
    _prepare(demo_project)
    region = _region(demo_project)
    bbox = flatten_bbox_zyx(region["bbox_zyx_half_open"])
    roi = np.asarray(region["roi_mask"], dtype=bool)
    coords = np.argwhere(roi)
    assert len(coords) >= 2
    hm = demo_project.hydraulic_map()
    mask_a = np.zeros(roi.shape, dtype=bool)
    mask_b = np.zeros(roi.shape, dtype=bool)
    mask_a[tuple(coords[0])] = True
    mask_b[tuple(coords[1])] = True
    hm.set_mask(mask_a, bbox, 2, provenance="manual_confirmed",
                evidence_type="pore_fraction", evidence_source="test",
                spatial_scale="voxel")
    hm.set_mask(mask_b, bbox, 3, provenance="manual_confirmed",
                evidence_type="low_k_test", evidence_source="test",
                spatial_scale="voxel")
    labels = hm.labels_for_bbox(bbox)
    assert labels[mask_a].tolist() == [2]
    assert labels[mask_b].tolist() == [3]
    before_preview = hm.labels_for_bbox(bbox).copy()
    preview = hm.preview_clear(mask_a, bbox)
    assert np.array_equal(hm.labels_for_bbox(bbox), before_preview)
    assert preview["target_voxel_count"] == 1
    assert preview["cleared_assigned_voxels"] == 1
    edit = hm.clear_mask(mask_a, bbox, scope="selection")
    assert edit["operation"] == "clear"
    labels = hm.labels_for_bbox(bbox)
    assert labels[mask_a].tolist() == [0]
    assert labels[mask_b].tolist() == [3]
    payload = hm.mapping_payload(bbox, roi, np.asarray(region["rock_labels"]),
                                 demo_project.model)
    assert payload["domains"][2]["voxel_count"] == 0
    assert payload["domains"][2]["mapping_status"] == "not_provided"
    assert payload["unassigned_in_roi_voxels"] >= 1
    assert payload["outside_roi_voxels"] == int(roi.size - roi.sum())

    undo = hm.undo_last_clear()
    assert undo["edit_id"] == edit["edit_id"]
    labels = hm.labels_for_bbox(bbox)
    assert labels[mask_a].tolist() == [2]
    assert labels[mask_b].tolist() == [3]
    redo = hm.redo_last_clear()
    assert redo["edit_id"] == edit["edit_id"]
    assert hm.labels_for_bbox(bbox)[mask_a].tolist() == [0]

    # The cleared state and the undo journal survive project save/reopen.
    demo_project.save()
    reopened = Project.load(demo_project.root_dir)
    rhm = reopened.hydraulic_map()
    assert rhm.labels_for_bbox(bbox)[mask_a].tolist() == [0]
    assert rhm.undo_depth() == 1
    assert rhm.redo_depth() == 0
    rhm.undo_last_clear()
    assert rhm.labels_for_bbox(bbox)[mask_a].tolist() == [2]
    rhm.redo_last_clear()
    assert rhm.labels_for_bbox(bbox)[mask_a].tolist() == [0]


def test_clear_failure_restores_codes_and_history(demo_project, monkeypatch):
    _prepare(demo_project)
    region = _region(demo_project)
    bbox = flatten_bbox_zyx(region["bbox_zyx_half_open"])
    roi = np.asarray(region["roi_mask"], dtype=bool)
    coord = tuple(np.argwhere(roi)[0])
    mask = np.zeros(roi.shape, dtype=bool)
    mask[coord] = True
    hm = demo_project.hydraulic_map()
    hm.set_mask(mask, bbox, 2, provenance="manual_confirmed",
                evidence_type="test", evidence_source="test",
                spatial_scale="voxel")
    before = hm.labels_for_bbox(bbox).copy()
    depth = hm.undo_depth()

    def fail_save():
        raise OSError("simulated mapping write failure")

    monkeypatch.setattr(hm, "save_mapping_metadata", fail_save)
    with pytest.raises(OSError):
        hm.clear_mask(mask, bbox, scope="selection")
    assert np.array_equal(hm.labels_for_bbox(bbox), before)
    assert hm.undo_depth() == depth
    assert not any(rec.get("operation") == "clear" for rec in hm.assignments)


def test_clear_domain_and_all_roi_are_distinct(demo_project):
    _prepare(demo_project)
    region = _region(demo_project)
    bbox = flatten_bbox_zyx(region["bbox_zyx_half_open"])
    roi = np.asarray(region["roi_mask"], dtype=bool)
    coords = np.argwhere(roi)
    hm = demo_project.hydraulic_map()
    for domain_id, coord in zip((2, 3), (coords[0], coords[1])):
        mask = np.zeros(roi.shape, dtype=bool)
        mask[tuple(coord)] = True
        hm.set_mask(mask, bbox, domain_id, provenance="manual_confirmed",
                    evidence_type="test_evidence", evidence_source="test",
                    spatial_scale="voxel")
    domain_edit = hm.clear_domain_in_roi(bbox, roi, 3)
    labels = hm.labels_for_bbox(bbox)
    assert labels[tuple(coords[0])] == 2
    assert labels[tuple(coords[1])] == 0
    assert domain_edit["affected_domains"] == [3]
    hm.undo_last_clear()
    assert hm.labels_for_bbox(bbox)[tuple(coords[1])] == 3

    roi_edit = hm.clear_roi(bbox, roi)
    assert roi_edit["target_voxel_count"] == int(roi.sum())
    payload = hm.mapping_payload(bbox, roi, np.asarray(region["rock_labels"]),
                                 demo_project.model)
    assert payload["outside_roi_voxels"] == int(roi.size - roi.sum())
    assert payload["unassigned_in_roi_voxels"] == int(roi.sum())
    assert all(rec["voxel_count"] == 0 for rec in payload["domains"][1:])
    # Raw/rock/ROI layers are untouched by a hydraulic clear.
    region_after = _region(demo_project)
    assert np.array_equal(region_after["gray"], region["gray"])
    assert np.array_equal(region_after["rock_labels"], region["rock_labels"])
    assert np.array_equal(region_after["roi_mask"], region["roi_mask"])


def test_multi_source_evidence_is_not_overwritten_by_last_assignment(demo_project):
    _prepare(demo_project)
    region = _region(demo_project)
    bbox = flatten_bbox_zyx(region["bbox_zyx_half_open"])
    roi = np.asarray(region["roi_mask"], dtype=bool)
    coords = np.argwhere(roi)
    hm = demo_project.hydraulic_map()
    for coord, evidence, source in ((coords[0], "pore_fraction", "sem_like_a"),
                                    (coords[1], "pore_fraction", "sem_like_b")):
        mask = np.zeros(roi.shape, dtype=bool)
        mask[tuple(coord)] = True
        hm.set_mask(mask, bbox, 2, provenance="manual_confirmed",
                    evidence_type=evidence, evidence_source=source,
                    spatial_scale="voxel")
    payload = hm.mapping_payload(bbox, roi, np.asarray(region["rock_labels"]),
                                 demo_project.model)
    rec = payload["domains"][2]
    assert rec["evidence_is_mixed"] is True
    assert len(rec["assignment_sources"]) >= 2
    assert {s["evidence_source"] for s in rec["assignment_sources"]} == {
        "sem_like_a", "sem_like_b"}


def test_export_after_clear_contains_zero_hydraulic_labels(tmp_path, demo_project):
    _prepare(demo_project)
    region = _region(demo_project)
    bbox = flatten_bbox_zyx(region["bbox_zyx_half_open"])
    roi = np.asarray(region["roi_mask"], dtype=bool)
    mask = np.zeros(roi.shape, dtype=bool)
    z, y, x = np.argwhere(roi)[0]
    mask[z, y, x] = True
    hm = demo_project.hydraulic_map()
    hm.set_mask(mask, bbox, 4, provenance="manual_confirmed",
                evidence_type="solid_test", evidence_source="test",
                spatial_scale="voxel")
    hm.clear_roi(bbox, roi)
    out = tmp_path / "cleared_export"
    summary = export_structure_package(str(out), demo_project)
    assert summary["verification"]["all_ok"], summary["verification"]["errors"]
    labels = np.fromfile(out / "arrays" / "hydraulic_domain_labels.uint8.raw",
                         dtype=np.uint8)
    assert int(labels.max()) == 0
    mapping = json.loads((out / "hydraulic_domain_mapping.json")
                         .read_text(encoding="utf-8"))
    assert all(rec["voxel_count"] == 0 for rec in mapping["domains"][1:])
    assert mapping["unassigned_in_roi_voxels"] == int(roi.sum())


def test_export_contains_hydraulic_arrays_and_mapping(tmp_path, demo_project):
    _prepare(demo_project)
    region = _region(demo_project)
    bbox = flatten_bbox_zyx(region["bbox_zyx_half_open"])
    roi = np.asarray(region["roi_mask"], dtype=bool)
    mask = np.zeros(roi.shape, dtype=bool)
    z, y, x = np.argwhere(roi)[0]
    mask[z, y, x] = True
    demo_project.hydraulic_map().set_mask(
        mask, bbox, 2, provenance="manual_confirmed",
        evidence_type="pore_fraction", evidence_source="unit_test",
        spatial_scale="voxel")
    out = tmp_path / "structure_export_v13"
    summary = export_structure_package(str(out), demo_project)
    assert summary["verification"]["all_ok"], summary["verification"]["errors"]
    for rel in ("arrays/hydraulic_domain_labels.uint8.raw",
                "arrays/hydraulic_domain_provenance.uint8.raw",
                "hydraulic_domain_mapping.json"):
        assert (out / rel).is_file()
    meta = json.loads((out / "metadata.json").read_text(encoding="utf-8"))
    assert "arrays/hydraulic_domain_labels.uint8.raw" in meta["array_contract"]
    assert meta["flow_parameters_included"] is False
    mapping = json.loads((out / "hydraulic_domain_mapping.json")
                         .read_text(encoding="utf-8"))
    assert mapping["domains"][2]["voxel_count"] == 1
    assert mapping["domains"][2]["source_attenuation_classes"]
    labels = np.fromfile(out / "arrays/hydraulic_domain_labels.uint8.raw",
                         dtype=np.uint8).reshape(meta["shape_zyx"])
    assert labels.sum() == 2
    assert labels.max() == 2
