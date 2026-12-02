"""Pore evidence layering: algorithm candidate / manual assignment / independent validation."""
import json
import os

import numpy as np
import pytest

from frreact_workbench.core.flow import (FlowAssignment, FlowAssignmentError, FlowRegion,
                                       default_regions)
from frreact_workbench.core.labels import RockModel, RockPhase
from frreact_workbench.core.pipeline import export_project


def model3():
    model = RockModel(phases=[
        RockPhase(phase_id=1, candidate_name="c1", gray_min=0, gray_max=1800),
        RockPhase(phase_id=2, candidate_name="c2", gray_min=1800, gray_max=3000),
        RockPhase(phase_id=3, candidate_name="c3", gray_min=3000, gray_max=65536),
    ])
    return model


def test_algorithm_default_is_candidate_not_void():
    model = model3()
    model.set_flow(1, 10)
    assignment = default_regions(model)
    region = assignment.regions[0]
    assert region.flow_model == "UNCERTAIN"
    assert region.assignment_source == "algorithm_default"
    assert region.scenario == "pore_candidate_requires_explicit_assignment"


def test_manual_assignment_is_unvalidated_candidate():
    model = model3()
    model.set_flow(1, 10)
    assignment = default_regions(model, source="manual")
    region = assignment.regions[0]
    assert region.flow_model == "RESOLVED_VOID"
    assert region.assignment_source == "manual"
    assert region.validation_status == "unvalidated_no_sem"


def test_rejected_cannot_stay_void():
    region = FlowRegion(region_id="r", name="v", selector={"rock_phase_ids": [1]},
                        flow_model="RESOLVED_VOID",
                        validation_status="rejected")
    with pytest.raises(FlowAssignmentError):
        region.validate()


def test_pore_evidence_codes_reflect_validation_status():
    ctx_shape = (1, 1, 3)
    from frreact_workbench.core.flow import AssignmentContext
    from frreact_workbench.core.labels import build_flow_labels, build_rock_labels
    model = model3()
    gray = np.array([[[500, 500, 500]]], dtype=np.uint16)
    roi = np.ones(ctx_shape, dtype=bool)
    rock = build_rock_labels(gray, roi, model)
    flow = build_flow_labels(rock, model)
    ctx = AssignmentContext(gray=gray, roi_mask=roi, rock_labels=rock, flow_labels=flow,
                            spacing_m_xyz=(1e-5, 1e-5, 1e-5), model=model)

    candidate = FlowAssignment(regions=[
        FlowRegion(region_id="r1", name="v", selector={"rock_phase_ids": [1]},
                   flow_model="RESOLVED_VOID", validation_status="unvalidated_no_sem")])
    maps = candidate.apply(ctx)
    assert int(maps["pore_evidence_code"].max()) == 1
    assert maps["pore_status"] == "candidate_unvalidated"
    assert maps["summary"]["pore_confirmed_voxels"] == 0

    confirmed = FlowAssignment(regions=[
        FlowRegion(region_id="r1", name="v", selector={"rock_phase_ids": [1]},
                   flow_model="RESOLVED_VOID", validation_status="user_confirmed")])
    maps2 = confirmed.apply(ctx)
    assert int(maps2["pore_evidence_code"].max()) == 2
    assert maps2["pore_status"] == "validated"

    sem = FlowAssignment(regions=[
        FlowRegion(region_id="r1", name="v", selector={"rock_phase_ids": [1]},
                   flow_model="RESOLVED_VOID", validation_status="sem_eds_supported")])
    maps3 = sem.apply(ctx)
    assert int(maps3["pore_evidence_code"].max()) == 3


def test_export_declares_candidate_status(tmp_path, demo_project, synthetic_volume):
    from frreact_workbench.core.dataset import Volume
    from frreact_workbench.core.pipeline import build_model_from_histogram, roi_histogram

    volume = Volume(synthetic_volume["manifest"])
    hist = roi_histogram(volume, demo_project.rois, bins=256)
    model, _ = build_model_from_histogram(hist, classes=3)
    model.set_flow(model.sorted_phases()[0].phase_id, 10)
    demo_project.model = model
    demo_project.flow = default_regions(model, source="manual")
    demo_project.save()

    out = tmp_path / "export_candidate"
    summary = export_project(demo_project, str(out))
    assert summary["verification"]["all_ok"], summary["verification"]["errors"]
    assert summary["pore_status"] == "candidate_unvalidated"
    meta = json.loads((out / "metadata.json").read_text(encoding="utf-8"))
    assert meta["status"]["PORE_VALIDATED"] == "candidate_only"
    assert meta["counts"]["pore_confirmed_voxels"] == 0
    assert meta["counts"]["pore_candidate_unvalidated_voxels"] == meta["counts"]["pore_voxels"]
    evidence = np.fromfile(out / "pore_evidence_code.raw", dtype=np.uint8)
    assert set(np.unique(evidence).tolist()) <= {0, 1}
    assert not (evidence >= 2).any()


def test_export_of_uncertain_only_project_has_no_pore(tmp_path, demo_project, synthetic_volume):
    from frreact_workbench.core.dataset import Volume
    from frreact_workbench.core.pipeline import build_model_from_histogram, roi_histogram

    volume = Volume(synthetic_volume["manifest"])
    hist = roi_histogram(volume, demo_project.rois, bins=256)
    model, _ = build_model_from_histogram(hist, classes=3)
    demo_project.model = model
    demo_project.flow = default_regions(model)  # algorithm default: nothing promoted to void
    demo_project.save()

    out = tmp_path / "export_no_pore"
    summary = export_project(demo_project, str(out))
    assert summary["pore_voxels"] == 0
    assert summary["pore_status"] == "no_pore_assigned"
    meta = json.loads((out / "metadata.json").read_text(encoding="utf-8"))
    assert meta["counts"]["pore_confirmed_voxels"] == 0
    assert meta["status"]["PORE_VALIDATED"] == "candidate_only"
