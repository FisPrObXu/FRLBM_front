import numpy as np
import pytest

from frreact_workbench.core.flow import (AssignmentContext, FlowAssignment,
                                       FlowAssignmentError, FlowRegion,
                                       Permeability, default_regions)
from frreact_workbench.core.labels import RockModel, RockPhase, build_rock_labels


def model3():
    model = RockModel(phases=[
        RockPhase(phase_id=1, candidate_name="c1", gray_min=0, gray_max=1800),
        RockPhase(phase_id=2, candidate_name="c2", gray_min=1800, gray_max=3000),
        RockPhase(phase_id=3, candidate_name="c3", gray_min=3000, gray_max=65536),
    ])
    return model


def ctx_for(gray):
    model = model3()
    roi = np.ones(gray.shape, dtype=bool)
    rock = build_rock_labels(gray, roi, model)
    from frreact_workbench.core.labels import build_flow_labels
    flow = build_flow_labels(rock, model)
    return AssignmentContext(gray=gray, roi_mask=roi, rock_labels=rock,
                             flow_labels=flow, spacing_m_xyz=(1e-5, 1e-5, 1e-5),
                             model=model)


def iso(k=1e-15, evidence="assumed"):
    return Permeability(tensor_m2=[[k, 0, 0], [0, k, 0], [0, 0, k]], evidence=evidence)


def test_resolved_void_forbids_manual_k():
    region = FlowRegion(region_id="r1", name="void", selector={"rock_phase_ids": [1]},
                        flow_model="RESOLVED_VOID", permeability=iso())
    with pytest.raises(FlowAssignmentError):
        region.validate()


def test_impermeable_requires_zero_porosity():
    region = FlowRegion(region_id="r2", name="solid", selector={"rock_phase_ids": [2]},
                        flow_model="IMPERMEABLE_SOLID", effective_porosity=0.3)
    with pytest.raises(FlowAssignmentError):
        region.validate()


def test_porous_requires_phi_and_k():
    no_phi = FlowRegion(region_id="r3", name="p", selector={"rock_phase_ids": [3]},
                        flow_model="HIGH_K_POROUS", permeability=iso())
    with pytest.raises(FlowAssignmentError):
        no_phi.validate()
    no_k = FlowRegion(region_id="r4", name="p", selector={"rock_phase_ids": [3]},
                      flow_model="LOW_K_POROUS", effective_porosity=0.05)
    with pytest.raises(FlowAssignmentError):
        no_k.validate()


def test_uncertain_requires_scenario():
    region = FlowRegion(region_id="r5", name="u", selector={"rock_phase_ids": [3]},
                        flow_model="UNCERTAIN", scenario=None)
    with pytest.raises(FlowAssignmentError):
        region.validate()
    region.scenario = "case_a"
    region.validate()


def test_unknown_selector_rejected():
    region = FlowRegion(region_id="r6", name="x", selector={"magic": 1},
                        flow_model="UNCERTAIN", scenario="s")
    with pytest.raises(FlowAssignmentError):
        region.validate()


def test_anisotropic_tensor_refused_by_isotropic_solver():
    aniso = Permeability(tensor_m2=[[1e-15, 0, 0], [0, 2e-15, 0], [0, 0, 3e-15]],
                         evidence="assumed")
    region = FlowRegion(region_id="r7", name="aniso", selector={"rock_phase_ids": [3]},
                        flow_model="HIGH_K_POROUS", effective_porosity=0.08,
                        permeability=aniso)
    with pytest.raises(FlowAssignmentError):
        region.validate(solver_isotropic_only=True)
    region.validate(solver_isotropic_only=True, allow_anisotropic_average=True)


def test_apply_builds_maps_and_evidence():
    gray = np.array([[[500, 2000, 4000, 4000]]], dtype=np.uint16)
    ctx = ctx_for(gray)
    assignment = FlowAssignment(regions=[
        FlowRegion(region_id="r1", name="void", selector={"rock_phase_ids": [1]},
                   flow_model="RESOLVED_VOID"),
        FlowRegion(region_id="r2", name="solid", selector={"rock_phase_ids": [2]},
                   flow_model="IMPERMEABLE_SOLID"),
        FlowRegion(region_id="r3", name="porous", selector={"rock_phase_ids": [3]},
                   flow_model="HIGH_K_POROUS", effective_porosity=0.08,
                   permeability=iso(2e-15, "assumed")),
    ])
    maps = assignment.apply(ctx)
    assert maps["porosity"][0, 0, 0] == 1.0
    assert np.isnan(maps["kxx"][0, 0, 0])
    assert maps["porosity"][0, 0, 1] == 0.0
    assert maps["kxx"][0, 0, 1] == 0.0
    assert maps["porosity"][0, 0, 2] == pytest.approx(0.08, abs=1e-6)
    assert maps["kxx"][0, 0, 2] == pytest.approx(2e-15, rel=1e-6)
    assert maps["evidence_code"][0, 0, 2] == 1  # assumed
    assert maps["summary"]["assumed_k_voxels"] == 2
    assert set(np.unique(maps["flow_labels"]).tolist()) == {10, 40, 20}


def test_apply_without_regions_leaves_uncertain():
    gray = np.array([[[500, 2000]]], dtype=np.uint16)
    ctx = ctx_for(gray)
    assignment = FlowAssignment(regions=[])
    maps = assignment.apply(ctx)
    assert set(np.unique(maps["flow_labels"]).tolist()) <= {50}
    assert np.isnan(maps["porosity"]).all()


def test_selector_by_gray_range_and_roi():
    gray = np.array([[[500, 2000]], [[500, 2000]]], dtype=np.uint16)
    ctx = ctx_for(gray)
    region = FlowRegion(region_id="rg", name="gray", selector={"gray_range": [0, 1800]},
                        flow_model="IMPERMEABLE_SOLID")
    assignment = FlowAssignment(regions=[region])
    maps = assignment.apply(ctx)
    assert maps["flow_labels"][0, 0, 0] == 40
    assert maps["flow_labels"][0, 0, 1] == 50


def test_selector_by_connectivity_and_thickness():
    gray = np.array([[[500, 500, 2000]]], dtype=np.uint16)
    ctx = ctx_for(gray)
    assignment = FlowAssignment(regions=[
        FlowRegion(region_id="rv", name="void", selector={"rock_phase_ids": [1]},
                   flow_model="RESOLVED_VOID")])
    assignment.apply(ctx)
    ctx2 = ctx_for(gray)
    ctx2.flow_labels[:] = 10
    ctx2.flow_labels[0, 0, 2] = 40
    region = FlowRegion(region_id="rc", name="largest",
                        selector={"connectivity": {"largest_only": True}},
                        flow_model="RESOLVED_VOID")
    maps = FlowAssignment(regions=[region]).apply(ctx2)
    assert maps["flow_labels"][0, 0, 2] == 40
    region_t = FlowRegion(region_id="rt", name="throat",
                          selector={"throat_range": {"min_m": 0.0, "max_m": 10.0}},
                          flow_model="UNCERTAIN", scenario="throat_case")
    ctx3 = ctx_for(gray)
    ctx3.flow_labels[:] = 10
    maps3 = FlowAssignment(regions=[region_t]).apply(ctx3)
    assert maps3["summary"]["uncertain_voxels"] >= 1


def test_default_regions_without_mapping_are_uncertain():
    model = RockModel(phases=[
        RockPhase(phase_id=1, candidate_name="c1", gray_min=0, gray_max=1800),
        RockPhase(phase_id=2, candidate_name="c2", gray_min=1800, gray_max=3000),
    ])
    assignment = default_regions(model)
    assert len(assignment.regions) == 2
    assert all(r.flow_model == "UNCERTAIN" for r in assignment.regions)
    assert all(r.scenario for r in assignment.regions)


def test_default_regions_honour_void_and_solid_mapping():
    model = RockModel(phases=[
        RockPhase(phase_id=1, candidate_name="c1", gray_min=0, gray_max=1800),
        RockPhase(phase_id=2, candidate_name="c2", gray_min=1800, gray_max=3000),
        RockPhase(phase_id=3, candidate_name="c3", gray_min=3000, gray_max=65536),
    ])
    model.set_flow(1, 10)
    model.set_flow(2, 40)
    model.set_flow(3, 20)
    assignment = default_regions(model, source="manual")
    models = [r.flow_model for r in assignment.regions]
    assert models == ["RESOLVED_VOID", "IMPERMEABLE_SOLID", "UNCERTAIN"]
    assert assignment.regions[0].assignment_source == "manual"
    assert assignment.regions[0].validation_status == "unvalidated_no_sem"
    assert assignment.regions[2].scenario.startswith("needs_phi_and_permeability_for_")
    assert assignment.regions[2].permeability is None


def test_algorithm_default_never_promotes_void():
    model = RockModel(phases=[
        RockPhase(phase_id=1, candidate_name="c1", gray_min=0, gray_max=1800),
    ])
    model.set_flow(1, 10)
    assignment = default_regions(model)  # algorithm_default
    assert assignment.regions[0].flow_model == "UNCERTAIN"
    assert assignment.regions[0].scenario == "pore_candidate_requires_explicit_assignment"
    with pytest.raises(FlowAssignmentError):
        FlowRegion(region_id="r", name="v", selector={"rock_phase_ids": [1]},
                   flow_model="RESOLVED_VOID",
                   assignment_source="algorithm_default").validate()


def test_assignment_roundtrip():
    assignment = FlowAssignment(regions=[
        FlowRegion(region_id="r", name="p", selector={"rock_phase_ids": [3]},
                   flow_model="LOW_K_POROUS", effective_porosity=0.05,
                   permeability=iso(1e-16, "inferred"), confidence="low")])
    doc = assignment.to_dict()
    loaded = FlowAssignment.from_dict(doc)
    assert loaded.regions[0].flow_model == "LOW_K_POROUS"
    assert loaded.regions[0].permeability.evidence == "inferred"
    assert loaded.regions[0].effective_porosity == pytest.approx(0.05)
