"""Order invariance: the same region set must produce identical maps for any order."""
import itertools

import numpy as np
import pytest

from frreact_workbench.core.flow import (AssignmentContext, FlowAssignment, FlowRegion,
                                       Permeability, build_metric_snapshot)
from frreact_workbench.core.labels import RockModel, RockPhase, build_flow_labels, build_rock_labels


def make_context():
    model = RockModel(phases=[
        RockPhase(phase_id=1, candidate_name="c1", gray_min=0, gray_max=1800),
        RockPhase(phase_id=2, candidate_name="c2", gray_min=1800, gray_max=3000),
        RockPhase(phase_id=3, candidate_name="c3", gray_min=3000, gray_max=65536),
    ])
    model.set_flow(1, 10)   # Zoom Candidate
    model.set_flow(2, 40)   # Solid
    model.set_flow(3, 50)   # I'm not sure.
    gray = np.zeros((4, 6, 5), dtype=np.uint16)
    gray[0:2] = 800
    gray[2:3] = 2400
    gray[3:4] = 4200
    roi = np.ones(gray.shape, dtype=bool)
    rock = build_rock_labels(gray, roi, model)
    flow = build_flow_labels(rock, model)
    return AssignmentContext(gray=gray, roi_mask=roi, rock_labels=rock,
                             flow_labels=flow, spacing_m_xyz=(1e-5, 1e-5, 1e-5),
                             model=model)


def isotropic(k=1e-15, evidence="assumed"):
    return Permeability(tensor_m2=[[k, 0, 0], [0, k, 0], [0, 0, k]], evidence=evidence)


def regions():
    return [
        FlowRegion(region_id="R_a_high", name="high", selector={"rock_phase_ids": [3]},
                   flow_model="HIGH_K_POROUS", effective_porosity=0.08,
                   permeability=isotropic(), priority=0),
        FlowRegion(region_id="R_b_solid", name="solid", selector={"gray_range": [0, 65536]},
                   flow_model="IMPERMEABLE_SOLID", priority=1),
        FlowRegion(region_id="R_c_void", name="void",
                   selector={"connectivity": {"largest_only": True}},
                   flow_model="RESOLVED_VOID", priority=2),
        FlowRegion(region_id="R_d_uncertain", name="unc", selector={"gray_range": [3000, 65536]},
                   flow_model="UNCERTAIN", scenario="poro_case", priority=3),
    ]


def compare(a, b):
    return (np.array_equal(a["flow_labels"], b["flow_labels"])
            and np.array_equal(a["porosity"], b["porosity"], equal_nan=True)
            and np.array_equal(a["kxx"], b["kxx"], equal_nan=True)
            and np.array_equal(a["kyy"], b["kyy"], equal_nan=True)
            and np.array_equal(a["kzz"], b["kzz"], equal_nan=True)
            and np.array_equal(a["evidence_code"], b["evidence_code"])
            and np.array_equal(a["pore_evidence_code"], b["pore_evidence_code"]))


def test_all_permutations_are_identical():
    ctx = make_context()
    snapshot = build_metric_snapshot(ctx)
    base_regions = regions()
    reference = None
    fingerprints = set()
    for perm in itertools.permutations(base_regions):
        assignment = FlowAssignment(regions=list(perm))
        maps = assignment.apply(ctx, snapshot=snapshot)
        fingerprints.add(maps["snapshot_fingerprint"])
        if reference is None:
            reference = maps
        else:
            assert compare(reference, maps), "The sequence changed the result: %s" % [r.region_id for r in perm]
    assert len(fingerprints) == 1
    assert reference["overlap_voxels"] > 0


def test_priority_tie_break_is_region_id():
    ctx = make_context()
    snapshot = build_metric_snapshot(ctx)
    a = FlowRegion(region_id="R_zzz", name="a", selector={"gray_range": [0, 65536]},
                   flow_model="IMPERMEABLE_SOLID", priority=0)
    b = FlowRegion(region_id="R_aaa", name="b", selector={"gray_range": [0, 65536]},
                   flow_model="UNCERTAIN", scenario="s", priority=0)
    first = FlowAssignment(regions=[a, b]).apply(ctx, snapshot=snapshot)
    second = FlowAssignment(regions=[b, a]).apply(ctx, snapshot=snapshot)
    assert compare(first, second)
    # lexicographically larger region_id wins at equal priority
    assert np.all(first["flow_labels"] == 40)


def test_snapshot_is_readonly_and_stable():
    ctx = make_context()
    snapshot = build_metric_snapshot(ctx)
    for arr in (snapshot.gray, snapshot.rock_labels, snapshot.roi_mask,
                snapshot.base_flow_labels, snapshot.initial_porosity,
                snapshot.component_ids, snapshot.thickness):
        assert arr.flags.writeable is False
    again = build_metric_snapshot(ctx)
    assert again.fingerprint == snapshot.fingerprint
    with pytest.raises(ValueError):
        snapshot.initial_porosity[0, 0, 0] = 0.5


def test_porosity_selector_uses_snapshot_not_partial_maps():
    ctx = make_context()
    snapshot = build_metric_snapshot(ctx)
    void_region = FlowRegion(region_id="R_void", name="v", selector={"rock_phase_ids": [1]},
                             flow_model="RESOLVED_VOID", priority=0)
    poro_region = FlowRegion(region_id="R_poro", name="p",
                             selector={"porosity_range": {"min": 0.5, "max": 1.5}},
                             flow_model="UNCERTAIN", scenario="poro", priority=1)
    baseline = FlowAssignment(regions=[void_region]).apply(ctx, snapshot=snapshot)
    with_poro = FlowAssignment(regions=[void_region, poro_region]).apply(ctx, snapshot=snapshot)
    reversed_order = FlowAssignment(regions=[poro_region, void_region]).apply(ctx, snapshot=snapshot)
    assert compare(with_poro, reversed_order)
    # the porosity selector still hits the snapshot void voxels even when the void region
    # is applied later in the list
    assert np.count_nonzero(with_poro["flow_labels"] == 50) > 0
    assert baseline["pore_evidence_code"].sum() > 0


def test_non_overlapping_regions_are_order_free():
    ctx = make_context()
    snapshot = build_metric_snapshot(ctx)
    r1 = FlowRegion(region_id="R1", name="solid", selector={"rock_phase_ids": [2]},
                    flow_model="IMPERMEABLE_SOLID")
    r2 = FlowRegion(region_id="R2", name="unc", selector={"rock_phase_ids": [3]},
                    flow_model="UNCERTAIN", scenario="s")
    a = FlowAssignment(regions=[r1, r2]).apply(ctx, snapshot=snapshot)
    b = FlowAssignment(regions=[r2, r1]).apply(ctx, snapshot=snapshot)
    assert compare(a, b)
