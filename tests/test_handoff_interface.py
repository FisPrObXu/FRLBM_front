"""A/B handoff contract: every array declares shape/dtype/endianness/axis/unit/coords/SHA256."""
import json
import os

import numpy as np

from frreact_workbench.core.export import sha256_file, verify_package
from frreact_workbench.core.flow import default_regions
from frreact_workbench.core.pipeline import (build_model_from_histogram, export_project,
                                            roi_histogram)


def prepare(demo_project, synthetic_volume, out, source="manual"):
    from frreact_workbench.core.dataset import Volume
    volume = Volume(synthetic_volume["manifest"])
    hist = roi_histogram(volume, demo_project.rois, bins=256)
    model, _ = build_model_from_histogram(hist, classes=3)
    model.set_flow(model.sorted_phases()[0].phase_id, 10)
    demo_project.model = model
    demo_project.flow = default_regions(model, source=source)
    demo_project.save()
    return export_project(demo_project, str(out))


def test_metadata_array_contract(tmp_path, demo_project, synthetic_volume):
    out = tmp_path / "export"
    prepare(demo_project, synthetic_volume, out)
    meta = json.loads((out / "metadata.json").read_text(encoding="utf-8"))
    contract = meta["array_contract"]
    required_raw = {"pore_u8.raw", "rock_phase_labels.raw", "flow_model_labels.raw",
                    "porosity_map.raw", "permeability_map.raw", "evidence_code.raw",
                    "pore_evidence_code.raw"}
    assert required_raw <= set(contract)
    for rel in required_raw:
        rec = contract[rel]
        assert rec["dtype"] in ("uint8", "float32")
        assert rec["axis_order"] == "ZYX"
        assert rec["order"] == "C"
        assert rec["unit"]
        assert rec["sha256"] == sha256_file(os.path.join(out, rel))
        assert rec["bytes"] == os.path.getsize(os.path.join(out, rel))
        if rec["dtype"] == "float32":
            assert rec["endianness"] == "little"
    # multi-component array
    assert contract["permeability_map.raw"]["components"] == 3
    assert contract["permeability_map.raw"]["shape_including_components"][-1] == 3
    # VTI entries
    assert contract["geometry.vti"]["arrays"]["ctpro_pore"] == "Float32"
    assert contract["openlb/geometry.vti"]["arrays"] == {"ctpro_pore": "Float32"}


def test_physical_coordinates_and_evidence(tmp_path, demo_project, synthetic_volume):
    out = tmp_path / "export"
    prepare(demo_project, synthetic_volume, out)
    meta = json.loads((out / "metadata.json").read_text(encoding="utf-8"))
    coords = meta["physical_coordinates"]
    assert coords["axis_order"] == "ZYX"
    assert coords["spacing_evidence"] == "assumed"
    assert coords["origin_evidence"] == "unknown_absolute_in_source_volume"
    assert coords["direction_evidence"] == "unknown_assumed_identity"
    assert len(coords["node_span_m_xyz"]) == 3
    assert all(a < b for a, b in zip(coords["node_span_m_xyz"],
                                     coords["voxel_support_size_m_xyz"]))
    assert coords["unit_status"] == "assumed"


def test_manifest_contract_matches_metadata(tmp_path, demo_project, synthetic_volume):
    out = tmp_path / "export"
    prepare(demo_project, synthetic_volume, out)
    meta = json.loads((out / "metadata.json").read_text(encoding="utf-8"))
    man = json.loads((out / "mesh_manifest.json").read_text(encoding="utf-8"))
    assert man["pore_status"] == meta["pore_status"]
    assert man["array_contract"]["pore_u8.raw"]["sha256"] == \
        meta["array_contract"]["pore_u8.raw"]["sha256"]
    for rel, rec in man["array_contract"].items():
        assert rec["sha256"]
        assert rec["bytes"] == os.path.getsize(os.path.join(out, rel))
    assert man["openlb_import_status"] == "not_tested_on_A"


def test_flow_assignment_document_declares_resolution_and_evidence(
        tmp_path, demo_project, synthetic_volume):
    out = tmp_path / "export"
    prepare(demo_project, synthetic_volume, out)
    doc = json.loads((out / "flow_assignment.json").read_text(encoding="utf-8"))
    assert doc["resolution_rule"] == "priority_then_region_id"
    assert "assignment_snapshot" in doc
    assert doc["assignment_snapshot"]["fingerprint"]
    assert doc["pore_status"] == "candidate_unvalidated"
    codes = doc["maps"]["pore_evidence_code.raw"]["codes"]
    assert codes["2"] == "user_confirmed"
    region = doc["diagnostics"][0]
    assert "assignment_source" in region and "validation_status" in region


def test_verify_package_checks_contract(tmp_path, demo_project, synthetic_volume):
    out = tmp_path / "export"
    prepare(demo_project, synthetic_volume, out)
    result = json.loads((out / "verification.json").read_text(encoding="utf-8"))
    assert result["all_ok"], result["errors"]
    assert result["checks"]["array_contract_hashes"] is True
    assert result["checks"]["metadata_declares_dtype_axis_unit"] is True
    assert result["checks"]["pore_evidence_matches_vti"] is True
    assert result["checks"]["pore_evidence_consistent"] is True


def test_single_scalar_openlb_vti_still_compatible(tmp_path, demo_project, synthetic_volume):
    out = tmp_path / "export"
    prepare(demo_project, synthetic_volume, out)
    geom = json.loads((out / "metadata.json").read_text(encoding="utf-8"))["array_contract"]
    assert "openlb/geometry.vti" in geom
    text = (out / "openlb" / "geometry.vti").read_text(encoding="ascii")
    assert 'Name="ctpro_pore"' in text
    assert 'type="Float32"' in text
    assert text.count("<Piece ") == 1
    # no porosity/K arrays leak into the single-scalar file
    assert "porosity" not in text
