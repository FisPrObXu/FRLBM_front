"""Field-manifest and read-only verification tests for the handoff builder."""
import os
import sys

import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "scripts"))

import handoff_structure_package as hs  # noqa: E402

PACKAGE = os.path.join(ROOT, "examples", "27C18R_pilot_128_v112", "structure_export")

pytestmark = pytest.mark.skipif(
    not os.path.isfile(os.path.join(PACKAGE, "manifest.json")),
    reason="Example structure package does not exist")


@pytest.fixture(scope="module")
def verified():
    return hs.verify_package(PACKAGE)


def test_package_reverifies_without_errors(verified):
    if verified["source_gray_matches"] is None:
        assert len(verified["errors"]) == 1
        assert verified["errors"][0].startswith("Source RAW is unavailable:")
    else:
        assert verified["errors"] == []
        assert verified["source_gray_matches"] is True
    assert verified["checks"]["vti_gray_matches_raw"] is True
    assert verified["checks"]["pore_within_roi"] is True
    assert verified["checks"]["flow_parameters_absent"] is True


def test_field_manifest_documents_every_array(verified):
    doc = hs.build_field_manifest(PACKAGE, verified, "unit_test")
    fields = {f["path"]: f for f in doc["array_fields"]}
    gray = fields["arrays/roi_gray.uint16.raw"]
    assert gray["dtype"] == "uint16"
    assert gray["endianness"] == "little"
    assert gray["axis_order"] == "ZYX" and gray["order"] == "C"
    assert gray["unit"] == "CT intensity (raw)"
    assert gray["shape_zyx"] == [128, 128, 128]
    assert gray["bytes"] == 128 ** 3 * 2
    assert len(gray["sha256"]) == 64
    assert gray["required"] is True

    mask = fields["arrays/roi_mask.uint8.raw"]
    assert mask["labels"] == {"0": "outside_roi", "1": "inside_roi"}
    pore = fields["arrays/pore_candidate.uint8.raw"]
    assert pore["unit"] == "1 (pore candidate)"
    assert pore["labels"]["1"] == "algorithm_candidate_unvalidated"

    vti = fields["geometry.vti"]
    assert vti["dtype"].startswith("multi-array")
    assert set(vti["arrays"]) == {"roi_gray", "envelope", "roi_mask",
                                  "rock_phase_label", "pore_candidate"}


def test_field_manifest_coordinates_and_optional_files(verified):
    doc = hs.build_field_manifest(PACKAGE, verified, "unit_test")
    assert doc["original_volume_index"]["bbox_zyx_half_open"] == [[936, 1064],
                                                                  [1015, 1143],
                                                                  [428, 556]]
    coords = doc["coordinates"]
    assert coords["spacing_evidence"] == "inferred"
    assert coords["origin_evidence"] == "unknown"
    assert coords["unit_status"] == "inferred"
    assert doc["pore_candidate"]["status"] == "candidate_only"
    assert doc["pore_candidate"]["rule"] == "lowest_attenuation_class"
    assert "Pbase13881" in doc["pore_candidate"]["provenance_statement"]
    optional = {f["path"]: f for f in doc["optional_files"]}
    assert optional["migration/flow_assignment.draft.json"]["present"] is True
    assert optional["migration/flow_assignment.draft.json"]["required"] is False
    assert "φ" in doc["not_included"]["porosity"]
    assert "permeability" in doc["not_included"]
