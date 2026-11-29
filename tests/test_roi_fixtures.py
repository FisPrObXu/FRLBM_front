"""Small non-rectangular ROI import fixtures: generation and invariants."""
import json
import os
import sys

import numpy as np
import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "scripts"))

import make_roi_import_fixtures as mk  # noqa: E402


@pytest.fixture(scope="module")
def built(tmp_path_factory):
    out = tmp_path_factory.mktemp("fixtures") / "roi_import_v1"
    return mk.build_fixtures(str(out))


def test_two_fixtures_with_non_rectangular_masks(built):
    assert len(built["fixtures"]) == 2
    kinds = [f["fixture_id"] for f in built["fixtures"]]
    assert kinds == ["circle_xy_extrusion", "quad_xy_extrusion"]
    for item in built["fixtures"]:
        fdir = item["dir"]
        shape = tuple(item["shape_zyx"])
        mask = np.fromfile(os.path.join(fdir, "roi_mask.u8.raw"),
                           dtype=np.uint8).reshape(shape)
        env = np.fromfile(os.path.join(fdir, "sample_envelope.u8.raw"),
                          dtype=np.uint8).reshape(shape)
        assert mask.sum() == item["roi_voxels"]
        assert env.sum() == item["envelope_voxels"] == int(np.prod(shape))
        # non-rectangular: ROI covers less than its bounding prism in every slice
        assert 0 < mask.sum() < env.sum()
        assert np.count_nonzero(mask[0]) < mask[0].size
        # Z extrusion: every slice identical
        assert np.array_equal(mask[0], mask[-1])
        doc = json.load(open(os.path.join(fdir, "fixture.json"), encoding="utf-8"))
        assert doc["z_convention"] == "half_open [z_start, z_end)"
        assert doc["shape_zyx"] == list(shape)
        assert doc["denominators"]["roi_voxels"] == item["roi_voxels"]
        assert doc["denominators"]["envelope_voxels"] == item["envelope_voxels"]
        assert doc["denominators"]["bbox_voxels"] == int(np.prod(shape))
        assert doc["denominators"]["z_slices"] == (
            doc["roi"]["z_end"] - doc["roi"]["z_start"])
        assert doc["status"] == "import_test_fixture_not_scientific_segmentation"
        assert doc["arrays"]["roi_mask.u8.raw"]["labels"]["1"] == "inside_roi"
        assert doc["arrays"]["sample_envelope.u8.raw"]["bytes"] == int(np.prod(shape))


def test_circle_is_round_not_square(built):
    item = [f for f in built["fixtures"] if f["fixture_id"] == "circle_xy_extrusion"][0]
    doc = json.load(open(os.path.join(item["dir"], "fixture.json"), encoding="utf-8"))
    area = doc["denominators"]["xy_area_voxels_per_slice"]
    bbox_area = (doc["bbox_parent_xy"]["x1"] - doc["bbox_parent_xy"]["x0"]) * \
                (doc["bbox_parent_xy"]["y1"] - doc["bbox_parent_xy"]["y0"])
    assert area < bbox_area
    assert 0.70 < area / bbox_area < 0.85  # pi*r^2/(2r)^2 ~ 0.785


def test_fixtures_refuse_overwrite(built):
    with pytest.raises(SystemExit):
        mk.build_fixtures(built["out_root"])


def test_checksums_cover_all_files(built):
    lines = open(os.path.join(built["out_root"], "checksums.sha256"),
                 encoding="ascii").read().strip().splitlines()
    listed = {line.split("  ", 1)[1] for line in lines}
    for rel in ("dataset/dataset_manifest.json", "dataset/synthetic_32x48x40.uint16.raw",
                "circle_xy_extrusion/roi_mask.u8.raw",
                "circle_xy_extrusion/sample_envelope.u8.raw",
                "quad_xy_extrusion/roi_mask.u8.raw", "quad_xy_extrusion/fixture.json",
                "fixtures_summary.json"):
        assert rel in listed, rel
