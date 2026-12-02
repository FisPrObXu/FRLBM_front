"""Tests for bounded Dragonfly import, mask ROI mapping and manifest provenance."""
from __future__ import annotations

import numpy as np
import pytest

from frreact_workbench.core.dataset import DatasetManifest
from frreact_workbench.core.dragonfly_import import (bbox_voxels, build_manifest,
                                                   center_bbox, full_bbox,
                                                   roi_runs_relative,
                                                   validate_bbox)
from frreact_workbench.core.roi import ROI, ROIError


def test_center_bbox_is_bounded_and_half_open():
    bbox = center_bbox((2300, 2300, 500), 256)
    assert bbox == [[1022, 1278], [1022, 1278], [122, 378]]
    assert bbox_voxels(bbox) == 256 ** 3
    validate_bbox(bbox, (2300, 2300, 500))
    assert full_bbox((2300, 2300, 500)) == [[0, 2300], [0, 2300], [0, 500]]


def test_mask_runs_roundtrip_and_voxel_count():
    mask = np.zeros((4, 6), dtype=bool)
    mask[1, 2:4] = True
    mask[2, 2:5] = True
    runs = roi_runs_relative(mask)
    assert runs == [[1, 2, 2], [2, 2, 3]]
    roi = ROI("r", "imported", "mask",
              {"x0": 10, "y0": 20, "x1": 16, "y1": 24, "runs": runs}, 3, 6)
    roi.validate((10, 100, 100))
    assert roi.voxel_count((10, 100, 100)) == 5 * 3
    slice_mask = roi.mask_slice(100, 100)
    assert slice_mask[21, 12:14].all()
    assert slice_mask[22, 12:15].all()
    assert not slice_mask[20].any()
    assert roi.bbox_xy((10, 100, 100)) == (10, 20, 16, 24)


def test_mask_roi_rejects_out_of_bbox_run():
    roi = ROI("r", "bad", "mask",
              {"x0": 0, "y0": 0, "x1": 3, "y1": 3, "runs": [[0, 2, 2]]}, 0, 1)
    with pytest.raises(ROIError):
        roi.validate((1, 3, 3))


def test_two_datasets_do_not_share_shape_or_spacing(tmp_path):
    def meta(title, shape, spacing, origin, bbox):
        return {"dtype": "uint16", "shape_zyx": [bbox[0][1] - bbox[0][0],
                                                  bbox[1][1] - bbox[1][0],
                                                  bbox[2][1] - bbox[2][0]],
                "source_spacing_xyz_m": spacing, "source_origin_xyz_m": origin,
                "bbox_zyx_half_open": bbox, "source_shape_zyx": shape,
                "source_guid": title, "source_title": title,
                "source_data_unit": "Density", "bytes": 16, "sha256": "x"}

    a = tmp_path / "a.raw"; a.write_bytes(b"\0" * 16)
    b = tmp_path / "b.raw"; b.write_bytes(b"\0" * 16)
    first = build_manifest(meta("FdkRecon-ushort-500x2300x2300", [2300, 2300, 500],
                                {"x": 9.69913e-6, "y": 9.69913e-6, "z": 9.69913e-6},
                                [-4.849565e-6] * 3, [[0, 2], [0, 2], [0, 2]]), str(a))
    second = build_manifest(meta("dataset-1200x1800x2000", [1200, 1800, 2000],
                                 {"x": 1.1e-5, "y": 1.1e-5, "z": 1.1e-5},
                                 [0.0, 0.0, 0.0], [[0, 2], [0, 2], [0, 2]]), str(b))
    assert first.shape_zyx == (2, 2, 2) and second.shape_zyx == (2, 2, 2)
    assert first.source_shape_zyx == (2300, 2300, 500)
    assert second.source_shape_zyx == (1200, 1800, 2000)
    assert first.spacing_m_xyz != second.spacing_m_xyz
    assert first.source_guid != second.source_guid


def test_manifest_keeps_source_identity_and_shifted_origin(tmp_path):
    raw = tmp_path / "subset.raw"
    raw.write_bytes(b"\x00\x00" * 8)
    meta = {"dtype": "uint16", "shape_zyx": [2, 2, 2],
            "source_spacing_xyz_m": {"x": 2e-6, "y": 3e-6, "z": 4e-6},
            "source_origin_xyz_m": [1e-6, 2e-6, 3e-6],
            "bbox_zyx_half_open": [[10, 12], [20, 22], [30, 32]],
            "source_shape_zyx": [2300, 2300, 500],
            "source_guid": "GUID-1", "source_title": "FdkRecon-ushort-500x2300x2300",
            "source_data_unit": "Density", "bytes": 16, "sha256": "x"}
    manifest = build_manifest(meta, str(raw))
    assert manifest.source_kind == "dragonfly_channel"
    assert manifest.source_guid == "GUID-1"
    assert manifest.source_bbox_zyx_half_open == (10, 12, 20, 22, 30, 32)
    assert manifest.source_shape_zyx == (2300, 2300, 500)
    assert manifest.origin_m_xyz == pytest.approx((1e-6 + 30 * 2e-6,
                                                   2e-6 + 20 * 3e-6,
                                                   3e-6 + 10 * 4e-6))
    assert manifest.spacing_evidence == "measured"
    restored = DatasetManifest.from_dict(manifest.to_dict())
    assert restored.source_bbox_zyx_half_open == manifest.source_bbox_zyx_half_open
    assert restored.source_shape_zyx == manifest.source_shape_zyx
