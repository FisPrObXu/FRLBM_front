"""v1.2.1 regression tests: arbitrary XYZ-plane ROI geometry and extrusion."""
import numpy as np
import pytest

from frreact_workbench.core.roi import ROI, ROIError

SHAPE = (12, 20, 16)  # Z, Y, X
NZ, NY, NX = SHAPE


def _roi(plane, kind="rectangle", **kwargs):
    defaults = {
        "roi_id": "r", "name": "t", "shape_kind": kind,
        "params": kwargs.pop("params"), "z_start": 0, "z_end": NZ,
        "plane": plane,
    }
    defaults.update(kwargs)
    roi = ROI(**defaults)
    roi.validate(SHAPE)
    return roi


def test_xy_rectangle_preserves_original_indices_and_half_open_range():
    roi = _roi("XY", params={"u0": 2, "v0": 3, "u1": 8, "v1": 9},
               z_start=4, z_end=7)
    assert roi.z_bounds(SHAPE) == (4, 7)
    assert roi.bbox_zyx(SHAPE) == (4, 7, 3, 9, 2, 8)
    assert roi.voxel_count(SHAPE) == 6 * 6 * 3
    m = roi.mask_at_z(4, NY, NX, NZ)
    assert m[3, 2] and m[8, 7]
    assert not m[2, 2] and not m[9, 7]
    with pytest.raises(ROIError):
        roi.mask_at_z(7, NY, NX, NZ)  # half-open end is exclusive


def test_xz_extrudes_along_y_and_keeps_z_x_mapping():
    roi = _roi("XZ", params={"u0": 2, "v0": 3, "u1": 8, "v1": 9},
               normal_start=5, normal_end=11)
    assert roi.normal_bounds(SHAPE) == (5, 11)
    assert roi.z_bounds(SHAPE) == (3, 9)
    assert roi.bbox_zyx(SHAPE) == (3, 9, 5, 11, 2, 8)
    assert roi.voxel_count(SHAPE) == 6 * 6 * 6
    m = roi.mask_at_z(5, NY, NX, NZ)
    # XZ slice row is Z; all extruded Y values are filled for X 2..7.
    assert m[5:11, 2:8].all()
    assert not m[4, 2] and not m[11, 2]
    assert not m[5, 1] and not m[5, 8]


def test_yz_extrudes_along_x_and_keeps_z_y_mapping():
    roi = _roi("YZ", params={"u0": 2, "v0": 3, "u1": 8, "v1": 9},
               normal_start=5, normal_end=11)
    assert roi.normal_bounds(SHAPE) == (5, 11)
    assert roi.z_bounds(SHAPE) == (3, 9)
    assert roi.bbox_zyx(SHAPE) == (3, 9, 2, 8, 5, 11)
    assert roi.voxel_count(SHAPE) == 6 * 6 * 6
    m = roi.mask_at_z(5, NY, NX, NZ)
    # YZ slice columns are Y; all extruded X values are filled for Y 2..7.
    assert m[2:8, 5:11].all()
    assert not m[1, 5] and not m[8, 5]
    assert not m[2, 4] and not m[2, 11]


def test_ellipse_and_polygon_are_true_3d_masks_on_every_plane():
    for plane, normal_key in (("XY", "z"), ("XZ", "normal"), ("YZ", "normal")):
        e = _roi(plane, kind="ellipse",
                 params={"cu": 8.5, "cv": 8.5, "ru": 3.5, "rv": 2.5},
                 **({"z_start": 2, "z_end": 6} if plane == "XY"
                    else {"normal_start": 2, "normal_end": 6}))
        assert e.voxel_count(SHAPE) > 0
        assert e.mask_plane(SHAPE).any()
        p = _roi(plane, kind="polygon",
                 params={"points": [[3, 2], [9, 2], [9, 7], [3, 7]]},
                 **({"z_start": 2, "z_end": 6} if plane == "XY"
                    else {"normal_start": 2, "normal_end": 6}))
        assert p.voxel_count(SHAPE) > 0
        assert p.mask_plane(SHAPE).any()


def test_serialization_roundtrip_keeps_plane_and_normal_interval():
    roi = _roi("YZ", kind="polygon",
               params={"points": [[2, 3], [7, 3], [7, 8], [2, 8]]},
               normal_start=4, normal_end=10)
    clone = ROI.from_dict(roi.to_dict())
    clone.validate(SHAPE)
    assert clone.plane == "YZ"
    assert clone.normal_bounds(SHAPE) == (4, 10)
    assert clone.voxel_count(SHAPE) == roi.voxel_count(SHAPE)
