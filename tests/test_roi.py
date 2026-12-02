import math

import numpy as np
import pytest

from frreact_workbench.core.roi import ROI, ROIError, ROISet

SHAPE = (5, 7, 11)  # non-cubic: Z, Y, X


def rect(x0, y0, x1, y1, z0=0, z1=5):
    return ROI(roi_id="", name="rect", shape_kind="rectangle",
               params={"x0": x0, "y0": y0, "x1": x1, "y1": y1}, z_start=z0, z_end=z1)


def test_rectangle_area_and_z_half_open():
    roi = rect(1, 2, 5, 6, z0=1, z1=4)
    roi.validate(SHAPE)
    mask = roi.mask_slice(7, 11)
    assert int(mask.sum()) == 4 * 4
    assert roi.voxel_count(SHAPE) == 16 * 3
    assert mask[2, 1] and mask[5, 4]
    assert not mask[1, 1] and not mask[2, 0]


def test_rectangle_rejects_inverted_bounds():
    roi = rect(5, 2, 1, 6)
    with pytest.raises(ROIError):
        roi.validate(SHAPE)


def test_ellipse_area_close_to_analytic():
    roi = ROI(roi_id="", name="ell", shape_kind="ellipse",
              params={"cx": 5.5, "cy": 3.5, "rx": 3.0, "ry": 2.0}, z_start=0, z_end=5)
    roi.validate(SHAPE)
    mask = roi.mask_slice(7, 11)
    expected = math.pi * 3.0 * 2.0
    assert abs(int(mask.sum()) - expected) <= 0.25 * expected


def test_polygon_mask():
    roi = ROI(roi_id="", name="poly", shape_kind="polygon",
              params={"points": [[0.0, 0.0], [10.0, 0.0], [0.0, 6.0]]},
              z_start=0, z_end=2)
    roi.validate(SHAPE)
    mask = roi.mask_slice(7, 11)
    assert mask.any()
    assert mask[0, 0]
    assert not mask[6, 10]


def test_polygon_needs_three_points():
    roi = ROI(roi_id="", name="poly", shape_kind="polygon",
              params={"points": [[0.0, 0.0], [5.0, 5.0]]}, z_start=0, z_end=1)
    with pytest.raises(ROIError):
        roi.validate(SHAPE)


def test_z_range_validation():
    roi = rect(0, 0, 4, 4, z0=3, z1=6)
    with pytest.raises(ROIError):
        roi.validate(SHAPE)
    roi2 = rect(0, 0, 4, 4, z0=3, z1=3)
    with pytest.raises(ROIError):
        roi2.validate(SHAPE)


def test_roi_set_undo_redo():
    rois = ROISet(SHAPE)
    rois.add(rect(0, 0, 4, 4))
    rois.add(rect(1, 1, 5, 5))
    assert len(rois) == 2
    assert rois.undo()
    assert len(rois) == 1
    assert rois.redo()
    assert len(rois) == 2


def test_union_mask_uses_visible_rois_only():
    rois = ROISet(SHAPE)
    a = rois.add(rect(0, 0, 4, 4, z0=0, z1=2))
    b = rois.add(rect(5, 0, 9, 4, z0=2, z1=4))
    union = rois.union_mask()
    assert int(union.sum()) == a.voxel_count(SHAPE) + b.voxel_count(SHAPE)
    b.visible = False
    union = rois.union_mask()
    assert int(union.sum()) == a.voxel_count(SHAPE)


def test_bbox_volume_matches_union():
    rois = ROISet(SHAPE)
    rois.add(rect(1, 2, 5, 6, z0=1, z1=3))
    rois.add(rect(3, 1, 8, 4, z0=2, z1=5))
    z0, z1, y0, y1, x0, x1 = rois.bbox_volume()
    assert (z0, z1) == (1, 5)
    assert (y0, y1) == (1, 6)
    assert (x0, x1) == (1, 8)


def test_duplicate_and_remove():
    rois = ROISet(SHAPE)
    roi = rois.add(rect(0, 0, 4, 4))
    dup = rois.duplicate(roi.roi_id)
    assert dup.roi_id != roi.roi_id
    rois.remove(dup.roi_id)
    assert len(rois) == 1
