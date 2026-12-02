import numpy as np
import pytest

from frreact_workbench.core.roi import ROI, ROISet, ROIError


def test_custom_roi_varies_by_z_and_roundtrips():
    mask = np.zeros((8, 10, 12), dtype=bool)
    mask[2, 3:7, 2:5] = True
    mask[3, 4:8, 4:9] = True
    roi = ROI.from_custom_mask(mask, "varying", z_start=0)
    assert roi.shape_kind == "custom"
    assert roi.z_start == 2 and roi.z_end == 4
    assert roi.voxel_count(mask.shape) == int(mask.sum())
    for z in range(mask.shape[0]):
        expected = mask[z]
        got = roi.mask_at_z(z, 10, 12) if roi.z_start <= z < roi.z_end else np.zeros((10, 12), dtype=bool)
        assert np.array_equal(got, expected)
    with pytest.raises(ROIError):
        roi.mask_slice(10, 12)


def test_custom_roi_validation_and_union():
    mask = np.zeros((6, 7, 8), dtype=bool)
    mask[1, 2, 3] = True
    roi = ROI.from_custom_mask(mask, "one", z_start=0)
    rois = ROISet(mask.shape)
    rois.add(roi)
    union = rois.union_mask()
    assert np.array_equal(union, mask)
    assert roi.voxel_count(mask.shape) == 1
    with pytest.raises(ROIError):
        ROI(roi_id="", name="bad", shape_kind="custom",
            params={"x0": 0, "y0": 0, "x1": 2, "y1": 2,
                    "runs": [[3, 0, 0, 1]]}, z_start=0, z_end=1).validate(mask.shape)


def test_custom_roi_physical_bbox():
    mask = np.zeros((6, 7, 8), dtype=bool)
    mask[2:5, 1:6, 3:7] = True
    roi = ROI.from_custom_mask(mask, "bbox", z_start=0)
    assert roi.bbox_xy(mask.shape) == (3, 1, 7, 6)
    assert roi.physical_extent_m((2.0, 3.0, 4.0))["z_m"] == pytest.approx(12.0)


def test_custom_roi_orthogonal_view_axes_are_not_swapped():
    mask = np.zeros((4, 5, 6), dtype=bool)
    mask[1, 2, 3] = True
    roi = ROI.from_custom_mask(mask, "orthogonal", z_start=0)
    view_y = roi.mask_view("y", 2, mask.shape)
    view_x = roi.mask_view("x", 3, mask.shape)
    assert view_y.shape == (4, 6)
    assert view_x.shape == (4, 5)
    assert bool(view_y[1, 3])
    assert bool(view_x[1, 2])
    assert int(view_y.sum()) == 1
    assert int(view_x.sum()) == 1
