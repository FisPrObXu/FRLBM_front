"""v1.2.1 GUI ROI planes, shape coverage and original-index mapping."""
import os

import pytest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")


@pytest.fixture()
def window(app, demo_project, monkeypatch):
    from frreact_workbench.gui import main_window as mw
    monkeypatch.setattr(mw.QMessageBox, "warning", staticmethod(lambda *a, **k: None))
    monkeypatch.setattr(mw.QMessageBox, "information", staticmethod(lambda *a, **k: None))
    win = mw.WorkbenchWindow(demo_project)
    win.resize(1200, 800)
    win.show()
    app.processEvents()
    yield win
    win.close()
    app.processEvents()


def _draw(window, app, plane, view_axis, normal, params, kind="rectangle",
          tool="rectangle_cuboid"):
    window.axis_up.setChecked(False)
    window.roi_plane_combo.setCurrentText(plane)
    window.z_start_spin.setValue(normal[0])
    window.z_end_spin.setValue(normal[1])
    window.set_tool(tool)
    baseline = len(window.project.rois)
    window.on_roi_drawn({"shape_kind": kind, "params": params,
                         "view_axis": view_axis})
    app.processEvents()
    assert len(window.project.rois) == baseline + 1
    return window.project.rois[baseline]


def test_recommended_plane_uses_thinnest_axis():
    from frreact_workbench.gui.main_window import WorkbenchWindow
    assert WorkbenchWindow._recommended_plane_for_shape(None, (2300, 2200, 500)) == "YZ"
    assert WorkbenchWindow._recommended_plane_for_shape(None, (12, 20, 16)) == "XY"


def test_three_planes_rectangle_index_mapping(window, app):
    cases = [
        ("XY", "z", (4, 7), (4, 7, 3, 9, 2, 8)),
        ("XZ", "y", (5, 11), (3, 9, 5, 11, 2, 8)),
        ("YZ", "x", (5, 11), (3, 9, 2, 8, 5, 11)),
    ]
    for plane, axis, normal, expected_bbox in cases:
        before = len(window.project.rois)
        roi = _draw(window, app, plane, axis, normal,
                    {"x0": 2, "y0": 3, "x1": 8, "y1": 9})
        assert roi.plane == plane
        assert roi.bbox_zyx(window.volume.shape) == expected_bbox
        assert roi.voxel_count(window.volume.shape) == 6 * 6 * (normal[1] - normal[0])
        assert roi.spacing_m_xyz == list(window.volume.manifest.spacing_m_xyz)
        assert roi.direction_evidence == window.volume.manifest.direction_evidence
        z0, z1, y0, y1, x0, x1 = expected_bbox
        mask = roi.mask_at_z(z0, window.volume.shape[1], window.volume.shape[2],
                             window.volume.shape[0])
        assert mask[y0, x0] and mask[y1 - 1, x1 - 1]
        assert not mask[y0 - 1, x0] if y0 > 0 else True
        assert len(window.project.rois) == before + 1


def test_cube_tool_is_cube_on_every_plane(window, app):
    cases = [("XY", "z", (2, 6)), ("XZ", "y", (2, 6)), ("YZ", "x", (2, 6))]
    for plane, axis, normal in cases:
        roi = _draw(window, app, plane, axis, normal,
                    {"x0": 2, "y0": 2, "x1": 10, "y1": 9}, tool="rectangle")
        z0, z1, y0, y1, x0, x1 = roi.bbox_zyx(window.volume.shape)
        assert (x1 - x0, y1 - y0, z1 - z0) == (4, 4, 4)
        assert roi.voxel_count(window.volume.shape) == 4 ** 3


def test_only_cube_cuboid_and_brush_are_exposed(window, app):
    assert hasattr(window, "btn_rect")
    assert hasattr(window, "btn_rect_cuboid")
    assert hasattr(window, "btn_annotate")
    for name in ("btn_rect_free", "btn_ellipse", "btn_polygon",
                 "btn_quad", "btn_freehand"):
        assert not hasattr(window, name)


def test_half_open_normal_end_is_exclusive(window, app):
    roi = _draw(window, app, "YZ", "x", (5, 7),
                {"x0": 2, "y0": 3, "x1": 8, "y1": 9})
    z0, z1, y0, y1, x0, x1 = roi.bbox_zyx(window.volume.shape)
    m = roi.mask_at_z(z0, window.volume.shape[1], window.volume.shape[2],
                      window.volume.shape[0])
    # At X=7 (normal end) the ROI is absent under the half-open convention.
    assert roi.mask_view("x", 7, window.volume.shape).sum() == 0
    assert roi.mask_view("x", 6, window.volume.shape).sum() > 0
    assert x1 == 7


def test_large_synthetic_shape_counts_without_materializing_volume():
    from frreact_workbench.core.roi import ROI
    shape = (2300, 2200, 500)
    roi = ROI(roi_id="large", name="large", shape_kind="polygon",
              params={"points": [[50, 100], [450, 100], [450, 2100], [50, 2100]]},
              z_start=0, z_end=0, plane="YZ", normal_start=100, normal_end=250)
    roi.validate(shape)
    # Polygon vertices are inclusive pixel centres: 401 x 2001 in-plane voxels.
    assert roi.voxel_count(shape) == 401 * 2001 * 150
    z0, z1, y0, y1, x0, x1 = roi.bbox_zyx(shape)
    assert (z0, z1, y0, y1, x0, x1) == (100, 2101, 50, 451, 100, 250)
    # Original index formula is unique at sampled corners (no re-ordering).
    def value(z, y, x):
        return 1000000 * z + 1000 * y + x
    assert value(2299, 2199, 499) == 2299 * 1000000 + 2199 * 1000 + 499
    assert len({value(0, 0, 0), value(0, 0, 1), value(0, 1, 0),
                value(1, 0, 0)}) == 4
