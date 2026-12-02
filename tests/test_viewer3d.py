"""3-D viewer state/math tests plus GUI wiring (headless: no GL context)."""
import os

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import numpy as np
import pytest
from PySide6.QtWidgets import QApplication

from frreact_workbench.core.project import Project
from frreact_workbench.gui.viewer3d import MODES, ThreeDViewModel, Vtk3DView


@pytest.fixture(scope="module")
def app():
    application = QApplication.instance() or QApplication([])
    yield application


def test_orientation_and_physical_extent_are_not_symmetric():
    model = ThreeDViewModel((12, 20, 16), (0.01, 0.02, 0.03))
    extent = model.physical_extent_m()
    # x from array axis 2 (16 voxels), y axis 1 (20), z axis 0 (12)
    assert extent["x"] == (0.0, pytest.approx(0.16))
    assert extent["y"] == (0.0, pytest.approx(0.40))
    assert extent["z"] == (0.0, pytest.approx(0.36))
    assert model.displayed_shape() == (12, 20, 16)
    probe = model.orientation_probe()
    assert "axis 2" in probe["physical_x"]
    assert "axis 1" in probe["physical_y"]
    assert "axis 0" in probe["physical_z"]


def test_stride_changes_display_shape_and_spacing_only():
    model = ThreeDViewModel((12, 20, 16), (0.01, 0.02, 0.03))
    model.set_stride(3)
    assert model.displayed_shape() == (4, 7, 6)  # ceil division
    assert model.display_spacing_m() == (pytest.approx(0.03),
                                         pytest.approx(0.06),
                                         pytest.approx(0.09))
    assert model.physical_extent_m()["x"][1] == pytest.approx(0.16)


def test_clip_changes_visible_extent_and_rejects_empty_range():
    model = ThreeDViewModel((12, 20, 16), (0.01, 0.02, 0.03))
    before = model.physical_extent_m()
    model.set_clip("z", 0.25, 0.75)
    after = model.physical_extent_m()
    assert after["z"] == (pytest.approx(0.09), pytest.approx(0.27))
    assert after["z"] != before["z"]
    assert model.sliced_shape()[0] == 6
    assert model.index_range("z") == (3, 9)
    with pytest.raises(ValueError):
        model.set_clip("z", 0.8, 0.2)
    model.reset_clip()
    assert model.index_range("z") == (0, 12)


def test_clip_endpoint_one_is_full_and_other_axes_supported():
    model = ThreeDViewModel((12, 20, 16), (0.01, 0.02, 0.03))
    # 1.0 is the far endpoint, not a half cut; 0–1 must show the whole axis.
    model.set_clip("z", 0.0, 1.0)
    assert model.index_range("z") == (0, 12)
    model.set_clip("x", 0.25, 0.75)
    assert model.index_range("x") == (4, 12)
    model.set_clip("y", 0.5, 0.5 + 1e-9)
    assert model.index_range("y") == (10, 11)


def test_camera_rotate_zoom_pan_change_signature_and_reset_restores():
    model = ThreeDViewModel((12, 20, 16), (0.01, 0.02, 0.03))
    base_sig = model.signature()
    pos0 = np.array(model.camera_state()["position"])
    focal = np.array(model.camera_state()["focal_point"])
    dist0 = np.linalg.norm(pos0 - focal)

    model.rotate(30, 10)
    sig_rot = model.signature()
    assert sig_rot != base_sig
    pos1 = np.array(model.camera_state()["position"])
    assert np.linalg.norm(pos1 - focal) == pytest.approx(dist0, rel=1e-4)

    model.zoom(1.5)
    sig_zoom = model.signature()
    assert sig_zoom != sig_rot
    pos2 = np.array(model.camera_state()["position"])
    assert np.linalg.norm(pos2 - focal) < dist0

    model.pan(0.1, -0.05)
    sig_pan = model.signature()
    assert sig_pan != sig_zoom
    assert model.camera_state()["focal_point"] != tuple(focal)

    model.reset_camera()
    assert model.signature() != sig_pan
    assert model.camera_state()["position"] == pytest.approx(
        ThreeDViewModel((12, 20, 16), (0.01,) * 3).camera_state()["position"])


def test_state_round_trip():
    model = ThreeDViewModel((12, 20, 16), (0.01, 0.02, 0.03))
    model.set_mode("Triangular slices")
    model.set_stride(2)
    model.set_clip("y", 0.1, 0.6)
    model.rotate(45, -20)
    doc = model.state()
    other = ThreeDViewModel((12, 20, 16), (0.01, 0.02, 0.03))
    other.apply_state(doc)
    assert other.mode == "Triangular slices"
    assert other.stride == 2
    assert other.index_range("y") == model.index_range("y")
    assert other.signature() == model.signature()
    assert other.displayed_shape() == model.displayed_shape()


def test_project_persists_view3d(tmp_path, demo_project):
    demo_project.view3d = {"mode": "Structure partitions", "stride": 4,
                           "clip": {"z": [0.25, 0.75], "y": [0.0, 1.0], "x": [0.0, 1.0]},
                           "camera": {"position": [1.0, -2.0, 3.0],
                                      "focal_point": [0.0, 0.0, 0.0],
                                      "up": [0.0, 0.0, 1.0]}}
    demo_project.save()
    reopened = Project.load(demo_project.root_dir)
    assert reopened.view3d["mode"] == "Structure partitions"
    assert reopened.view3d["stride"] == 4
    assert reopened.view3d["clip"]["z"] == [0.25, 0.75]
    model = ThreeDViewModel((12, 20, 16), (1.15e-5,) * 3)
    model.apply_state(reopened.view3d)
    assert model.index_range("z") == (3, 9)


def test_viewer_reports_headless_instead_of_fake_render(app):
    widget = Vtk3DView()
    assert widget.headless is True
    assert widget.available is False
    assert "headless" in widget.last_error
    widget.clear_scene()  # must not raise
    widget.show_gray(np.zeros((4, 4, 4), dtype=np.uint16),
                     ThreeDViewModel((4, 4, 4), (1e-5,) * 3))
    widget.close()


def test_gui_3d_tab_modes_without_gl(app, demo_project, synthetic_volume, monkeypatch):
    from frreact_workbench.core.flow import default_regions
    from frreact_workbench.core.pipeline import build_model_from_histogram, roi_histogram
    from frreact_workbench.gui import main_window as mw
    from frreact_workbench.core.dataset import Volume

    monkeypatch.setattr(mw.QMessageBox, "information", staticmethod(lambda *a, **k: None))
    volume = Volume(synthetic_volume["manifest"])
    hist = roi_histogram(volume, demo_project.rois, bins=64)
    model, _ = build_model_from_histogram(hist, classes=3)
    demo_project.model = model
    demo_project.flow = default_regions(model, source="manual")
    demo_project.save()

    window = mw.WorkbenchWindow(demo_project)
    window.show()
    app.processEvents()
    window.show_3d_preview()
    app.processEvents()
    assert window.view3d_model is not None
    assert window.preview_mode_combo.currentText() == "Greyscale"
    # headless: honest status, no exception, other tabs still fine
    assert "3D rendering not available" in window.preview_status.text()

    window.preview_mode_combo.setCurrentText("Structure partitions")
    app.processEvents()
    assert "3D rendering not available" in window.preview_status.text()

    window.preview_clip_axis.setCurrentText("Z (Standpoint)")
    window.preview_clip_lo.setValue(0.25)
    window.preview_clip_hi.setValue(0.75)
    window.apply_clip_3d()
    app.processEvents()
    nz = window.view3d_model.shape[0]
    assert window.view3d_model.index_range("z") == (round(0.25 * nz),
                                                    round(0.75 * nz))
    window.reset_clip_3d()
    app.processEvents()
    assert window.view3d_model.index_range("z") == (0, nz)
    window.close()


def test_roi_mask_crop_matches_roi_xy_and_z(app, demo_project, synthetic_volume):
    from frreact_workbench.gui import main_window as mw

    window = mw.WorkbenchWindow(demo_project)
    masks = window._roi_masks_for_view((12, 20, 16), (0, 12, 0, 20, 0, 16))
    assert len(masks) == 1
    roi, mask = masks[0]
    assert mask.shape == (12, 20, 16)
    assert mask[1:10, 3:15, 2:12].all()
    assert not mask[0].any() and not mask[10:].any()
    assert int(mask.sum()) == roi.voxel_count((12, 20, 16))
    window.close()


def test_modes_cover_required_views():
    assert MODES == ("Greyscale", "Triangular slices", "Structure partitions", "Hydraulic Domains")


def test_without_roi_uses_bounded_centre_window(app, synthetic_volume, tmp_path):
    from frreact_workbench.core.project import create_project
    from frreact_workbench.gui import main_window as mw

    project = create_project(str(tmp_path / "no_roi"), "no_roi",
                             synthetic_volume["manifest"])
    project.save()
    window = mw.WorkbenchWindow(project)
    window.show()
    app.processEvents()
    window.show_3d_preview()
    app.processEvents()
    assert window.view3d_auto_crop is True
    assert window.view3d_model.shape == tuple(synthetic_volume["shape"])
    status = window.preview_status.text()
    assert "Undefined ROI" in status or "3D rendering not available" in status
    window.close()


def test_roi_change_rebuilds_bounds_and_refits(app, demo_project, synthetic_volume, monkeypatch):
    from frreact_workbench.gui import main_window as mw

    monkeypatch.setattr(mw.QMessageBox, "warning", staticmethod(lambda *a, **k: None))
    # start from a project without the demo ROI to exercise the transition
    for roi_id in [r.roi_id for r in demo_project.rois.rois]:
        demo_project.rois.remove(roi_id)
    assert len(demo_project.rois) == 0
    window = mw.WorkbenchWindow(demo_project)
    window.show()
    app.processEvents()
    assert window.view3d_auto_crop is True
    window.z_start_spin.setValue(2)
    window.z_end_spin.setValue(8)
    window.set_tool("rectangle")
    window.on_roi_drawn({"shape_kind": "rectangle", "view_axis": "z",
                         "params": {"x0": 4, "y0": 5, "x1": 12, "y1": 15}})
    app.processEvents()
    assert window.view3d_auto_crop is False
    # The new rectangle tool produces a cube: XY side == Z interval length.
    assert window.view3d_model.shape == (6, 6, 6)
    assert window.view3d_model.index_range("z") == (0, 6)
    window.close()
