"""v1.2.1 end-to-end GUI flow: YZ cube -> brush -> save/reopen."""
import os

import pytest
from PySide6.QtCore import QEvent, QPointF, Qt
from PySide6.QtGui import QMouseEvent

from frreact_workbench.core.project import Project

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")


@pytest.fixture()
def window(app, demo_project, monkeypatch):
    from frreact_workbench.gui import main_window as mw
    monkeypatch.setattr(mw.QMessageBox, "warning", staticmethod(lambda *a, **k: None))
    monkeypatch.setattr(mw.QMessageBox, "information", staticmethod(lambda *a, **k: None))
    monkeypatch.setattr(mw.QMessageBox, "critical", staticmethod(lambda *a, **k: None))
    win = mw.WorkbenchWindow(demo_project)
    win.resize(1400, 900)
    win.show()
    app.processEvents()
    yield win
    win.close()
    app.processEvents()


def _mouse(view, kind, pos, button=Qt.LeftButton, buttons=Qt.LeftButton):
    local = QPointF(pos)
    glob = QPointF(view.mapToGlobal(pos))
    return QMouseEvent(kind, local, glob, button, buttons, Qt.NoModifier)


def _drag(view, p0, p1):
    a = view.widget_pos_for_image_point(*p0)
    b = view.widget_pos_for_image_point(*p1)
    view.mousePressEvent(_mouse(view, QEvent.MouseButtonPress, a))
    view.mouseMoveEvent(_mouse(view, QEvent.MouseMove, b, Qt.NoButton, Qt.LeftButton))
    view.mouseReleaseEvent(_mouse(view, QEvent.MouseButtonRelease, b,
                                  Qt.LeftButton, Qt.NoButton))


def test_yz_cube_extrusion_brush_and_reopen(window, app, demo_project, tmp_path):
    window.roi_plane_combo.setCurrentText("YZ")
    window.axis_up.setChecked(False)
    window.z_start_spin.setValue(2)
    window.z_end_spin.setValue(8)
    window.set_tool("rectangle")
    window.tabs.setCurrentIndex(2)
    app.processEvents()
    view = window.views["x"]
    _drag(view, (3, 2), (12, 9))
    app.processEvents()
    assert len(demo_project.rois) >= 1
    roi = demo_project.rois[-1]
    assert roi.plane == "YZ"
    assert roi.normal_bounds(demo_project.dataset_manifest.shape) == (2, 8)
    z0, z1, y0, y1, x0, x1 = roi.bbox_zyx(demo_project.dataset_manifest.shape)
    assert (x1 - x0, y1 - y0, z1 - z0) == (6, 6, 6)
    assert roi.voxel_count(demo_project.dataset_manifest.shape) == 6 ** 3

    # Brush a pore stroke on the same YZ view and save one sparse stroke.
    window.brush_spin.setValue(3)
    window.brush_depth_spin.setValue(1)
    window.brush_mode_combo.setCurrentText("2D Current Slice")
    window.annotation_label.setCurrentText("Pore candidate")
    window.set_tool("annotation")
    window.sliders["x"].setValue(4)
    window.on_annotation_painted("x", {"x": 5, "y": 4, "erase": False,
                                       "view_axis": "x", "slice_index": 4})
    window.finish_annotation_stroke("x", {})
    store = demo_project.annotation_store()
    assert len(store.strokes) == 1
    assert store.strokes[0].plane == "YZ"

    window.save_project()
    reopened = Project.load(demo_project.root_dir)
    assert len(reopened.rois) >= 1
    assert any(r.plane == "YZ" for r in reopened.rois)
    reopened_store = reopened.annotation_store()
    assert len(reopened_store.strokes) == 1
    assert reopened_store.strokes[0].label == "Pore candidate"
    assert reopened_store.active_voxel_count() == len(store.strokes[0].voxels)
