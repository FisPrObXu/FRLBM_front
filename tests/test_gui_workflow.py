"""End-to-end GUI test: draw ROI with the mouse, edit phases, save, reopen, export."""
import json
import os
from pathlib import Path

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import numpy as np
import pytest
from PySide6.QtCore import QEvent, QPoint, QPointF, Qt
from PySide6.QtGui import QMouseEvent
from PySide6.QtTest import QTest
from PySide6.QtWidgets import QApplication, QFileDialog, QPushButton

from frreact_workbench.core.project import Project
from frreact_workbench.gui import main_window as mw

ARTIFACTS = Path(__file__).resolve().parents[1] / "artifacts"


@pytest.fixture(scope="session")
def app():
    application = QApplication.instance() or QApplication([])
    yield application


@pytest.fixture()
def window(app, demo_project, monkeypatch):
    monkeypatch.setattr(mw.QMessageBox, "information", staticmethod(lambda *a, **k: None))
    monkeypatch.setattr(mw.QMessageBox, "warning", staticmethod(lambda *a, **k: None))
    monkeypatch.setattr(mw.QMessageBox, "critical", staticmethod(lambda *a, **k: None))
    win = mw.WorkbenchWindow(demo_project)
    win.resize(1400, 900)
    win.show()
    app.processEvents()
    yield win
    win.close()
    app.processEvents()


def _mouse(view, event_type, pos, button=Qt.LeftButton, buttons=Qt.LeftButton):
    local = QPointF(pos)
    glob = QPointF(view.mapToGlobal(pos))
    event = QMouseEvent(event_type, local, glob, button, buttons, Qt.NoModifier)
    return event


def drag(view, p0, p1):
    a = view.widget_pos_for_image_point(*p0)
    b = view.widget_pos_for_image_point(*p1)
    view.mousePressEvent(_mouse(view, QEvent.MouseButtonPress, a))
    view.mouseMoveEvent(_mouse(view, QEvent.MouseMove, b, Qt.NoButton, Qt.LeftButton))
    view.mouseReleaseEvent(_mouse(view, QEvent.MouseButtonRelease, b, Qt.LeftButton, Qt.NoButton))


def click(view, p):
    pos = view.widget_pos_for_image_point(*p)
    view.mousePressEvent(_mouse(view, QEvent.MouseButtonPress, pos))
    view.mouseReleaseEvent(_mouse(view, QEvent.MouseButtonRelease, pos, Qt.LeftButton, Qt.NoButton))


def test_gui_draws_cube_rectangle_only(window, app, demo_project):
    baseline = len(demo_project.rois)
    window.z_start_spin.setValue(2)
    window.z_end_spin.setValue(8)
    view = window.views["z"]
    window.set_tool("rectangle")
    drag(view, (2, 2), (12, 10))
    app.processEvents()
    assert len(demo_project.rois) == baseline + 1
    roi = demo_project.rois[baseline]
    assert roi.shape_kind == "rectangle"
    assert (roi.z_start, roi.z_end) == (2, 8)
    side = roi.z_end - roi.z_start
    x0, y0, x1, y1 = roi.bbox_xy(demo_project.dataset_manifest.shape)
    assert (x1 - x0, y1 - y0) == (side, side)
    assert roi.voxel_count(demo_project.dataset_manifest.shape) > 0

    # The GUI intentionally exposes only cube and cuboid rectangle tools.
    assert hasattr(window, "btn_rect")
    assert hasattr(window, "btn_rect_cuboid")
    assert not hasattr(window, "btn_rect_free")
    assert not hasattr(window, "btn_ellipse")
    assert not hasattr(window, "btn_polygon")
    assert not hasattr(window, "btn_quad")
    assert not hasattr(window, "btn_freehand")

    ARTIFACTS.mkdir(parents=True, exist_ok=True)
    window.grab().save(str(ARTIFACTS / "gui_01_rois.png"))


def test_gui_draws_freely_sized_cuboid(window, app, demo_project):
    baseline = len(demo_project.rois)
    window.z_start_spin.setValue(2)
    window.z_end_spin.setValue(8)
    view = window.views["z"]
    window.set_tool("rectangle_cuboid")
    drag(view, (2, 2), (12, 10))
    app.processEvents()
    assert len(demo_project.rois) == baseline + 1
    roi = demo_project.rois[baseline]
    assert roi.shape_kind == "rectangle"
    x0, y0, x1, y1 = roi.bbox_xy(demo_project.dataset_manifest.shape)
    assert abs((x1 - x0) - 10) <= 1
    assert abs((y1 - y0) - 8) <= 1
    assert (roi.z_end - roi.z_start) == 6
    assert (x1 - x0) != (y1 - y0)


def test_gui_recommendation_and_phase_editing(window, app, demo_project):
    view = window.views["z"]
    window.set_tool("rectangle")
    drag(view, (2, 3), (12, 15))
    app.processEvents()
    window.classes_spin.setValue(3)
    window.run_recommendation()
    app.processEvents()
    assert window.hist is not None
    assert window.last_recommendation is not None
    assert window.hist_view.boundaries, "There should be a threshold boundary after recommendation"
    window.apply_boundaries()
    app.processEvents()
    assert len(demo_project.model.phases) == 3
    assert window.phase_table.rowCount() == 3
    window.grab().save(str(ARTIFACTS / "gui_02_phases.png"))

    item = window.phase_table.item(0, 0)
    item.setText("attenuation_class_1_edited")
    app.processEvents()
    assert demo_project.model.sorted_phases()[0].candidate_name == "attenuation_class_1_edited"

    window.phase_table.selectRow(0)
    window.show_3d_preview = window.show_3d_preview  # keep reference for clarity
    from frreact_workbench.core.pipeline import compute_region
    from frreact_workbench.gui.preview3d import Preview3DWidget
    region = compute_region(window.volume, demo_project.rois, demo_project.model,
                            demo_project.flow)
    colors = {p.phase_id: mw._phase_color(p) for p in demo_project.model.phases}
    preview = Preview3DWidget()
    preview.resize(640, 480)
    preview.set_labels(region["flow_labels"], colors)
    preview.show()
    app.processEvents()
    preview.grab().save(str(ARTIFACTS / "gui_03_preview3d.png"))
    preview.close()


def test_gui_save_reopen_roundtrip(window, app, demo_project, tmp_path):
    expected_rois = len(demo_project.rois) + 1
    view = window.views["z"]
    window.set_tool("rectangle")
    drag(view, (2, 3), (12, 15))
    window.run_recommendation()
    window.apply_boundaries()
    app.processEvents()
    demo_project.model.sorted_phases()[0].candidate_name = "class_one_renamed"
    window.refresh_phase_table()
    window.save_project()
    app.processEvents()

    assert os.path.isfile(os.path.join(demo_project.rock_model_dir, "rock_phase_labels.raw"))
    assert os.path.isfile(os.path.join(demo_project.rock_model_dir, "porosity_map.raw"))

    reopened = Project.load(demo_project.root_dir)
    assert len(reopened.rois) == expected_rois
    assert reopened.model.sorted_phases()[0].candidate_name == "class_one_renamed"
    assert len(reopened.model.phases) == 3

    win2 = mw.WorkbenchWindow(reopened)
    win2.resize(1400, 900)
    win2.show()
    app.processEvents()
    assert win2.phase_table.rowCount() == 3
    assert win2.roi_list.count() == expected_rois
    win2.grab().save(str(ARTIFACTS / "gui_04_reopened.png"))
    win2.close()


def test_gui_export_model_package(window, app, demo_project, tmp_path, monkeypatch):
    view = window.views["z"]
    window.set_tool("rectangle")
    drag(view, (2, 3), (12, 15))
    window.run_recommendation()
    window.apply_boundaries()
    app.processEvents()

    monkeypatch.setattr(QFileDialog, "getExistingDirectory",
                        staticmethod(lambda *a, **k: str(tmp_path)))
    window.export_model()
    app.processEvents()

    exports = [p for p in tmp_path.iterdir() if p.is_dir() and p.name.startswith("export_")]
    assert exports, "Export directory should be generated"
    out = exports[0]
    assert (out / "mesh_manifest.json").is_file()
    assert (out / "verification.json").is_file()
    verification = json.loads((out / "verification.json").read_text(encoding="utf-8"))
    assert verification["all_ok"], verification["errors"]
    assert window.project.export_records


def test_unimplemented_features_are_not_exposed_as_buttons(window):
    texts = [b.text() for b in window.findChildren(QPushButton)]
    for forbidden in ("Random Forest", "RF training", "watershed", "U-Net", "U-Net training"):
        assert not any(forbidden.lower() in t.lower() for t in texts), forbidden
