"""Real-window v1.2.1 acceptance: YZ polygon ROI, extrusion range, brush, save/reopen.

Run in a desktop session (not offscreen)::

    .venv\\Scripts\\python.exe scripts\\gui_v121_acceptance.py

The script writes screenshots and a JSON evidence file under
``artifacts/gui_v121_acceptance``.  It never touches example/raw source data.
"""
from __future__ import annotations

import json
import os
import sys
import time
from datetime import datetime

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
os.environ.setdefault("QT_QPA_FONTDIR",
                      os.path.join(os.environ.get("WINDIR", r"C:\Windows"), "Fonts"))

from PySide6.QtCore import QEvent, QPointF, Qt  # noqa: E402
from PySide6.QtGui import QMouseEvent  # noqa: E402
from PySide6.QtWidgets import QApplication  # noqa: E402
import numpy as np  # noqa: E402

from frreact_workbench.core.dataset import DatasetManifest  # noqa: E402
from frreact_workbench.core.project import Project, create_project  # noqa: E402
from frreact_workbench.gui import main_window as mw  # noqa: E402

OUT = os.path.join(ROOT, "artifacts", "gui_v121_acceptance")
SHOTS = os.path.join(OUT, "shots")


def wait(app, ms=350):
    end = time.time() + ms / 1000.0
    while time.time() < end:
        app.processEvents()
        time.sleep(0.02)


def _mouse(view, kind, pos, button=Qt.LeftButton, buttons=Qt.LeftButton):
    local = QPointF(pos)
    glob = QPointF(view.mapToGlobal(pos))
    return QMouseEvent(kind, local, glob, button, buttons, Qt.NoModifier)


def _click(view, image_point):
    pos = view.widget_pos_for_image_point(*image_point)
    view.mousePressEvent(_mouse(view, QEvent.MouseButtonPress, pos))
    view.mouseReleaseEvent(_mouse(view, QEvent.MouseButtonRelease, pos,
                                  Qt.LeftButton, Qt.NoButton))


def draw_cube(view, p0, p1):
    a = view.widget_pos_for_image_point(*p0)
    b = view.widget_pos_for_image_point(*p1)
    view.mousePressEvent(_mouse(view, QEvent.MouseButtonPress, a))
    view.mouseMoveEvent(_mouse(view, QEvent.MouseMove, b, Qt.NoButton, Qt.LeftButton))
    view.mouseReleaseEvent(_mouse(view, QEvent.MouseButtonRelease, b,
                                  Qt.LeftButton, Qt.NoButton))


def brush_stroke(view, image_point):
    pos = view.widget_pos_for_image_point(*image_point)
    view.mousePressEvent(_mouse(view, QEvent.MouseButtonPress, pos))
    view.mouseMoveEvent(_mouse(view, QEvent.MouseMove, pos, Qt.NoButton, Qt.LeftButton))
    view.mouseReleaseEvent(_mouse(view, QEvent.MouseButtonRelease, pos,
                                  Qt.LeftButton, Qt.NoButton))


def make_project():
    os.makedirs(SHOTS, exist_ok=True)
    shape = (12, 20, 16)  # Z, Y, X
    arr = np.empty(shape, dtype=np.uint16)
    for i in range(6):
        arr[i * 2:(i + 1) * 2] = 1000 * i + 500
    raw = os.path.join(OUT, "v121_acceptance.raw")
    arr.tofile(raw)
    manifest = DatasetManifest(
        dataset_id="v121_accept", path=raw, format="raw", dtype="uint16",
        endianness="<", header_bytes=0, shape_zyx=shape, order="C",
        spacing_m_xyz=(1.15e-5, 1.15e-5, 1.15e-5), spacing_evidence="assumed",
        value_range=(0.0, 65535.0))
    root = os.path.join(OUT, "project_" + datetime.now().strftime("%Y%m%d_%H%M%S_%f"))
    return create_project(root, "v121_acceptance", manifest)


def main():
    app = QApplication.instance() or QApplication([])
    for name in ("information", "warning", "critical"):
        setattr(mw.QMessageBox, name, staticmethod(lambda *a, **k: None))
    project = make_project()
    window = mw.WorkbenchWindow(project)
    window.resize(1500, 950)
    window.show()
    wait(app, 700)

    result = {
        "timestamp": datetime.now().isoformat(),
        "qt_platform": QApplication.platformName(),
        "shape_zyx": list(window.volume.shape),
        "checks": {},
        "screenshots": [],
    }

    # 1) YZ plane, X extrusion range, cube drawn with real canvas events.
    window.roi_plane_combo.setCurrentText("YZ")
    window.axis_up.setChecked(False)
    window.z_start_spin.setValue(2)
    window.z_end_spin.setValue(8)
    window.set_tool("rectangle")
    window.tabs.setCurrentIndex(2)
    wait(app, 300)
    draw_cube(window.views["x"], (3, 2), (12, 9))
    wait(app, 300)
    roi = project.rois[-1]
    z0, z1, y0, y1, x0, x1 = roi.bbox_zyx(window.volume.shape)
    result["checks"]["roi"] = {
        "plane": roi.plane,
        "shape": roi.shape_kind,
        "normal_bounds": list(roi.normal_bounds(window.volume.shape)),
        "bbox_zyx": [z0, z1, y0, y1, x0, x1],
        "voxel_count": roi.voxel_count(window.volume.shape),
        "mask_view_x5_nonzero": int(roi.mask_view("x", 5, window.volume.shape).sum()),
        "mask_view_x6_nonzero": int(roi.mask_view("x", 6, window.volume.shape).sum()),
        "mask_view_x8_is_empty": int(roi.mask_view("x", 8, window.volume.shape).sum()) == 0,
    }
    window.grab().save(os.path.join(SHOTS, "01_YZ_cube_extruded.png"))
    result["screenshots"].append("01_YZ_cube_extruded.png")

    # 2) Two real brush strokes on separate classes.
    window.brush_spin.setValue(5)
    window.brush_depth_spin.setValue(1)
    window.brush_mode_combo.setCurrentText("2D Current Slice")
    window.sliders["x"].setValue(5)
    window.annotation_label.setCurrentText("Pore candidate")
    window.set_tool("annotation")
    wait(app, 200)
    brush_stroke(window.views["x"], (5, 4))
    wait(app, 200)
    window.annotation_label.setCurrentText("Attenuation A")
    brush_stroke(window.views["x"], (8, 6))
    wait(app, 300)
    store = project.annotation_store()
    result["checks"]["brush"] = {
        "stroke_count": len(store.strokes),
        "classes": sorted({s.label for s in store.strokes}),
        "planes": sorted({s.plane for s in store.strokes}),
        "active_voxels": store.active_voxel_count(),
        "stroke_voxels": [len(s.voxels) for s in store.strokes],
    }
    window.views["x"]._brush_pos = (5.0, 4.0)
    window.views["x"].update()
    window.grab().save(os.path.join(SHOTS, "02_two_class_brush.png"))
    result["screenshots"].append("02_two_class_brush.png")

    # 3) Save, close, reopen from disk.
    window.save_project()
    wait(app, 300)
    root_dir = project.root_dir
    window.close()
    wait(app, 200)
    reopened = Project.load(root_dir)
    reopened_store = reopened.annotation_store()
    reopened_roi = reopened.rois[-1]
    result["checks"]["reopen"] = {
        "roi_count": len(reopened.rois),
        "roi_plane": reopened_roi.plane,
        "roi_normal_bounds": list(reopened_roi.normal_bounds(reopened.dataset_manifest.shape)),
        "roi_voxel_count": reopened_roi.voxel_count(reopened.dataset_manifest.shape),
        "stroke_count": len(reopened_store.strokes),
        "stroke_classes": sorted({s.label for s in reopened_store.strokes}),
        "stroke_voxels": reopened_store.active_voxel_count(),
    }
    window2 = mw.WorkbenchWindow(reopened)
    window2.resize(1500, 950)
    window2.show()
    wait(app, 600)
    window2.grab().save(os.path.join(SHOTS, "03_reopened_project.png"))
    result["screenshots"].append("03_reopened_project.png")
    result["ok"] = (
        result["checks"]["roi"]["plane"] == "YZ"
        and result["checks"]["roi"]["normal_bounds"] == [2, 8]
        and result["checks"]["roi"]["mask_view_x8_is_empty"]
        and result["checks"]["brush"]["stroke_count"] == 2
        and result["checks"]["reopen"]["stroke_count"] == 2
        and result["checks"]["reopen"]["roi_plane"] == "YZ"
    )
    window2.close()
    with open(os.path.join(OUT, "acceptance.json"), "w", encoding="utf-8") as handle:
        json.dump(result, handle, ensure_ascii=False, indent=2)
        handle.write("\n")
    print(json.dumps(result, ensure_ascii=False, indent=2))
    return 0 if result["ok"] else 2


if __name__ == "__main__":
    raise SystemExit(main())
