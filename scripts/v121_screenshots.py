"""Generate v1.2.1 quick-start screenshots from the real Qt window.

Run from a desktop session::

    .venv\\Scripts\\python.exe scripts\\v121_screenshots.py

The script creates a disposable project under ``artifacts/v121_screenshots`` and
never touches example/raw data.  It also records a JSON summary of the UI state
so the screenshots can be tied to actual geometry, not mockups.
"""
from __future__ import annotations

import json
import os
import sys
import time
from datetime import datetime

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
os.environ.setdefault("QT_QPA_FONTDIR", os.path.join(os.environ.get("WINDIR", r"C:\Windows"), "Fonts"))

from PySide6.QtWidgets import QApplication  # noqa: E402
import numpy as np  # noqa: E402

from frreact_workbench.core.dataset import DatasetManifest  # noqa: E402
from frreact_workbench.core.project import create_project  # noqa: E402
from frreact_workbench.core.roi import ROI  # noqa: E402
from frreact_workbench.gui import main_window as mw  # noqa: E402

OUT = os.path.join(ROOT, "artifacts", "v121_screenshots")
ASSETS = os.path.join(ROOT, "docs", "assets")


def wait(app, ms=500):
    deadline = time.time() + ms / 1000.0
    while time.time() < deadline:
        app.processEvents()
        time.sleep(0.02)


def build_project():
    os.makedirs(OUT, exist_ok=True)
    shape = (16, 20, 20)
    arr = np.empty(shape, dtype=np.uint16)
    for i in range(8):
        arr[i * 2:(i + 1) * 2] = 1000 * i + 500
    raw = os.path.join(OUT, "v121_eight_class.raw")
    arr.tofile(raw)
    manifest = DatasetManifest(
        dataset_id="v121_shot", path=raw, format="raw", dtype="uint16",
        endianness="<", header_bytes=0, shape_zyx=shape, order="C",
        spacing_m_xyz=(1.0e-5, 1.0e-5, 1.0e-5), spacing_evidence="assumed",
        value_range=(0.0, 65535.0))
    project_dir = os.path.join(OUT, "project_" +
                               datetime.now().strftime("%Y%m%d_%H%M%S_%f"))
    project = create_project(project_dir, "v121_quickstart", manifest)
    project.rois.add(ROI(roi_id="", name="YZ_cube", shape_kind="rectangle",
                         params={"u0": 2, "v0": 2, "u1": 10, "v1": 10,
                                 "cube_side": 8},
                         z_start=0, z_end=0, plane="YZ",
                         normal_start=2, normal_end=10))
    project.save()
    return project


def main():
    os.makedirs(ASSETS, exist_ok=True)
    app = QApplication.instance() or QApplication([])
    for name in ("information", "warning", "critical"):
        setattr(mw.QMessageBox, name, staticmethod(lambda *a, **k: None))
    project = build_project()
    window = mw.WorkbenchWindow(project)
    window.resize(1500, 950)
    window.show()
    wait(app, 900)

    summary = {"recommended_plane": window.recommended_plane(),
               "shape_zyx": list(window.volume.shape),
               "screenshots": []}

    window.roi_plane_combo.setCurrentText("YZ")
    window.sliders["x"].setValue(5)
    window.window_min.setValue(0.0)
    window.window_max.setValue(8000.0)
    window.refresh_views()
    window.tabs.setCurrentIndex(2)
    wait(app, 400)
    window.grab().save(os.path.join(ASSETS, "v121_01_YZ_roi_plane.png"))
    summary["screenshots"].append("v121_01_YZ_roi_plane.png")

    window.classes_spin.setValue(4)
    window.algorithm_combo.setCurrentText("multi_otsu")
    window.run_recommendation()
    wait(app, 400)
    window.grab().save(os.path.join(ASSETS, "v121_02_histogram_pending.png"))
    summary["screenshots"].append("v121_02_histogram_pending.png")
    summary["pending_thresholds"] = list(window._pending_thresholds)
    window.apply_boundaries()
    wait(app, 400)
    window.grab().save(os.path.join(ASSETS, "v121_03_histogram_applied.png"))
    summary["screenshots"].append("v121_03_histogram_applied.png")
    summary["phase_counts"] = [{"name": p.candidate_name,
                                "voxels": p.voxel_count,
                                "range": [p.gray_min, p.gray_max]}
                               for p in project.model.phases]

    window.brush_spin.setValue(5)
    window.brush_depth_spin.setValue(1)
    window.brush_mode_combo.setCurrentText("2D Current Slice")
    window.set_tool("annotation")
    window.sliders["x"].setValue(4)
    window.on_annotation_painted("x", {"x": 5, "y": 4, "erase": False,
                                       "view_axis": "x", "slice_index": 4})
    window.finish_annotation_stroke("x", {})
    # Show the circular brush cursor in the documentation screenshot without
    # writing another artificial stroke.
    window.views["x"]._brush_pos = (5.0, 4.0)
    window.views["x"].update()
    wait(app, 400)
    window.grab().save(os.path.join(ASSETS, "v121_04_annotation_brush.png"))
    summary["screenshots"].append("v121_04_annotation_brush.png")
    summary["stroke_count"] = len(project.annotation_store().strokes)
    summary["stroke_voxels"] = project.annotation_store().active_voxel_count()

    with open(os.path.join(OUT, "ui_summary.json"), "w", encoding="utf-8") as handle:
        json.dump(summary, handle, ensure_ascii=False, indent=2)
        handle.write("\n")
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    window.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
