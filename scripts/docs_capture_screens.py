"""Capture real FRReact GUI screenshots for the independent user manual.

Run from a desktop session with the current project and Dragonfly bridge available.
No project state is saved; only window grabs are written under docs/assets.
"""
from __future__ import annotations

import os
import sys
import time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DEMO1 = os.path.dirname(ROOT)
sys.path.insert(0, ROOT)
OUT = os.path.join(ROOT, "docs", "assets")
PROJECT = os.path.join(DEMO1, "artifacts", "gui_run_v113", "dragonfly_workflow",
                       "workflow_20261109_000230")
if os.environ.get("QT_QPA_PLATFORM", "") in ("offscreen", "minimal"):
    raise SystemExit("Please run a session on the desktop, not using offscreen")


def wait(app, ms=900):
    end = time.time() + ms / 1000.0
    while time.time() < end:
        app.processEvents()
        time.sleep(0.02)


def main():
    os.makedirs(OUT, exist_ok=True)
    from PySide6.QtWidgets import QApplication
    from frreact_workbench.core.project import Project
    from frreact_workbench.gui import main_window as mw
    from frreact_workbench.gui.dialogs import DragonflyImportDialog, NewProjectDialog

    app = QApplication.instance() or QApplication([])
    for name in ("information", "warning", "critical"):
        setattr(mw.QMessageBox, name, staticmethod(lambda *a, **k: None))
    project = Project.load(PROJECT)
    window = mw.WorkbenchWindow(project)
    window.resize(1500, 950)
    window.show()
    wait(app, 1500)
    window.grab().save(os.path.join(OUT, "01_main_window.png"))

    window.show_3d_preview()
    window.preview_mode_combo.setCurrentText("Greyscale")
    window.refresh_3d(force=True)
    wait(app, 1200)
    window.grab().save(os.path.join(OUT, "02_3d_gray.png"))

    window.preview_clip_axis.setCurrentText("Z (Standpoint)")
    window.preview_clip_lo.setValue(0.25)
    window.preview_clip_hi.setValue(0.75)
    window.apply_clip_3d()
    wait(app, 900)
    window.grab().save(os.path.join(OUT, "03_z_clip.png"))
    window.reset_clip_3d()
    wait(app, 600)

    window.preview_mode_combo.setCurrentText("Structure partitions")
    window.refresh_3d(force=True)
    wait(app, 1200)
    window.grab().save(os.path.join(OUT, "04_zones_3d.png"))

    # ROI list/detail view
    if window.roi_list.count():
        window.roi_list.setCurrentRow(0)
        wait(app, 300)
        window.grab().save(os.path.join(OUT, "05_roi_panel.png"))

    # Show a real cube ROI created through the same handler used by dragging.
    window.tabs.setCurrentIndex(0)
    window.z_start_spin.setValue(0)
    window.z_end_spin.setValue(64)
    window.set_tool("rectangle")
    window.on_roi_drawn({"shape_kind": "rectangle",
                         "params": {"x0": 32, "y0": 32, "x1": 96, "y1": 96}})
    wait(app, 500)
    window.grab().save(os.path.join(OUT, "13_cube_roi.png"))

    window.z_start_spin.setValue(96)
    window.z_end_spin.setValue(128)
    window.set_tool("rectangle_cuboid")
    window.on_roi_drawn({"shape_kind": "rectangle",
                         "params": {"x0": 12, "y0": 40, "x1": 52, "y1": 104}})
    wait(app, 500)
    window.grab().save(os.path.join(OUT, "14_cuboid_roi.png"))

    new_dialog = NewProjectDialog(window)
    new_dialog.show()
    wait(app, 500)
    new_dialog.grab().save(os.path.join(OUT, "11_new_project_dialog.png"))
    new_dialog.close()

    # Histogram recommendation is read-only for the saved project: do not save afterwards.
    if window.roi_list.count():
        window.roi_list.setCurrentRow(0)
        window.run_recommendation()
        wait(app, 600)
        window.grab().save(os.path.join(OUT, "12_histogram_recommendation.png"))

    dialog = DragonflyImportDialog(window)
    dialog.show()
    dialog.refresh_channels()
    wait(app, 1200)
    dialog.grab().save(os.path.join(OUT, "06_dragonfly_import_dialog.png"))
    dialog.close()
    window.close()
    print("screenshots:", OUT)


if __name__ == "__main__":
    main()
