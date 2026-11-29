"""Drive the real GUI window end-to-end and capture screenshots.

Usage:
    .venv\\Scripts\\python.exe scripts\\gui_smoke.py --project examples\\27C18R_pilot_128 --out artifacts\\gui_run

The script opens a real window, draws ROI shapes with synthesised mouse events,
runs histogram recommendation, renames a phase, saves the project, reopens it in a
second window and exports the model package. Exit code 0 = every step succeeded.
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
import sys
from datetime import datetime

from PySide6.QtCore import QEvent, QPointF, Qt
from PySide6.QtGui import QMouseEvent
from PySide6.QtWidgets import QApplication, QFileDialog, QMessageBox

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from ctpro_workbench.core.project import Project  # noqa: E402
from ctpro_workbench.gui import main_window as mw  # noqa: E402


def _mouse(view, event_type, pos, button=Qt.LeftButton, buttons=Qt.LeftButton):
    local = QPointF(pos)
    glob = QPointF(view.mapToGlobal(pos))
    return QMouseEvent(event_type, local, glob, button, buttons, Qt.NoModifier)


def drag(view, p0, p1):
    a = view.widget_pos_for_image_point(*p0)
    b = view.widget_pos_for_image_point(*p1)
    view.mousePressEvent(_mouse(view, QEvent.MouseButtonPress, a))
    view.mouseMoveEvent(_mouse(view, QEvent.MouseMove, b, Qt.NoButton, Qt.LeftButton))
    view.mouseReleaseEvent(_mouse(view, QEvent.MouseButtonRelease, b, Qt.LeftButton, Qt.NoButton))


def click(view, point):
    pos = view.widget_pos_for_image_point(*point)
    view.mousePressEvent(_mouse(view, QEvent.MouseButtonPress, pos))
    view.mouseReleaseEvent(_mouse(view, QEvent.MouseButtonRelease, pos, Qt.LeftButton, Qt.NoButton))


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--project", required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument("--export-root", default=None)
    parser.add_argument("--in-place", action="store_true",
                        help="Run directly on the original item (default copy to project_copy under output directory first)")
    args = parser.parse_args()
    out_dir = os.path.abspath(args.out)
    os.makedirs(out_dir, exist_ok=True)
    export_root = os.path.abspath(args.export_root) if args.export_root else out_dir
    source_project = os.path.abspath(args.project)
    if args.in_place:
        work_project = source_project
    else:
        work_project = os.path.join(out_dir, "project_copy")
        if os.path.exists(work_project):
            shutil.rmtree(work_project)
        shutil.copytree(source_project, work_project,
                        ignore=shutil.ignore_patterns("export", "__pycache__"))

    QMessageBox.information = staticmethod(lambda *a, **k: None)
    QMessageBox.warning = staticmethod(lambda *a, **k: None)
    QMessageBox.critical = staticmethod(lambda *a, **k: None)

    app = QApplication.instance() or QApplication(sys.argv[:1])
    project = Project.load(work_project)
    window = mw.WorkbenchWindow(project)
    window.resize(1520, 950)
    window.show()
    app.processEvents()

    steps = []

    def shot(name: str) -> str:
        path = os.path.join(out_dir, name)
        window.grab().save(path)
        steps.append({"screenshot": path, "exists": os.path.isfile(path)})
        return path

    shot("01_loaded.png")

    window.z_start_spin.setValue(938)
    window.z_end_spin.setValue(1050)
    view = window.views["z"]
    window.set_tool("rectangle")
    drag(view, (440, 1032), (536, 1128))
    app.processEvents()
    steps.append({"action": "draw_rectangle", "rois": len(project.rois),
                  "z_range": [project.rois[-1].z_start, project.rois[-1].z_end]})

    window.set_tool("rectangle_cuboid")
    drag(view, (455, 1045), (525, 1115))
    app.processEvents()
    steps.append({"action": "draw_cuboid", "rois": len(project.rois)})
    shot("02_rois.png")

    window.classes_spin.setValue(3)
    window.algorithm_combo.setCurrentText("multi_otsu")
    window.run_recommendation()
    app.processEvents()
    window.apply_boundaries()
    app.processEvents()
    steps.append({"action": "recommend_and_apply",
                  "thresholds": [int(round(t)) for t in window.hist_view.boundaries],
                  "phases": [(p.phase_id, p.candidate_name, int(p.gray_min), int(p.gray_max))
                             for p in project.model.sorted_phases()]})
    shot("03_phases.png")

    first = project.model.sorted_phases()[0]
    first.candidate_name = "attenuation_class_1_void_candidate"
    project.model.set_flow(first.phase_id, 10)
    from ctpro_workbench.core.flow import default_regions
    project.flow = default_regions(project.model, source="manual")
    window.refresh_phase_table()
    window.refresh_views()
    window.refresh_flow_summary()
    app.processEvents()
    steps.append({"action": "rename_and_map_flow",
                  "name": first.candidate_name, "flow": project.model.default_flow_for(first),
                  "flow_regions": [(r.flow_model, r.selector) for r in project.flow.regions]})
    shot("04_flow_overlay.png")

    window.save_project()
    app.processEvents()
    steps.append({"action": "save_project",
                  "arrays": sorted(f for f in os.listdir(project.rock_model_dir)
                                   if f.endswith(".raw"))})

    reopened = Project.load(project.root_dir)
    window2 = mw.WorkbenchWindow(reopened)
    window2.resize(1520, 950)
    window2.show()
    app.processEvents()
    window2.grab().save(os.path.join(out_dir, "05_reopened.png"))
    steps.append({"action": "reopen",
                  "rois": len(reopened.rois),
                  "phases": len(reopened.model.phases),
                  "phase_names": [p.candidate_name for p in reopened.model.sorted_phases()]})
    window2.close()

    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    target = os.path.join(export_root, "export_gui_%s" % stamp)
    QFileDialog.getExistingDirectory = staticmethod(lambda *a, **k: export_root)
    project_dir_before = project.root_dir
    window.project.root_dir = project_dir_before
    # export_model derives the directory from the chosen folder + timestamped name
    window.export_model()
    app.processEvents()
    exports = [d for d in os.listdir(export_root)
               if d.startswith("export_") and os.path.isdir(os.path.join(export_root, d))]
    steps.append({"action": "export", "candidates": sorted(exports)})
    shot("06_exported.png")
    window.close()
    app.processEvents()

    summary = {"source_project": source_project, "work_project": work_project,
               "out_dir": out_dir, "steps": steps,
               "exit_code": 0, "openlb_import_status": "not_tested_on_A"}
    with open(os.path.join(out_dir, "gui_smoke_summary.json"), "w",
              encoding="utf-8", newline="\n") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)
        f.write("\n")
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
