"""v1.1.2 End-to-end process script evidence (Practical interface processing function and real control value).

Process: New item (father directory + project name, software automatically build subfolder) loads  ⁇ 3D preview
ROI customize the threshold partition saves and reopens the export structure data package.

Usage:
    .venv\\Scripts\\python.exe scripts\\gui_acceptance_v112.py [--online]
Not-- online Use when Qt offscreen Platform, avoid bullet window interference; all steps are consistent with buttons.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from datetime import datetime

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
_FONTS = os.path.join(os.environ.get("WINDIR", r"C:\Windows"), "Fonts")
if os.path.isdir(_FONTS):
    os.environ.setdefault("QT_QPA_FONTDIR", _FONTS)

from PySide6.QtGui import QFont  # noqa: E402
from PySide6.QtWidgets import QApplication, QFileDialog, QMessageBox  # noqa: E402

from ctpro_workbench import __version__  # noqa: E402
from ctpro_workbench.core import backend as backend_probe  # noqa: E402
from ctpro_workbench.core.project import Project, create_project  # noqa: E402
from ctpro_workbench.gui import main_window as mw  # noqa: E402
from ctpro_workbench.gui.dialogs import NewProjectDialog  # noqa: E402

EXAMPLE = os.path.join(ROOT, "examples", "27C18R_pilot_128_v112")
OUT_DIR = os.path.join(ROOT, "artifacts", "gui_run_v112")
SHOTS = os.path.join(OUT_DIR, "workflow")


def _silence(monkeypatch_target):
    for name in ("information", "warning", "critical"):
        setattr(monkeypatch_target, name, staticmethod(lambda *a, **k: None))


def main(argv=None) -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--online", action="store_true", help="Use a real window system")
    args = parser.parse_args(argv)

    os.makedirs(SHOTS, exist_ok=True)
    app = QApplication.instance() or QApplication([])
    if not args.online:
        app.setFont(QFont("Microsoft YaHei UI", 9))
    _silence(QMessageBox)

    steps = []
    started = time.time()

    def shot(window, name):
        path = os.path.join(SHOTS, name + ".png")
        window.grab().save(path)
        return path

    # 1) New items: Only parent directories selected and names entered, software created subfolders
    manifest = Project.load(EXAMPLE).dataset_manifest
    parent = os.path.join(OUT_DIR, "projects")
    os.makedirs(parent, exist_ok=True)
    name = "accept_%s" % datetime.now().strftime("%Y%m%d_%H%M%S")
    dialog = NewProjectDialog()
    dialog.name_edit.setText(name)
    dialog.parent_edit.setText(parent)
    dialog.raw_edit.setText(manifest.path)
    dialog.shape_edit.setText(" ".join(str(v) for v in manifest.shape_zyx))
    dialog.dtype_combo.setCurrentText(manifest.dtype)
    dialog.spacing_spin.setValue(manifest.spacing_m_xyz[0] * 1000.0)
    dialog.spacing_unit.setCurrentText("mm")
    dialog.evidence_combo.setCurrentText(manifest.spacing_evidence)
    dlg_name, dlg_manifest, dlg_parent, target = dialog.build()
    dialog.close()
    assert os.path.basename(target) == dlg_name and not os.path.exists(target)
    project = create_project(target, dlg_name, dlg_manifest)
    project.save()
    steps.append({"step": "1_new_project", "parent": dlg_parent, "name": dlg_name,
                  "target": target, "auto_created": True,
                  "project_json": os.path.isfile(os.path.join(target, "project.json"))})

    window = mw.WorkbenchWindow(project)
    window.resize(1500, 950)
    window.show()
    app.processEvents()
    steps[-1]["screenshot"] = shot(window, "01_new_project")
    steps[-1]["backend"] = window.backend_status.ui_text()

    # 2) Open 3D preview after loading (threeD pages are available on start-up)
    window.show_3d_preview()
    app.processEvents()
    steps.append({"step": "2_three_d_before_roi", "current_tab": window.tabs.tabText(
        window.tabs.currentIndex()), "status": window.preview_status.text()})
    steps[-1]["screenshot"] = shot(window, "02_preview_before_roi")

    # 3) ROI Cut (a 128 ⁇ 3 window consistent with the example)
    window.z_start_spin.setValue(936)
    window.z_end_spin.setValue(1064)
    window.on_roi_drawn({"shape_kind": "rectangle",
                         "params": {"x0": 428, "y0": 1015, "x1": 556, "y1": 1143}})
    app.processEvents()
    roi = window.project.rois[0]
    steps.append({"step": "3_roi_crop", "roi": roi.to_dict(),
                  "voxels": int(roi.voxel_count(window.volume.shape))})
    steps[-1]["screenshot"] = shot(window, "03_roi_crop")

    # 4) Threshold recommendations and structural partitions
    window.classes_spin.setValue(3)
    window.run_recommendation()
    app.processEvents()
    suggestion = window.last_recommendation
    window.apply_boundaries()
    app.processEvents()
    steps.append({
        "step": "4_partition", "thresholds": [round(t, 2) for t in
                                              suggestion["suggested_thresholds"]],
        "phases": [{"id": p.phase_id, "gray": [p.gray_min, p.gray_max],
                    "flow": window.project.model.default_flow_for(p)}
                   for p in window.project.model.phases]})
    steps[-1]["screenshot"] = shot(window, "04_partition")

    # 5) 3D preview (post-partition)
    window.show_3d_preview()
    app.processEvents()
    labels = window.preview3d.labels
    steps.append({"step": "5_three_d_after_partition",
                  "labels_shape": None if labels is None else list(labels.shape),
                  "status": window.preview_status.text()})
    steps[-1]["screenshot"] = shot(window, "05_preview_after_partition")

    # 6) Save and reopen
    window.save_project()
    saved = Project.load(target)
    window.close()
    reopened = mw.WorkbenchWindow(saved)
    reopened.resize(1500, 950)
    reopened.show()
    app.processEvents()
    steps.append({"step": "6_save_and_reopen",
                  "roi_count": len(saved.rois),
                  "phase_count": len(saved.model.phases),
                  "flow_regions": len(saved.flow.regions),
                  "title": reopened.windowTitle()})
    steps[-1]["screenshot"] = shot(reopened, "06_reopened")

    # 7) Export structure package (A master delivery, phi/K not required)
    exports = os.path.join(OUT_DIR, "exports")
    os.makedirs(exports, exist_ok=True)
    QFileDialog.getExistingDirectory = staticmethod(lambda *a, **k: exports)
    reopened.export_structure()
    app.processEvents()
    out_dir = os.path.dirname(reopened.last_structure_export["out_dir"])
    structure_dir = reopened.last_structure_export["out_dir"]
    verification = json.load(open(os.path.join(structure_dir, "verification.json"),
                                  encoding="utf-8"))
    steps.append({"step": "7_export_structure", "out_dir": structure_dir,
                  "verification_ok": verification["all_ok"],
                  "pore_candidate_voxels": reopened.last_structure_export["counts"][
                      "pore_candidate_voxels"],
                  "flow_parameters_included": reopened.last_structure_export.get(
                      "flow_parameters_included", False)})
    steps[-1]["screenshot"] = shot(reopened, "07_exported")
    reopened.close()

    summary = {
        "app_version": __version__,
        "mode": "online" if args.online else "offscreen",
        "backend": backend_probe.current().to_dict(),
        "example_project": EXAMPLE,
        "project_root": target,
        "export_parent": out_dir,
        "elapsed_s": round(time.time() - started, 2),
        "steps": steps,
        "ok": all(s.get("verification_ok", True) for s in steps),
    }
    os.makedirs(OUT_DIR, exist_ok=True)
    path = os.path.join(OUT_DIR, "gui_acceptance_v112_summary.json")
    with open(path, "w", encoding="utf-8", newline="\n") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)
        f.write("\n")
    print(json.dumps({"summary": path, "ok": summary["ok"],
                      "steps": [s["step"] for s in steps]}, ensure_ascii=False))
    return 0 if summary["ok"] else 1


if __name__ == "__main__":
    sys.exit(main())
