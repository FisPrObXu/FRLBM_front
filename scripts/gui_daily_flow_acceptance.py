"""Daily-flow acceptance in a real window: create -> load -> 3-D -> ROI -> zones ->
save -> export+package. Reopen is done separately through run_workbench.cmd.

Run from a desktop session (not offscreen):

    .venv\\Scripts\\python.exe scripts\\gui_daily_flow_acceptance.py
"""
from __future__ import annotations

import json
import os
import sys
import time
from datetime import datetime

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

if os.environ.get("QT_QPA_PLATFORM", "") in ("offscreen", "minimal"):
    raise SystemExit("Please run at a terminal with a desktop session: cannot use the offscreen platform")

from PySide6.QtWidgets import QApplication, QFileDialog, QMessageBox  # noqa: E402

from ctpro_workbench import __version__  # noqa: E402
from ctpro_workbench.core.project import Project, create_project  # noqa: E402
from ctpro_workbench.gui import main_window as mw  # noqa: E402
from ctpro_workbench.gui.dialogs import NewProjectDialog  # noqa: E402

EXAMPLE = os.path.join(ROOT, "examples", "27C18R_pilot_128_v112")
OUT = os.path.join(ROOT, "artifacts", "gui_run_v113", "daily")
SHOTS = os.path.join(OUT, "shots")


def log(msg):
    print("[daily] %s" % msg, flush=True)


def wait(app, ms=800):
    deadline = time.time() + ms / 1000.0
    while time.time() < deadline:
        app.processEvents()
        time.sleep(0.02)


def main() -> int:
    os.makedirs(SHOTS, exist_ok=True)
    app = QApplication.instance() or QApplication([])
    for name in ("information", "warning", "critical"):
        setattr(mw.QMessageBox, name, staticmethod(lambda *a, **k: None))
    setattr(QMessageBox, "information", staticmethod(lambda *a, **k: None))

    manifest = Project.load(EXAMPLE).dataset_manifest
    parent = os.path.join(OUT, "projects")
    os.makedirs(parent, exist_ok=True)
    name = "daily_%s" % datetime.now().strftime("%Y%m%d_%H%M%S")

    # 1) same code path as the "New project." dialog : parent + name only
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
    project = create_project(target, dlg_name, dlg_manifest)
    project.save()
    log("project created: %s" % target)

    window = mw.WorkbenchWindow(project)
    window.resize(1500, 950)
    window.show()
    wait(app, 1500)
    window.show_3d_preview()
    window.preview_mode_combo.setCurrentText("Greyscale")
    window.refresh_3d(force=True)
    wait(app, 1500)
    window.grab().save(os.path.join(SHOTS, "01_gray_3d.png"))
    log("gray 3D rendered; backend=%s" % window.backend_status.ui_text())

    # 2) XY rectangle + Z half-open selection
    window.z_start_spin.setValue(936)
    window.z_end_spin.setValue(1000)
    window.on_roi_drawn({"shape_kind": "rectangle",
                         "params": {"x0": 428, "y0": 1015, "x1": 492, "y1": 1079}})
    wait(app, 500)
    roi = project.rois.rois[0]
    log("ROI added: %s z=[%d,%d)" % (roi.name, roi.z_start, roi.z_end))

    # 3) thresholds -> zones
    window.classes_spin.setValue(3)
    window.run_recommendation()
    wait(app, 300)
    window.apply_boundaries()
    window.preview_mode_combo.setCurrentText("Structure partitions")
    window.refresh_3d(force=True)
    wait(app, 1200)
    window.grab().save(os.path.join(SHOTS, "02_zones_3d.png"))
    log("zones applied: %d phases" % len(project.model.phases))

    # 4) save + export and package (new one-click button handler)
    window.save_project()
    exports = os.path.join(OUT, "exports")
    os.makedirs(exports, exist_ok=True)
    QFileDialog.getExistingDirectory = staticmethod(lambda *a, **k: exports)
    window.export_structure_and_package()
    wait(app, 800)
    window.grab().save(os.path.join(SHOTS, "03_exported.png"))
    handoff = getattr(window, "last_handoff", None)
    if handoff is None:
        raise SystemExit("Export and package not produced last_handoff")
    log("packaged: %s" % handoff["zip_path"])

    summary = {
        "app_version": __version__,
        "platform": QApplication.platformName(),
        "project_root": target,
        "roi": roi.to_dict(),
        "phases": [p.to_dict() for p in project.model.phases],
        "structure_export": window.last_structure_export["out_dir"],
        "structure_verification_ok": window.last_structure_export["verification"]["all_ok"],
        "handoff": {k: handoff[k] for k in
                    ("zip_path", "zip_bytes", "zip_sha256", "sidecar_path",
                     "run_dir", "field_manifest_md", "transfer_performed")},
        "screenshots": sorted(os.listdir(SHOTS)),
    }
    path = os.path.join(OUT, "daily_flow_summary.json")
    with open(path, "w", encoding="utf-8", newline="\n") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)
        f.write("\n")
    window.close()
    print(json.dumps({"summary": path, "project": target,
                      "zip": handoff["zip_path"]}, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    sys.exit(main())
