"""Real-window workflow acceptance on the imported Dragonfly project.

Load -> 3-D gray -> Z clip -> XY ROI (imported mask) -> histogram zones -> save ->
reopen -> export structure + ZIP. The source RAW is read-only; no whole-volume copy.
"""
from __future__ import annotations

import json
import os
import shutil
import sys
import time
from datetime import datetime

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DEMO1 = os.path.dirname(ROOT)
sys.path.insert(0, ROOT)
if os.environ.get("QT_QPA_PLATFORM", "") in ("offscreen", "minimal"):
    raise SystemExit("Please run a session on the desktop; cannot use the offscreen platform")

from PySide6.QtWidgets import QApplication, QFileDialog  # noqa: E402

from ctpro_workbench import __version__  # noqa: E402
from ctpro_workbench.core.project import Project  # noqa: E402
from ctpro_workbench.gui import main_window as mw  # noqa: E402

SOURCE_PROJECT = os.path.join(DEMO1, "artifacts", "gui_run_v113", "dragonfly_roi",
                              "dragonfly_roi_roundtrip")
OUT = os.path.join(DEMO1, "artifacts", "gui_run_v113", "dragonfly_workflow")
SHOTS = os.path.join(OUT, "shots")


def wait(app, ms=900):
    deadline = time.time() + ms / 1000.0
    while time.time() < deadline:
        app.processEvents()
        time.sleep(0.02)


def main() -> int:
    os.makedirs(SHOTS, exist_ok=True)
    app = QApplication.instance() or QApplication([])
    for name in ("information", "warning", "critical"):
        setattr(mw.QMessageBox, name, staticmethod(lambda *a, **k: None))
    source = Project.load(SOURCE_PROJECT)
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    target = os.path.join(OUT, "workflow_%s" % stamp)
    shutil.copytree(SOURCE_PROJECT, target)
    project = Project.load(target)
    project.dataset_manifest.path = os.path.join(target, "dataset", "source_dragonfly.raw")
    project.save()
    raw_before = project.dataset_manifest.sha256
    window = mw.WorkbenchWindow(project)
    window.resize(1500, 950)
    window.show()
    wait(app, 1500)
    window.show_3d_preview()
    window.preview_mode_combo.setCurrentText("Greyscale")
    window.refresh_3d(force=True)
    wait(app, 1500)
    window.grab().save(os.path.join(SHOTS, "01_gray_3d.png"))

    window.preview_clip_axis.setCurrentText("Z (Standpoint)")
    window.preview_clip_lo.setValue(0.25)
    window.preview_clip_hi.setValue(0.75)
    window.apply_clip_3d()
    wait(app, 1000)
    clipped_shape = window.view3d_model.displayed_shape()
    window.grab().save(os.path.join(SHOTS, "02_z_clip.png"))
    window.reset_clip_3d()
    wait(app, 600)

    window.classes_spin.setValue(3)
    window.run_recommendation()
    wait(app, 500)
    window.apply_boundaries()
    window.preview_mode_combo.setCurrentText("Structure partitions")
    window.refresh_3d(force=True)
    wait(app, 1500)
    window.grab().save(os.path.join(SHOTS, "03_zones_3d.png"))

    window.save_project()
    window.close()
    wait(app, 300)
    reopened = Project.load(target)
    reopened.volume()
    window = mw.WorkbenchWindow(reopened)
    window.resize(1500, 950)
    window.show()
    wait(app, 1200)
    window.show_3d_preview()
    window.refresh_3d(force=True)
    wait(app, 1200)
    window.grab().save(os.path.join(SHOTS, "04_reopened.png"))

    exports = os.path.join(OUT, "exports")
    os.makedirs(exports, exist_ok=True)
    QFileDialog.getExistingDirectory = staticmethod(lambda *a, **k: exports)
    window.export_structure_and_package()
    wait(app, 1000)
    window.grab().save(os.path.join(SHOTS, "05_exported.png"))
    handoff = getattr(window, "last_handoff", None)
    if handoff is None:
        raise SystemExit("Export and package not produced last_handoff")
    summary = {
        "app_version": __version__, "platform": QApplication.platformName(),
        "source_project": SOURCE_PROJECT, "project": target,
        "source_guid": project.dataset_manifest.source_guid,
        "source_shape_zyx": list(project.dataset_manifest.source_shape_zyx or []),
        "source_bbox_zyx_half_open": list(project.dataset_manifest.source_bbox_zyx_half_open or []),
        "raw_sha256_before": raw_before,
        "raw_sha256_after": reopened.dataset_manifest.sha256,
        "roi": [{"name": r.name, "kind": r.shape_kind, "z":[r.z_start, r.z_end],
                 "voxels": r.voxel_count(reopened.volume().shape)}
                for r in reopened.rois],
        "phases": [p.to_dict() for p in reopened.model.phases],
        "clipped_shape_zyx": list(clipped_shape),
        "structure_export": window.last_structure_export.get("out_dir"),
        "structure_verification_ok": window.last_structure_export.get("verification", {}).get("all_ok"),
        "handoff": {k: handoff.get(k) for k in
                    ("zip_path", "zip_bytes", "zip_sha256", "sidecar_path",
                     "run_dir", "field_manifest_md", "transfer_performed")},
        "screenshots": sorted(os.listdir(SHOTS)),
    }
    path = os.path.join(OUT, "workflow_summary_%s.json" % stamp)
    with open(path, "w", encoding="utf-8", newline="\n") as handle:
        json.dump(summary, handle, ensure_ascii=False, indent=2)
        handle.write("\n")
    window.close()
    print(json.dumps({"summary": path, "project": target,
                      "zip": handoff.get("zip_path")}, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
