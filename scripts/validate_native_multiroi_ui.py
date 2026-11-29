"""Validate MultiROI label -> project 3-D ROI through the real FRLBM GUI.

This is an explicit validation harness, not a product entry point.  It uses a
copy of the accepted 60R project so the original acceptance evidence is not
modified.  The Dragonfly MultiROI must already exist in the live bridge session.
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
import sys
from datetime import datetime

PACKAGE_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if PACKAGE_ROOT not in sys.path:
    sys.path.insert(0, PACKAGE_ROOT)

from PySide6.QtWidgets import QApplication, QInputDialog, QMessageBox

from ctpro_workbench.core import backend as backend_probe
from ctpro_workbench.core.project import Project
from ctpro_workbench.gui.main_window import WorkbenchWindow

SOURCE_PROJECT = os.path.join(PACKAGE_ROOT, "projects", "60R_native_20261126_234828")
MULTI_GUID = "91E0B550530940A2B1B98327DAEDD7F7CxvLabeledMultiROI"
OUT_ROOT = os.path.join(PACKAGE_ROOT, "artifacts", "frlbm_native")


def _dialog(*args, **_kwargs):
    text = args[2] if len(args) > 2 else args
    print("DIALOG:", text)
    return QMessageBox.Ok


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--source-project", default=SOURCE_PROJECT)
    parser.add_argument("--multi-guid", default=MULTI_GUID)
    parser.add_argument("--out-root", default=OUT_ROOT)
    args = parser.parse_args()
    QMessageBox.information = staticmethod(_dialog)
    QMessageBox.warning = staticmethod(_dialog)
    QMessageBox.critical = staticmethod(_dialog)

    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    dst = os.path.join(args.out_root, "multiroi_ui_project_" + stamp)
    shutil.copytree(
        args.source_project, dst,
        ignore=shutil.ignore_patterns("structure_export_native_*"))
    client = backend_probe.active_bridge_client(timeout=10.0)
    client.request("select_object", {"guid": args.multi_guid}, timeout=15)
    project = Project.load(dst)
    app = QApplication.instance() or QApplication(sys.argv[:1])
    window = WorkbenchWindow(project)
    window.show()
    window.right_tabs.setCurrentIndex(2)
    app.processEvents()
    window.read_native_selection()
    app.processEvents()
    combo = window.native_multiroi_label_combo
    print("LABEL_COUNT:", combo.count())
    if combo.count() <= 0:
        print("NO_MULTIROI_LABELS")
        return 2
    combo.setCurrentIndex(0)
    before = len(project.rois)
    window.import_native_multiroi_label()
    app.processEvents()
    after = len(project.rois)
    roi = project.rois[-1] if after > before else None
    record = combo.currentData() or {}
    phase_name = "native_multiroi_label_%s" % record.get("label")
    QInputDialog.getText = staticmethod(
        lambda *args, **kwargs: (phase_name, True))
    phases_before = len(project.model.phases)
    window.apply_native_result_as_phase()
    app.processEvents()
    phases_after = len(project.model.phases)
    phase = next((item for item in project.model.phases
                  if item.spatial_only and roi and
                  roi.roi_id in (item.spatial_roi_ids or [])), None)
    result = {
        "schema": "frlbm.native_multiroi_ui/1",
        "created_at": datetime.now().astimezone().isoformat(),
        "source_project": args.source_project,
        "validation_project": dst,
        "multi_roi_guid": args.multi_guid,
        "label_count": combo.count(),
        "selected_label": record.get("label"),
        "selected_label_voxels": record.get("voxel_count"),
        "rois_before": before,
        "rois_after": after,
        "new_roi_id": roi.roi_id if roi else None,
        "new_roi_shape_kind": roi.shape_kind if roi else None,
        "new_roi_voxel_count": (roi.voxel_count(project.volume().shape)
                                if roi else None),
        "new_roi_runs": len(roi.params.get("runs") or []) if roi else None,
        "phases_before": phases_before,
        "phases_after": phases_after,
        "phase_id": phase.phase_id if phase else None,
        "phase_name": phase.candidate_name if phase else None,
        "phase_spatial_roi_ids": phase.spatial_roi_ids if phase else None,
        "phase_voxel_count": phase.voxel_count if phase else None,
        "ok": bool(roi and roi.shape_kind == "custom"
                   and roi.voxel_count(project.volume().shape)
                   == int(record.get("voxel_count") or -1)
                   and phase is not None
                   and roi.roi_id in (phase.spatial_roi_ids or [])),
    }
    out_json = os.path.join(args.out_root,
                            "multiroi_ui_validation_" + stamp + ".json")
    with open(out_json, "x", encoding="utf-8", newline="\n") as handle:
        json.dump(result, handle, ensure_ascii=False, indent=2)
        handle.write("\n")
    shot = os.path.join(args.out_root, "frlbm_v150_multiroi_import.png")
    window.grab().save(shot)
    shot_phase = os.path.join(args.out_root, "frlbm_v150_multiroi_phase.png")
    window.grab().save(shot_phase)
    print(json.dumps(result, ensure_ascii=False, indent=2))
    window.close()
    app.quit()
    return 0 if result["ok"] else 3


if __name__ == "__main__":
    raise SystemExit(main())
