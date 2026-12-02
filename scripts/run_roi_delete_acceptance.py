"""Run the actual ROI-deletion acceptance on an isolated project copy.

Produces before/after audit JSON, exported package evidence, a GUI screenshot
and a same-name ROI resurrection check.  It never writes the source project.
"""
from __future__ import annotations

import json
import os
import sys

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from frreact_workbench.core.project import Project
from frreact_workbench.core.roi import ROI
from frreact_workbench.core.roi_lifecycle import (audit_hydraulic_residuals,
                                                delete_rois)
from frreact_workbench.core.structure_export import export_structure_package


def main() -> int:
    project_path = os.path.abspath(sys.argv[1])
    out_dir = os.path.abspath(sys.argv[2])
    os.makedirs(out_dir, exist_ok=False)
    project = Project.load(project_path)
    rois_before = [roi.to_dict() for roi in project.rois]
    assert len(rois_before) == 1, "acceptance expects the controlled one-ROI copy"
    roi = project.rois.rois[0]
    roi_id = roi.roi_id
    bbox = roi.bbox_zyx(project.dataset_manifest.shape)
    before = audit_hydraulic_residuals(project)
    export_dir = os.path.join(out_dir, "export_before_delete")
    export = export_structure_package(export_dir, project)
    screenshot_before = os.path.join(out_dir, "gui_before_delete.png")
    try:
        from PySide6.QtWidgets import QApplication
        import frreact_workbench.gui.main_window as mw
        app = QApplication.instance() or QApplication([])
        window = mw.WorkbenchWindow(project)
        window.show()
        app.processEvents()
        window.grab().save(screenshot_before)
        window.close()
    except Exception as exc:  # noqa: BLE001
        screenshot_before = "NOT_VERIFIED: %s" % exc
    result = delete_rois(project, [roi_id], save=True)
    after_delete = audit_hydraulic_residuals(project)
    reopened = Project.load(project_path)
    after_reopen = audit_hydraulic_residuals(reopened)
    roi_files = sorted(os.listdir(reopened.roi_dir))
    screenshot_empty = os.path.join(out_dir, "gui_after_delete_empty.png")
    try:
        from PySide6.QtWidgets import QApplication
        import frreact_workbench.gui.main_window as mw
        app = QApplication.instance() or QApplication([])
        window = mw.WorkbenchWindow(reopened)
        window.show()
        app.processEvents()
        window.grab().save(screenshot_empty)
        window.close()
    except Exception as exc:  # noqa: BLE001
        screenshot_empty = "NOT_VERIFIED: %s" % exc
    # Re-create a new ROI with the same display name; it must have a new ID and
    # must not resurrect the deleted per-voxel hydraulic contribution.
    old = ROI.from_dict(rois_before[0])
    old.roi_id = ""
    old.name = str(old.name)
    reopened.rois.add(old)
    reopened.save()
    new_id = reopened.rois.rois[-1].roi_id
    after_same_name = audit_hydraulic_residuals(reopened)
    screenshot_after = os.path.join(out_dir, "gui_after_same_name_roi.png")
    try:
        from PySide6.QtWidgets import QApplication
        import frreact_workbench.gui.main_window as mw
        app = QApplication.instance() or QApplication([])
        window = mw.WorkbenchWindow(reopened)
        window.show()
        app.processEvents()
        window.grab().save(screenshot_after)
        window.close()
    except Exception as exc:  # noqa: BLE001
        screenshot_after = "NOT_VERIFIED: %s" % exc
    evidence = {
        "project_copy": project_path,
        "source_roi_id": roi_id,
        "old_bbox_zyx_half_open": list(bbox),
        "before": before,
        "delete_result": result,
        "after_delete": after_delete,
        "after_reopen": after_reopen,
        "roi_files_after_delete": roi_files,
        "export_before_delete": export,
        "same_name_roi": {"new_roi_id": new_id,
                          "id_changed": new_id != roi_id,
                          "audit": after_same_name},
        "screenshots": {"before": screenshot_before,
                        "empty_after_delete": screenshot_empty,
                        "after_same_name_roi": screenshot_after},
    }
    with open(os.path.join(out_dir, "acceptance.json"), "w",
              encoding="utf-8") as handle:
        json.dump(evidence, handle, ensure_ascii=False, indent=2, default=str)
        handle.write("\n")
    print(json.dumps({"out": out_dir, "mode": result.get("hydraulic_mode"),
                      "before_nonzero": before["nonzero_voxels"],
                      "after_delete_nonzero": after_delete["nonzero_voxels"],
                      "after_reopen_nonzero": after_reopen["nonzero_voxels"],
                      "new_id": new_id}, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
