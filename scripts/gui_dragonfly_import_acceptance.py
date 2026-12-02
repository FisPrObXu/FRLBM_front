"""Headless real-window acceptance of the Dragonfly import dialog.

Selects the real 500x2300x2300 Channel through the same dialog a user uses,
creates a bounded 256^3 project, and verifies the on-disk manifest/RAW.
"""
from __future__ import annotations

import json
import os
import sys
import time

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), os.pardir))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from PySide6.QtWidgets import QApplication  # noqa: E402

from frreact_workbench.core.project import Project  # noqa: E402
from frreact_workbench.gui import main_window as mw  # noqa: E402
from frreact_workbench.gui.dialogs import DragonflyImportDialog  # noqa: E402


def main() -> int:
    app = QApplication.instance() or QApplication([])
    window = mw.WorkbenchWindow()
    dialog = DragonflyImportDialog(window)
    dialog.refresh_channels()
    target_guid = "33B5D02AA14A4BFFAE67715CB922D82ECxvChannel"
    row = -1
    for r in range(dialog.table.rowCount()):
        if dialog.table.item(r, 1).text() == target_guid:
            row = r
            break
    summary = {"target_guid": target_guid, "row": row,
               "channel_rows": dialog.table.rowCount()}
    if row < 0:
        summary["ok"] = False
        summary["error"] = "Target Channel is not in the list"
    else:
        dialog.table.selectRow(row)
        stamp = time.strftime("%Y%m%d_%H%M%S")
        parent = os.path.join(ROOT, "artifacts", "gui_run_v113", "dragonfly_gui")
        os.makedirs(parent, exist_ok=True)
        dialog.name_edit.setText("dragonfly_gui_500_%s" % stamp)
        dialog.parent_edit.setText(parent)
        dialog.size_spin.setValue(256)
        dialog._update_bbox()
        spec = dialog.build()
        summary.update({"spec": spec, "import_ok": window.import_dragonfly_spec(spec)})
        project = Project.load(spec["target"])
        volume = project.volume()
        summary.update({
            "project": spec["target"],
            "manifest_shape_zyx": list(volume.shape),
            "manifest_dtype": str(volume.dtype),
            "manifest_spacing_m_xyz": list(project.dataset_manifest.spacing_m_xyz),
            "source_guid": project.dataset_manifest.source_guid,
            "source_title": project.dataset_manifest.source_title,
            "source_shape_zyx": list(project.dataset_manifest.source_shape_zyx or []),
            "source_bbox": list(project.dataset_manifest.source_bbox_zyx_half_open or []),
            "raw_bytes": os.path.getsize(project.dataset_manifest.path),
            "ok": bool(summary["import_ok"] and volume.shape == (256, 256, 256)
                       and project.dataset_manifest.source_guid == target_guid),
        })
    window.close()
    os.makedirs(os.path.join(ROOT, "results"), exist_ok=True)
    path = os.path.join(ROOT, "results", "gui_dragonfly_import_%s.json"
                        % time.strftime("%Y%m%d_%H%M%S"))
    with open(path, "x", encoding="utf-8", newline="\n") as handle:
        json.dump(summary, handle, ensure_ascii=False, indent=2)
        handle.write("\n")
    print(json.dumps({"report": path, "ok": summary.get("ok"),
                      "project": summary.get("project"),
                      "error": summary.get("error")}, ensure_ascii=False, indent=2))
    return 0 if summary.get("ok") else 1


if __name__ == "__main__":
    raise SystemExit(main())
