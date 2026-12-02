"""Open the real Dragonfly import dialog, select target and prove OK is enabled."""
from __future__ import annotations

import json
import os
import sys

os.environ.setdefault("QT_QPA_PLATFORM", "windows")
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from PySide6.QtWidgets import QApplication, QDialogButtonBox

from frreact_workbench.gui.dialogs import DragonflyImportDialog


def main() -> int:
    out = os.path.abspath(sys.argv[1])
    app = QApplication.instance() or QApplication([])
    dialog = DragonflyImportDialog()
    dialog.parent_edit.setText(os.path.join(ROOT, "projects"))
    dialog.name_edit.setText("imported_volume_gui_preflight")
    dialog.mode.setCurrentText("Whole Channel")
    dialog.refresh_channels()
    target_row = None
    for row in range(dialog.table.rowCount()):
        if dialog.table.item(row, 0).text() == "FdkRecon-ushort-500x1800x2300":
            target_row = row
            break
    if target_row is None:
        raise SystemExit("target channel not found")
    dialog.table.selectRow(target_row)
    dialog._on_select()
    dialog._update_bbox()
    enabled = dialog.buttons.button(QDialogButtonBox.Ok).isEnabled()
    spec = dialog.build() if enabled else None
    dialog.show()
    app.processEvents()
    os.makedirs(os.path.dirname(out), exist_ok=True)
    dialog.grab().save(out)
    result = {
        "ok_enabled": bool(enabled),
        "preflight_text": dialog.preflight.text(),
        "target_text": dialog.target_label.text(),
        "t_size": spec.get("t_size") if spec else None,
        "time_index": spec.get("time_index") if spec else None,
        "chunk_voxels": spec.get("chunk_voxels") if spec else None,
        "screenshot": out,
    }
    print(json.dumps(result, ensure_ascii=False, indent=2))
    dialog.close()
    return 0 if enabled else 1


if __name__ == "__main__":
    raise SystemExit(main())
