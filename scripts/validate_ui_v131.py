"""Validate the v1.3.1 UI cleanup on a real project.

Checks:
1. duplicate flow-label UI is gone;
2. hydraulic overlay is off by default and only appears when enabled;
3. 3-D mode list has no duplicate ’ `Flowing label ’ mode ;
4. saves off/on screenshots for visual review.

The project is opened read-only; no project or hydraulic file is written.
"""
from __future__ import annotations

import argparse
import json
import os
import sys

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)

import numpy as np
from PySide6.QtWidgets import QApplication, QPushButton

from frreact_workbench.core.project import Project
from frreact_workbench.gui import main_window as mw


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("project")
    parser.add_argument("--out", required=True)
    args = parser.parse_args()

    project = Project.load(args.project)
    app = QApplication.instance() or QApplication([])
    window = mw.WorkbenchWindow(project)
    window.resize(1600, 920)
    window.show()
    app.processEvents()
    try:
        assert not hasattr(window, "show_flow")
        assert not hasattr(window, "btn_phase_flow")
        texts = [button.text() for button in window.findChildren(QPushButton)]
        assert not any("Set Mobile Model" in text or "Flow Value" in text
                       for text in texts)
        modes = [window.preview_mode_combo.itemText(i)
                 for i in range(window.preview_mode_combo.count())]
        assert "Hydraulic Domains" in modes
        assert "Mobile Tabs" not in modes
        assert window.show_hydraulic.isChecked() is False

        window.select_entire_hydraulic_class()
        app.processEvents()
        assert window.hyd_selection is not None
        assert window.show_hydraulic.isChecked() is True
        selection = window.hyd_selection
        z0 = int(window.hyd_selection_bbox[0])
        z_local = int(np.argmax(selection.reshape(selection.shape[0], -1).sum(axis=1)))
        window.sliders["z"].setValue(z0 + z_local)
        os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
        off_path = args.out + "_hyd_off.png"
        on_path = args.out + "_hyd_on.png"

        window.show_hydraulic.setChecked(False)
        app.processEvents()
        off_overlays = window.views["z"]._overlays
        off_colors = [color.name() for _mask, color, _alpha in off_overlays]
        assert "#f7dc6f" not in off_colors, "No more yellow previews of hydro-constituents should be shown after closing"
        off_count = len(off_overlays)
        assert window.grab().save(off_path)

        window.show_hydraulic.setChecked(True)
        app.processEvents()
        on_overlays = window.views["z"]._overlays
        on_colors = [color.name() for _mask, color, _alpha in on_overlays]
        assert "#f7dc6f" in on_colors, "The yellow preview of the hydro-constituent should be shown when it’s open"
        on_count = len(on_overlays)
        assert on_count > off_count
        assert window.grab().save(on_path)

        window.show_hydraulic.setChecked(False)
        app.processEvents()
        after_count = len(window.views["z"]._overlays)
        assert after_count == off_count

        result = {
            "status": "ok",
            "project": os.path.abspath(args.project),
            "z_slice": int(z0) + z_local,
            "overlays_off": off_count,
            "overlays_on": on_count,
            "overlays_after_off": after_count,
            "selection_color_hidden_when_off": True,
            "screenshot_off": os.path.abspath(off_path),
            "screenshot_on": os.path.abspath(on_path),
            "flow_ui_absent": True,
            "hydraulic_default_off": True,
        }
        print(json.dumps(result, ensure_ascii=False, indent=2))
        return 0
    finally:
        window.close()
        app.processEvents()


if __name__ == "__main__":
    sys.exit(main())
