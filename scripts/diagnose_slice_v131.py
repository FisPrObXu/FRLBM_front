"""Measure 2-D slice refresh cost with hydraulic overlay off/on."""
from __future__ import annotations

import json
import os
import sys
import time

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)

from PySide6.QtWidgets import QApplication

from frreact_workbench.core.project import Project
from frreact_workbench.gui import main_window as mw


def measure(window, app, axis: str, count: int = 6) -> dict:
    samples = []
    max_index = window.sliders[axis].maximum()
    for i in range(count):
        window.sliders[axis].setValue((i * 17) % (max_index + 1))
        start = time.perf_counter()
        window.refresh_view(axis)
        app.processEvents()
        samples.append(time.perf_counter() - start)
    return {
        "samples_s": samples,
        "mean_s": sum(samples) / len(samples),
        "max_s": max(samples),
        "overlays": len(window.views[axis]._overlays),
    }


def main() -> int:
    project = Project.load(sys.argv[1])
    app = QApplication.instance() or QApplication([])
    window = mw.WorkbenchWindow(project)
    window.resize(1400, 900)
    window.show()
    app.processEvents()
    try:
        window.select_entire_hydraulic_class()
        app.processEvents()
        off = None
        on = None
        window.show_hydraulic.setChecked(False)
        window.refresh_views()
        app.processEvents()
        off = measure(window, app, "z")
        window.show_hydraulic.setChecked(True)
        app.processEvents()
        on = measure(window, app, "z")
        window.show_hydraulic.setChecked(False)
        app.processEvents()
        off_again = measure(window, app, "z")
        print(json.dumps({"off": off, "on": on, "off_again": off_again},
                         ensure_ascii=False, indent=2))
        return 0
    finally:
        window.close()
        app.processEvents()


if __name__ == "__main__":
    sys.exit(main())
