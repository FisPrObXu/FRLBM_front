"""Launch the FRReact workbench GUI: ``python -m frreact_workbench [--project DIR]``."""

from __future__ import annotations

import argparse
import sys


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(prog="frreact_workbench", description="FRReact desktop application")
    parser.add_argument("--project", help="Project Directory (with project. json)")
    parser.add_argument("--screenshot", help="Save window screenshot and exit after startup (self-check)")
    parser.add_argument("--tab", choices=["first", "preview", "native"], default=None,
                        help="Switch to the specified tab page after startup (preview = 3D preview, native = Dragonfly original)")
    parser.add_argument("--screenshot-delay", type=int, default=1500,
                        help="milliseconds to wait before intercepting")
    args = parser.parse_args(argv)

    from PySide6.QtCore import QTimer
    from PySide6.QtWidgets import QApplication

    from .core.project import Project
    from .gui.main_window import WorkbenchWindow

    app = QApplication.instance() or QApplication(sys.argv[:1])
    project = Project.load(args.project) if args.project else None
    window = WorkbenchWindow(project)
    window.show()
    if args.tab == "preview":
        window.show_3d_preview()
    elif args.tab == "native":
        window.right_tabs.setCurrentIndex(2)
    elif args.tab == "first":
        window.tabs.setCurrentIndex(0)
    if args.screenshot:
        def capture():
            window.grab().save(args.screenshot)
            app.quit()
        QTimer.singleShot(args.screenshot_delay, capture)
    return app.exec()


if __name__ == "__main__":
    sys.exit(main())
