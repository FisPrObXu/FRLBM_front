"""CTPro plugin main form: Shows only start/stop and exchange directories, and not split."""

from __future__ import annotations

import json
import os

from PyQt6.QtCore import QTimer
from PyQt6.QtWidgets import (QHBoxLayout, QLabel, QPushButton, QTextEdit,
                             QVBoxLayout)
from OrsLibraries.workingcontext import WorkingContext
from ORSServiceClass.windowclasses.orsabstractwindow import OrsAbstractWindow


class MainFormCTProBridge(OrsAbstractWindow):
    def __init__(self, implementation, parent=None):
        super().__init__(implementation, parent)
        self.plugin = implementation
        WorkingContext.registerOrsWidget("CTProBridge", implementation,
                                         "MainForm", self)
        layout = QVBoxLayout(self)
        self.status = QLabel("Bridge’s not working.")
        self.detail = QLabel("")
        self.detail.setWordWrap(True)
        self.log = QTextEdit()
        self.log.setReadOnly(True)
        buttons = QHBoxLayout()
        self.start_btn = QPushButton("Start the bridge.")
        self.stop_btn = QPushButton("Stop the bridge!")
        self.refresh_btn = QPushButton("Refresh Status")
        for button in (self.start_btn, self.stop_btn, self.refresh_btn):
            buttons.addWidget(button)
        buttons.addStretch(1)
        layout.addWidget(self.status)
        layout.addWidget(self.detail)
        layout.addLayout(buttons)
        layout.addWidget(self.log, 1)
        self.start_btn.clicked.connect(self._start)
        self.stop_btn.clicked.connect(self._stop)
        self.refresh_btn.clicked.connect(self.refresh)
        self._timer = QTimer(self)
        self._timer.setInterval(1000)
        self._timer.timeout.connect(self.refresh)
        self._timer.start()
        self.refresh()

    def _start(self):
        self.plugin.startBridge()
        self.refresh()

    def _stop(self):
        self.plugin.stopBridge()
        self.refresh()

    def refresh(self):
        text, detail = self.plugin.status_text()
        self.status.setText(text)
        self.detail.setText(detail)
        self.start_btn.setEnabled(self.plugin.host is None)
        self.stop_btn.setEnabled(self.plugin.host is not None)
        lines = list(getattr(self.plugin, "_log", []))
        heartbeat = os.path.join(self.plugin.exchange_dir or "", "host",
                                 "heartbeat.json")
        if os.path.isfile(heartbeat):
            try:
                with open(heartbeat, "r", encoding="utf-8") as handle:
                    beat = json.load(handle)
                lines.append("Heart beat: pid = %s state ZXZ %s"
                             % (beat.get("pid"),
                                beat.get("state") or "heartbeat"))
            except Exception as exc:  # noqa: BLE001
                lines.append("Heart beat reading failed: %s" % exc)
        capability = os.path.join(self.plugin.exchange_dir or "", "host",
                                  "capabilities.json")
        if os.path.isfile(capability):
            try:
                with open(capability, "r", encoding="utf-8") as handle:
                    cap = json.load(handle)
                object_access = cap.get("object_access_ok")
                if object_access is None:
                    object_access = "Not validated (in %1 CTPro Dot retest backend reading Channel ）"
                roi_created = cap.get("roi_created")
                if roi_created is None:
                    roi_created = "Uncreated"
                lines.append("Capacity: ui_context_ok = %s object_access_ok = %s roi_created = %s"
                             % (cap.get("ui_context_ok"), object_access,
                                roi_created))
            except Exception as exc:  # noqa: BLE001
                lines.append("Capability to read failed: %s" % exc)
        self.log.setPlainText("\n".join(lines))
