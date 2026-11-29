"""Dragonfly application plugin for the FRLBM native bridge.

The bridge host implementation stays in
``ctpro_workbench/dragonfly/ctpro_dragonfly_bridge.py``.  This file only
provides the Dragonfly plugin lifecycle and English UI labels.  The historical
folder/class name ``CTProBridge`` caused Dragonfly to render the tab title as
``????`` on some Windows configurations, so the user-facing plugin name is now
English and stable.
"""

from __future__ import annotations

import importlib.util
import json
import os
import secrets
import time
import traceback
import uuid

from PyQt6.QtCore import QTimer
from ORSServiceClass.OrsPlugin.orsPlugin import OrsPlugin
from ORSServiceClass.OrsPlugin.uidescriptor import UIDescriptor
from ORSServiceClass.decorators.infrastructure import menuItem
from ORSServiceClass.actionAndMenu.menu import Menu

_PLUGIN_DIR = os.path.dirname(os.path.abspath(__file__))
_INSTALL_INFO = os.path.join(_PLUGIN_DIR, "install_info.json")


def _bridge_script_path():
    if os.path.isfile(_INSTALL_INFO):
        with open(_INSTALL_INFO, encoding="utf-8-sig") as handle:
            return json.load(handle)["bridge_script"]
    return os.path.abspath(os.path.join(_PLUGIN_DIR, os.pardir,
                                        "ctpro_dragonfly_bridge.py"))


BRIDGE_SCRIPT = _bridge_script_path()
BRIDGE_ROOT = os.path.abspath(os.path.join(os.path.dirname(BRIDGE_SCRIPT),
                                           os.pardir, os.pardir, "exports",
                                           "dragonfly_bridge"))
BRIDGE_SCHEMA = "ctpro.dragonfly.bridge/1"

ACTION_NAMES = [
    "handshake", "session_info", "list_selected", "list_channels",
    "selected_channel_info", "create_bbox_roi", "create_roi_from_mask",
    "select_object", "export_selected_roi", "export_channel_subset",
    "show_roi", "export_roi_subsample", "native_capabilities",
    "list_rois", "list_multirois", "native_threshold_roi",
    "native_local_otsu", "native_roi_boolean", "native_connected_components",
    "native_roi_to_multiroi", "native_export_multiroi",
    "open_native_tool", "native_tool_status",
    "diagnostic_create_channel_from_raw", "delete_object", "stop",
]


def _create_session(root):
    os.makedirs(root, exist_ok=True)
    node = "session_%s_plugin_%s" % (time.strftime("%Y%m%d_%H%M%S"),
                                     uuid.uuid4().hex[:8])
    exchange = os.path.join(root, node)
    os.makedirs(exchange, exist_ok=False)
    for sub in ("requests", "responses", "host", "output"):
        os.makedirs(os.path.join(exchange, sub), exist_ok=True)
    token = secrets.token_hex(16)
    with open(os.path.join(exchange, "protocol.json"), "x",
              encoding="utf-8") as handle:
        json.dump({"schema": BRIDGE_SCHEMA, "token": token, "direction": "b_to_a",
                   "created_by": "dragonfly_plugin", "created_at": time.time(),
                   "actions": ACTION_NAMES},
                  handle, ensure_ascii=False, indent=1)
    return exchange, token


def _load_bridge_module():
    spec = importlib.util.spec_from_file_location("frlbm_bridge_host_runtime",
                                                  BRIDGE_SCRIPT)
    if spec is None or spec.loader is None:
        raise RuntimeError("Cannot load bridge host: %s" % BRIDGE_SCRIPT)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


class FRLBMBridge(OrsPlugin):
    multiple = False
    savable = False
    keepAlive = True
    showInToolbar = True

    UIDescriptors = [
        UIDescriptor(name="MainForm", title="FRLBM Native Bridge", dock="Right",
                     tab="FRLBM", modal=False, collapsible=True, movable=True,
                     floatable=True),
    ]

    def __init__(self, varname=None, **kwargs):
        super().__init__(varname, **kwargs)
        self.host = None
        self.exchange_dir = None
        self.last_error = ""
        QTimer.singleShot(0, self.startBridge)

    @classmethod
    def getMainFormClass(cls):
        from .mainform_frlbm_bridge import MainFormFRLBMBridge
        return MainFormFRLBMBridge

    @classmethod
    @menuItem("Utilities")
    def frlbmBridge(cls):
        return Menu(id_="FRLBMBridge", title="FRLBM Native Bridge",
                    section="050_Utilities",
                    action=cls.getActionStringForStartupDefault())

    def startBridge(self):
        if self.host is not None:
            return True
        try:
            self.exchange_dir, token = _create_session(BRIDGE_ROOT)
            module = _load_bridge_module()
            self.host = module.DragonflyBridgeHost(
                self.exchange_dir, plugin_instance=self, host_kind="plugin",
                allowed_root=BRIDGE_ROOT).start()
            self.last_error = ""
            self._append_log("Started %s (token=%s...)" % (self.exchange_dir,
                                                           token[:6]))
            return True
        except Exception as exc:  # noqa: BLE001
            self.host = None
            self.last_error = "%s: %s" % (type(exc).__name__, exc)
            traceback.print_exc()
            return False

    def stopBridge(self):
        if self.host is None:
            return False
        try:
            self.host.stop()
        except Exception as exc:  # noqa: BLE001
            self.last_error = "%s: %s" % (type(exc).__name__, exc)
            return False
        self.host = None
        self._append_log("Stopped")
        return True

    def status_text(self):
        if self.host is None:
            return ("Bridge not started", self.last_error or "Click Start")
        return ("Bridge started; waiting for FRLBM handshake", self.exchange_dir)

    def _append_log(self, text):
        self._log = getattr(self, "_log", [])
        self._log.append("%s %s" % (time.strftime("%H:%M:%S"), text))
        del self._log[:-50]
