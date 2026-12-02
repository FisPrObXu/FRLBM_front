"""Load and start the deployed FRReact plugin from Dragonfly's Python console.

Usage in Dragonfly console:
    exec(open(r"...\\scripts\\start_frreact_plugin_in_dragonfly.py",
              encoding="utf-8").read())

The plugin class is instantiated in the Dragonfly process.  The host session
is the same JSON bridge implementation used by the installed plugin; this
script only exists to reload the new class without restarting Dragonfly while
another bridge session is still running.
"""
from __future__ import annotations

import os
import sys

PLUGIN_DIR = os.path.join(
    os.environ.get("LOCALAPPDATA", ""),
    "Comet", "Dragonfly2025.1", "pythonUserExtensions", "Plugins",
    "FRReactBridge")
PLUGIN_FILE = os.path.join(PLUGIN_DIR, "FRReactBridge.py")

if not os.path.isfile(PLUGIN_FILE):
    raise FileNotFoundError(PLUGIN_FILE)
plugins_root = os.path.dirname(PLUGIN_DIR)
if plugins_root not in sys.path:
    sys.path.insert(0, plugins_root)
from FRReactBridge import FRReactBridge

frreact_plugin_host = FRReactBridge()
frreact_plugin_host.startBridge()
print("FRREACT_PLUGIN_READY session=%s host=%s" % (
    frreact_plugin_host.exchange_dir, type(frreact_plugin_host.host).__name__))
