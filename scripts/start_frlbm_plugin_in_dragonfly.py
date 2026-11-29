"""Load and start the deployed FRLBM plugin from Dragonfly's Python console.

Usage in Dragonfly console:
    exec(open(r"...\\scripts\\start_frlbm_plugin_in_dragonfly.py",
              encoding="utf-8").read())

The plugin class is instantiated in the Dragonfly process.  The host session
is the same JSON bridge implementation used by the installed plugin; this
script only exists to reload the new class without restarting Dragonfly while
the old CTProBridge session is still running.
"""
from __future__ import annotations

import importlib.util
import os
import sys

PLUGIN_DIR = os.path.join(
    os.environ.get("LOCALAPPDATA", ""),
    "Comet", "Dragonfly2025.1", "pythonUserExtensions", "Plugins",
    "FRLBMBridge")
PLUGIN_FILE = os.path.join(PLUGIN_DIR, "FRLBMBridge.py")

if not os.path.isfile(PLUGIN_FILE):
    raise FileNotFoundError(PLUGIN_FILE)
if PLUGIN_DIR not in sys.path:
    sys.path.insert(0, PLUGIN_DIR)
spec = importlib.util.spec_from_file_location("frlbm_plugin_runtime", PLUGIN_FILE)
module = importlib.util.module_from_spec(spec)
assert spec.loader is not None
spec.loader.exec_module(module)
frlbm_plugin_host = module.FRLBMBridge()
frlbm_plugin_host.startBridge()
print("FRLBM_PLUGIN_READY session=%s host=%s" % (
    frlbm_plugin_host.exchange_dir, type(frlbm_plugin_host.host).__name__))
