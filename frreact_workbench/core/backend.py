"""Dragonfly capability probe and bridge-aware backend status (v1.1.3).

Corrected diagnosis: Dragonfly's Python API is not a module named ``Dragonfly``
or ``Ors``. It lives in ``<install>\\python`` as ``ORSModel`` (``ors.pyd``),
``OrsLibraries`` (``workingcontext.py``), ``OrsHelpers`` and ``OrsApplication``,
and requires the environment documented by ``setEVarsForPythonIDE.bat``
(``PYTHONPATH=<install>\\python`` plus the DLL directories). Not finding the two
old names proved nothing; that check is removed.

Reported states, kept separate on purpose:

* ``install_missing``           — no Dragonfly installation found;
* ``api_import_failed``         — modules exist but the probe import failed (real error kept);
* ``api_import_ok_no_session``  — all API modules import, but no bridge handshake;
* ``dragonfly_running_no_bridge`` — Dragonfly.exe is running, bridge not loaded;
* ``dragonfly_connected``       — bridge handshake + fresh heartbeat matched.

Import success alone never sets ``session_established``.
"""
from __future__ import annotations

import json
import os
import subprocess
import sys
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Dict, List, Optional

from . import dragonfly_bridge

DEFAULT_INSTALL = r"C:\Program Files\Dragonfly"
API_MODULE_FILES = {
    "ORSModel": os.path.join("python", "ORSModel", "ors.pyd"),
    "OrsLibraries.workingcontext": os.path.join("python", "OrsLibraries", "workingcontext.py"),
    "OrsHelpers": os.path.join("python", "OrsHelpers", "__init__.py"),
    "OrsApplication": os.path.join("python", "OrsApplication.pyd"),
}
IMPORT_PROBE_CODE = r'''
import json, os, sys
INSTALL = os.environ.get("orspath") or r"C:\Program Files\Dragonfly"
PY = os.path.join(INSTALL, "python")
if os.path.isdir(PY) and PY not in sys.path:
    sys.path.insert(0, PY)
for d in (INSTALL, os.path.join(INSTALL, "libs"), os.path.join(INSTALL, "plugins"),
          os.path.join(INSTALL, "Python_env", "Library", "bin")):
    try:
        if hasattr(os, "add_dll_directory") and os.path.isdir(d):
            os.add_dll_directory(d)
    except Exception:
        pass
out = {"python": sys.version, "executable": sys.executable, "modules": {}}
for name in ("ORSModel", "ORSModel.ors", "OrsLibraries.workingcontext",
             "OrsHelpers", "OrsApplication"):
    entry = {"imported": False}
    try:
        module = __import__(name, fromlist=["*"])
        entry["imported"] = True
        entry["file"] = getattr(module, "__file__", None)
        entry["has_workingcontext"] = hasattr(module, "WorkingContext")
    except Exception as exc:
        entry["error_type"] = type(exc).__name__
        entry["error"] = str(exc)
    out["modules"][name] = entry
print("FRREACT_PROBE_JSON:" + json.dumps(out))
'''


def probe_env(install: str) -> Dict[str, str]:
    """Environment from setEVarsForPythonIDE.bat (read-only, no install writes)."""
    env = os.environ.copy()
    py_code = os.path.join(install, "python")
    env["orspath"] = install
    env["orspython"] = py_code
    env["orspythonhome"] = os.path.join(install, "Python_env")
    env["PYTHONHOME"] = os.path.join(install, "Python_env")
    env["PYTHONPATH"] = py_code
    env["QT_PLUGIN_PATH"] = os.path.join(install, "plugins", "platforms")
    env["CRYPTOGRAPHY_OPENSSL_NO_LEGACY"] = "1"
    env["GMT_SHAREDIR"] = os.path.join(install, "libs")
    env["PATH"] = os.pathsep.join([
        install, os.path.join(install, "libs"), os.path.join(install, "plugins"),
        os.path.join(install, "Python_env", "Library", "bin"),
        env.get("PATH", "")])
    return env


def module_files(install: str) -> Dict[str, Dict]:
    out = {}
    for name, rel in API_MODULE_FILES.items():
        path = os.path.join(install, rel)
        out[name] = {"path": path, "exists": os.path.isfile(path),
                     "bytes": os.path.getsize(path) if os.path.isfile(path) else None}
    return out


def running_app_pids(timeout: float = 20.0):
    if os.name != "nt":
        return [], "Windows only fulfils task query"
    flags = getattr(subprocess, "CREATE_NO_WINDOW", 0)
    try:
        proc = subprocess.run(
            ["tasklist", "/FI", "IMAGENAME eq Dragonfly.exe", "/FO", "CSV", "/NH"],
            capture_output=True, text=True, timeout=timeout, creationflags=flags)
    except (OSError, subprocess.SubprocessError) as exc:  # noqa: BLE001
        return [], str(exc)
    pids: List[int] = []
    for line in proc.stdout.splitlines():
        parts = [p.strip('"') for p in line.split('","')]
        if len(parts) >= 2 and parts[0].lower() == "dragonfly.exe":
            try:
                pids.append(int(parts[1]))
            except ValueError:
                continue
    return pids, None


def bridge_status(probe: bool = True, timeout: float = 4.0) -> Dict:
    root = dragonfly_bridge.default_root()
    if not os.path.isdir(root):
        return {"state": "not_initialized", "session_established": False,
                "root": root, "detail": "A bridge exchange directory has not been created",
                "host_script": dragonfly_bridge.host_script_path()}
    candidates = []
    for name in os.listdir(root):
        proto = os.path.join(root, name, "protocol.json")
        if os.path.isfile(proto):
            candidates.append((os.path.getmtime(proto), os.path.join(root, name)))
    if not candidates:
        return {"state": "not_initialized", "session_established": False,
                "root": root, "detail": "No bridge session with protocol. json",
                "host_script": dragonfly_bridge.host_script_path()}
    # A console host and the Dragonfly application plugin can both be alive.
    # Never let an older/newer console session hide a usable plugin session:
    # prefer a live session that reports UI context, then fall back to the newest.
    evaluated = []
    for _mtime, exchange in sorted(candidates, reverse=True)[:10]:
        try:
            client = dragonfly_bridge.BridgeClient(exchange_dir=exchange)
            status = client.status(probe=probe, timeout=timeout)
        except Exception as exc:  # noqa: BLE001
            evaluated.append({"state": "client_error", "session_established": False,
                              "root": root, "exchange_dir": exchange,
                              "detail": "%s: %s" % (type(exc).__name__, exc),
                              "host_script": dragonfly_bridge.host_script_path(),
                              "ui_context_ok": False,
                              "transport_connected": False})
            continue
        status["exchange_dir"] = exchange
        status["host_script"] = dragonfly_bridge.host_script_path()
        status["load_command"] = client.load_command
        evaluated.append(status)
        if status.get("transport_connected") and status.get("ui_context_ok"):
            return status
    if evaluated:
        # No UI-context session available: return the newest status honestly
        # (usually the console path, which cannot read native objects).
        return evaluated[0]
    return {"state": "not_initialized", "session_established": False,
            "root": root, "detail": "No bridging session available",
            "host_script": dragonfly_bridge.host_script_path()}


def active_bridge_client(timeout: float = 8.0):
    """Return a client bound to the newest live plugin/console session.

    Requires transport plus UI context; object access is intentionally not required
    here because ``list_channels`` itself is the object-read proof.
    """
    status = bridge_status(probe=True, timeout=timeout)
    if not status.get("transport_connected") or not status.get("ui_context_ok"):
        raise RuntimeError("The Dragonfly bridge is not available for plugins/ UI context: %s"
                           % status.get("detail", status.get("state")))
    exchange = status.get("exchange_dir")
    if not exchange:
        raise RuntimeError("Bridge session missing exchange_dir")
    return dragonfly_bridge.BridgeClient(exchange_dir=exchange)


@dataclass(frozen=True)
class BackendStatus:
    kind: str                     # see module docstring
    label: str
    detail: str
    evidence: str
    checked_at: str
    install_dir: Optional[str]
    python_executable: Optional[str]
    api_modules_present: bool
    api_import_ok: bool
    api_modules: Dict[str, Dict] = field(default_factory=dict)
    import_error: Optional[str] = None
    app_running: bool = False
    app_pids: List[int] = field(default_factory=list)
    bridge: Dict = field(default_factory=dict)
    session_established: bool = False
    transport_connected: bool = False
    object_access_ok: bool = False
    ui_context_ok: bool = False
    native_backend_ready: bool = False

    @property
    def is_dragonfly(self) -> bool:
        return self.kind in ("dragonfly_connected", "dragonfly_running_no_bridge",
                             "api_import_ok_no_session")

    @property
    def api_module_found(self) -> bool:
        """Kept for older callers: means the API files exist and import succeeds."""
        return bool(self.api_import_ok)

    def ui_text(self) -> str:
        return "Backend: %s" % self.label

    def to_dict(self) -> dict:
        return {
            "kind": self.kind, "label": self.label, "detail": self.detail,
            "evidence": self.evidence, "checked_at": self.checked_at,
            "install_dir": self.install_dir,
            "python_executable": self.python_executable,
            "api_modules_present": self.api_modules_present,
            "api_import_ok": self.api_import_ok,
            "api_module_found": self.api_module_found,
            "api_modules": self.api_modules,
            "import_error": self.import_error,
            "app_running": self.app_running,
            "app_pids": list(self.app_pids),
            "bridge": self.bridge,
            "session_established": bool(self.session_established),
            "transport_connected": bool(self.transport_connected),
            "object_access_ok": bool(self.object_access_ok),
            "ui_context_ok": bool(self.ui_context_ok),
            "native_backend_ready": bool(self.native_backend_ready),
            "note": ("session_established is only true when the handshake + the heartbeat survival check passes;"
                     "native_backend_ready also requires that the plugin/window context and the actual object read to be validated."),
        }


def _now() -> str:
    return datetime.now(timezone.utc).isoformat()


def probe(install_dir: Optional[str] = None,
          python_executable: Optional[str] = None,
          timeout: float = 120.0,
          check_bridge: bool = True) -> BackendStatus:
    """Read-only probe: files, official-env import, process list, bridge handshake.

    Never installs, copies DLLs, edits the installation or opens a Dragonfly session.
    """
    install = os.path.abspath(install_dir or os.environ.get("orspath") or DEFAULT_INSTALL)
    install_exists = os.path.isdir(install)
    exe = os.path.join(install, "Dragonfly.exe")
    python = python_executable or os.path.join(install, "Python_env", "python.exe")
    modules = module_files(install) if install_exists else {}
    present = bool(modules) and all(rec["exists"] for rec in modules.values())
    import_ok = False
    import_error: Optional[str] = None
    probe_payload: Dict = {}
    detail_parts: List[str] = []

    if not install_exists:
        detail_parts.append("No installation directory %s detected" % install)
    else:
        detail_parts.append("Install directory exists" if os.path.isfile(exe)
                            else "Install directory exists but not found Dragonfly. exe")
        detail_parts.append("API module file %s" % ("All of them." if present else "Not all of them."))
        if present and os.path.isfile(python):
            flags = getattr(subprocess, "CREATE_NO_WINDOW", 0)
            try:
                proc = subprocess.run([python, "-c", IMPORT_PROBE_CODE],
                                      capture_output=True, text=True, timeout=timeout,
                                      creationflags=flags, env=probe_env(install))
                marker = "FRREACT_PROBE_JSON:"
                for line in proc.stdout.splitlines():
                    if line.startswith(marker):
                        probe_payload = json.loads(line[len(marker):])
                        break
                imported = (probe_payload.get("modules") or {})
                import_ok = bool(imported) and all(
                    rec.get("imported") for rec in imported.values())
                if not import_ok:
                    failures = ["%s: %s" % (name, rec.get("error") or rec.get("error_type"))
                                for name, rec in imported.items() if not rec.get("imported")]
                    import_error = "; ".join(failures) or \
                        (proc.stderr.strip()[-800:] if proc.stderr else "Unknown import failed")
                detail_parts.append("API Import = %s" % ("Success" if import_ok else "Failed"))
            except (OSError, subprocess.SubprocessError, ValueError) as exc:  # noqa: BLE001
                import_error = "%s: %s" % (type(exc).__name__, exc)
                detail_parts.append("API import detection anomaly")
        elif not os.path.isfile(python):
            detail_parts.append("No Dragonfly Python interpreter found")

    pids, pid_error = running_app_pids()
    app_running = bool(pids)
    detail_parts.append("Dragonfly Process=%s" % ("Running PID %s" % pids if app_running
                                              else "Not Run"))
    if pid_error:
        detail_parts.append("Process query failed: %s" % pid_error)

    bridge = bridge_status(probe=check_bridge and app_running, timeout=4.0) \
        if check_bridge else {"state": "not_checked", "session_established": False}
    transport_connected = bool(bridge.get("transport_connected") or
                               bridge.get("session_established"))
    ui_context_ok = bool(bridge.get("ui_context_ok"))
    object_access_ok = bool(bridge.get("object_access_ok"))
    native_backend_ready = bool(bridge.get("native_backend_ready"))

    if native_backend_ready:
        kind = "dragonfly_native_ready"
        label = "Dragonfly Native Available (Communication + Context + Object Validation)"
        evidence = "bridge_handshake_ui_context_and_object_access"
    elif transport_connected:
        kind = "dragonfly_connected"
        label = "Dragonfly connected (Communication OK; raw object not validated)"
        evidence = "bridge_handshake_without_native_object_proof"
    elif app_running:
        kind = "dragonfly_running_no_bridge"
        label = "Dragonfly running (bridge not loaded, session not created)"
        evidence = "process_running_without_bridge_handshake"
    elif import_ok:
        kind = "api_import_ok_no_session"
        label = "Dragonfly API importable (no session created)"
        evidence = "official_env_import_ok_no_session"
    elif present:
        kind = "api_import_failed"
        label = "Dragonfly API import failed (no session created)"
        evidence = "official_env_import_failed"
    elif install_exists:
        kind = "install_missing"
        label = "Incomplete installation (outside backend)"
        evidence = "module_files_missing"
    else:
        kind = "install_missing"
        label = "Offline: Dragonfly is unavailable"
        evidence = "install_dir_missing"
    if import_error:
        detail_parts.append("Import error: %s" % import_error[:300])

    return BackendStatus(
        kind=kind, label=label, detail="；".join(detail_parts), evidence=evidence,
        checked_at=_now(),
        install_dir=install if install_exists else None,
        python_executable=python if os.path.isfile(python) else None,
        api_modules_present=present, api_import_ok=import_ok,
        api_modules=modules,
        import_error=import_error, app_running=app_running, app_pids=pids,
        bridge=bridge, session_established=transport_connected,
        transport_connected=transport_connected,
        object_access_ok=object_access_ok, ui_context_ok=ui_context_ok,
        native_backend_ready=native_backend_ready)


_CACHE: Optional[BackendStatus] = None
_CACHE_EPOCH = 0.0
CACHE_TTL_S = 60.0


def current(refresh: bool = False) -> BackendStatus:
    global _CACHE, _CACHE_EPOCH
    import time
    if _CACHE is None or refresh or (time.time() - _CACHE_EPOCH) > CACHE_TTL_S:
        _CACHE = probe()
        _CACHE_EPOCH = time.time()
    return _CACHE
