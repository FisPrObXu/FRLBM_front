"""FRReact -> Dragonfly session bridge (host side, loaded INSIDE Dragonfly).

ONE-STEP LOAD (Dragonfly main window -> Python console), paste exactly one line:

    exec(open(r"<BRIDGE_PATH>", encoding="utf-8").read()); host = start_bridge()

``<BRIDGE_PATH>`` is printed by ``python -m frreact_workbench.cli dragonfly-bridge-info``.
After that the FRReact workbench switches from "awaiting host" to "connected" only
when it receives a matching handshake response from this host.

Design constraints (enforced here):
* fixed action allowlist, JSON args only — no eval/exec, no shell, no sockets;
* all reads/writes stay inside the exchange directory recorded in protocol.json;
* Dragonfly objects are only touched from the Qt main thread (QTimer callback);
* new objects are derived only (a fresh ROI); the source channel is never modified;
* every response echoes request_id + token and records capability attempts.
"""
from __future__ import annotations

import hashlib
import json
import os
import sys
import time
import traceback
import uuid
from datetime import datetime, timezone

BRIDGE_SCHEMA = "ctpro.dragonfly.bridge/1"
BRIDGE_VERSION = "1.0.0"
DEFAULT_ROOT = os.path.abspath(os.path.join(
    os.path.dirname(__file__), os.pardir, os.pardir, "exports", "dragonfly_bridge"))
POLL_MS = 250
SESSION_TTL_S = 7200

ALLOWED_ACTIONS = (
    "handshake", "session_info", "list_selected", "list_channels",
    "selected_channel_info", "create_bbox_roi", "create_roi_from_mask",
    "select_object", "export_selected_roi",
    "export_channel_subset", "show_roi",
    "export_roi_subsample", "native_capabilities",
    "list_rois", "list_multirois", "native_threshold_roi",
    "native_local_otsu", "native_roi_boolean",
    "native_connected_components", "native_roi_to_multiroi",
    "native_export_multiroi", "open_native_tool", "native_tool_status",
    "diagnostic_create_channel_from_raw", "delete_object", "stop",
)

DEFAULT_MAX_CHUNK_VOXELS = 32_000_000
DEFAULT_MAX_NATIVE_VOXELS = 64_000_000
MAX_ROI_RUNS = 2_000_000

# Fixed, allowlisted native tools.  The bridge never executes arbitrary class
# names or Python code; only these mappings can be scheduled.
NATIVE_TOOL_SPECS = {
    "segmentation_wizard": {
        "prefix": "OrsSegmentationWizard_",
        "title": "Segmentation Wizard (native AI)",
        "startup": "channels",
        "note": "Requires a Dragonfly-supported deep-learning model; the native dialog remains interactive.",
    },
    "trainer": {
        "prefix": "OrsTrainer",
        "title": "Machine Learning Segmentation / Trainer",
        "startup": "default",
        "note": "Native feature-based classifier UI; labels and model stay in Dragonfly.",
    },
    "segment_with_ai": {
        "prefix": "OrsSegmentWithAI_",
        "title": "Segment with AI",
        "startup": "default",
        "note": "Native AI application plugin; model/licence availability is checked by Dragonfly.",
    },
    "histographic_segmentation": {
        "prefix": "OrsHistographicSegmentation",
        "title": "Histographic Segmentation",
        "startup": "default",
        "note": "Native histogram and brush workflow; A reads the resulting ROI afterwards.",
    },
    "volume_roi_painter": {
        "prefix": "OrsVolumeROIPainter",
        "title": "Volume ROI Painter",
        "startup": "default",
        "note": "Native manual brush tool for interactive foreground/background marking.",
    },
    "volume_roi_tools": {
        "prefix": "OrsVolumeROITools",
        "title": "Volume ROI Tools",
        "startup": "default",
        "note": "Native ROI boolean/edit tools.",
    },
}
# MAX_IMPORT_VOXELS is intentionally absent: a whole Channel is transferred
# as bounded chunks, not rejected by an arbitrary total-size cap.
DTYPE_BY_ENUM = {0: "uint8", 2: "uint16", 4: "uint32", 6: "float32", 7: "float64"}
SUPPORTED_IMPORT_DTYPES = ("uint8", "uint16", "uint32", "float32")


class BridgeError(Exception):
    def __init__(self, kind, message, **extra):
        super().__init__(message)
        self.kind = kind
        self.message = message
        self.extra = extra


def _now():
    return datetime.now(timezone.utc).isoformat()


def _sha256_text(text):
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _atomic_write_json(path, payload):
    tmp = "%s.tmp.%s" % (path, uuid.uuid4().hex[:8])
    with open(tmp, "w", encoding="utf-8", newline="\n") as f:
        json.dump(payload, f, ensure_ascii=False, indent=2)
        f.write("\n")
        f.flush()
        os.fsync(f.fileno())
    last = None
    for _ in range(20):
        try:
            os.replace(tmp, path)
            return
        except PermissionError as exc:  # reader holds the destination briefly
            last = exc
            time.sleep(0.02)
    try:
        os.remove(tmp)
    except OSError:
        pass
    raise last


def _read_json(path):
    with open(path, "r", encoding="utf-8-sig") as f:
        return json.load(f)


def _is_within(base, path):
    base = os.path.realpath(base)
    path = os.path.realpath(path)
    try:
        return os.path.commonpath([base, path]) == base
    except ValueError:
        return False


def _try_call(obj, names, *args):
    """Try candidate method names; returns (value, method_name, attempts)."""
    attempts = []
    for name in names:
        fn = getattr(obj, name, None)
        if not callable(fn):
            attempts.append({"method": name, "ok": False, "reason": "missing"})
            continue
        try:
            value = fn(*args)
            attempts.append({"method": name, "ok": True})
            return value, name, attempts
        except Exception as exc:  # noqa: BLE001
            attempts.append({"method": name, "ok": False,
                             "reason": "%s: %s" % (type(exc).__name__, exc)})
    return None, None, attempts


def _vec3_to_xyz(value):
    if value is None:
        return None
    for attrs in (("x", "y", "z"), ("getX", "getY", "getZ")):
        if all(hasattr(value, attr) for attr in attrs):
            try:
                return [float(getattr(value, attr)() if attr.startswith("get")
                              else getattr(value, attr)) for attr in attrs]
            except Exception:  # noqa: BLE001
                pass
    try:
        return [float(v) for v in value]
    except Exception:  # noqa: BLE001
        return None


def _dtype_name(channel):
    value, method, attempts = _try_call(channel, ("getDataType",))
    try:
        enum = int(value)
    except (TypeError, ValueError):
        enum = None
    return DTYPE_BY_ENUM.get(enum), enum, method, attempts


def _runs_from_mask(mask):
    """RLE in [y, x_start, length] relative to the mask's own bbox."""
    import numpy as np
    arr = np.squeeze(np.asarray(mask, dtype=bool))
    if arr.ndim != 2:
        raise BridgeError("bad_request", "The mask must be 2D. Copy that. %s." % (arr.shape,))
    runs = []
    for y in range(arr.shape[0]):
        row = np.asarray(arr[y]).reshape(-1)
        if not row.any():
            continue
        padded = np.concatenate(([False], row, [False]))
        changes = np.flatnonzero(padded[1:] != padded[:-1])
        for start, end in zip(changes[0::2], changes[1::2]):
            runs.append([int(y), int(start), int(end - start)])
    return runs


def _mask_from_runs(runs, height, width):
    import numpy as np
    mask = np.zeros((int(height), int(width)), dtype=bool)
    for item in runs or []:
        if not (isinstance(item, (list, tuple)) and len(item) == 3):
            raise BridgeError("bad_request", "mask_rle Each shall be [y, x_start, length]")
        y, start, length = (int(v) for v in item)
        if y < 0 or y >= height or start < 0 or length <= 0 or start + length > width:
            raise BridgeError("bad_request", "mask_rle Crossing Border: %r" % (item,))
        mask[y, start:start + length] = True
    if not mask.any():
        raise BridgeError("bad_request", "mask_rle is empty")
    return mask


def _plugin_classes():
    """Return official OrsPlugin subclasses, or an empty list with evidence."""
    try:
        from ORSServiceClass.OrsPlugin.abstractPlugin import AbstractPlugin
        return list(AbstractPlugin.getAllSubclasses() or []), {
            "step": "AbstractPlugin.getAllSubclasses", "ok": True}
    except Exception as exc:  # noqa: BLE001
        return [], {"step": "AbstractPlugin.getAllSubclasses", "ok": False,
                    "reason": "%s: %s" % (type(exc).__name__, exc)}


def _find_plugin_class(classes, prefix):
    for cls in classes or []:
        if str(getattr(cls, "__name__", "")).startswith(prefix):
            return cls
    return None


def _class_title(cls):
    try:
        descriptor = (getattr(cls, "UIDescriptors", None) or [None])[0]
        title = getattr(descriptor, "getUITitle", None)
        if callable(title):
            return str(title())
        title = getattr(descriptor, "title", None)
        if title:
            return str(title)
        method = getattr(cls, "getMainFormTitle", None)
        if callable(method):
            return str(method())
    except Exception:  # noqa: BLE001
        pass
    return str(getattr(cls, "__name__", ""))


def _plugin_tool_table(classes):
    tools = []
    for key, spec in NATIVE_TOOL_SPECS.items():
        cls = _find_plugin_class(classes, spec["prefix"])
        entry = {
            "key": key,
            "title": spec["title"],
            "plugin_class": getattr(cls, "__name__", None) if cls else None,
            "available": bool(cls),
            "startup": spec["startup"],
            "note": spec["note"],
        }
        if cls is not None:
            if spec["startup"] == "channels":
                entry["available"] = callable(
                    getattr(cls, "startupFromChannels", None))
                entry["startup_method"] = "startupFromChannels"
            else:
                entry["available"] = callable(
                    getattr(cls, "startupDefault", None))
                entry["startup_method"] = "startupDefault"
            entry["native_title"] = _class_title(cls)
            entry["features"] = {
                "multiple_instances": bool(getattr(cls, "multiple", False)),
                "savable": bool(getattr(cls, "savable", False)),
            }
        if not entry["available"]:
            entry["reason"] = ("Dragonfly does not currently load the plugin class or lacks a starter method;"
                               "Do Not Show Executable Buttons")
        tools.append(entry)
    return tools


def _native_algorithm_table(tool_table, api):
    by_key = {item["key"]: item for item in tool_table}

    def row(key, status, label, action=None, reason=""):
        return {"key": key, "label": label, "status": status,
                "action": action, "reason": reason}

    algorithms = [
        row("native_threshold", "available" if api["roi"]["available"] else "unavailable",
            "Dragonfly greyscale threshold", "native_threshold_roi"),
        row("native_local_otsu",
            "available" if api["threshold_helper"]["available"] else "unavailable",
            "Dragonfly Local Otsu", "native_local_otsu"),
        row("native_roi_boolean",
            "available" if api["roi_boolean"]["available"] else "unavailable",
            "Dragonfly ROI Boolean Operations", "native_roi_boolean"),
        row("native_connected_components",
            "available" if api["connected_components"]["available"] else "unavailable",
            "Dragonfly 3D connectivity cluster", "native_connected_components"),
        row("native_watershed",
            "api_available_not_wired"
            if api["watershed"]["available"] else "unavailable",
            "Dragonfly Watershed",
            reason=("Watershed class and method exist, but the A-end has not yet map the torrent ROI and the output label"
                    "Connect through the bridge; no false execution buttons are provided.")),
        row("native_point_click",
            "interactive_required" if by_key["volume_roi_painter"]["available"]
            else "unavailable",
            "Dragonfly Interactive ROI/ Foreground Background Tag",
            "open_native_tool",
            "Click/ brush to finish in the Dragonfly native interface; the A-end is only prepared to enter and read back ROI."),
        row("native_histographic",
            "interactive_required"
            if by_key["histographic_segmentation"]["available"] else "unavailable",
            "Dragonfly Histographic Segmentation", "open_native_tool",
            "Histograms/brushes need to be completed in the original window of Dragonfly."),
        row("native_random_forest",
            "interactive_required" if by_key["trainer"]["available"] else "unavailable",
            "Dragonfly Machine Learning Segmentation / Trainer",
            "open_native_tool",
            "Training, model selection and prediction were done in Dragonfly primary plugins; A-end return reading results."),
        row("native_segmentation_wizard",
            "interactive_required"
            if by_key["segmentation_wizard"]["available"] else "unavailable",
            "Dragonfly Segmentation Wizard", "open_native_tool",
            "Dragonfly is required to install an in-depth learning model/licence and to select the model by the user."),
        row("native_segment_with_ai",
            "interactive_required"
            if by_key["segment_with_ai"]["available"] else "unavailable",
            "Dragonfly Segment with AI", "open_native_tool",
            "Native AI application; model, permit and input type verified by Dragonfly."),
    ]
    return algorithms


class DragonflyBridgeHost:
    def __init__(self, exchange_dir=None, poll_ms=POLL_MS, ttl_s=SESSION_TTL_S,
                 allowed_root=None, plugin_instance=None, host_kind="console"):
        self.allowed_root = os.path.abspath(allowed_root or DEFAULT_ROOT)
        self.plugin_instance = plugin_instance
        self.host_kind = host_kind
        self.exchange_dir = self._resolve_exchange(exchange_dir)
        self.protocol = _read_json(os.path.join(self.exchange_dir, "protocol.json"))
        if self.protocol.get("schema") != BRIDGE_SCHEMA:
            raise BridgeError("protocol_mismatch",
                              "protocol. json schema mismatch: %s" % self.protocol.get("schema"))
        self.token = self.protocol.get("token")
        if not self.token:
            raise BridgeError("protocol_mismatch", "protocol. json Missing token")
        self.poll_ms = int(poll_ms)
        self.ttl_s = int(ttl_s)
        self.started_at = _now()
        self.tick = 0
        self._timer = None
        self._stop = False
        self._native_tool_refs = {}
        self._native_tool_state = {}
        source_path = globals().get("__file__")
        if source_path and os.path.isfile(source_path):
            with open(source_path, "r", encoding="utf-8") as f:
                self._sha = _sha256_text(f.read())
            self._bridge_path = source_path
        else:
            # exec'd from a Jupyter/Dragonfly console cell: there is no __file__
            self._sha = "unavailable_exec_context"
            self._bridge_path = None
        for sub in ("requests", "processed", "responses", "host", "output"):
            os.makedirs(os.path.join(self.exchange_dir, sub), exist_ok=True)
        self._write_startup()

    # ------------------------------------------------------------- setup
    def _resolve_exchange(self, exchange_dir):
        if exchange_dir:
            candidate = os.path.abspath(exchange_dir)
            if not _is_within(self.allowed_root, candidate):
                raise BridgeError("path_rejected",
                                  "Exchange directory must be inside the approved root: %s" % self.allowed_root)
            return candidate
        root = self.allowed_root
        if not os.path.isdir(root):
            raise BridgeError("exchange_missing", "No exchange root: %s" % root)
        candidates = []
        for name in os.listdir(root):
            path = os.path.join(root, name)
            proto = os.path.join(path, "protocol.json")
            if os.path.isfile(proto):
                candidates.append((os.path.getmtime(proto), path))
        if not candidates:
            raise BridgeError("exchange_missing", "No exchange directory with protocol. json found")
        return max(candidates)[1]

    def _write_startup(self):
        _atomic_write_json(os.path.join(self.exchange_dir, "host", "startup.json"), {
            "schema": BRIDGE_SCHEMA, "token": self.token, "pid": os.getpid(),
            "started_at": self.started_at, "bridge_version": BRIDGE_VERSION,
            "bridge_sha256": self._sha, "bridge_path": self._bridge_path,
            "python": sys.version,
            "executable": sys.executable, "orspath": os.environ.get("orspath"),
            "allowed_actions": list(ALLOWED_ACTIONS),
            "poll_ms": self.poll_ms, "ttl_s": self.ttl_s,
        })

    def start(self):
        try:
            from PyQt6.QtCore import QTimer
        except Exception as exc:  # noqa: BLE001
            raise BridgeError("qt_unavailable",
                              "Unable to import PyQt6. QtCore. QTimer: %s" % exc)
        self._tick()  # heartbeat + any pending request, even before the Qt loop ticks
        self._timer = QTimer()
        self._timer.setInterval(self.poll_ms)
        self._timer.timeout.connect(self._tick)
        self._timer.start()
        print("[FRReact bridge] started, exchange=%s pid=%d" % (self.exchange_dir, os.getpid()))
        print("[FRReact bridge] Turns off Dragonfly or executes stop actions automatically.")
        return self

    # ------------------------------------------------------------- loop
    def _tick(self):
        try:
            self.tick += 1
            started = time.monotonic()
            _atomic_write_json(os.path.join(self.exchange_dir, "host", "heartbeat.json"), {
                "schema": BRIDGE_SCHEMA, "token": self.token, "pid": os.getpid(),
                "tick": self.tick, "ts_utc": _now(), "epoch_s": time.time(),
                "bridge_sha256": self._sha,
                "executable": sys.executable,
            })
            if time.monotonic() - started > self.ttl_s:
                self.stop("ttl_expired")
                return
            processed = 0
            req_dir = os.path.join(self.exchange_dir, "requests")
            for name in sorted(os.listdir(req_dir)):
                if processed >= 4:
                    break
                if not name.endswith(".json"):
                    continue
                path = os.path.join(req_dir, name)
                if not _is_within(req_dir, path):
                    continue
                try:
                    request = _read_json(path)
                except Exception:  # noqa: BLE001
                    continue
                self._handle(request, name)
                processed += 1
            if self._stop and self._timer is not None:
                self._timer.stop()
        except Exception as exc:  # noqa: BLE001
            print("[FRReact bridge] tick error: %s" % exc)

    def stop(self, reason="requested"):
        self._stop = True
        if self._timer is not None:
            try:
                self._timer.stop()
            except Exception:  # noqa: BLE001
                pass
        _atomic_write_json(os.path.join(self.exchange_dir, "host", "stopped.json"),
                           {"schema": BRIDGE_SCHEMA, "token": self.token,
                            "reason": reason, "stopped_at": _now()})
        print("[FRReact bridge] stopped (%s)" % reason)

    # ------------------------------------------------------------- dispatch
    def _handle(self, request, name):
        request_id = str(request.get("request_id") or "")
        action = str(request.get("action") or "")
        out_name = os.path.basename(name)
        ack = {"request_id": request_id, "ok": False, "action": action,
               "error": None, "result": None, "attempts": [],
               "host": {"pid": os.getpid(), "tick": self.tick,
                        "bridge_sha256": self._sha}}
        try:
            if request.get("token") != self.token:
                raise BridgeError("token_mismatch", "token mismatches")
            if not request_id:
                raise BridgeError("bad_request", "Missing request_id")
            if action not in ALLOWED_ACTIONS:
                raise BridgeError("action_not_allowed",
                                  "Action not on whitelist: %s" % action)
            handler = getattr(self, "_action_%s" % action)
            ack["result"], ack["attempts"] = handler(request.get("args") or {}) \
                if action != "stop" else ({"stopping": True}, [])
            ack["ok"] = True
        except BridgeError as exc:
            ack["error"] = {"type": exc.kind, "message": exc.message,
                            **getattr(exc, "extra", {})}
        except Exception as exc:  # noqa: BLE001
            ack["error"] = {"type": "unhandled", "message": "%s: %s" % (
                type(exc).__name__, exc), "traceback": traceback.format_exc().splitlines()[-5:]}
        ack.update({"schema": BRIDGE_SCHEMA, "token": self.token,
                    "completed_at": _now(), "request_id": request_id})
        response_path = os.path.join(self.exchange_dir, "responses", out_name)
        _atomic_write_json(response_path, ack)
        try:
            os.replace(os.path.join(self.exchange_dir, "requests", out_name),
                       os.path.join(self.exchange_dir, "processed", out_name))
        except OSError:
            pass
        if action == "stop":
            self.stop("client_requested")

    # ------------------------------------------------------------- ORS access
    def _ors(self):
        attempts = []
        modules = {}
        try:
            import ORSModel
            import ORSModel.ors as ors
            modules["ors"] = ors
            modules["orsObj"] = ORSModel.orsObj
            attempts.append({"import": "ORSModel.ors", "ok": True})
            attempts.append({"import": "ORSModel.orsObj", "ok": True})
        except Exception as exc:  # noqa: BLE001
            attempts.append({"import": "ORSModel.ors", "ok": False,
                             "reason": "%s: %s" % (type(exc).__name__, exc)})
            raise BridgeError("ors_import_failed", "Unable to import ORSModel. ors",
                              attempts=attempts)
        try:
            from OrsLibraries.workingcontext import WorkingContext
            modules["WorkingContext"] = WorkingContext
            attempts.append({"import": "OrsLibraries.workingcontext", "ok": True})
        except Exception as exc:  # noqa: BLE001
            attempts.append({"import": "OrsLibraries.workingcontext", "ok": False,
                             "reason": "%s: %s" % (type(exc).__name__, exc)})
        for name in ("OrsHelpers",):
            try:
                __import__(name)
                attempts.append({"import": name, "ok": True})
            except Exception as exc:  # noqa: BLE001
                attempts.append({"import": name, "ok": False,
                                 "reason": "%s: %s" % (type(exc).__name__, exc)})
        return modules, attempts

    def _plugin_context(self):
        """Best-effort lookup of the running plugin/context instance."""
        candidates = []
        if self.plugin_instance is not None:
            candidates.append({"plugin_instance": self.plugin_instance})
        for scope in (globals(), __builtins__ if isinstance(__builtins__, dict)
                      else vars(__builtins__)):
            for key in ("plugin", "orsPlugin", "pluginInstance", "currentPlugin"):
                if key in scope:
                    candidates.append({key: scope[key]})
        return candidates

    def _write_capabilities(self, **values):
        path = os.path.join(self.exchange_dir, "host", "capabilities.json")
        current = {}
        if os.path.isfile(path):
            try:
                current = _read_json(path)
            except Exception:  # noqa: BLE001
                current = {}
        current.update(values)
        current.update({"schema": BRIDGE_SCHEMA, "token": self.token,
                        "pid": os.getpid(), "updated_at": _now()})
        _atomic_write_json(path, current)

    # ------------------------------------------------------------- actions
    def _action_handshake(self, args):
        modules, attempts = self._ors()
        contexts = self._plugin_context()
        ui_context_ok = bool(contexts) and (
            self.host_kind == "plugin" or self.plugin_instance is not None
            or any("plugin_instance" in c for c in contexts))
        result = {
            "bridge_version": BRIDGE_VERSION,
            "bridge_sha256": self._sha,
            "host_kind": self.host_kind,
            "pid": os.getpid(),
            "executable": sys.executable,
            "python": sys.version,
            "orspath": os.environ.get("orspath"),
            "py_code_dir": os.path.dirname(os.path.dirname(modules["ors"].__file__)),
            "ors_model_file": modules["ors"].__file__,
            "workingcontext": "WorkingContext" in modules,
            "started_at": self.started_at,
            "tick": self.tick,
            "plugin_context_candidates": len(contexts),
            "ui_context_ok": bool(ui_context_ok),
            "in_dragonfly_process": bool(self.host_kind == "plugin" or
                                          self.plugin_instance is not None),
            "host_time_utc": _now(),
        }
        self._write_capabilities(transport_connected=True,
                                 ui_context_ok=bool(ui_context_ok),
                                 host_kind=self.host_kind)
        return result, attempts

    def _action_session_info(self, args):
        modules, attempts = self._ors()
        info = {
            "pid": os.getpid(), "executable": sys.executable,
            "argv": sys.argv[:5], "orspath": os.environ.get("orspath"),
            "in_dragonfly_process": "dragonfly" in os.path.basename(sys.executable).lower()
                                    or "dragonfly" in " ".join(sys.argv).lower(),
            "plugin_context_candidates": len(self._plugin_context()),
            "note": ("This script runs in its Python process; is it in Dragonfly main process"
                     "by executable/argv We’re not alone in judging with handshake information. import Success."),
        }
        return info, attempts

    def _selected_objects(self, class_name=None):
        attempts = []
        modules, ors_attempts = self._ors()
        attempts.extend(ors_attempts)
        if class_name is None:
            class_name = modules["ors"].Channel.getClassNameStatic()
        try:
            from COMWrapper.ORS_def import OrsSelectedObjects
        except Exception as exc:  # noqa: BLE001
            attempts.append({"step": "import OrsSelectedObjects", "ok": False,
                             "reason": "%s: %s" % (type(exc).__name__, exc)})
            raise BridgeError("selection_api_unavailable",
                              "Unable to import OrsSelectedObjects", attempts=attempts)
        errors = []
        for candidate in self._plugin_context():
            instance = list(candidate.values())[0]
            try:
                objs = modules["WorkingContext"].getEntitiesOfClassAsObjects(
                    instance, OrsSelectedObjects, class_name)
                attempts.append({"step": "WorkingContext.getEntitiesOfClassAsObjects",
                                 "ok": True, "count": len(objs or [])})
                return list(objs or []), attempts
            except Exception as exc:  # noqa: BLE001
                errors.append("%s: %s" % (type(exc).__name__, exc))
                attempts.append({"step": "WorkingContext.getEntitiesOfClassAsObjects",
                                 "ok": False, "reason": errors[-1]})
        raise BridgeError("selection_context_unavailable",
                          "No examples of available plugin settings found; please run in Dragonfly with plugins/console settings",
                          errors=errors, attempts=attempts)

    def _action_list_selected(self, args):
        modules, attempts = self._ors()
        class_names = []
        for attr in ("Channel", "ROI", "MultiROI"):
            cls = getattr(modules["ors"], attr, None)
            if cls is None:
                continue
            value, method, more = _try_call(cls, ("getClassNameStatic",))
            attempts.extend(more)
            if method and value:
                class_names.append(str(value))
        items = []
        seen = set()
        for class_name in class_names:
            try:
                objects, more = self._selected_objects(class_name=class_name)
            except BridgeError as exc:
                attempts.append({"step": "selected_objects",
                                 "class_name": class_name, "ok": False,
                                 "reason": str(exc)})
                continue
            attempts.extend(more)
            for obj in objects:
                title, _, a1 = _try_call(obj, ("getTitle", "getDescription"))
                guid, _, a2 = _try_call(obj, ("getGUID", "getUUID", "getID"))
                attempts.extend(a1 + a2)
                guid_text = str(guid) if guid is not None else None
                if not guid_text or guid_text in seen:
                    continue
                seen.add(guid_text)
                items.append({"title": title, "guid": guid_text,
                              "class": class_name})
        if items:
            self._write_capabilities(object_access_ok=True,
                                     last_object_access="list_selected",
                                     selected_count=len(items))
        return {"count": len(items), "items": items}, attempts

    def _action_list_channels(self, args):
        modules, attempts = self._ors()
        limit = max(1, min(500, int(args.get("limit") or 200)))
        try:
            channels = modules["ors"].Channel.getAllInstances()
            attempts.append({"step": "Channel.getAllInstances", "ok": True,
                             "count": len(channels or [])})
        except Exception as exc:  # noqa: BLE001
            raise BridgeError("channel_enumeration_failed", str(exc), attempts=attempts)
        items = []
        for channel in list(channels or [])[:limit]:
            try:
                info, more = self._channel_info(channel)
            except Exception as exc:  # noqa: BLE001
                attempts.append({"step": "channel_info", "ok": False,
                                 "reason": str(exc)})
                continue
            attempts.extend(more)
            if not info.get("guid"):
                continue
            info["identity_source"] = "Dragonfly Channel.getAllInstances + getGUID"
            items.append(info)
        self._write_capabilities(object_access_ok=bool(items),
                                 last_object_access="list_channels",
                                 channel_count=len(items))
        return {"count": len(items), "items": items,
                "note": "Lists only the current visible examples of Dragonfly; t_size is not an object for 1 and is not used for 3D items."}, attempts

    def _channel_info(self, obj):
        attempts = []
        info = {}
        title, _, a = _try_call(obj, ("getTitle", "getDescription"))
        attempts.extend(a)
        info["title"] = title
        cls, _, a = _try_call(obj, ("getClassNameStatic",))
        attempts.extend(a)
        info["class"] = cls
        guid, _, a = _try_call(obj, ("getGUID", "getUUID"))
        attempts.extend(a)
        info["guid"] = str(guid) if guid is not None else None
        dims = {}
        for axis, names in (("x", ("getXSpacing",)), ("y", ("getYSpacing",)),
                            ("z", ("getZSpacing",))):
            value, _, a = _try_call(obj, names)
            attempts.extend(a)
            dims[axis] = value
        info["spacing_xyz_m"] = dims
        origin, _, a = _try_call(obj, ("getOrigin",))
        attempts.extend(a)
        info["origin_xyz_m"] = _vec3_to_xyz(origin)
        sizes = {}
        for axis, names in (("x", ("getXSize",)), ("y", ("getYSize",)),
                            ("z", ("getZSize",))):
            value, _, a = _try_call(obj, names)
            attempts.extend(a)
            sizes[axis] = value
        info["shape_xyz"] = sizes
        info["shape_zyx"] = [sizes.get("z"), sizes.get("y"), sizes.get("x")]
        dtype, _, a = _try_call(obj, ("getDataType",))
        attempts.extend(a)
        info["data_type_enum"] = dtype
        dtype_name, _, _, a = _dtype_name(obj)
        attempts.extend(a)
        info["dtype_name"] = dtype_name
        bytes_per_sample, _, a = _try_call(obj, ("getByteCountPerSample",))
        attempts.extend(a)
        info["bytes_per_sample"] = bytes_per_sample
        total_bytes, _, a = _try_call(obj, ("getTotalByteCount",))
        attempts.extend(a)
        info["total_bytes"] = total_bytes
        unit, _, a = _try_call(obj, ("getDataUnit",))
        attempts.extend(a)
        info["data_unit"] = unit
        t_size, _, a = _try_call(obj, ("getTSize",))
        attempts.extend(a)
        info["t_size"] = t_size
        for key, names in (("visible", ("getIsVisible", "isVisible")),
                           ("temporary", ("getIsATemporaryObject", "isTemporary"))):
            value, _, a = _try_call(obj, names)
            attempts.extend(a)
            info[key] = bool(value) if value is not None else None
        info["spacing_evidence"] = (
            "measured_from_dragonfly_Channel_getXSpacing_getYSpacing_getZSpacing"
            if all(isinstance(v, (int, float)) for v in dims.values()) else "unknown")
        info["origin_evidence"] = (
            "measured_from_dragonfly_Channel_getOrigin"
            if info.get("origin_xyz_m") is not None else "unknown")
        direction_rows = []
        direction_ok = True
        for index in range(3):
            value, method, a = _try_call(obj, ("getDirection",), index)
            attempts.extend(a)
            vector = _vec3_to_xyz(value) if method else None
            if vector is None:
                value, method, a = _try_call(
                    obj, ("getDirection%d" % index,))
                attempts.extend(a)
                vector = _vec3_to_xyz(value) if method else None
            if vector is None:
                direction_ok = False
                direction_rows.append(None)
            else:
                direction_rows.append(vector)
        info["direction_xyz"] = direction_rows
        info["direction_evidence"] = (
            "measured_from_dragonfly_Channel_getDirection"
            if direction_ok else "unknown_api_unavailable")
        return info, attempts

    def _action_selected_channel_info(self, args):
        guid = args.get("guid")
        if guid:
            modules, attempts = self._ors()
            try:
                obj = modules["orsObj"](str(guid))
                attempts.append({"step": "orsObj(guid)", "ok": True})
            except Exception as exc:  # noqa: BLE001
                raise BridgeError("object_lookup_failed", str(exc), attempts=attempts)
        else:
            objects, attempts = self._selected_objects()
            if not objects:
                raise BridgeError("nothing_selected", "Current selection is empty", attempts=attempts)
            obj = objects[0]
        info, more = self._channel_info(obj)
        self._write_capabilities(object_access_ok=True,
                                 last_object_access="selected_channel_info",
                                 last_guid=info.get("guid"))
        return info, attempts + more

    def _action_create_bbox_roi(self, args):
        modules, attempts = self._ors()
        ors = modules["ors"]
        bbox = args.get("bbox_zyx_half_open")
        if not (isinstance(bbox, list) and len(bbox) == 3 and
                all(isinstance(v, list) and len(v) == 2 for v in bbox)):
            raise BridgeError("bad_request",
                              "bbox_zyx_half_open shall be [[[z0, z1], [y0, y1], [x0, x1]]")
        guid = args.get("guid")
        source = None
        if guid:
            try:
                source = modules["orsObj"](str(guid))
                attempts.append({"step": "orsObj(source_guid)", "ok": True})
            except Exception as exc:  # noqa: BLE001
                raise BridgeError("object_lookup_failed", str(exc), attempts=attempts)
        else:
            objects, more = self._selected_objects()
            attempts.extend(more)
            if not objects:
                raise BridgeError("nothing_selected", "No source Channel selected", attempts=attempts)
            source = objects[0]
        nx, ny, nz = 0, 0, 0
        for axis, names in (("x", ("getXSize",)), ("y", ("getYSize",)),
                            ("z", ("getZSize",))):
            value, _, a = _try_call(source, names)
            attempts.extend(a)
            if axis == "x":
                nx = int(value or 0)
            elif axis == "y":
                ny = int(value or 0)
            else:
                nz = int(value or 0)
        if min(nx, ny, nz) <= 0:
            raise BridgeError("source_geometry_unavailable",
                              "Unable to read source Channel dimensions", attempts=attempts)
        (z0, z1), (y0, y1), (x0, x1) = bbox
        if not (0 <= z0 < z1 <= nz and 0 <= y0 < y1 <= ny and 0 <= x0 < x1 <= nx):
            raise BridgeError("bad_request", "bbox exceeding source Channel")
        name = str(args.get("name") or "FRReact_derived_roi")
        try:
            roi = ors.ROI()
            attempts.append({"step": "ROI()", "ok": True})
        except Exception as exc:  # noqa: BLE001
            raise BridgeError("roi_create_failed", str(exc), attempts=attempts)
        _, copy_method, a = _try_call(roi, ("copyShapeFromStructuredGrid",), source)
        attempts.extend(a)
        if copy_method is None:
            raise BridgeError("roi_geometry_failed",
                              "copyShapeFromStructuredGrid not available",
                              attempts=attempts)
        added = 0
        try:
            for z in range(z0, z1):
                base = nx * ny * z
                for y in range(y0, y1):
                    start = base + nx * y + x0
                    end = base + nx * y + x1 - 1
                    roi.addVoxelInterval(start, end)
                    added += 1
            attempts.append({"step": "roi.addVoxelInterval", "ok": True,
                             "intervals": added, "interval_inclusive": True})
        except Exception as exc:  # noqa: BLE001
            raise BridgeError("roi_voxel_api_failed", str(exc), attempts=attempts)
        _, _, a = _try_call(roi, ("setTitle",), name)
        attempts.extend(a)
        _, _, a = _try_call(roi, ("setWillBeDisplayed",), True)
        attempts.extend(a)
        _, _, a = _try_call(roi, ("setIsVisible",), True)
        attempts.extend(a)
        info, more = self._channel_info(roi)
        self._write_capabilities(roi_created=True, last_roi_guid=info.get("guid"))
        return {"created": True, "name": name, "roi": info,
                "source_guid": str(guid) if guid else None,
                "source_modified": False, "intervals": added}, attempts + more

    def _action_show_roi(self, args):
        modules, attempts = self._ors()
        guid = args.get("guid")
        if not guid:
            raise BridgeError("bad_request", "show_roi requires guid")
        try:
            from OrsHelpers.roihelper import ROIHelper
            from OrsLibraries.workingcontext import WorkingContext
        except Exception as exc:  # noqa: BLE001
            raise BridgeError("helper_import_failed", str(exc), attempts=attempts)
        try:
            roi = modules["orsObj"](str(guid))
        except Exception as exc:  # noqa: BLE001
            raise BridgeError("object_lookup_failed", str(exc), attempts=attempts)
        shown = {}
        views = []
        for candidate in self._plugin_context():
            instance = list(candidate.values())[0]
            try:
                view = WorkingContext.getCurrentView(instance)
                if view is not None:
                    views.append(view)
            except Exception as exc:  # noqa: BLE001
                attempts.append({"step": "WorkingContext.getCurrentView", "ok": False,
                                 "reason": str(exc)})
        for view in views:
            for method in ("setIsVisibleIn2D", "setIsVisibleIn3D"):
                try:
                    getattr(ROIHelper, method)(roi, view, True)
                    shown[method] = True
                except Exception as exc:  # noqa: BLE001
                    shown[method] = False
                    attempts.append({"step": "%s" % method, "ok": False, "reason": str(exc)})
            try:
                ROIHelper.fitToView(roi, view)
                shown["fitToView"] = True
            except Exception as exc:  # noqa: BLE001
                shown["fitToView"] = False
                attempts.append({"step": "ROIHelper.fitToView", "ok": False,
                                 "reason": str(exc)})
        return {"guid": str(guid), "visible_views": len(views), "shown": shown}, attempts

    def _action_export_channel_subset(self, args):
        import ctypes
        import numpy as np
        modules, attempts = self._ors()
        guid = args.get("guid")
        bbox = args.get("bbox_zyx_half_open")
        if not guid:
            raise BridgeError("bad_request", "export_channel_subset requires guid")
        if not (isinstance(bbox, list) and len(bbox) == 3 and
                all(isinstance(v, list) and len(v) == 2 for v in bbox)):
            raise BridgeError("bad_request", "bbox_zyx_half_open shall be [[[z0, z1], [y0, y1], [x0, x1]]")
        (z0, z1), (y0, y1), (x0, x1) = (list(map(int, v)) for v in bbox)
        t_index = int(args.get("t_index") or 0)
        volume = (z1 - z0) * (y1 - y0) * (x1 - x0)
        max_chunk = int(args.get("max_chunk_voxels") or DEFAULT_MAX_CHUNK_VOXELS)
        if volume <= 0:
            raise BridgeError("bad_request", "The sub-group numbers must be positive. Copy %d." % volume)
        if t_index < 0:
            raise BridgeError("bad_request", "Time t_index cannot be negative")
        if volume > max_chunk:
            raise BridgeError(
                "chunk_too_large",
                "Single %d The body is above the limit of the transfer block of this consultation. %d ;please import by client segment"
                % (volume, max_chunk))
        try:
            channel = modules["orsObj"](str(guid))
            attempts.append({"step": "orsObj(source_guid)", "ok": True})
        except Exception as exc:  # noqa: BLE001
            raise BridgeError("object_lookup_failed", str(exc), attempts=attempts)
        source_info, more = self._channel_info(channel)
        attempts.extend(more)
        nx, ny, nz = (int(source_info["shape_xyz"].get(k) or 0) for k in ("x", "y", "z"))
        if not (0 <= z0 < z1 <= nz and 0 <= y0 < y1 <= ny and 0 <= x0 < x1 <= nx):
            raise BridgeError("bad_request", "bbox exceeding source Channel")
        t_size = int(source_info.get("t_size") or 1)
        if not (0 <= t_index < max(1, t_size)):
            raise BridgeError(
                "bad_request",
                "Time t_index = %d Excess Channel t_size = %s" % (t_index, t_size))
        dtype_name, dtype_enum, _, a = _dtype_name(channel)
        attempts.extend(a)
        if dtype_name not in SUPPORTED_IMPORT_DTYPES:
            raise BridgeError("unsupported_dtype",
                              "FRReact Import does not support source dtype=%s (enum=%s)" % (dtype_name, dtype_enum),
                              attempts=attempts)
        try:
            subset = channel.getSubset(x0, y0, z0, t_index,
                                       x1 - 1, y1 - 1, z1 - 1, t_index,
                                       None, None)
            attempts.append({"step": "channel.getSubset", "ok": True,
                             "time_index": t_index, "t_size": t_size})
        except Exception as exc:  # noqa: BLE001
            raise BridgeError("subset_api_failed", str(exc), attempts=attempts)
        if subset is None:
            raise BridgeError("subset_api_failed", "getSubset does not return subset objects", attempts=attempts)
        ctype_by_dtype = {"uint8": ctypes.c_uint8, "uint16": ctypes.c_uint16,
                          "uint32": ctypes.c_uint32, "float32": ctypes.c_float}
        pointer = None
        try:
            pointer = subset.getRawDataChunk(0, 0)
            if pointer is None:
                raise BridgeError("raw_data_unavailable", "Subset getRawDataChunk returns empty pointer")
            ptr = ctypes.cast(int(pointer), ctypes.POINTER(ctype_by_dtype[dtype_name]))
            view = np.ctypeslib.as_array(ptr, shape=(z1 - z0, y1 - y0, x1 - x0))
            array = np.array(view, copy=True, order="C")
        except BridgeError:
            raise
        except Exception as exc:  # noqa: BLE001
            raise BridgeError("raw_data_unavailable", str(exc), attempts=attempts)
        finally:
            try:
                subset.deleteObject()
                attempts.append({"step": "subset.deleteObject", "ok": True})
            except Exception as exc:  # noqa: BLE001
                attempts.append({"step": "subset.deleteObject", "ok": False,
                                 "reason": str(exc)})
        request_id = str(args.get("request_id") or uuid.uuid4().hex)
        out_dir = os.path.join(self.exchange_dir, "output", request_id)
        if not _is_within(os.path.join(self.exchange_dir, "output"), out_dir):
            raise BridgeError("path_rejected", "Output path crossed.")
        os.makedirs(out_dir, exist_ok=True)
        dtype_le = np.dtype(dtype_name).newbyteorder("<")
        array_le = np.ascontiguousarray(array.astype(dtype_le, copy=False))
        array_path = os.path.join(out_dir, "subset.raw")
        with open(array_path, "xb") as handle:
            handle.write(array_le.tobytes(order="C"))
        payload = array_le.tobytes(order="C")
        meta = {
            "request_id": request_id, "source_guid": str(guid),
            "source_title": source_info.get("title"),
            "source_class": source_info.get("class"),
            "source_shape_zyx": [nz, ny, nx],
            "source_spacing_xyz_m": source_info.get("spacing_xyz_m"),
            "source_origin_xyz_m": source_info.get("origin_xyz_m"),
            "source_data_unit": source_info.get("data_unit"),
            "bbox_zyx_half_open": [[z0, z1], [y0, y1], [x0, x1]],
            "shape_zyx": [z1 - z0, y1 - y0, x1 - x0],
            "dtype": dtype_name, "dtype_enum": dtype_enum,
            "endianness": "<", "array_file": "subset.raw",
            "t_index": t_index, "t_size": t_size,
            "bytes": len(payload), "sha256": hashlib.sha256(payload).hexdigest(),
            "axis_order": "ZYX", "order": "C",
            "source_modified": False,
            "note": ("Copy by Dragonfly getSubset+getRawDataChunk; source Channel read-only."
                     "The file is ZYX/C sequence, little - endian; not retraced."),
        }
        _atomic_write_json(os.path.join(out_dir, "subset_meta.json"), meta)
        self._write_capabilities(object_access_ok=True, last_object_access="export_channel_subset",
                                 last_guid=str(guid), last_export=request_id)
        return {"out_dir": out_dir, "meta": meta}, attempts

    def _action_select_object(self, args):
        modules, attempts = self._ors()
        guid = args.get("guid")
        if not guid:
            raise BridgeError("bad_request", "select_object requires guid")
        try:
            obj = modules["orsObj"](str(guid))
            attempts.append({"step": "orsObj(guid)", "ok": True})
        except Exception as exc:  # noqa: BLE001
            raise BridgeError("object_lookup_failed", str(exc), attempts=attempts)
        contexts = self._plugin_context()
        if not contexts:
            raise BridgeError("selection_context_unavailable",
                              "No Plugin/ UI context, object cannot be selected", attempts=attempts)
        instance = list(contexts[0].values())[0]
        for name in ("selectExclusively", "select"):
            fn = getattr(obj, name, None)
            if not callable(fn):
                continue
            try:
                fn(instance)
                attempts.append({"step": "obj.%s" % name, "ok": True})
                cls, _, a = _try_call(obj, ("getClassNameStatic",))
                attempts.extend(a)
                items, more = self._selected_objects(class_name=cls) if cls else (None, [])
                attempts.extend(more)
                if items is None:
                    items, more = self._selected_objects()
                    attempts.extend(more)
                self._write_capabilities(object_access_ok=True,
                                         last_object_access="select_object",
                                         last_guid=str(guid))
                formatted = []
                for item in items:
                    title, _, _ = _try_call(item, ("getTitle", "getDescription"))
                    item_guid, _, _ = _try_call(item, ("getGUID", "getUUID"))
                    formatted.append({"title": title,
                                      "guid": str(item_guid) if item_guid else None})
                return {"selected": formatted, "guid": str(guid)}, attempts
            except Exception as exc:  # noqa: BLE001
                attempts.append({"step": "obj.%s" % name, "ok": False,
                                 "reason": str(exc)})
        raise BridgeError("select_failed", "Dragonfly rejects selected objects", attempts=attempts)

    def _action_export_selected_roi(self, args):
        import numpy as np
        modules, attempts = self._ors()
        roi_class = modules["ors"].ROI.getClassNameStatic()
        objects, more = self._selected_objects(class_name=roi_class)
        attempts.extend(more)
        roi = None
        for obj in objects:
            cls, _, a = _try_call(obj, ("getClassNameStatic",))
            attempts.extend(a)
            if "roi" in str(cls).lower() and "multi" not in str(cls).lower():
                roi = obj
                break
        if roi is None:
            raise BridgeError("nothing_selected", "Please select a Volume ROI", attempts=attempts)
        info, more = self._channel_info(roi)
        attempts.extend(more)
        nx, ny, nz = (int(info["shape_xyz"].get(k) or 0) for k in ("x", "y", "z"))
        box, _, a = _try_call(roi, ("getBoundingBox",), 0)
        attempts.extend(a)
        if box is None:
            raise BridgeError("roi_bbox_unavailable", "Unable to retrieve ROI encirclement box", attempts=attempts)
        wmin, _, a = _try_call(box, ("getSummitmmm",))
        attempts.extend(a)
        wmax, _, a = _try_call(box, ("getSummitppp",))
        attempts.extend(a)
        vmin, _, a = _try_call(roi, ("getWorldToVoxelCoordinates",), wmin)
        attempts.extend(a)
        vmax, _, a = _try_call(roi, ("getWorldToVoxelCoordinates",), wmax)
        attempts.extend(a)
        if vmin is None or vmax is None:
            raise BridgeError("roi_bbox_unavailable", "Unable to convert ROI encirclement box to body", attempts=attempts)
        vmin_xyz = _vec3_to_xyz(vmin)
        vmax_xyz = _vec3_to_xyz(vmax)
        if vmin_xyz is None or vmax_xyz is None:
            raise BridgeError("roi_bbox_unavailable", "ROI body vector not readable", attempts=attempts)
        x0 = max(0, min(nx - 1, int(round(vmin_xyz[0]))))
        y0 = max(0, min(ny - 1, int(round(vmin_xyz[1]))))
        z0 = max(0, min(nz - 1, int(round(vmin_xyz[2]))))
        x1 = max(x0 + 1, min(nx, int(round(vmax_xyz[0])) + 1))
        y1 = max(y0 + 1, min(ny, int(round(vmax_xyz[1])) + 1))
        z1 = max(z0 + 1, min(nz, int(round(vmax_xyz[2])) + 1))
        volume = (z1 - z0) * (y1 - y0) * (x1 - x0)
        max_roi_voxels = int(args.get("max_roi_voxels") or DEFAULT_MAX_CHUNK_VOXELS)
        if volume > max_roi_voxels:
            raise BridgeError(
                "roi_too_large",
                "ROI encirclement box %d bodyware exceeds the maximum ROI read limit of %d for this consultation;"
                "Please read in blocks or use custom 3D ROI import" % (volume, max_roi_voxels),
                attempts=attempts)
        dtype_name, _, _, a = _dtype_name(roi)
        attempts.extend(a)
        expected_voxels, _, a = _try_call(roi, ("getVoxelCount",), 0)
        attempts.extend(a)
        import numpy as np
        mask = np.zeros((z1 - z0, y1 - y0, x1 - x0), dtype=bool)
        tmp_channel = None
        try:
            tmp_channel = modules["ors"].Channel()
            tmp_channel.setAsTemporaryObject()
            for z in range(z0, z1):
                roi.getSubset(0, 0, z, 0, nx - 1, ny - 1, z, 0, tmp_channel, None)
                plane = np.asarray(tmp_channel.getNDArray())
                while plane.ndim > 2 and plane.shape[0] == 1:
                    plane = plane[0]
                plane = np.squeeze(plane)
                if plane.ndim != 2 or plane.shape != (ny, nx):
                    raise BridgeError("roi_slice_shape_mismatch",
                                      "ROI slice shape = %s, Expectation (%d, %d)"
                                      % (plane.shape, ny, nx), attempts=attempts)
                mask[z - z0] = plane[y0:y1, x0:x1].astype(bool)
            attempts.append({"step": "roi.getSubset + getNDArray", "ok": True,
                             "slices": z1 - z0})
        except BridgeError:
            raise
        except Exception as exc:  # noqa: BLE001
            raise BridgeError("roi_raw_data_unavailable", str(exc), attempts=attempts)
        finally:
            if tmp_channel is not None:
                try:
                    tmp_channel.deleteObject()
                    attempts.append({"step": "tmp_channel.deleteObject", "ok": True})
                except Exception as exc:  # noqa: BLE001
                    attempts.append({"step": "tmp_channel.deleteObject", "ok": False,
                                     "reason": str(exc)})
        last_count = int(mask.sum())
        if expected_voxels is not None and last_count != int(expected_voxels):
            raise BridgeError("roi_voxel_count_mismatch",
                              "ROI Mask Count %s does not match getVoxelCount %s"
                              % (last_count, expected_voxels), attempts=attempts)
        if mask.ndim != 3:
            raise BridgeError("roi_mask_shape_invalid", "Mask shape Illegal: %s" % (mask.shape,),
                              attempts=attempts)
        zs = np.flatnonzero(mask.any(axis=(1, 2)))
        if zs.size == 0:
            raise BridgeError("roi_empty", "ROI does not have Z layer in the box", attempts=attempts)
        pz0, pz1 = int(zs.min()), int(zs.max()) + 1
        # Tighten Y/X over the complete 3-D mask, not just the first slice.
        any_xy = mask.any(axis=0)
        ys, xs = np.nonzero(any_xy)
        if ys.size == 0:
            raise BridgeError("roi_empty", "ROI has no body in the box.", attempts=attempts)
        py0, py1 = int(ys.min()), int(ys.max()) + 1
        px0, px1 = int(xs.min()), int(xs.max()) + 1
        tight = np.ascontiguousarray(mask[pz0:pz1, py0:py1, px0:px1])
        y0, y1 = y0 + py0, y0 + py1
        x0, x1 = x0 + px0, x0 + px1
        z0, z1 = z0 + pz0, z0 + pz1
        attempts.append({"step": "tighten_roi_bbox", "ok": True,
                         "bbox": [[z0, z1], [y0, y1], [x0, x1]]})
        plane_mask = tight[0]
        extruded = np.broadcast_to(plane_mask, tight.shape)
        is_extruded = bool(np.array_equal(tight, extruded))
        if is_extruded:
            runs = _runs_from_mask(plane_mask)
            runs3d = None
        else:
            runs3d = []
            for local_z in range(tight.shape[0]):
                for local_y in range(tight.shape[1]):
                    row = tight[local_z, local_y]
                    if not row.any():
                        continue
                    padded = np.concatenate(([False], row, [False]))
                    changes = np.flatnonzero(padded[1:] != padded[:-1])
                    for start, end in zip(changes[0::2], changes[1::2]):
                        runs3d.append([int(local_z), int(local_y), int(start),
                                       int(end - start)])
                    if len(runs3d) > MAX_ROI_RUNS:
                        raise BridgeError("roi_too_complex",
                                          "ROI 3D runs in excess of the maximum %d" % MAX_ROI_RUNS,
                                          attempts=attempts)
            runs = None
        self._write_capabilities(object_access_ok=True, last_object_access="export_selected_roi",
                                 last_roi_guid=info.get("guid"))
        return {"guid": info.get("guid"), "title": info.get("title"),
                "class": info.get("class"), "shape_zyx": [nz, ny, nx],
                "bbox_zyx_half_open": [[z0, z1], [y0, y1], [x0, x1]],
                "mask_rle": runs, "mask_rle_3d": runs3d,
                "mask_is_xy_extruded": is_extruded,
                "voxel_count": int(mask.sum()),
                "mask_dtype": "uint8_from_getNDArray",
                "spacing_xyz_m": info.get("spacing_xyz_m"),
                "origin_xyz_m": info.get("origin_xyz_m"),
                "source_modified": False}, attempts

    def _action_create_roi_from_mask(self, args):
        import numpy as np
        modules, attempts = self._ors()
        guid = args.get("guid")
        bbox = args.get("bbox_zyx_half_open")
        runs = args.get("mask_rle")
        runs3d = args.get("mask_rle_3d")
        if not guid:
            raise BridgeError("bad_request", "create_roi_from_mask Require source Channel guid")
        if not (isinstance(bbox, list) and len(bbox) == 3):
            raise BridgeError("bad_request", "bbox_zyx_half_open required")
        (z0, z1), (y0, y1), (x0, x1) = (list(map(int, v)) for v in bbox)
        try:
            source = modules["orsObj"](str(guid))
            attempts.append({"step": "orsObj(source_guid)", "ok": True})
        except Exception as exc:  # noqa: BLE001
            raise BridgeError("object_lookup_failed", str(exc), attempts=attempts)
        source_info, more = self._channel_info(source)
        attempts.extend(more)
        nx, ny, nz = (int(source_info["shape_xyz"].get(k) or 0) for k in ("x", "y", "z"))
        if not (0 <= z0 < z1 <= nz and 0 <= y0 < y1 <= ny and 0 <= x0 < x1 <= nx):
            raise BridgeError("bad_request", "bbox exceeding source Channel")
        if runs3d is not None:
            if not isinstance(runs3d, list) or not runs3d:
                raise BridgeError("bad_request", "mask_rle_3d must be a non-empty list")
            dz, dy = z1 - z0, y1 - y0
            for run in runs3d:
                if not isinstance(run, list) or len(run) != 4:
                    raise BridgeError("bad_request", "mask_rle_3d Each shall be [z, y, x, length]")
                lz, ly, sx, ln = (int(v) for v in run)
                if not (0 <= lz < dz and 0 <= ly < dy and 0 <= sx < x1 - x0
                        and ln > 0 and sx + ln <= x1 - x0):
                    raise BridgeError("bad_request", "mask_rle_3d run Cross-border: %r" % (run,))
            mask = None
        else:
            mask = _mask_from_runs(runs, y1 - y0, x1 - x0)
            if not mask.any():
                raise BridgeError("bad_request", "mask_rle is empty")
        try:
            roi = modules["ors"].ROI()
            _, copy_method, a = _try_call(roi, ("copyShapeFromStructuredGrid",), source)
            attempts.extend(a)
            if copy_method is None:
                raise BridgeError("roi_geometry_failed", "copyShapeFromStructuredGrid not available")
            count = 0
            if runs3d is not None:
                for lz, ly, sx, ln in runs3d:
                    first = (x0 + int(sx)) + nx * ((y0 + int(ly)) + ny * (z0 + int(lz)))
                    last = first + int(ln) - 1
                    roi.addVoxelInterval(first, last)
                    count += int(ln)
            else:
                for z in range(z0, z1):
                    for y in range(y0, y1):
                        row = mask[y - y0]
                        if not row.any():
                            continue
                        padded = np.concatenate(([False], row, [False]))
                        changes = np.flatnonzero(padded[1:] != padded[:-1])
                        for start, end in zip(changes[0::2], changes[1::2]):
                            first = x0 + int(start) + nx * (y + ny * z)
                            last = x0 + int(end) - 1 + nx * (y + ny * z)
                            roi.addVoxelInterval(first, last)
                            count += int(end - start)
            attempts.append({"step": "roi.addVoxelInterval", "ok": True, "voxels": count})
        except BridgeError:
            raise
        except Exception as exc:  # noqa: BLE001
            raise BridgeError("roi_create_failed", str(exc), attempts=attempts)
        name = str(args.get("name") or "FRReact_derived_roi")
        _, _, a = _try_call(roi, ("setTitle",), name)
        attempts.extend(a)
        _, _, a = _try_call(roi, ("setWillBeDisplayed",), True)
        attempts.extend(a)
        _, _, a = _try_call(roi, ("setIsVisible",), True)
        attempts.extend(a)
        info, more = self._channel_info(roi)
        self._write_capabilities(roi_created=True, last_roi_guid=info.get("guid"),
                                 object_access_ok=True)
        return {"created": True, "name": name, "roi": info,
                "source_guid": str(guid), "source_modified": False,
                "voxels": count}, attempts + more

    def _action_export_roi_subsample(self, args):
        from array import array
        modules, attempts = self._ors()
        request_id = str(args.get("request_id") or uuid.uuid4().hex)
        out_dir = os.path.join(self.exchange_dir, "output", request_id)
        if not _is_within(os.path.join(self.exchange_dir, "output"), out_dir):
            raise BridgeError("path_rejected", "Output path crossed.")
        os.makedirs(out_dir, exist_ok=True)
        guid = args.get("guid")
        bbox = args.get("bbox_zyx_half_open")
        if not guid:
            raise BridgeError("bad_request", "export_roi_subsample requires guid")
        if not (isinstance(bbox, list) and len(bbox) == 3):
            raise BridgeError("bad_request", "bbox_zyx_half_open required")
        (z0, z1), (y0, y1), (x0, x1) = bbox
        volume = (z1 - z0) * (y1 - y0) * (x1 - x0)
        if volume <= 0 or volume > 32768:
            raise BridgeError("bad_request", "Small block prime numbers must be between 1.32768")
        try:
            channel = modules["orsObj"](str(guid))
            attempts.append({"step": "orsObj(source_guid)", "ok": True})
        except Exception as exc:  # noqa: BLE001
            raise BridgeError("object_lookup_failed", str(exc), attempts=attempts)
        values = array("f")
        try:
            for z in range(int(z0), int(z1)):
                for y in range(int(y0), int(y1)):
                    for x in range(int(x0), int(x1)):
                        values.append(float(channel.getValueAsDoubleAtIndex(x, y, z, 0)))
            attempts.append({"step": "channel.getValueAsDoubleAtIndex", "ok": True,
                             "voxels": len(values)})
        except Exception as exc:  # noqa: BLE001
            raise BridgeError("voxel_read_failed", str(exc), attempts=attempts)
        raw_path = os.path.join(out_dir, "subset_float32.raw")
        with open(raw_path, "xb") as f:
            f.write(values.tobytes())
        # Re-read the file and compare fixed sample voxels against fresh native calls.
        with open(raw_path, "rb") as f:
            raw_bytes = f.read()
        file_values = array("f")
        file_values.frombytes(raw_bytes)
        checks = []
        for idx in sorted({0, len(values) // 2, len(values) - 1}):
            z = z0 + idx // ((y1 - y0) * (x1 - x0))
            rem = idx % ((y1 - y0) * (x1 - x0))
            y = y0 + rem // (x1 - x0)
            x = x0 + rem % (x1 - x0)
            live = float(channel.getValueAsDoubleAtIndex(x, y, z, 0))
            checks.append({"index": idx, "x": x, "y": y, "z": z,
                           "file": file_values[idx], "native": live,
                           "equal": file_values[idx] == live})
        all_equal = all(item["equal"] for item in checks)
        native_values = list(values)
        meta = {"request_id": request_id, "source_guid": str(guid),
                "bbox_zyx_half_open": bbox, "shape_zyx": [z1 - z0, y1 - y0, x1 - x0],
                "dtype": "float32-le", "order": "ZYX/C", "bytes": len(raw_bytes),
                "array_file": "subset_float32.raw",
                "native_values_zyx": native_values,
                "value_checks": checks, "file_matches_native_samples": all_equal,
                "exported_at": _now(),
                "note": ("Read and export from Dragonfly original to point; native_values_zyx is the same as array "
                         "ZYX/C sequences for the client to independently read back to all vivos.")}
        _atomic_write_json(os.path.join(out_dir, "subset_meta.json"), meta)
        self._write_capabilities(export_ok=True, last_export=request_id,
                                 last_export_matches=all_equal)
        return {"out_dir": out_dir, "meta": meta}, attempts

    # ---------------------------------------------------- native capabilities
    def _native_api_table(self, ors):
        def has_method(cls, name):
            return callable(getattr(cls, name, None)) if cls is not None else False

        roi = getattr(ors, "ROI", None)
        multi = getattr(ors, "MultiROI", None)
        threshold = getattr(ors, "ThresholdHelper", None)
        watershed = getattr(ors, "Watershed", None)
        api = {
            "roi": {
                "available": bool(roi and has_method(roi, "getVoxelCount")),
                "class": getattr(roi, "__name__", None),
                "methods": {name: has_method(roi, name) for name in (
                    "getVoxelCount", "removeAllVoxelsIfNotInRange",
                    "removeAllVoxelsIfInRange", "getIntersectionWithROI",
                    "getUnionWithROI", "getReversed", "getConnectedComponent",
                    "getAsMultiROI", "addToVolumeROI")},
            },
            "multi_roi": {
                "available": bool(multi and has_method(multi, "getLabelSize")),
                "class": getattr(multi, "__name__", None),
                "methods": {name: has_method(multi, name) for name in (
                    "getLabelSize", "getLabelCount", "getNonEmptyLabels",
                    "getAsArray", "getAsChannelWithLabelOffset",
                    "addToVolumeROI", "setLabelName")},
            },
            "threshold_helper": {
                "available": bool(threshold and has_method(threshold, "getOtsuThreshold")),
                "class": getattr(threshold, "__name__", None),
                "methods": {name: has_method(threshold, name) for name in (
                    "getOtsuThreshold", "getOtsuThresholdGivenRange",
                    "getGaussianThreshold")},
            },
            "watershed": {
                "available": bool(watershed and has_method(watershed, "compute")),
                "class": getattr(watershed, "__name__", None),
                "methods": {name: has_method(watershed, name) for name in (
                    "compute", "setInputChannelAndWorkingArea", "setVolumeROI",
                    "setMaskROI", "computeAdaptiveSeedsFromROI")},
            },
            "roi_boolean": {
                "available": bool(roi and has_method(roi, "getUnionWithROI")
                                  and has_method(roi, "getIntersectionWithROI")),
            },
            "connected_components": {
                "available": bool(roi and has_method(roi, "getConnectedComponent")),
            },
        }
        return api

    def _action_native_capabilities(self, args):
        modules, attempts = self._ors()
        ors = modules["ors"]
        classes, plugin_evidence = _plugin_classes()
        attempts.append(plugin_evidence)
        tool_table = _plugin_tool_table(classes)
        api = self._native_api_table(ors)
        version = {}
        for key, names in (
                ("major", ("getMajorVersion",)),
                ("build", ("getBuildNumber",)),
                ("dll", ("getDLLVersion",))):
            value, method, a = _try_call(ors.Model, names)
            attempts.extend(a)
            version[key] = value if method else None
        license_expiry = None
        license_error = None
        try:
            value, method, a = _try_call(ors.Model, ("getLicenseExpiry",))
            attempts.extend(a)
            if method:
                license_expiry = value
        except Exception as exc:  # noqa: BLE001
            license_error = "%s: %s" % (type(exc).__name__, exc)
        result = {
            "schema": "frlbm.dragonfly.native_capabilities/1",
            "host": {
                "pid": os.getpid(),
                "executable": sys.executable,
                "in_dragonfly_process": bool(self.host_kind == "plugin" or
                                             self.plugin_instance is not None),
            },
            "dragonfly": {
                "version": version,
                "ors_model_file": getattr(ors, "__file__", None),
                "license": {
                    "expiry": license_expiry,
                    "error": license_error,
                    "note": "Only read expired information; no license key, account number or active string is exported.",
                },
            },
            "api": api,
            "plugins": tool_table,
            "algorithms": _native_algorithm_table(tool_table, api),
            "evidence": {
                "plugin_enumeration": plugin_evidence,
                "api_methods_checked_by_getattr": True,
                "note": ("The presence of plugin is not equal to a licence; the algorithm status distinction is parametrical API,"
                         "Original interactive and unconnected. heartbeat does not itself provide proof of capability."),
            },
        }
        self._write_capabilities(native_capabilities=result,
                                 native_capabilities_checked=True)
        return result, attempts

    def _action_list_rois(self, args):
        modules, attempts = self._ors()
        ors = modules["ors"]
        items = []
        limit = max(1, min(500, int(args.get("limit") or 200)))
        try:
            instances = list(ors.ROI.getAllInstances() or [])
            attempts.append({"step": "ROI.getAllInstances", "ok": True,
                             "count": len(instances)})
        except Exception as exc:  # noqa: BLE001
            raise BridgeError("roi_enumeration_failed", str(exc), attempts=attempts)
        for roi in instances[:limit]:
            try:
                info, more = self._channel_info(roi)
                attempts.extend(more)
                count, _, a = _try_call(roi, ("getVoxelCount",), 0)
                attempts.extend(a)
                info["voxel_count"] = int(count) if count is not None else None
                info["object_kind"] = "ROI"
                items.append(info)
            except Exception as exc:  # noqa: BLE001
                attempts.append({"step": "roi_info", "ok": False,
                                 "reason": str(exc)})
        return {"count": len(items), "items": items}, attempts

    def _label_summary(self, multi, limit=512):
        import numpy as np
        attempts = []
        labels = []
        try:
            labels_obj = multi.getNonEmptyLabels(None)
            if labels_obj is not None:
                labels = [int(v) for v in labels_obj]
                attempts.append({"step": "MultiROI.getNonEmptyLabels", "ok": True,
                                 "count": len(labels)})
        except Exception as exc:  # noqa: BLE001
            attempts.append({"step": "MultiROI.getNonEmptyLabels", "ok": False,
                             "reason": str(exc)})
        if not labels:
            try:
                count = int(multi.getLabelCount())
                labels = list(range(1, count + 1))
                attempts.append({"step": "MultiROI.getLabelCount fallback", "ok": True,
                                 "count": count})
            except Exception as exc:  # noqa: BLE001
                attempts.append({"step": "MultiROI.getLabelCount", "ok": False,
                                 "reason": str(exc)})
                return {"labels": [], "truncated": False}, attempts
        records = []
        for label in labels[:limit]:
            try:
                size = int(multi.getLabelSize(int(label)))
                name = None
                if callable(getattr(multi, "getLabelName", None)):
                    name = multi.getLabelName(int(label))
                if size > 0:
                    records.append({"label": int(label), "voxel_count": size,
                                    "name": name})
            except Exception as exc:  # noqa: BLE001
                attempts.append({"step": "MultiROI.getLabelSize", "ok": False,
                                 "label": int(label), "reason": str(exc)})
        records.sort(key=lambda item: item["voxel_count"], reverse=True)
        return {"labels": records, "truncated": len(labels) > limit,
                "label_count": len(labels)}, attempts

    def _action_list_multirois(self, args):
        modules, attempts = self._ors()
        ors = modules["ors"]
        items = []
        limit = max(1, min(200, int(args.get("limit") or 100)))
        try:
            instances = list(ors.MultiROI.getAllInstances() or [])
            attempts.append({"step": "MultiROI.getAllInstances", "ok": True,
                             "count": len(instances)})
        except Exception as exc:  # noqa: BLE001
            raise BridgeError("multiroi_enumeration_failed", str(exc),
                              attempts=attempts)
        for multi in instances[:limit]:
            try:
                info, more = self._channel_info(multi)
                attempts.extend(more)
                labels, more = self._label_summary(multi)
                attempts.extend(more)
                info.update({"object_kind": "MultiROI", **labels})
                items.append(info)
            except Exception as exc:  # noqa: BLE001
                attempts.append({"step": "multiroi_info", "ok": False,
                                 "reason": str(exc)})
        return {"count": len(items), "items": items}, attempts

    def _load_native_object(self, modules, guid, expected=None):
        try:
            obj = modules["orsObj"](str(guid))
        except Exception as exc:  # noqa: BLE001
            raise BridgeError("object_lookup_failed", str(exc))
        if expected:
            cls = str(getattr(obj, "getClassNameStatic", lambda: "")()).lower()
            if expected.lower() not in cls:
                raise BridgeError("object_type_mismatch",
                                  "Expectation %s, Actual %s" % (expected, cls))
        return obj

    def _new_bbox_roi(self, ors, source, bbox, name, source_roi=None,
                      max_voxels=DEFAULT_MAX_NATIVE_VOXELS):
        attempts = []
        (z0, z1), (y0, y1), (x0, x1) = (list(map(int, v)) for v in bbox)
        nx = int(source.getXSize())
        ny = int(source.getYSize())
        nz = int(source.getZSize())
        if not (0 <= z0 < z1 <= nz and 0 <= y0 < y1 <= ny and 0 <= x0 < x1 <= nx):
            raise BridgeError("bad_request", "bbox Beyond Source Object")
        volume = (z1 - z0) * (y1 - y0) * (x1 - x0)
        if volume > int(max_voxels):
            raise BridgeError("roi_too_large",
                              "Native analysis ROI %d body matter exceeding upper limit %d; please reduce bbox"
                              % (volume, int(max_voxels)))
        roi = ors.ROI()
        try:
            roi.copyShapeFromStructuredGrid(source)
            attempts.append({"step": "ROI.copyShapeFromStructuredGrid", "ok": True})
        except Exception as exc:  # noqa: BLE001
            raise BridgeError("roi_geometry_failed", str(exc), attempts=attempts)
        try:
            for z in range(z0, z1):
                for y in range(y0, y1):
                    first = x0 + nx * (y + ny * z)
                    last = x1 - 1 + nx * (y + ny * z)
                    roi.addVoxelInterval(first, last)
            attempts.append({"step": "ROI.addVoxelInterval", "ok": True,
                             "rows": (z1 - z0) * (y1 - y0)})
        except Exception as exc:  # noqa: BLE001
            raise BridgeError("roi_voxel_api_failed", str(exc), attempts=attempts)
        if source_roi is not None:
            result, method, a = _try_call(roi, ("getIntersectionWithROI",),
                                          source_roi, roi)
            attempts.extend(a)
            if method is None:
                raise BridgeError("roi_boolean_failed",
                                  "Dragonfly ROI. getIntersectionWithROI is not available",
                                  attempts=attempts)
            if result is not None:
                roi = result
            attempts.append({"step": "ROI.intersect_with_source_roi", "ok": True})
        _try_call(roi, ("setTitle",), str(name))
        _try_call(roi, ("setWillBeDisplayed",), True)
        _try_call(roi, ("setIsVisible",), True)
        return roi, attempts

    def _roi_result(self, roi, attempts, extra=None):
        info, more = self._channel_info(roi)
        attempts.extend(more)
        count, _, a = _try_call(roi, ("getVoxelCount",), 0)
        attempts.extend(a)
        info["voxel_count"] = int(count) if count is not None else None
        payload = {"roi": info, "voxel_count": info["voxel_count"],
                   "source_modified": False, "object_kind": "ROI"}
        if extra:
            payload.update(extra)
        return payload, attempts

    def _action_native_threshold_roi(self, args):
        modules, attempts = self._ors()
        ors = modules["ors"]
        guid = args.get("channel_guid")
        bbox = args.get("bbox_zyx_half_open")
        if not guid or not bbox:
            raise BridgeError("bad_request",
                              "native_threshold_roi requires channel_guid and bbox")
        source = self._load_native_object(modules, guid, "channel")
        source_roi = None
        if args.get("source_roi_guid"):
            source_roi = self._load_native_object(modules, args["source_roi_guid"],
                                                   "roi")
        lower = float(args.get("lower", 0.0))
        upper = float(args.get("upper", 65535.0))
        if not upper > lower:
            raise BridgeError("bad_request", "Threshold must be upper > lower")
        mode = str(args.get("mode") or "inside")
        roi, more = self._new_bbox_roi(
            ors, source, bbox, args.get("name") or "FRReact_native_threshold",
            source_roi=source_roi,
            max_voxels=int(args.get("max_roi_voxels") or DEFAULT_MAX_NATIVE_VOXELS))
        attempts.extend(more)
        try:
            if mode == "outside":
                roi.removeAllVoxelsIfInRange(0, lower, upper, source)
            else:
                roi.removeAllVoxelsIfNotInRange(0, lower, upper, source)
            attempts.append({"step": "ROI.removeAllVoxelsIf%sRange" %
                             ("In" if mode == "outside" else "NotIn"),
                             "ok": True, "lower": lower, "upper": upper,
                             "mode": mode})
        except Exception as exc:  # noqa: BLE001
            raise BridgeError("native_threshold_failed", str(exc),
                              attempts=attempts)
        payload, more = self._roi_result(
            roi, attempts, {"algorithm": "native_threshold",
                            "lower": lower, "upper": upper, "mode": mode,
                            "source_guid": str(guid)})
        self._write_capabilities(native_threshold_ok=True,
                                 native_last_roi=(payload["roi"] or {}).get("guid"))
        return payload, attempts + more

    def _action_native_local_otsu(self, args):
        modules, attempts = self._ors()
        ors = modules["ors"]
        guid = args.get("channel_guid")
        bbox = args.get("bbox_zyx_half_open")
        if not guid or not bbox:
            raise BridgeError("bad_request",
                              "native_local_otsu requires channel_guid and bbox")
        source = self._load_native_object(modules, guid, "channel")
        source_roi = None
        if args.get("source_roi_guid"):
            source_roi = self._load_native_object(modules, args["source_roi_guid"],
                                                   "roi")
        domain, more = self._new_bbox_roi(
            ors, source, bbox, args.get("name") or "FRReact_native_otsu_domain",
            source_roi=source_roi,
            max_voxels=int(args.get("max_roi_voxels") or DEFAULT_MAX_NATIVE_VOXELS))
        attempts.extend(more)
        bins = max(2, min(4096, int(args.get("bins") or 256)))
        range_min = args.get("range_min")
        range_max = args.get("range_max")
        if range_min is not None and range_max is not None:
            threshold, method, a = _try_call(
                ors.ThresholdHelper, ("getOtsuThresholdGivenRange",),
                source, domain, 0, float(range_min), float(range_max), 0, bins)
        else:
            threshold, method, a = _try_call(
                ors.ThresholdHelper, ("getOtsuThreshold",),
                source, domain, 0, 0, bins)
        attempts.extend(a)
        if method is None or threshold is None:
            raise BridgeError("local_otsu_failed",
                              "ThresholdHelper. getOtsuThreshold failed to return the threshold",
                              attempts=attempts)
        threshold = float(threshold)
        select = str(args.get("select") or "below")
        try:
            if select == "above":
                domain.removeAllVoxelsIfInRange(0, -1.0e30, threshold, source)
            else:
                domain.removeAllVoxelsIfNotInRange(0, -1.0e30, threshold, source)
            attempts.append({"step": "ROI.threshold_on_otsu", "ok": True,
                             "threshold": threshold, "select": select})
        except Exception as exc:  # noqa: BLE001
            raise BridgeError("local_otsu_threshold_failed", str(exc),
                              attempts=attempts)
        payload, more = self._roi_result(
            domain, attempts, {"algorithm": "native_local_otsu",
                               "otsu_threshold": threshold, "bins": bins,
                               "range_min": range_min, "range_max": range_max,
                               "select": select, "source_guid": str(guid)})
        self._write_capabilities(native_local_otsu_ok=True,
                                 native_last_roi=(payload["roi"] or {}).get("guid"))
        return payload, attempts + more

    def _action_native_roi_boolean(self, args):
        modules, attempts = self._ors()
        ors = modules["ors"]
        a_guid = args.get("roi_a_guid")
        b_guid = args.get("roi_b_guid")
        operation = str(args.get("operation") or "intersection")
        if not a_guid:
            raise BridgeError("bad_request", "native_roi_boolean requires roi_a_guid")
        a = self._load_native_object(modules, a_guid, "roi")
        b = self._load_native_object(modules, b_guid, "roi") if b_guid else None
        if operation not in ("union", "intersection", "difference", "reverse"):
            raise BridgeError("bad_request", "operation It must be. union/intersection/difference/reverse")
        out = ors.ROI()
        out.copyShapeFromStructuredGrid(a)
        try:
            if operation == "union":
                result, method, more = _try_call(a, ("getUnionWithROI",), b, 0, out)
            elif operation == "intersection":
                result, method, more = _try_call(a, ("getIntersectionWithROI",), b, out)
            elif operation == "difference":
                reversed_b, method, more = _try_call(b, ("getReversed",), None)
                attempts.extend(more)
                if method is None or reversed_b is None:
                    raise BridgeError("roi_boolean_failed",
                                      "Unable to retrieve reverse mask for ROIB", attempts=attempts)
                result, method, more = _try_call(a, ("getIntersectionWithROI",),
                                                 reversed_b, out)
            else:
                result, method, more = _try_call(a, ("getReversed",), out)
            attempts.extend(more)
            if method is None:
                raise BridgeError("roi_boolean_failed",
                                  "Dragonfly ROI Boolean not available", attempts=attempts)
            if result is not None:
                out = result
        except BridgeError:
            raise
        except Exception as exc:  # noqa: BLE001
            raise BridgeError("roi_boolean_failed", str(exc), attempts=attempts)
        _try_call(out, ("setTitle",), args.get("name") or ("FRReact_%s" % operation))
        _try_call(out, ("setWillBeDisplayed",), True)
        payload, more = self._roi_result(out, attempts,
                                         {"algorithm": "native_roi_boolean",
                                          "operation": operation,
                                          "roi_a_guid": str(a_guid),
                                          "roi_b_guid": str(b_guid) if b_guid else None})
        return payload, attempts + more

    def _action_native_connected_components(self, args):
        modules, attempts = self._ors()
        ors = modules["ors"]
        guid = args.get("roi_guid")
        if not guid:
            raise BridgeError("bad_request", "native_connected_components requires roi_guid")
        roi = self._load_native_object(modules, guid, "roi")
        consider = bool(args.get("consider_diagonal", False))
        multi, method, more = _try_call(
            roi, ("getConnectedComponent",), 0, consider, None, None)
        attempts.extend(more)
        if method is None or multi is None:
            raise BridgeError("connected_components_failed",
                              "ROI. getConnectedComponent did not return MultiROI",
                              attempts=attempts)
        _try_call(multi, ("setTitle",),
                  args.get("name") or "FRReact_native_components")
        labels, more = self._label_summary(multi, limit=512)
        attempts.extend(more)
        payload = {"algorithm": "native_connected_components",
                   "source_roi_guid": str(guid),
                   "multi_roi": None, "labels": labels,
                   "label_count": labels.get("label_count"),
                   "consider_diagonal": consider,
                   "source_modified": False}
        info, more = self._channel_info(multi)
        attempts.extend(more)
        payload["multi_roi"] = info
        extract = args.get("extract_label")
        if extract is not None:
            out = ors.ROI()
            out.copyShapeFromStructuredGrid(roi)
            try:
                multi.addToVolumeROI(out, int(extract))
                _try_call(out, ("setTitle",),
                          args.get("extract_name") or
                          ("FRReact_component_%s" % int(extract)))
                _try_call(out, ("setWillBeDisplayed",), True)
                _try_call(out, ("setIsVisible",), True)
                attempts.append({"step": "MultiROI.addToVolumeROI", "ok": True,
                                 "label": int(extract)})
            except Exception as exc:  # noqa: BLE001
                raise BridgeError("component_extract_failed", str(exc),
                                  attempts=attempts)
            extracted, more = self._roi_result(out, attempts,
                                                {"extracted_label": int(extract)})
            payload["extracted_roi"] = extracted["roi"]
        self._write_capabilities(native_connected_components_ok=True)
        return payload, attempts + more

    def _action_native_roi_to_multiroi(self, args):
        modules, attempts = self._ors()
        ors = modules["ors"]
        guid = args.get("roi_guid")
        if not guid:
            raise BridgeError("bad_request", "native_roi_to_multiroi requires roi_guid")
        roi = self._load_native_object(modules, guid, "roi")
        multi, method, more = _try_call(roi, ("getAsMultiROI",), None, None)
        attempts.extend(more)
        if method is None or multi is None:
            raise BridgeError("multiroi_creation_failed",
                              "ROI. getAsMultiROI did not return MultiROI", attempts=attempts)
        _try_call(multi, ("setTitle",),
                  args.get("name") or "FRReact_native_multiroi")
        labels, more = self._label_summary(multi)
        attempts.extend(more)
        info, more = self._channel_info(multi)
        attempts.extend(more)
        return {"algorithm": "native_roi_to_multiroi", "source_roi_guid": str(guid),
                "multi_roi": info, "labels": labels,
                "source_modified": False}, attempts + more

    def _action_native_export_multiroi(self, args):
        import numpy as np
        modules, attempts = self._ors()
        ors = modules["ors"]
        guid = args.get("multi_roi_guid")
        if not guid:
            raise BridgeError("bad_request", "native_export_multiroi requires multi_roi_guid")
        multi = self._load_native_object(modules, guid, "multiroi")
        info, more = self._channel_info(multi)
        attempts.extend(more)
        nx, ny, nz = (int(info["shape_xyz"].get(k) or 0) for k in ("x", "y", "z"))
        volume = nx * ny * nz
        max_voxels = int(args.get("max_voxels") or DEFAULT_MAX_NATIVE_VOXELS)
        if volume > max_voxels:
            raise BridgeError("multiroi_too_large",
                              "MultiROI %d Phenomenons above the readout limit %d"
                              % (volume, max_voxels), attempts=attempts)
        channel, method, more = _try_call(
            multi, ("getAsChannelWithLabelOffset",), 0, None)
        attempts.extend(more)
        if method is None or channel is None:
            raise BridgeError("multiroi_export_failed",
                              "getAsChannelWithLabelOffset failed to return Channel",
                              attempts=attempts)
        try:
            array = np.asarray(channel.getNDArray(), dtype=np.uint32)
            while array.ndim > 3 and array.shape[0] == 1:
                array = array[0]
            if array.shape != (nz, ny, nx):
                raise BridgeError("multiroi_shape_mismatch",
                                  "Tab array shape = %s, expected %s"
                                  % (array.shape, (nz, ny, nx)), attempts=attempts)
            request_id = str(args.get("request_id") or uuid.uuid4().hex)
            out_dir = os.path.join(self.exchange_dir, "output", request_id)
            if not _is_within(os.path.join(self.exchange_dir, "output"), out_dir):
                raise BridgeError("path_rejected", "Output path crossed.")
            os.makedirs(out_dir, exist_ok=True)
            raw_path = os.path.join(out_dir, "labels_uint32.raw")
            payload = np.ascontiguousarray(
                array.astype(np.dtype("<u4"), copy=False)).tobytes(order="C")
            with open(raw_path, "xb") as handle:
                handle.write(payload)
        except BridgeError:
            raise
        except Exception as exc:  # noqa: BLE001
            raise BridgeError("multiroi_export_failed", str(exc), attempts=attempts)
        finally:
            try:
                channel.deleteObject()
            except Exception:  # noqa: BLE001
                pass
        labels, more = self._label_summary(multi)
        attempts.extend(more)
        meta = {"request_id": request_id, "multi_roi_guid": str(guid),
                "source_title": info.get("title"),
                "shape_zyx": [nz, ny, nx], "dtype": "uint32", "endianness": "<",
                "array_file": "labels_uint32.raw", "bytes": len(payload),
                "sha256": hashlib.sha256(payload).hexdigest(),
                "labels": labels, "spacing_xyz_m": info.get("spacing_xyz_m"),
                "origin_xyz_m": info.get("origin_xyz_m"),
                "source_modified": False,
                "note": "Exported by MultiROI. getAsChannelWithLabelOffset + getNDArray; label value is not CT greyscale."}
        _atomic_write_json(os.path.join(out_dir, "labels_meta.json"), meta)
        return {"out_dir": out_dir, "meta": meta}, attempts

    def _action_open_native_tool(self, args):
        from PyQt6.QtCore import QTimer
        tool = str(args.get("tool") or "")
        if tool not in NATIVE_TOOL_SPECS:
            raise BridgeError("bad_request",
                              "Only fixed allowlist It’s... native tool Available: %s"
                              % sorted(NATIVE_TOOL_SPECS))
        modules, attempts = self._ors()
        classes, evidence = _plugin_classes()
        attempts.append(evidence)
        cls = _find_plugin_class(classes, NATIVE_TOOL_SPECS[tool]["prefix"])
        if cls is None:
            raise BridgeError("native_tool_unavailable",
                              "Dragonfly Unmounted Plugin %s" % tool, attempts=attempts)
        spec = NATIVE_TOOL_SPECS[tool]
        channel_guid = str(args.get("channel_guid") or "")
        roi_guid = str(args.get("roi_guid") or "")
        channel = None
        if spec["startup"] == "channels":
            guid = channel_guid
            if not guid:
                raise BridgeError("bad_request",
                                  "Segmentation Wizard requires the current Channel guid")
            channel = self._load_native_object(modules, guid, "channel")
            if not callable(getattr(cls, "startupFromChannels", None)):
                raise BridgeError("native_tool_unavailable",
                                  "Plugin Missing startupFromChannels", attempts=attempts)
        elif not callable(getattr(cls, "startupDefault", None)):
            raise BridgeError("native_tool_unavailable",
                              "Plugin Missing startupDefault", attempts=attempts)
        state = {"tool": tool, "plugin_class": cls.__name__,
                 "requested_at": _now(), "scheduled": True,
                 "opened": False, "error": None,
                 "channel_guid": channel_guid, "roi_guid": roi_guid}
        if roi_guid:
            try:
                selected, more = self._action_select_object({"guid": roi_guid})
                attempts.extend(more)
                state["roi_selected"] = bool(selected.get("selected"))
            except Exception as exc:  # noqa: BLE001
                state["roi_selected"] = False
                state["roi_select_error"] = "%s: %s" % (type(exc).__name__, exc)
        self._native_tool_state[tool] = state

        def _launch():
            try:
                if spec["startup"] == "channels":
                    instance = cls.startupFromChannels([channel], True)
                else:
                    instance = cls.startupDefault()
                self._native_tool_refs[tool] = instance
                state.update({"opened": instance is not None,
                              "opened_at": _now(),
                              "instance_class": type(instance).__name__
                              if instance is not None else None})
                # Histographic needs an explicit dataset/ROI pair.  This is
                # input preparation only; the user still performs the actual
                # histogram/brush workflow in the native window.
                if (tool == "histographic_segmentation" and instance is not None
                        and channel_guid and roi_guid):
                    if callable(getattr(instance, "setDatasets", None)):
                        result = instance.setDatasets(
                            channel_guid, channel_guid, 0, 0, roi_guid, 0)
                        state["set_datasets_result"] = result
                        state["input_prepared"] = (result == 0)
                    else:
                        state["input_prepared"] = False
                        state["input_error"] = "instance.setDatasets unavailable"
            except Exception as exc:  # noqa: BLE001
                state.update({"opened": False, "error": "%s: %s"
                              % (type(exc).__name__, exc),
                              "traceback": traceback.format_exc().splitlines()[-5:]})

        QTimer.singleShot(0, _launch)
        self._write_capabilities(native_tool_last_requested=tool)
        return {"scheduled": True, "tool": tool,
                "plugin_class": cls.__name__, "title": spec["title"],
                "note": spec["note"], "channel_guid": channel_guid,
                "roi_guid": roi_guid}, attempts

    def _action_native_tool_status(self, args):
        return {"tools": self._native_tool_state}, []

    def _action_diagnostic_create_channel_from_raw(self, args):
        """Create a read-only test Channel from a raw subset inside the exchange.

        This is a regression harness, not a product import path.  It is used to
        reload a real sample subset after Dragonfly restarts, so native API
        actions can be verified without pretending a missing Channel exists.
        """
        import numpy as np
        modules, attempts = self._ors()
        ors = modules["ors"]
        raw_path = os.path.abspath(str(args.get("raw_path") or ""))
        if not (raw_path and _is_within(self.exchange_dir, raw_path)
                and os.path.isfile(raw_path)):
            raise BridgeError("path_rejected",
                              "diagnostic RAW must be located in the current exchange directory")
        shape = [int(v) for v in (args.get("shape_zyx") or [])]
        if len(shape) != 3 or min(shape) <= 0:
            raise BridgeError("bad_request", "shape_zyx must be three positive integers")
        dtype_name = str(args.get("dtype") or "uint16")
        if dtype_name not in ("uint8", "uint16"):
            raise BridgeError("bad_request", "Diagnosis only supports uint8/uint16")
        expected = int(np.prod(shape, dtype=np.int64)) * np.dtype(dtype_name).itemsize
        if os.path.getsize(raw_path) != expected:
            raise BridgeError("bad_request",
                              "RAW size %d does not match shape/dtype expectations %d"
                              % (os.path.getsize(raw_path), expected))
        nz, ny, nx = shape
        channel = ors.Channel()
        channel.setXSize(nx)
        channel.setYSize(ny)
        channel.setZSize(nz)
        channel.setTSize(1)
        channel.setDataType(2 if dtype_name == "uint16" else 0)
        try:
            if dtype_name == "uint16":
                channel.initializeDataForUSHORT()
            else:
                channel.initializeDataForUCHAR()
            attempts.append({"step": "Channel.initializeDataFor%s"
                             % ("USHORT" if dtype_name == "uint16" else "UCHAR"),
                             "ok": True})
        except Exception as exc:  # noqa: BLE001
            raise BridgeError("channel_initialize_failed", str(exc), attempts=attempts)
        spacing = args.get("spacing_xyz_m") or [1e-6, 1e-6, 1e-6]
        channel.setXSpacing(float(spacing[0]))
        channel.setYSpacing(float(spacing[1]))
        channel.setZSpacing(float(spacing[2]))
        origin = args.get("origin_xyz_m") or [0.0, 0.0, 0.0]
        channel.setOrigin(ors.Vector3(float(origin[0]), float(origin[1]),
                                      float(origin[2])))
        channel.setTitle(str(args.get("title") or "FRReact_diagnostic_channel"))
        _try_call(channel, ("setWillBeDisplayed",), True)
        _try_call(channel, ("setIsVisible",), True)
        arr = np.asarray(channel.getNDArray())
        if arr.shape != (nz, ny, nx):
            raise BridgeError("channel_shape_mismatch",
                              "Dragonfly array shape = %s, expected %s"
                              % (arr.shape, (nz, ny, nx)))
        data = np.memmap(raw_path, dtype=np.dtype(dtype_name).newbyteorder("<"),
                         mode="r", shape=(nz, ny, nx), order="C")
        try:
            arr[...] = data
            attempts.append({"step": "Channel.getNDArray[write]", "ok": True,
                             "shape": list(arr.shape), "dtype": str(arr.dtype)})
        except Exception as exc:  # noqa: BLE001
            raise BridgeError("channel_write_failed", str(exc), attempts=attempts)
        info, more = self._channel_info(channel)
        attempts.extend(more)
        sample = [int(arr[0, 0, 0]), int(arr[nz // 2, ny // 2, nx // 2]),
                  int(arr[-1, -1, -1])]
        self._write_capabilities(object_access_ok=True,
                                 diagnostic_channel_guid=info.get("guid"))
        return {"channel": info, "sample_zyx": sample,
                "raw_path": raw_path, "source_modified": False}, attempts

    def _action_delete_object(self, args):
        """Delete a FRReact-created derived ROI after explicit confirmation.

        The action is deliberately narrow: it accepts only ROI-like Dragonfly
        objects and verifies that the GUID is no longer resolvable afterwards.
        """
        if args.get("confirm") is not True:
            raise BridgeError("confirmation_required",
                              "delete_object requires confirm = true")
        guid = args.get("guid")
        if not guid:
            raise BridgeError("bad_request", "delete_object requires guid")
        modules, attempts = self._ors()
        try:
            obj = modules["orsObj"](str(guid))
            attempts.append({"step": "orsObj(target_guid)", "ok": True})
        except Exception as exc:  # noqa: BLE001
            raise BridgeError("object_lookup_failed", str(exc), attempts=attempts)
        type_name = type(obj).__name__.lower()
        title = ""
        value, _, a = _try_call(obj, ("getTitle",))
        attempts.extend(a)
        if value is not None:
            title = str(value)
        if "roi" not in type_name and "region" not in type_name:
            raise BridgeError(
                "object_type_rejected",
                "Only ROI/Region objects are allowed to be deleted, and the target type is %s" % type(obj).__name__,
                attempts=attempts)
        deleted = False
        for method in ("deleteObject", "removeObject"):
            fn = getattr(obj, method, None)
            if not callable(fn):
                attempts.append({"method": method, "ok": False, "reason": "missing"})
                continue
            try:
                fn()
                attempts.append({"method": method, "ok": True})
                deleted = True
                break
            except Exception as exc:  # noqa: BLE001
                attempts.append({"method": method, "ok": False,
                                 "reason": "%s: %s" % (type(exc).__name__, exc)})
        if not deleted:
            raise BridgeError("delete_failed", "Dragonfly does not provide available deletion methods",
                              attempts=attempts)
        still_there = True
        try:
            modules["orsObj"](str(guid))
        except Exception:  # noqa: BLE001
            still_there = False
        attempts.append({"step": "verify_guid_absent", "ok": not still_there})
        if still_there:
            raise BridgeError("delete_unverified", "GUID can still be parsed after deleting",
                              attempts=attempts)
        return {"deleted": True, "guid": str(guid), "title": title,
                "type": type(obj).__name__}, attempts

    def _action_stop(self, args):
        return {"stopping": True}, []


def start_bridge(exchange_dir=None):
    """Entry point used by the one-step console load."""
    host = DragonflyBridgeHost(exchange_dir).start()
    return host
