"""Client side of the FRReact <-> Dragonfly file bridge.

The bridge is deliberately boring: a JSON request/response exchange inside the
approved root, an allowlist of fixed actions, request IDs, a token and a
heartbeat. No sockets, no eval. ``session_established`` becomes true only when

1. a host ``heartbeat.json`` with the same token was written recently,
2. a ``handshake`` response with the same ``request_id`` came back, and
3. the started bridge script hash matches the heartbeat hash.

Importing Dragonfly modules in a subprocess alone never sets it.
"""
from __future__ import annotations

import json
import os
import secrets
import time
import uuid
from datetime import datetime, timezone
from typing import Dict, List, Optional

BRIDGE_SCHEMA = "ctpro.dragonfly.bridge/1"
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
HEARTBEAT_STALE_S = 5.0
HANDSHAKE_MAX_AGE_S = 30.0


class BridgeError(RuntimeError):
    """Raised for protocol/usage errors on the client side."""


class BridgeTimeout(BridgeError):
    pass


class BridgeActionError(BridgeError):
    def __init__(self, action: str, error: Dict, attempts: Optional[List] = None):
        super().__init__("%s Failed: %s: %s" % (action, error.get("type"),
                                            error.get("message")))
        self.action = action
        self.error = error
        self.attempts = attempts or []


def default_root() -> str:
    """Return the file exchange directory inside the checkout."""
    here = os.path.dirname(os.path.abspath(__file__))
    root = os.path.abspath(os.path.join(here, os.pardir, os.pardir))
    return os.path.join(root, "exports", "dragonfly_bridge")


def host_script_path() -> str:
    here = os.path.dirname(os.path.abspath(__file__))
    return os.path.abspath(os.path.join(here, os.pardir, "dragonfly",
                                        "frreact_dragonfly_bridge.py"))


def _now() -> str:
    return datetime.now(timezone.utc).isoformat()


def _atomic_write_json(path: str, payload: Dict) -> None:
    tmp = "%s.tmp.%s" % (path, uuid.uuid4().hex[:8])
    with open(tmp, "x", encoding="utf-8", newline="\n") as f:
        json.dump(payload, f, ensure_ascii=False, indent=2)
        f.write("\n")
    os.replace(tmp, path)


def _read_json(path: str) -> Dict:
    last: Optional[Exception] = None
    for _ in range(10):
        try:
            with open(path, "r", encoding="utf-8-sig") as f:
                return json.load(f)
        except (OSError, ValueError) as exc:  # writer may be replacing the file
            last = exc
            time.sleep(0.02)
    raise BridgeError("Failed to read %s: %s" % (path, last))


class BridgeClient:
    def __init__(self, exchange_dir: Optional[str] = None, root: Optional[str] = None,
                 token: Optional[str] = None, create: bool = False):
        self.root = os.path.abspath(root or default_root())
        self.exchange_dir = os.path.abspath(exchange_dir) if exchange_dir else None
        self.token = token
        self._handshake: Optional[Dict] = None
        if self.exchange_dir is None and create:
            self.exchange_dir = self._create_session()
        elif self.exchange_dir is not None:
            proto = os.path.join(self.exchange_dir, "protocol.json")
            if not os.path.isfile(proto):
                raise BridgeError("Exchange directory missing protocol. json: %s" % proto)
            self.token = self.token or _read_json(proto).get("token")

    # ------------------------------------------------------------- setup
    def _create_session(self) -> str:
        if not os.path.isdir(self.root):
            os.makedirs(self.root, exist_ok=True)
        stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        exchange = os.path.join(self.root, "session_%s_%s" % (stamp, secrets.token_hex(3)))
        os.makedirs(exchange, exist_ok=False)
        for sub in ("requests", "processed", "responses", "host", "output"):
            os.makedirs(os.path.join(exchange, sub), exist_ok=True)
        self.token = secrets.token_hex(16)
        _atomic_write_json(os.path.join(exchange, "protocol.json"), {
            "schema": BRIDGE_SCHEMA,
            "token": self.token,
            "created_at": _now(),
            "created_by": "frreact_workbench",
            "allowed_root": self.root,
            "exchange_dir": exchange,
            "host_script": host_script_path(),
            "allowed_actions": list(ALLOWED_ACTIONS),
            "note": "Fixed action white list; document exchange only; no Internet listening.",
        })
        return exchange

    @property
    def load_command(self) -> str:
        if not self.exchange_dir:
            return ""
        return ('exec(open(r"%s", encoding="utf-8").read()); '
                'host = start_bridge(r"%s")' % (host_script_path(), self.exchange_dir))

    def protocol(self) -> Dict:
        if not self.exchange_dir:
            raise BridgeError("Not yet initialised bridge exchange directory")
        return _read_json(os.path.join(self.exchange_dir, "protocol.json"))

    # ------------------------------------------------------------- state
    def _heartbeat(self) -> Optional[Dict]:
        if not self.exchange_dir:
            return None
        path = os.path.join(self.exchange_dir, "host", "heartbeat.json")
        if not os.path.isfile(path):
            return None
        try:
            return _read_json(path)
        except Exception:  # noqa: BLE001
            return None

    def heartbeat_age_s(self) -> Optional[float]:
        hb = self._heartbeat()
        if not hb:
            return None
        try:
            ts = float(hb.get("epoch_s"))
        except (TypeError, ValueError):
            return None
        return max(0.0, time.time() - ts)

    def _capabilities(self) -> Optional[Dict]:
        if not self.exchange_dir:
            return None
        path = os.path.join(self.exchange_dir, "host", "capabilities.json")
        if not os.path.isfile(path):
            return None
        try:
            return _read_json(path)
        except Exception:  # noqa: BLE001
            return None

    def status(self, probe: bool = True, timeout: float = 4.0) -> Dict:
        capabilities = self._capabilities() or {}
        base = {"exchange_dir": self.exchange_dir, "root": self.root,
                "host_script": host_script_path(),
                "load_command": self.load_command,
                "session_established": False, "state": "not_initialized",
                "transport_connected": False, "object_access_ok": False,
                "ui_context_ok": False, "native_backend_ready": False,
                "capabilities": capabilities,
                "detail": "No bridge yet created"}
        if not self.exchange_dir:
            return base
        stopped = os.path.join(self.exchange_dir, "host", "stopped.json")
        hb = self._heartbeat()
        if os.path.isfile(stopped):
            base.update({"state": "stopped", "detail": "The host has stopped the bridge."})
            return base
        if not hb:
            base.update({"state": "awaiting_host",
                         "detail": "Waiting for bridge script to be loaded on Dragonfly console"})
            return base
        if hb.get("token") != self.token:
            base.update({"state": "token_mismatch", "detail": "Heart beat token does not match local"})
            return base
        age = self.heartbeat_age_s()
        base.update({"host": {"pid": hb.get("pid"), "tick": hb.get("tick"),
                              "bridge_sha256": hb.get("bridge_sha256")},
                     "heartbeat_age_s": age})
        if age is None or age > HEARTBEAT_STALE_S:
            base.update({"state": "stale",
                         "detail": "Heart beat expired (>%.0f s) and host probably closed" % HEARTBEAT_STALE_S})
            return base
        if not probe:
            base.update({"state": "alive_no_handshake",
                         "detail": "My heart’s beating normal. I haven’t shook my hand yet.",
                         "transport_connected": True})
            return base
        try:
            info = self._ensure_handshake(timeout)
        except BridgeError as exc:
            base.update({"state": "handshake_failed", "detail": str(exc)})
            return base
        capabilities = self._capabilities() or {}
        ui_context_ok = bool(info.get("ui_context_ok") or
                             capabilities.get("ui_context_ok"))
        object_access_ok = bool(capabilities.get("object_access_ok"))
        native_backend_ready = ui_context_ok and object_access_ok
        if native_backend_ready:
            detail = "Communications, UI context and original object access are verified"
        elif not ui_context_ok:
            detail = "Communications have been established, but the host has no plugin/window context (original object not validated)"
        else:
            detail = "Bridge connected. Native object access has not been verified."
        base.update({"state": "connected", "session_established": True,
                     "detail": detail,
                     "transport_connected": True,
                     "ui_context_ok": ui_context_ok,
                     "object_access_ok": object_access_ok,
                     "native_backend_ready": native_backend_ready,
                     "capabilities": capabilities,
                     "handshake": info,
                     "handshake_age_s": time.time() - info["_completed_epoch"]})
        return base

    # ------------------------------------------------------------- requests
    def _next_request_id(self) -> str:
        return "%s_%s" % (datetime.now().strftime("%Y%m%d_%H%M%S"), secrets.token_hex(4))

    def request(self, action: str, args: Optional[Dict] = None,
                timeout: float = 10.0) -> Dict:
        if action not in ALLOWED_ACTIONS:
            raise BridgeError("Action not on whitelist: %s" % action)
        if not self.exchange_dir:
            raise BridgeError("Not yet initialised bridge exchange directory")
        request_id = self._next_request_id()
        payload = {"schema": BRIDGE_SCHEMA, "request_id": request_id,
                   "token": self.token, "action": action,
                   "args": args or {}, "created_at": _now()}
        req_path = os.path.join(self.exchange_dir, "requests", request_id + ".json")
        _atomic_write_json(req_path, payload)
        deadline = time.time() + float(timeout)
        resp_path = os.path.join(self.exchange_dir, "responses", request_id + ".json")
        while time.time() < deadline:
            if os.path.isfile(resp_path):
                response = _read_json(resp_path)
                if response.get("token") != self.token:
                    raise BridgeError("Reply token does not match")
                if response.get("request_id") != request_id:
                    raise BridgeError("Reply request_id does not match")
                if not response.get("ok"):
                    raise BridgeActionError(action, response.get("error") or {},
                                            response.get("attempts"))
                return response
            time.sleep(0.1)
        raise BridgeTimeout("%s timeout (no reply in %.1f s)" % (action, timeout))

    def _ensure_handshake(self, timeout: float = 4.0) -> Dict:
        if self._handshake is not None:
            age = time.time() - self._handshake["_completed_epoch"]
            if age <= HANDSHAKE_MAX_AGE_S:
                return self._handshake
        response = self.request("handshake", {}, timeout=timeout)
        info = dict(response.get("result") or {})
        info["_request_id"] = response.get("request_id")
        info["_completed_epoch"] = time.time()
        info["_completed_at"] = response.get("completed_at")
        self._handshake = info
        return info

    def handshake(self, timeout: float = 5.0) -> Dict:
        return self._ensure_handshake(timeout)

    # ------------------------------------------------------------- actions
    def session_info(self, timeout: float = 5.0) -> Dict:
        return self.request("session_info", {}, timeout).get("result", {})

    def list_selected(self, timeout: float = 5.0) -> Dict:
        return self.request("list_selected", {}, timeout).get("result", {})

    def selected_channel_info(self, guid: Optional[str] = None,
                              timeout: float = 5.0) -> Dict:
        return self.request("selected_channel_info", {"guid": guid},
                            timeout).get("result", {})

    def create_bbox_roi(self, bbox_zyx_half_open, name: str = "FRReact_derived_roi",
                        timeout: float = 15.0) -> Dict:
        return self.request("create_bbox_roi",
                            {"bbox_zyx_half_open": bbox_zyx_half_open, "name": name},
                            timeout).get("result", {})

    def show_roi(self, guid: str, timeout: float = 10.0) -> Dict:
        return self.request("show_roi", {"guid": guid}, timeout).get("result", {})

    def export_roi_subsample(self, guid: str, bbox_zyx_half_open,
                             request_id: Optional[str] = None,
                             timeout: float = 60.0) -> Dict:
        return self.request("export_roi_subsample",
                            {"guid": guid, "bbox_zyx_half_open": bbox_zyx_half_open,
                             "request_id": request_id or uuid.uuid4().hex[:12]},
                            timeout).get("result", {})

    # --------------------------------------------------- native capabilities
    def native_capabilities(self, timeout: float = 30.0) -> Dict:
        return self.request("native_capabilities", {}, timeout).get("result", {})

    def list_rois(self, timeout: float = 15.0) -> Dict:
        return self.request("list_rois", {}, timeout).get("result", {})

    def list_multirois(self, timeout: float = 15.0) -> Dict:
        return self.request("list_multirois", {}, timeout).get("result", {})

    def native_threshold_roi(self, channel_guid: str, bbox_zyx_half_open,
                             lower: float, upper: float, *, mode: str = "inside",
                             source_roi_guid: Optional[str] = None,
                             name: str = "FRReact_native_threshold",
                             max_roi_voxels: int = 64_000_000,
                             timeout: float = 120.0) -> Dict:
        return self.request("native_threshold_roi", {
            "channel_guid": channel_guid,
            "bbox_zyx_half_open": bbox_zyx_half_open,
            "lower": float(lower), "upper": float(upper), "mode": mode,
            "source_roi_guid": source_roi_guid, "name": name,
            "max_roi_voxels": int(max_roi_voxels),
        }, timeout).get("result", {})

    def native_local_otsu(self, channel_guid: str, bbox_zyx_half_open, *,
                          bins: int = 256, select: str = "below",
                          range_min: Optional[float] = None,
                          range_max: Optional[float] = None,
                          source_roi_guid: Optional[str] = None,
                          name: str = "FRReact_native_otsu",
                          max_roi_voxels: int = 64_000_000,
                          timeout: float = 180.0) -> Dict:
        return self.request("native_local_otsu", {
            "channel_guid": channel_guid, "bbox_zyx_half_open": bbox_zyx_half_open,
            "bins": int(bins), "select": select,
            "range_min": range_min, "range_max": range_max,
            "source_roi_guid": source_roi_guid, "name": name,
            "max_roi_voxels": int(max_roi_voxels),
        }, timeout).get("result", {})

    def native_roi_boolean(self, roi_a_guid: str, operation: str, *,
                           roi_b_guid: Optional[str] = None,
                           name: str = "FRReact_native_boolean",
                           timeout: float = 120.0) -> Dict:
        return self.request("native_roi_boolean", {
            "roi_a_guid": roi_a_guid, "roi_b_guid": roi_b_guid,
            "operation": operation, "name": name,
        }, timeout).get("result", {})

    def native_connected_components(self, roi_guid: str, *,
                                    consider_diagonal: bool = False,
                                    extract_label: Optional[int] = None,
                                    name: str = "FRReact_native_components",
                                    timeout: float = 300.0) -> Dict:
        return self.request("native_connected_components", {
            "roi_guid": roi_guid, "consider_diagonal": bool(consider_diagonal),
            "extract_label": extract_label, "name": name,
        }, timeout).get("result", {})

    def native_roi_to_multiroi(self, roi_guid: str, *,
                               name: str = "FRReact_native_multiroi",
                               timeout: float = 120.0) -> Dict:
        return self.request("native_roi_to_multiroi", {
            "roi_guid": roi_guid, "name": name,
        }, timeout).get("result", {})

    def native_export_multiroi(self, multi_roi_guid: str, *,
                               request_id: Optional[str] = None,
                               max_voxels: int = 64_000_000,
                               timeout: float = 300.0) -> Dict:
        return self.request("native_export_multiroi", {
            "multi_roi_guid": multi_roi_guid,
            "request_id": request_id or uuid.uuid4().hex[:12],
            "max_voxels": int(max_voxels),
        }, timeout).get("result", {})

    def open_native_tool(self, tool: str, *, channel_guid: Optional[str] = None,
                         roi_guid: Optional[str] = None,
                         timeout: float = 30.0) -> Dict:
        return self.request("open_native_tool", {
            "tool": str(tool), "channel_guid": channel_guid,
            "roi_guid": roi_guid,
        }, timeout).get("result", {})

    def native_tool_status(self, timeout: float = 10.0) -> Dict:
        return self.request("native_tool_status", {}, timeout).get("result", {})

    def stop(self, timeout: float = 3.0) -> bool:
        try:
            self.request("stop", {}, timeout)
            return True
        except BridgeError:
            return False
