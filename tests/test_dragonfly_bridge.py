"""Bridge protocol tests with a stub host, plus real backend-probe honesty checks.

The stub speaks the same JSON protocol as ``frreact_dragonfly_bridge.py`` but is NOT
Dragonfly: it only proves the client state machine (handshake/request id/heartbeat/
token/allowlist). A real Dragonfly connection requires the host script to be loaded
inside Dragonfly and is reported separately as NOT_VERIFIED when unavailable.
"""
import json
import os
import threading
import time
import uuid

import pytest

from frreact_workbench.core import backend as backend_probe
from frreact_workbench.core import dragonfly_bridge
from frreact_workbench.dragonfly import frreact_dragonfly_bridge as host_module


def _atomic(path, payload):
    tmp = path + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(payload, f, ensure_ascii=False)
    for _ in range(20):
        try:
            os.replace(tmp, path)
            return
        except PermissionError:
            time.sleep(0.02)
    raise RuntimeError("stub could not replace %s" % path)


class StubHost(threading.Thread):
    """Minimal protocol-compatible host used only for client tests."""

    def __init__(self, exchange, token, handshake=None, stale=False, capabilities=None):
        super().__init__(daemon=True)
        self.exchange = exchange
        self.token = token
        self.handshake = handshake or {"bridge_version": "stub", "pid": os.getpid()}
        self.stale = stale
        self.capabilities = capabilities
        self._stop_event = threading.Event()
        self.served = []

    def run(self):
        req_dir = os.path.join(self.exchange, "requests")
        resp_dir = os.path.join(self.exchange, "responses")
        hb = os.path.join(self.exchange, "host", "heartbeat.json")
        if self.capabilities:
            cap = dict(self.capabilities)
            cap.update({"schema": dragonfly_bridge.BRIDGE_SCHEMA, "token": self.token,
                        "pid": os.getpid()})
            _atomic(os.path.join(self.exchange, "host", "capabilities.json"), cap)
        while not self._stop_event.is_set():
            epoch = time.time() - (3600 if self.stale else 0)
            _atomic(hb, {"schema": dragonfly_bridge.BRIDGE_SCHEMA, "token": self.token,
                         "pid": os.getpid(), "tick": len(self.served),
                         "epoch_s": epoch, "bridge_sha256": "stub"})
            for name in sorted(os.listdir(req_dir)):
                if not name.endswith(".json"):
                    continue
                path = os.path.join(req_dir, name)
                try:
                    request = json.load(open(path, encoding="utf-8"))
                except Exception:  # noqa: BLE001
                    continue
                ok = request.get("token") == self.token
                payload = {
                    "schema": dragonfly_bridge.BRIDGE_SCHEMA,
                    "token": self.token, "request_id": request.get("request_id"),
                    "action": request.get("action"), "ok": ok,
                    "result": self.handshake if request.get("action") == "handshake" else {},
                    "error": None if ok else {"type": "token_mismatch", "message": "bad token"},
                    "attempts": [],
                }
                _atomic(os.path.join(resp_dir, name), payload)
                self.served.append(request.get("action"))
                os.replace(path, os.path.join(self.exchange, "processed", name))
            time.sleep(0.02)

    def stop(self):
        self._stop_event.set()
        self.join(timeout=2)


@pytest.fixture()
def stub_session(tmp_path):
    client = dragonfly_bridge.BridgeClient(root=str(tmp_path / "bridge"), create=True)
    host = StubHost(client.exchange_dir, client.token)
    host.start()
    deadline = time.time() + 3
    while not os.path.isfile(os.path.join(client.exchange_dir, "host", "heartbeat.json")):
        if time.time() > deadline:
            break
        time.sleep(0.02)
    yield client, host
    host.stop()


def test_vec3_supports_getx_style_vector():
    class Vector:
        def getX(self): return 1.0
        def getY(self): return 2.0
        def getZ(self): return 3.0

    assert host_module._vec3_to_xyz(Vector()) == [1.0, 2.0, 3.0]


def test_try_call_returns_value_and_method_name():
    class Sample:
        def getXSize(self):
            return 7

    value, method, attempts = host_module._try_call(Sample(), ("getXSize",))
    assert value == 7
    assert method == "getXSize"
    assert attempts[-1]["ok"] is True


def test_connected_requires_handshake_and_heartbeat(stub_session):
    client, host = stub_session
    alive = client.status(probe=False)
    assert alive["state"] == "alive_no_handshake"
    assert alive["transport_connected"] is True
    assert alive["native_backend_ready"] is False
    status = client.status(probe=True)
    assert status["state"] == "connected"
    assert status["session_established"] is True
    assert status["transport_connected"] is True
    assert status["ui_context_ok"] is False
    assert status["object_access_ok"] is False
    assert status["native_backend_ready"] is False
    assert status["handshake"]["bridge_version"] == "stub"
    assert "handshake" in host.served


def _wait_heartbeat(exchange, timeout=3.0):
    deadline = time.time() + timeout
    path = os.path.join(exchange, "host", "heartbeat.json")
    while not os.path.isfile(path):
        if time.time() > deadline:
            raise AssertionError("stub heartbeat not written")
        time.sleep(0.02)


def test_ui_context_without_object_read_is_not_native(tmp_path):
    client = dragonfly_bridge.BridgeClient(root=str(tmp_path / "b"), create=True)
    host = StubHost(client.exchange_dir, client.token,
                    handshake={"bridge_version": "stub", "ui_context_ok": True},
                    capabilities={"ui_context_ok": True})
    host.start()
    try:
        _wait_heartbeat(client.exchange_dir)
        status = client.status(probe=True)
        assert status["transport_connected"] is True
        assert status["ui_context_ok"] is True
        assert status["object_access_ok"] is False
        assert status["native_backend_ready"] is False
        assert "Native object access has not been verified" in status["detail"]
    finally:
        host.stop()


def test_native_ready_requires_ui_context_and_object_access(tmp_path):
    client = dragonfly_bridge.BridgeClient(root=str(tmp_path / "b"), create=True)
    host = StubHost(client.exchange_dir, client.token,
                    handshake={"bridge_version": "stub", "ui_context_ok": True},
                    capabilities={"ui_context_ok": True, "object_access_ok": True})
    host.start()
    try:
        _wait_heartbeat(client.exchange_dir)
        status = client.status(probe=True)
        assert status["transport_connected"] is True
        assert status["ui_context_ok"] is True
        assert status["object_access_ok"] is True
        assert status["native_backend_ready"] is True
    finally:
        host.stop()


def test_stale_heartbeat_is_not_a_session(tmp_path):
    client = dragonfly_bridge.BridgeClient(root=str(tmp_path / "b"), create=True)
    host = StubHost(client.exchange_dir, client.token, stale=True)
    host.start()
    try:
        time.sleep(0.1)
        status = client.status(probe=True)
        assert status["state"] == "stale"
        assert status["session_established"] is False
    finally:
        host.stop()


def test_token_mismatch_is_detected(tmp_path):
    client = dragonfly_bridge.BridgeClient(root=str(tmp_path / "b"), create=True)
    host = StubHost(client.exchange_dir, "not-the-token")
    host.start()
    try:
        time.sleep(0.1)
        status = client.status(probe=True)
        assert status["state"] == "token_mismatch"
        assert status["session_established"] is False
    finally:
        host.stop()


def test_client_rejects_unknown_action_without_writing(stub_session):
    client, _ = stub_session
    before = len(os.listdir(os.path.join(client.exchange_dir, "requests")))
    with pytest.raises(dragonfly_bridge.BridgeError):
        client.request("os.system", {"cmd": "whoami"})
    after = len(os.listdir(os.path.join(client.exchange_dir, "requests")))
    assert before == after


def test_load_command_is_one_line(tmp_path):
    client = dragonfly_bridge.BridgeClient(root=str(tmp_path / "b"), create=True)
    command = client.load_command
    assert "\n" not in command
    assert "start_bridge(" in command
    assert os.path.isfile(dragonfly_bridge.host_script_path())


def test_host_rejects_disallowed_action_and_bad_token(tmp_path):
    client = dragonfly_bridge.BridgeClient(root=str(tmp_path / "b"), create=True)
    host = host_module.DragonflyBridgeHost(client.exchange_dir,
                                          allowed_root=str(tmp_path / "b"))
    req_ok = {"request_id": uuid.uuid4().hex, "token": client.token,
              "action": "handshake", "args": {}}
    host._handle(dict(req_ok), "req_ok.json")
    resp = json.load(open(os.path.join(client.exchange_dir, "responses", "req_ok.json"),
                          encoding="utf-8"))
    # handshake runs the real ORS import check; it may fail on a machine without the
    # documented env, but the response must always be well-formed and echoed.
    assert resp["request_id"] == req_ok["request_id"]
    assert resp["token"] == client.token
    assert set(("ok", "error", "attempts", "completed_at")) <= set(resp)

    req_bad = {"request_id": uuid.uuid4().hex, "token": client.token,
               "action": "shell", "args": {}}
    host._handle(dict(req_bad), "req_bad.json")
    resp_bad = json.load(open(os.path.join(client.exchange_dir, "responses",
                                           "req_bad.json"), encoding="utf-8"))
    assert resp_bad["ok"] is False
    assert resp_bad["error"]["type"] == "action_not_allowed"

    req_token = {"request_id": uuid.uuid4().hex, "token": "wrong",
                 "action": "handshake", "args": {}}
    host._handle(dict(req_token), "req_token.json")
    resp_token = json.load(open(os.path.join(client.exchange_dir, "responses",
                                             "req_token.json"), encoding="utf-8"))
    assert resp_token["ok"] is False
    assert resp_token["error"]["type"] == "token_mismatch"


def test_host_path_boundary():
    inside = os.path.join(host_module.DEFAULT_ROOT, "x", "output", "1")
    outside = os.path.abspath(os.path.join(host_module.DEFAULT_ROOT, os.pardir, "evil"))
    assert host_module._is_within(host_module.DEFAULT_ROOT, inside)
    assert not host_module._is_within(host_module.DEFAULT_ROOT, outside)


@pytest.mark.skipif(not os.path.isdir(backend_probe.DEFAULT_INSTALL),
                    reason="Dragonfly is not installed")
def test_backend_probe_never_claims_session_from_import():
    status = backend_probe.probe(check_bridge=False)
    data = status.to_dict()
    assert data["session_established"] is False
    assert data["kind"] in ("api_import_ok_no_session", "dragonfly_running_no_bridge",
                            "api_import_failed", "install_missing")
    assert data["api_modules_present"] is True
    # corrected diagnosis: the real module files are found and imported
    assert data["api_import_ok"] is True, data["import_error"]
    assert "No Session Created" in data["label"] or "Running" in data["label"]
    assert "Dragonfly" not in data["label"] or "Disconnected" not in data["label"]
