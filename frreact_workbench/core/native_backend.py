"""FRReact client for Dragonfly-native capabilities.

This module deliberately contains no reimplementation of Dragonfly algorithms.
It only normalizes capability evidence and invokes the allowlisted bridge
actions.  A missing method or plugin is reported as unavailable; no button or
algorithm status is fabricated.
"""
from __future__ import annotations

from typing import Dict, List, Optional

from . import backend as backend_probe
from .dragonfly_bridge import BridgeActionError, BridgeError


class NativeBackendError(RuntimeError):
    pass


def _client():
    try:
        return backend_probe.active_bridge_client(timeout=10.0)
    except Exception as exc:  # noqa: BLE001
        raise NativeBackendError("Dragonfly no original backend available: %s" % exc) from exc


def capabilities() -> Dict:
    """Read actual API/plugin capabilities from the Dragonfly plugin host."""
    try:
        return _client().native_capabilities()
    except (BridgeError, BridgeActionError) as exc:
        raise NativeBackendError(str(exc)) from exc


def list_native_objects(kind: str = "roi") -> List[Dict]:
    client = _client()
    try:
        if kind.lower() == "multiroi":
            return list(client.list_multirois().get("items") or [])
        return list(client.list_rois().get("items") or [])
    except (BridgeError, BridgeActionError) as exc:
        raise NativeBackendError(str(exc)) from exc


def threshold_roi(channel_guid: str, bbox_zyx_half_open, lower: float,
                  upper: float, *, mode: str = "inside",
                  source_roi_guid: Optional[str] = None,
                  name: str = "FRReact_native_threshold") -> Dict:
    try:
        return _client().native_threshold_roi(
            channel_guid, bbox_zyx_half_open, lower, upper, mode=mode,
            source_roi_guid=source_roi_guid, name=name)
    except (BridgeError, BridgeActionError) as exc:
        raise NativeBackendError(str(exc)) from exc


def local_otsu(channel_guid: str, bbox_zyx_half_open, *, bins: int = 256,
               select: str = "below", range_min: Optional[float] = None,
               range_max: Optional[float] = None,
               source_roi_guid: Optional[str] = None,
               name: str = "FRReact_native_otsu") -> Dict:
    try:
        return _client().native_local_otsu(
            channel_guid, bbox_zyx_half_open, bins=bins, select=select,
            range_min=range_min, range_max=range_max,
            source_roi_guid=source_roi_guid, name=name)
    except (BridgeError, BridgeActionError) as exc:
        raise NativeBackendError(str(exc)) from exc


def roi_boolean(roi_a_guid: str, operation: str, *,
                roi_b_guid: Optional[str] = None,
                name: str = "FRReact_native_boolean") -> Dict:
    try:
        return _client().native_roi_boolean(
            roi_a_guid, operation, roi_b_guid=roi_b_guid, name=name)
    except (BridgeError, BridgeActionError) as exc:
        raise NativeBackendError(str(exc)) from exc


def connected_components(roi_guid: str, *, consider_diagonal: bool = False,
                         extract_label: Optional[int] = None) -> Dict:
    try:
        return _client().native_connected_components(
            roi_guid, consider_diagonal=consider_diagonal,
            extract_label=extract_label)
    except (BridgeError, BridgeActionError) as exc:
        raise NativeBackendError(str(exc)) from exc


def open_tool(tool: str, channel_guid: Optional[str] = None,
              roi_guid: Optional[str] = None) -> Dict:
    try:
        return _client().open_native_tool(
            tool, channel_guid=channel_guid, roi_guid=roi_guid)
    except (BridgeError, BridgeActionError) as exc:
        raise NativeBackendError(str(exc)) from exc


def tool_status() -> Dict:
    try:
        return _client().native_tool_status()
    except (BridgeError, BridgeActionError) as exc:
        raise NativeBackendError(str(exc)) from exc


def export_multiroi(multi_roi_guid: str) -> Dict:
    try:
        return _client().native_export_multiroi(multi_roi_guid)
    except (BridgeError, BridgeActionError) as exc:
        raise NativeBackendError(str(exc)) from exc


def select_object(guid: str) -> Dict:
    try:
        return _client().request("select_object", {"guid": guid})["result"]
    except (BridgeError, BridgeActionError) as exc:
        raise NativeBackendError(str(exc)) from exc


def selected_objects() -> Dict:
    try:
        return _client().list_selected()
    except (BridgeError, BridgeActionError) as exc:
        raise NativeBackendError(str(exc)) from exc


def export_selected_roi() -> Dict:
    try:
        return _client().request("export_selected_roi", {},
                                 timeout=120.0)["result"]
    except (BridgeError, BridgeActionError) as exc:
        raise NativeBackendError(str(exc)) from exc
