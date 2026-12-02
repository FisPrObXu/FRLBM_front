"""Native Dragonfly acceptance: read-only selection -> derived ROI -> show -> small export.

Run only after the FRReactBridge plugin is loaded in Dragonfly and a small
Channel/ROI is selected. Never edits or overwrites source data. Reports five
statuses separately; anything not actually exercised stays NOT_VERIFIED.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), os.pardir))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from frreact_workbench.core import dragonfly_bridge  # noqa: E402


def newest_session(root):
    candidates = []
    for name in os.listdir(root):
        proto = os.path.join(root, name, "protocol.json")
        if os.path.isfile(proto):
            candidates.append((os.path.getmtime(proto), os.path.join(root, name)))
    return max(candidates)[1] if candidates else None


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--exchange", default=None)
    parser.add_argument("--size", type=int, default=8)
    parser.add_argument("--out", default=os.path.join(ROOT, "results"))
    args = parser.parse_args()

    exchange = args.exchange or newest_session(dragonfly_bridge.default_root())
    report = {"generated_at": time.strftime("%Y-%m-%dT%H:%M:%S"),
              "exchange_dir": exchange, "transfer_performed": False,
              "statuses": {"communication": "NOT_VERIFIED",
                           "object_read": "NOT_VERIFIED",
                           "roi": "NOT_VERIFIED",
                           "display": "NOT_VERIFIED",
                           "export": "NOT_VERIFIED"},
              "steps": {}, "errors": []}
    if not exchange:
        report["errors"].append("No bridge session; start first with Dragonfly plugin for FRReactBridge")
        return finish(report, args.out, 2)

    client = dragonfly_bridge.BridgeClient(exchange_dir=exchange)
    status = client.status(probe=True)
    report["transport"] = {k: status.get(k) for k in
                           ("state", "transport_connected", "ui_context_ok",
                            "object_access_ok", "native_backend_ready",
                            "ui_context_evidence", "object_access_evidence")}
    report["host_kind"] = (status.get("handshake") or {}).get("host_kind")
    if not status.get("transport_connected"):
        report["errors"].append("Communication not established: %s" % status.get("detail"))
        return finish(report, args.out, 2)
    report["statuses"]["communication"] = "PASS"

    try:
        selected = client.request("list_selected", {})["result"]
        report["steps"]["list_selected"] = selected
        items = [item for item in selected.get("items", []) if item.get("guid")]
        if not items:
            report["errors"].append("There are no readable selected objects; please in Dragonfly Select a small one of these Channel or ROI Back and forth.")
            return finish(report, args.out, 3)
        info = None
        guid = None
        for item in items[:8]:
            candidate = client.request("selected_channel_info",
                                       {"guid": item["guid"]})["result"]
            report["steps"].setdefault("candidates", []).append(candidate)
            is_channel = "channel" in str(candidate.get("class", "")).lower()
            has_data = candidate.get("data_type_enum") is not None
            if is_channel and has_data:
                guid, info = item["guid"], candidate
                break
            if info is None:
                guid, info = item["guid"], candidate
        report["steps"]["selected_channel_info"] = info
        shape = info.get("shape_zyx") or []
        if not (len(shape) == 3 and all(isinstance(v, int) and v > 0 for v in shape)):
            report["errors"].append("objects read, but size fields are incomplete; objects read unrecognized")
            return finish(report, args.out, 4)
        report["statuses"]["object_read"] = "PASS"
    except Exception as exc:  # noqa: BLE001
        report["errors"].append("Object reading failed: %s: %s" % (type(exc).__name__, exc))
        return finish(report, args.out, 4)

    nz, ny, nx = shape
    half = max(1, args.size // 2)
    cz, cy, cx = nz // 2, ny // 2, nx // 2
    bbox = [[max(0, cz - half), min(nz, cz + half + 1)],
            [max(0, cy - half), min(ny, cy + half + 1)],
            [max(0, cx - half), min(nx, cx + half + 1)]]
    try:
        created = client.request("create_bbox_roi",
                                 {"guid": guid, "bbox_zyx_half_open": bbox,
                                  "name": "FRReact_native_acceptance"})["result"]
        report["steps"]["create_bbox_roi"] = created
        report["statuses"]["roi"] = "PASS"
    except Exception as exc:  # noqa: BLE001
        report["errors"].append("Creation of ROI failed: %s: %s" % (type(exc).__name__, exc))
        return finish(report, args.out, 5)

    roi_guid = (created.get("roi") or {}).get("guid")
    if not roi_guid:
        report["errors"].append("ROI created but not returned GUID; displaying steps could not be verified")
        return finish(report, args.out, 6)
    try:
        shown = client.request("show_roi", {"guid": roi_guid})["result"]
        report["steps"]["show_roi"] = shown
        if shown.get("visible_views", 0) > 0 and any(shown.get("shown", {}).values()):
            report["statuses"]["display"] = "PASS"
        else:
            report["errors"].append("ROI created but not confirmed visible view; displaying NOT_VERIFIED maintained")
    except Exception as exc:  # noqa: BLE001
        report["errors"].append("Show Failed: %s: %s" % (type(exc).__name__, exc))

    try:
        exported = client.request("export_roi_subsample",
                                  {"guid": guid, "bbox_zyx_half_open": bbox})["result"]
        report["steps"]["export_roi_subsample"] = exported
        if (exported.get("meta") or {}).get("file_matches_native_samples") is True:
            report["statuses"]["export"] = "PASS"
        else:
            report["errors"].append("Export file not consistent with original sample; export maintains NOT_VERIFIED")
    except Exception as exc:  # noqa: BLE001
        report["errors"].append("Export failed: %s: %s" % (type(exc).__name__, exc))

    code = 0 if all(v == "PASS" for v in report["statuses"].values()) else 7
    return finish(report, args.out, code)


def finish(report, out_dir, code):
    os.makedirs(out_dir, exist_ok=True)
    path = os.path.join(out_dir, "native_acceptance_%s.json" %
                        time.strftime("%Y%m%d_%H%M%S"))
    with open(path, "x", encoding="utf-8", newline="\n") as handle:
        json.dump(report, handle, ensure_ascii=False, indent=2)
        handle.write("\n")
    print(json.dumps({"report": path, "statuses": report["statuses"],
                      "errors": report["errors"]}, ensure_ascii=False, indent=2))
    return code


if __name__ == "__main__":
    raise SystemExit(main())
