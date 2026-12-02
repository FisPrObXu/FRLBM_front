"""Independent 729-voxel re-read check for the accepted 9x9x9 Dragonfly export.

The host returns a float32 raw file plus the full native ZYX/C value list. This
script reopens the file as a separate consumer, compares every voxel, and checks
the ZYX/C index mapping and physical coordinates. It never writes to the source.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
import time

import numpy as np

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), os.pardir))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from frreact_workbench.core import backend  # noqa: E402


def sha256_bytes(payload: bytes) -> str:
    return hashlib.sha256(payload).hexdigest()


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--bbox", nargs=6, type=int, default=None,
                        metavar=("Z0", "Z1", "Y0", "Y1", "X0", "X1"))
    parser.add_argument("--out", default=os.path.join(ROOT, "results"))
    args = parser.parse_args()
    client = backend.active_bridge_client()
    status = client.status(probe=True)
    report = {"generated_at": time.strftime("%Y-%m-%dT%H:%M:%S"),
              "exchange_dir": client.exchange_dir,
              "transport": {k: status.get(k) for k in
                            ("state", "transport_connected", "ui_context_ok",
                             "object_access_ok", "native_backend_ready")}}
    try:
        selected = client.request("list_selected", {})["result"]
        items = [item for item in selected.get("items", []) if item.get("guid")]
        if not items:
            raise RuntimeError("No Channel Selected")
        info = client.request("selected_channel_info", {"guid": items[0]["guid"]})["result"]
        report["channel"] = info
        shape = [int(v) for v in info["shape_zyx"]]
        if args.bbox:
            z0, z1, y0, y1, x0, x1 = args.bbox
        else:
            cz, cy, cx = shape[0] // 2, shape[1] // 2, shape[2] // 2
            z0, z1, y0, y1, x0, x1 = cz - 4, cz + 5, cy - 4, cy + 5, cx - 4, cx + 5
        bbox = [[z0, z1], [y0, y1], [x0, x1]]
        if not (0 <= z0 < z1 <= shape[0] and 0 <= y0 < y1 <= shape[1]
                and 0 <= x0 < x1 <= shape[2]):
            raise RuntimeError("bbox Crossing Border: %r vs %r" % (bbox, shape))
        volume = (z1 - z0) * (y1 - y0) * (x1 - x0)
        if volume <= 0 or volume > 32768:
            raise RuntimeError("This examination only accepts < = 32768 body")
        result = client.request("export_roi_subsample",
                                {"guid": info["guid"], "bbox_zyx_half_open": bbox})["result"]
        meta = result["meta"]
        out_dir = result["out_dir"]
        raw_path = os.path.join(out_dir, meta["array_file"])
        native = np.asarray(meta.get("native_values_zyx"), dtype=np.float64)
        raw_bytes = open(raw_path, "rb").read()
        raw = np.frombuffer(raw_bytes, dtype="<f4").astype(np.float64)
        nz, ny, nx = z1 - z0, y1 - y0, x1 - x0
        if native.size != volume or raw.size != volume:
            raise RuntimeError("The body count does not match: native = %d raw = %d expected = %d"
                               % (native.size, raw.size, volume))
        raw_zyx = raw.reshape((nz, ny, nx))
        diff = np.flatnonzero(native != raw)
        report.update({
            "bbox_zyx_half_open": bbox, "source_shape_zyx": shape,
            "shape_zyx": [nz, ny, nx], "voxel_count": int(volume),
            "raw_file": raw_path, "raw_bytes": len(raw_bytes),
            "raw_sha256": sha256_bytes(raw_bytes),
            "native_sha256": sha256_bytes(native.astype("<f8").tobytes()),
            "native_count": int(native.size), "raw_count": int(raw.size),
            "mismatch_count": int(diff.size),
            "first_mismatches": [{"index": int(i), "native": float(native[i]),
                                  "file": float(raw[i])} for i in diff[:10]],
            "all_729_equal": bool(diff.size == 0),
            "axis_order": "ZYX", "order": "C",
            "index_contract": "flat_index = x + nx*(y + ny*z)",
            "coordinate_checks": [],
        })
        for z, y, x in ((0, 0, 0), (nz // 2, ny // 2, nx // 2),
                        (nz - 1, ny - 1, nx - 1)):
            flat = x + nx * (y + ny * z)
            report["coordinate_checks"].append({
                "z": z0 + z, "y": y0 + y, "x": x0 + x, "flat_index": flat,
                "raw_value": float(raw_zyx[z, y, x]),
                "native_value": float(native[flat]),
                "equal": bool(raw_zyx[z, y, x] == native[flat]),
            })
        spacing = info.get("spacing_xyz_m") or {}
        origin = info.get("origin_xyz_m") or [0, 0, 0]
        try:
            dx, dy, dz = (float(spacing[k]) for k in ("x", "y", "z"))
            report["physical_position"] = {
                "origin_m_xyz": [float(v) for v in origin],
                "spacing_m_xyz": [dx, dy, dz],
                "corner_m_xyz": [float(origin[0]) + x0 * dx,
                                  float(origin[1]) + y0 * dy,
                                  float(origin[2]) + z0 * dz],
                "evidence": "spacing/origin measured from Dragonfly; direction unknown",
            }
        except Exception as exc:  # noqa: BLE001
            report["physical_position"] = {"error": str(exc)}
        report["all_coordinates_equal"] = all(
            item["equal"] for item in report["coordinate_checks"])
        report["ok"] = bool(report["all_729_equal"] and report["all_coordinates_equal"])
    except Exception as exc:  # noqa: BLE001
        report["ok"] = False
        report["error"] = "%s: %s" % (type(exc).__name__, exc)
    os.makedirs(args.out, exist_ok=True)
    path = os.path.join(args.out, "verify_729_%s.json" % time.strftime("%Y%m%d_%H%M%S"))
    with open(path, "x", encoding="utf-8", newline="\n") as handle:
        json.dump(report, handle, ensure_ascii=False, indent=2)
        handle.write("\n")
    print(json.dumps({"report": path, "ok": report.get("ok"),
                      "voxel_count": report.get("voxel_count"),
                      "mismatch_count": report.get("mismatch_count"),
                      "error": report.get("error")}, ensure_ascii=False, indent=2))
    return 0 if report.get("ok") else 1


if __name__ == "__main__":
    raise SystemExit(main())
