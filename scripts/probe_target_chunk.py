"""Read a small real chunk from the target Dragonfly Channel through the bridge."""
from __future__ import annotations

import json
import os
import sys

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from frreact_workbench.core import backend
from frreact_workbench.core import dragonfly_bridge


def main() -> int:
    client = backend.active_bridge_client()
    channels = client.request("list_channels", {})["result"]["items"]
    target = next(c for c in channels if c["title"] == "FdkRecon-ushort-500x1800x2300")
    bbox = [[0, 4], [0, 4], [0, 4]]
    response = client.request("export_channel_subset", {
        "guid": target["guid"], "bbox_zyx_half_open": bbox,
        "t_index": 0, "max_chunk_voxels": int(np.prod([4, 4, 4])),
        "request_id": "probe_target_chunk",
    }, timeout=120.0)
    result = response["result"]
    raw = os.path.join(result["out_dir"], result["meta"]["array_file"])
    arr = np.fromfile(raw, dtype="<u2").reshape(4, 4, 4)
    print(json.dumps({"channel": target, "meta": result["meta"],
                      "shape": list(arr.shape), "min": int(arr.min()),
                      "max": int(arr.max()), "sum": int(arr.sum()),
                      "raw_bytes": os.path.getsize(raw)}, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
