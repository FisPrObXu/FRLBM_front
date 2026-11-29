"""Record real native tool preparation states for the 60R sample."""
from __future__ import annotations

import json
import os
import sys
import time
from datetime import datetime, timezone

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from ctpro_workbench.core import backend as backend_probe
from ctpro_workbench.core import native_backend

CHANNEL = "953CCB3205134383B5918BDB9C4596E2CxvChannel"
ROI = "A81CBABB75654C7D9EB2EEBB4790C6D2CxvVolume_ROI"


def main() -> int:
    native_backend.open_tool("histographic_segmentation", CHANNEL, roi_guid=ROI)
    time.sleep(2.0)
    first = native_backend.tool_status()
    native_backend.open_tool("volume_roi_painter", CHANNEL, roi_guid=ROI)
    time.sleep(2.0)
    second = native_backend.tool_status()
    payload = {
        "schema": "frlbm.native_tool_preparation/1",
        "created_at": datetime.now(timezone.utc).isoformat(),
        "channel_guid": CHANNEL,
        "roi_guid": ROI,
        "histographic": (first.get("tools") or {}).get("histographic_segmentation"),
        "volume_roi_painter": (second.get("tools") or {}).get("volume_roi_painter"),
        "note": ("input_prepared/opened only means that the original tool has been opened and received Channel/ROI;"
                 "Does not mean that the user has completed the partition."),
    }
    out = os.path.join(ROOT, "artifacts", "frlbm_native",
                       "native_tool_preparation.json")
    with open(out, "w", encoding="utf-8", newline="\n") as handle:
        json.dump(payload, handle, ensure_ascii=False, indent=2)
        handle.write("\n")
    print(json.dumps(payload, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
