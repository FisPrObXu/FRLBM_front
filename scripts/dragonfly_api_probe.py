"""Read-only Dragonfly API probe run with Dragonfly's supported Python env."""
from __future__ import annotations

import json
import os
import sys

print("EXECUTABLE", sys.executable)
print("ORS_PATH", os.environ.get("orspath"))
try:
    import ORSModel
    import ORSModel.ors as ors
    print("ORS_IMPORT_OK", ORSModel.__file__)
    channels = list(ors.Channel.getAllInstances() or [])
    print("CHANNEL_COUNT", len(channels))
    for channel in channels:
        row = {"title": channel.getTitle(), "guid": str(channel.getGUID())}
        for name in ("getXSize", "getYSize", "getZSize", "getXSpacing",
                     "getYSpacing", "getZSpacing", "getDataType",
                     "getByteCountPerSample", "getTotalByteCount", "getTSize"):
            try:
                row[name] = getattr(channel, name)()
            except Exception as exc:
                row[name] = "ERR:%s" % exc
        print(json.dumps(row, ensure_ascii=False, default=str))
except Exception as exc:
    import traceback

    print("ORS_IMPORT_FAILED", type(exc).__name__, exc)
    traceback.print_exc()
