"""Print the CUDA device selected by FRReact and fail if it is not the preferred GPU."""
from __future__ import annotations

import json
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from frreact_workbench.ase.gpu import PREFERRED_GPU_ENV, cupy_status  # noqa: E402


def main() -> int:
    status = cupy_status()
    print(json.dumps(status, ensure_ascii=False, indent=2))
    preferred = os.environ.get(PREFERRED_GPU_ENV, "").strip()
    if not status.get("available"):
        return 2
    if preferred and preferred.lower() not in str(status.get("name", "")).lower():
        print("GPU policy violation: expected %r, got %r"
              % (preferred, status.get("name")), file=sys.stderr)
        return 3
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
