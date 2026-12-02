"""Audit/clean hydraulic voxels outside the current ROI union.

Read-only by default.  ``--cleanup`` clears only voxels that have no surviving
ROI source; it never classifies or clears a whole assignment bbox.
"""
from __future__ import annotations

import argparse
import json
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from frreact_workbench.core.project import Project
from frreact_workbench.core.roi_lifecycle import (audit_hydraulic_residuals,
                                                cleanup_outside_roi_codes)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("project")
    parser.add_argument("--cleanup", action="store_true")
    parser.add_argument("--chunk-z", type=int, default=16)
    parser.add_argument("--output", default="")
    args = parser.parse_args()
    project = Project.load(os.path.abspath(args.project))
    if args.cleanup:
        result = cleanup_outside_roi_codes(project, chunk_z=args.chunk_z)
    else:
        result = audit_hydraulic_residuals(project, chunk_z=args.chunk_z)
    text = json.dumps(result, ensure_ascii=False, indent=2, default=str)
    if args.output:
        with open(os.path.abspath(args.output), "w", encoding="utf-8") as handle:
            handle.write(text + "\n")
    print(text)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
