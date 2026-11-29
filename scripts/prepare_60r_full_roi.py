"""Prepare the real 60R full-Channel sample with a reusable 300^3 ROI.

This is sample preparation, not a synthetic data generator.  It reuses the
existing 4.14 GB source RAW and only creates a project ROI plus a corresponding
Dragonfly ROI.  No voxel data is resampled or rewritten.
"""
from __future__ import annotations

import argparse
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from ctpro_workbench.core import backend as backend_probe
from ctpro_workbench.core.project import Project
from ctpro_workbench.core.roi import ROI

DEFAULT_PROJECT = os.path.join(ROOT, "projects", "60R-1W98-101")
NAME = "ROI_60R_center_300"
BBOX_ZYX = [[1000, 1300], [750, 1050], [100, 400]]


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--project", default=DEFAULT_PROJECT)
    parser.add_argument("--name", default=NAME)
    parser.add_argument("--apply-dragonfly", action="store_true",
                        help="Current Dragonfly Create corresponding to session Volume ROI")
    args = parser.parse_args()

    project = Project.load(args.project)
    existing = next((r for r in project.rois if r.name == args.name), None)
    if existing is None:
        existing = ROI(
            roi_id="", name=args.name, shape_kind="rectangle",
            params={"x0": BBOX_ZYX[2][0], "y0": BBOX_ZYX[1][0],
                    "x1": BBOX_ZYX[2][1], "y1": BBOX_ZYX[1][1]},
            z_start=BBOX_ZYX[0][0], z_end=BBOX_ZYX[0][1],
            color="#48c9b0",
            notes=("Real 60R complete RAW Centre 3003 ROI ；"
                   "No sampling is repeated, only the local analysis field is defined."))
        project.rois.add(existing)
        project.save()
        print("ROI_CREATED", existing.roi_id)
    else:
        print("ROI_REUSED", existing.roi_id)

    if args.apply_dragonfly:
        manifest = project.dataset_manifest
        if not manifest.source_guid:
            raise RuntimeError("Project manifest No source_guid")
        client = backend_probe.active_bridge_client(timeout=10.0)
        result = client.request(
            "create_bbox_roi",
            {"guid": manifest.source_guid,
             "bbox_zyx_half_open": BBOX_ZYX,
             "name": "FRLBM_" + args.name},
            timeout=180)["result"]
        info = result.get("roi") or {}
        guid = str(info.get("guid") or "")
        if not guid:
            raise RuntimeError("Dragonfly did not return ROI GUID: %s" % result)
        existing.dragonfly_roi_guid = guid
        project.save()
        print("DRAGONFLY_ROI", guid, "voxels", result.get("voxel_count"))

    print("PROJECT", args.project)
    print("ROI", existing.roi_id, "bbox_zyx", BBOX_ZYX)
    print("ROIS", [r.roi_id for r in project.rois])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
