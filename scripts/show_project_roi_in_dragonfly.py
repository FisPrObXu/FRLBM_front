"""Create/show one FRLBM project ROI as a Dragonfly Volume ROI.

This is the non-GUI companion of the native 'show in Dragonfly' button.  It
preserves the project bbox and 3-D RLE; no resampling or source modification.
"""
from __future__ import annotations

import argparse
import json
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from ctpro_workbench.core import backend as backend_probe
from ctpro_workbench.core.project import Project


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--project", default=os.path.join(ROOT, "projects", "60R-1W98-101"))
    parser.add_argument("--roi-name", required=True)
    parser.add_argument("--name", default=None)
    args = parser.parse_args()
    project = Project.load(args.project)
    roi = next((r for r in project.rois if r.name == args.roi_name), None)
    if roi is None:
        raise RuntimeError("ROI not found: %s" % args.roi_name)
    if roi.shape_kind != "custom" or not roi.params.get("runs"):
        raise RuntimeError("Current script for 3D custom ROI ;other shapes go GUI It’s... XY Send Path")
    manifest = project.dataset_manifest
    sb = manifest.source_bbox_zyx_half_open
    if not sb or not manifest.source_guid:
        raise RuntimeError("Project missing Dragonfly source_guid/source_bbox")
    source_bbox = [
        [int(sb[0]) + int(roi.z_start), int(sb[0]) + int(roi.z_end)],
        [int(sb[2]) + int(roi.params["y0"]), int(sb[2]) + int(roi.params["y1"])],
        [int(sb[4]) + int(roi.params["x0"]), int(sb[4]) + int(roi.params["x1"])],
    ]
    client = backend_probe.active_bridge_client(timeout=10.0)
    result = client.request("create_roi_from_mask", {
        "guid": manifest.source_guid,
        "bbox_zyx_half_open": source_bbox,
        "mask_rle_3d": roi.params["runs"],
        "name": args.name or ("FRLBM_view_" + roi.name),
    }, timeout=300)["result"]
    guid = str((result.get("roi") or {}).get("guid") or "")
    shown = client.request("show_roi", {"guid": guid}, timeout=30)["result"] if guid else None
    selected = client.request("select_object", {"guid": guid}, timeout=15)["result"] if guid else None
    payload = {
        "schema": "frlbm.dragonfly.show_roi/1",
        "project": project.root_dir,
        "roi_name": roi.name,
        "roi_id": roi.roi_id,
        "project_bbox_zyx": source_bbox,
        "dragonfly_roi_guid": guid,
        "voxel_count": (result.get("roi") or {}).get("voxel_count"),
        "show": shown,
        "select": selected,
        "source_modified": False,
    }
    print(json.dumps(payload, ensure_ascii=False, indent=2))
    return 0 if guid else 2


if __name__ == "__main__":
    raise SystemExit(main())
