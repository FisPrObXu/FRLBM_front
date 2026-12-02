"""Import a bounded real Dragonfly Channel subset into a FRReact project (CLI)."""
from __future__ import annotations

import argparse
import json
import os
import shutil
import sys
import uuid

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), os.pardir))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from frreact_workbench.core import backend  # noqa: E402
from frreact_workbench.core.dragonfly_import import (bbox_voxels, build_manifest,
                                                   center_bbox, copy_verified_subset,
                                                   full_bbox, validate_bbox)
from frreact_workbench.core.project import create_project  # noqa: E402
from frreact_workbench.core.roi import ROI  # noqa: E402


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--name", default="dragonfly_import")
    parser.add_argument("--parent", default=os.path.join(ROOT, "artifacts", "gui_run_v113"))
    parser.add_argument("--size", type=int, default=256)
    parser.add_argument("--guid", default=None)
    parser.add_argument("--roi", action="store_true", help="use current selected Dragonfly ROI")
    parser.add_argument("--list", action="store_true")
    args = parser.parse_args()
    client = backend.active_bridge_client()
    channels = client.request("list_channels", {})["result"]["items"]
    for item in channels:
        print("%-40s %s %s %s" % (item.get("title"), item.get("guid"),
                                  item.get("shape_zyx"), item.get("dtype_name")))
    if args.list:
        return 0
    if args.guid:
        info = next((c for c in channels if c.get("guid") == args.guid), None)
        if info is None:
            info = client.request("selected_channel_info", {"guid": args.guid})["result"]
    else:
        selected = client.request("list_selected", {})["result"].get("items", [])
        if not selected:
            raise RuntimeError("No Channel selected and no --guid provided")
        info = client.request("selected_channel_info",
                              {"guid": selected[0]["guid"]})["result"]
    if info.get("t_size") not in (None, 1):
        raise RuntimeError("Only t=1 Channel")
    shape = [int(v) for v in info["shape_zyx"]]
    roi_info = None
    if args.roi:
        roi_info = client.request("export_selected_roi", {})["result"]
        bbox = roi_info["bbox_zyx_half_open"]
    else:
        bbox = center_bbox(shape, args.size)
    validate_bbox(bbox, shape)
    if bbox_voxels(bbox) > 32_000_000:
        raise RuntimeError("Import body in excess of 32M")
    request_id = uuid.uuid4().hex
    result = client.request("export_channel_subset", {
        "guid": info["guid"], "bbox_zyx_half_open": bbox,
        "request_id": request_id})["result"]
    meta = result["meta"]
    target = os.path.join(os.path.abspath(args.parent), args.name)
    if os.path.exists(target):
        raise RuntimeError("Item Exists: %s" % target)
    os.makedirs(target, exist_ok=False)
    raw_path = os.path.join(target, "dataset", "source_dragonfly.raw")
    raw_sha = copy_verified_subset(result["out_dir"], raw_path, meta)
    manifest = build_manifest(meta, raw_path)
    project = create_project(target, args.name, manifest)
    if roi_info:
        sb = manifest.source_bbox_zyx_half_open
        rb = roi_info["bbox_zyx_half_open"]
        rel = [int(rb[0][0]) - sb[0], int(rb[0][1]) - sb[0],
               int(rb[1][0]) - sb[2], int(rb[1][1]) - sb[2],
               int(rb[2][0]) - sb[4], int(rb[2][1]) - sb[4]]
        if (0 <= rel[0] < rel[1] <= manifest.shape_zyx[0]
                and 0 <= rel[2] < rel[3] <= manifest.shape_zyx[1]
                and 0 <= rel[4] < rel[5] <= manifest.shape_zyx[2]):
            project.rois.add(ROI("", str(roi_info.get("title") or "Dragonfly_ROI"),
                                 "mask", {"x0": rel[4], "y0": rel[2], "x1": rel[5],
                                          "y1": rel[3], "runs": roi_info["mask_rle"]},
                                 rel[0], rel[1],
                                 notes="Imported from %s" % roi_info.get("guid")))
    project.notes = "Dragonfly import; source GUID=%s; bbox=%s" % (info["guid"], bbox)
    project.save()
    with open(os.path.join(target, "dataset", "source_import.json"), "x",
              encoding="utf-8") as handle:
        json.dump({"bridge_meta": meta, "selected_roi": roi_info,
                   "import_bbox_zyx_half_open": bbox, "raw_sha256": raw_sha},
                  handle, ensure_ascii=False, indent=2)
        handle.write("\n")
    shutil.rmtree(result["out_dir"], ignore_errors=True)
    print(json.dumps({"project": target, "source_guid": info["guid"],
                      "source_title": info.get("title"), "source_shape": shape,
                      "bbox": bbox, "raw_sha256": raw_sha,
                      "roi": bool(roi_info)}, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
