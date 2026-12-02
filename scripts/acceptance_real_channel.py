"""Real Dragonfly Channel acceptance for v1.2.

Run only while Dragonfly and the FRReactBridge plugin are active.  The script does
not fabricate a session or a Channel; if the bridge is unavailable it reports
NOT_VERIFIED and exits 3.

Examples:
  python scripts\\acceptance_real_channel.py --list
  python scripts\\acceptance_real_channel.py --channel <guid> --whole --out <new_project>
  python scripts\\acceptance_real_channel.py --channel <guid> --bbox 0 512 0 512 0 512 ^
      --out <new_project> --export-stream <new_dir>
"""
from __future__ import annotations

import argparse
import json
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from frreact_workbench.core import backend
from frreact_workbench.core.import_stream import import_streamed_channel
from frreact_workbench.core.pipeline import build_model_from_histogram, roi_histogram
from frreact_workbench.core.project import create_project, Project
from frreact_workbench.core.roi import ROI


def _not_verified(message: str, code: int = 3) -> int:
    print(json.dumps({"status": "NOT_VERIFIED", "reason": message},
                     ensure_ascii=False, indent=2))
    return code


def main(argv=None) -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--channel", default=None, help="Channel GUID")
    p.add_argument("--title", default=None, help="Select by Title (Accurate Match)")
    p.add_argument("--list", action="store_true")
    p.add_argument("--whole", action="store_true")
    p.add_argument("--bbox", nargs=6, type=int,
                   metavar=("Z0", "Z1", "Y0", "Y1", "X0", "X1"))
    p.add_argument("--out", required=False, help="New Project Directory")
    p.add_argument("--export-stream", default=None, help="Optional: Division Structure Export Directory")
    p.add_argument("--chunk-voxels", type=int, default=16_000_000)
    args = p.parse_args(argv)
    try:
        client = backend.active_bridge_client()
        status = client.status(probe=True)
    except Exception as exc:  # noqa: BLE001
        return _not_verified("Could not create bridge client: %s: %s" % (type(exc).__name__, exc))
    if not status.get("session_established") or not status.get("native_backend_ready"):
        return _not_verified("Bridge/plugin not ready: %s" % status.get("detail"))
    channels = client.request("list_channels", {})["result"].get("items", [])
    if args.list:
        print(json.dumps({"status": "OK", "channels": channels},
                         ensure_ascii=False, indent=2))
        return 0
    selected = None
    for item in channels:
        if args.channel and str(item.get("guid")) == args.channel:
            selected = item
            break
        if args.title and str(item.get("title")) == args.title:
            selected = item
            break
    if selected is None:
        return _not_verified("No designation found Channel ;first-- list View Actual Name/ GUID")
    shape = tuple(int(v) for v in selected["shape_zyx"])
    if args.bbox:
        bbox = [[args.bbox[0], args.bbox[1]], [args.bbox[2], args.bbox[3]],
                [args.bbox[4], args.bbox[5]]]
    elif args.whole:
        bbox = [[0, shape[0]], [0, shape[1]], [0, shape[2]]]
    else:
        # Default is a >256^3 centre window, not a total-size cap.
        side = min(512, *shape)
        starts = [(shape[i] - side) // 2 for i in range(3)]
        bbox = [[starts[0], starts[0] + side],
                [starts[1], starts[1] + side],
                [starts[2], starts[2] + side]]
    if not args.out:
        return _not_verified("Need --out New Project Directory")
    result = import_streamed_channel(args.out, "real_channel", selected, bbox, client,
                                     chunk_voxels=args.chunk_voxels)
    project = create_project(args.out, "real_channel", result["manifest"])
    # Do not invent a scientific ROI/phase.  A full-window ROI is only a geometric
    # analysis region and is explicitly recorded as such.
    nz, ny, nx = project.dataset_manifest.shape
    project.rois.add(ROI(roi_id="", name="acceptance_window", shape_kind="rectangle",
                         params={"x0": 0, "y0": 0, "x1": nx, "y1": ny},
                         z_start=0, z_end=nz,
                         notes="Full window for acceptance ROI; not scientific partition or mineral conclusion."))
    project.save()
    report = {"status": "IMPORT_PASS", "project": args.out,
              "source_guid": selected.get("guid"), "source_title": selected.get("title"),
              "source_shape_zyx": list(shape), "bbox": bbox,
              "imported_shape_zyx": list(result["manifest"].shape),
              "raw_sha256": result["raw_sha256"], "chunk_plan": result["plan"],
              "note": "Proves only that the segments are read/written and verified; this does not mean partition or physical authentication."}
    if args.export_stream:
        from frreact_workbench.core.structure_stream import export_structure_stream
        hist = roi_histogram(project.volume(), project.rois, bins=512)
        model, _ = build_model_from_histogram(hist, classes=3, method="multi_otsu")
        project.model = model
        project.save()
        exported = export_structure_stream(args.export_stream, project)
        report["export"] = {"dir": exported["out_dir"],
                            "verification_ok": exported["verification"]["all_ok"],
                            "counts": exported["counts"],
                            "package_kind": exported["package_kind"]}
    with open(os.path.join(args.out, "acceptance_real_channel.json"), "x",
              encoding="utf-8", newline="\n") as handle:
        json.dump(report, handle, ensure_ascii=False, indent=2)
        handle.write("\n")
    print(json.dumps(report, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
