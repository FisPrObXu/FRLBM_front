"""Verify the imported 4.14 GB RAW against Dragonfly chunks at real coordinates."""
from __future__ import annotations

import json
import os
import sys
import uuid

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from frreact_workbench.core import backend
from frreact_workbench.core.project import Project


def fetch(client, guid, bbox, t_index=0):
    result = client.request("export_channel_subset", {
        "guid": guid, "bbox_zyx_half_open": bbox,
        "t_index": t_index, "max_chunk_voxels": 1_000_000,
        "request_id": "verify_%s_%s_%s" % (
            t_index, uuid.uuid4().hex[:8], "_".join(
                str(v) for pair in bbox for v in pair)),
    }, timeout=120.0)["result"]
    raw = os.path.join(result["out_dir"], result["meta"]["array_file"])
    shape = tuple(int(v) for v in result["meta"]["shape_zyx"])
    dtype = np.dtype(result["meta"]["dtype"]).newbyteorder("<")
    return np.fromfile(raw, dtype=dtype).reshape(shape)


def main() -> int:
    project = Project.load(os.path.abspath(sys.argv[1]))
    volume = project.volume()
    client = backend.active_bridge_client()
    guid = project.dataset_manifest.source_guid
    shape = volume.shape
    samples = {
        "first": [[0, 4], [0, 4], [0, 4]],
        "middle": [[shape[0] // 2, shape[0] // 2 + 4],
                   [shape[1] // 2, shape[1] // 2 + 4],
                   [shape[2] // 2, shape[2] // 2 + 4]],
        "last": [[shape[0] - 4, shape[0]],
                 [shape[1] - 4, shape[1]], [shape[2] - 4, shape[2]]],
        "z_chunk_boundary": [[227, 231], [0, 4], [0, 4]],
        "y_chunk_boundary": [[0, 4], [227, 231], [0, 4]],
        "x_chunk_boundary": [[0, 4], [0, 4], [250, 254]],
    }
    checks = {}
    for name, bbox in samples.items():
        local = volume.read(bbox[0][0], bbox[0][1], bbox[1][0], bbox[1][1],
                            bbox[2][0], bbox[2][1])
        source = fetch(client, guid, bbox, 0)
        checks[name] = {
            "bbox": bbox,
            "equal": bool(np.array_equal(local, source)),
            "local_min": int(local.min()), "local_max": int(local.max()),
            "source_min": int(source.min()), "source_max": int(source.max()),
        }
    # A t=1 sample is checked only when the source actually has another timepoint.
    if int(volume.manifest.source_t_size or 1) > 1:
        t1 = fetch(client, guid, samples["first"], 1)
        t0 = fetch(client, guid, samples["first"], 0)
        checks["timepoint_not_substituted"] = {
            "t0_equals_t1": bool(np.array_equal(t0, t1)),
            "t0_sum": int(t0.sum()), "t1_sum": int(t1.sum()),
        }
    manifest = project.dataset_manifest
    report = {
        "project": project.root_dir, "project_id": project.project_id,
        "manifest": manifest.to_dict(),
        "raw_size": os.path.getsize(manifest.path),
        "expected_size": manifest.expected_bytes,
        "all_checks_ok": all(v["equal"] for k, v in checks.items()
                             if k != "timepoint_not_substituted"),
        "checks": checks,
    }
    print(json.dumps(report, ensure_ascii=False, indent=2, default=str))
    with open(os.path.join(project.root_dir, "import_verification.json"), "w",
              encoding="utf-8") as handle:
        json.dump(report, handle, ensure_ascii=False, indent=2, default=str)
        handle.write("\n")
    return 0 if report["all_checks_ok"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
