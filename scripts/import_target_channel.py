"""Import the real target Dragonfly Channel into a new FRReact project.

This is the production streamed-import path: one bounded bridge chunk at a time,
preallocated local RAW, atomic project publication after verification.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time

import numpy as np
import psutil

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from frreact_workbench.core import backend
from frreact_workbench.core.dataset import Volume
from frreact_workbench.core.import_stream import import_streamed_channel
from frreact_workbench.core.project import create_project

TARGET_TITLE = "FdkRecon-ushort-500x1800x2300"


def rss(pid: int) -> int:
    try:
        return int(psutil.Process(pid).memory_info().rss)
    except Exception:
        return 0


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--target", required=True)
    parser.add_argument("--name", default="imported_volume")
    parser.add_argument("--title", default=TARGET_TITLE)
    parser.add_argument("--chunk-voxels", type=int, default=16_000_000)
    parser.add_argument("--time-index", type=int, default=0)
    args = parser.parse_args()
    target = os.path.abspath(args.target)
    if os.path.exists(os.path.join(target, "project.json")):
        raise SystemExit("Target item already exists, denied: %s" % target)
    client = backend.active_bridge_client()
    channels = client.request("list_channels", {})["result"]["items"]
    channel = next(c for c in channels if c["title"] == args.title)
    shape = tuple(int(v) for v in channel["shape_zyx"])
    bbox = [[0, shape[0]], [0, shape[1]], [0, shape[2]]]
    before = {"client_rss": rss(os.getpid()),
              "dragonfly_rss": rss(63340),
              "bridge_rss": rss(63340)}
    started = time.perf_counter()
    result = import_streamed_channel(
        target, args.name, channel, bbox, client,
        chunk_voxels=args.chunk_voxels, time_index=args.time_index)
    elapsed = time.perf_counter() - started
    manifest = result["manifest"]
    project = create_project(target, args.name, manifest)
    project.notes = ("STREAMED_IMPORT from Dragonfly %s; source t=%d/%d; "
                     "raw_sha256=%s" % (channel["guid"], args.time_index,
                                        channel.get("t_size"), result["raw_sha256"]))
    project.save()
    volume = Volume(manifest)
    raw_size = os.path.getsize(manifest.path)
    expected = int(np.prod(shape, dtype=np.int64) * np.dtype(manifest.dtype).itemsize)
    metrics = {
        "channel": channel, "target": target, "project_id": project.project_id,
        "bbox": bbox, "time_index": args.time_index,
        "chunk_voxels": args.chunk_voxels,
        "plan": result["plan"], "raw_path": manifest.path,
        "raw_file_size": raw_size, "expected_bytes": expected,
        "size_ok": raw_size == expected,
        "dtype": manifest.dtype, "shape_zyx": list(manifest.shape_zyx),
        "spacing_m_xyz": list(manifest.spacing_m_xyz),
        "origin_m_xyz": list(manifest.origin_m_xyz),
        "direction_evidence": manifest.direction_evidence,
        "source_t_size": manifest.source_t_size,
        "source_t_index": manifest.source_t_index,
        "sha256": result["raw_sha256"],
        "elapsed_s": elapsed,
        "throughput_mib_s": (raw_size / 2**20) / elapsed if elapsed else 0.0,
        "rss_before": before,
        "rss_after": {"client_rss": rss(os.getpid()),
                      "dragonfly_rss": rss(63340),
                      "bridge_rss": rss(63340)},
        "first_slice": {"min": int(volume.slice_xy(0).min()),
                        "max": int(volume.slice_xy(0).max())},
        "middle_slice": {"min": int(volume.slice_xy(shape[0] // 2).min()),
                         "max": int(volume.slice_xy(shape[0] // 2).max())},
        "last_slice": {"min": int(volume.slice_xy(shape[0] - 1).min()),
                       "max": int(volume.slice_xy(shape[0] - 1).max())},
    }
    with open(os.path.join(target, "import_metrics.json"), "w",
              encoding="utf-8") as handle:
        json.dump(metrics, handle, ensure_ascii=False, indent=2, default=str)
        handle.write("\n")
    print(json.dumps(metrics, ensure_ascii=False, indent=2, default=str))
    return 0 if metrics["size_ok"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
