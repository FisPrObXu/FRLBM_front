"""Verify that a spatial phase (phase 6) is physically present in a package."""
from __future__ import annotations

import argparse
import json
import os
import sys

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

DEFAULT_PACKAGE = os.path.join(
    ROOT, "projects", "60R-1W98-101",
    "structure_export_full60r_20261127_125453")


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--package", default=DEFAULT_PACKAGE)
    args = parser.parse_args()
    package = os.path.abspath(args.package)
    metadata = json.load(open(os.path.join(package, "metadata.json"),
                               encoding="utf-8"))
    segmentation = json.load(open(os.path.join(package, "segmentation.json"),
                                  encoding="utf-8"))
    shape = tuple(int(v) for v in metadata["shape_zyx"])
    labels_path = os.path.join(package, "arrays", "rock_phase_labels.uint8.raw")
    labels = np.memmap(labels_path, dtype=np.uint8, mode="r",
                       shape=shape, order="C")
    counts = {int(k): int(v) for k, v in
              zip(*np.unique(labels, return_counts=True))}
    phases = {int(p["phase_id"]): p for p in segmentation["phases"]}
    phase6 = phases.get(6)
    zz, yy, xx = np.nonzero(np.asarray(labels == 6))
    phase6_payload = None
    if zz.size:
        phase6_payload = {
            "voxel_count": int(zz.size),
            "bbox_zyx_half_open_local": [
                [int(zz.min()), int(zz.max()) + 1],
                [int(yy.min()), int(yy.max()) + 1],
                [int(xx.min()), int(xx.max()) + 1],
            ],
            "centroid_zyx_local": [float(zz.mean()), float(yy.mean()), float(xx.mean())],
        }
    result = {
        "schema": "frlbm.phase6_package_verification/1",
        "package": package,
        "shape_zyx": list(shape),
        "label_counts": counts,
        "phase6_declared": phase6,
        "phase6_present": bool(zz.size),
        "phase6_array": phase6_payload,
        "phase6_declared_count_matches_array": bool(
            phase6 and phase6_payload and
            int(phase6.get("voxel_count", -1)) == phase6_payload["voxel_count"]),
        "spatial_overlays": segmentation.get("spatial_overlays"),
        "spatial_pair_overlaps": segmentation.get("spatial_pair_overlaps"),
        "thresholds": segmentation.get("thresholds"),
        "physical_coordinates": metadata.get("physical_coordinates"),
        "source_index": metadata.get("identity", {}).get("source_index"),
        "dragonfly_source": metadata.get("identity", {}).get("dragonfly_source"),
        "all_ok": bool(phase6_payload and
                       int(phase6.get("voxel_count", -1)) == phase6_payload["voxel_count"]
                       and counts.get(6, 0) == phase6_payload["voxel_count"]),
    }
    out = os.path.join(ROOT, "artifacts", "frlbm_native",
                       "phase6_package_verification.json")
    with open(out, "w", encoding="utf-8", newline="\n") as handle:
        json.dump(result, handle, ensure_ascii=False, indent=2)
        handle.write("\n")
    print(json.dumps(result, ensure_ascii=False, indent=2))
    return 0 if result["all_ok"] else 2


if __name__ == "__main__":
    raise SystemExit(main())
