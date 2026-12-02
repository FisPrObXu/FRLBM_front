"""Measure on-demand slice read latency on the imported 4.14 GB project."""
from __future__ import annotations

import json
import os
import statistics
import sys
import time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from frreact_workbench.core.project import Project


def main() -> int:
    project = Project.load(os.path.abspath(sys.argv[1]))
    volume = project.volume()
    nz, ny, nx = volume.shape
    result = {"shape_zyx": list(volume.shape), "axes": {}}
    for axis, fn, count in (("xy", volume.slice_xy, nz),
                            ("xz", volume.slice_xz, ny),
                            ("yz", volume.slice_yz, nx)):
        times = []
        for index in [0, count // 4, count // 2, 3 * count // 4, count - 1]:
            started = time.perf_counter()
            arr = fn(index)
            times.append((time.perf_counter() - started) * 1000.0)
            assert arr.shape == (ny, nx) if axis == "xy" else True
        result["axes"][axis] = {
            "samples_ms": times,
            "median_ms": statistics.median(times),
            "max_ms": max(times),
        }
    print(json.dumps(result, ensure_ascii=False, indent=2))
    with open(os.path.join(project.root_dir, "slice_benchmark.json"), "w",
              encoding="utf-8") as handle:
        json.dump(result, handle, ensure_ascii=False, indent=2)
        handle.write("\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
