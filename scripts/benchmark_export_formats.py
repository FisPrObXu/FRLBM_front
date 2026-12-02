"""Benchmark export encodings on real CT arrays: ASCII VTI vs binary RAW vs compressed.

Only measures. The default export format (ASCII VTI) is NOT changed here, because a
format switch requires a verified reader on machine B.
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
import sys
import time
from datetime import datetime

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from frreact_workbench.core import export as exporter
from frreact_workbench.core.flow import default_regions
from frreact_workbench.core.pipeline import build_model_from_histogram, compute_region, roi_histogram
from frreact_workbench.core.project import Project


def timed(fn):
    t0 = time.perf_counter()
    value = fn()
    return value, time.perf_counter() - t0


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--project", required=True)
    parser.add_argument("--out", required=True, help="Output JSON Path")
    parser.add_argument("--crop", type=int, default=64, help="Cubic length of the participating baseline")
    args = parser.parse_args()

    project = Project.load(args.project)
    volume = project.volume()
    z0, z1, y0, y1, x0, x1 = project.rois.bbox_volume()
    side = min(args.crop, z1 - z0, y1 - y0, x1 - x0)
    from frreact_workbench.core.roi import ROI, ROISet
    rois = ROISet(volume.shape)
    rois.add(ROI(roi_id="bench", name="bench", shape_kind="rectangle",
                 params={"x0": x0, "y0": y0, "x1": x0 + side, "y1": y0 + side},
                 z_start=z0, z_end=z0 + side))
    hist = roi_histogram(volume, rois, bins=1024)
    model, _ = build_model_from_histogram(hist, classes=3)
    model.set_flow(model.sorted_phases()[0].phase_id, 10)
    flow = default_regions(model, source="manual")
    region = compute_region(volume, rois, model, flow)

    shape = tuple(region["shape_zyx"])
    arrays = {
        "ctpro_pore": (region["flow_labels"] == 10).astype(np.float32),
        "rock_phase_label": region["rock_labels"],
        "flow_model_label": region["flow_labels"],
        "porosity": region["porosity"],
        "kxx": region["kxx"], "kyy": region["kyy"], "kzz": region["kzz"],
    }
    raw_arrays = {
        "pore_u8.raw": (region["flow_labels"] == 10).astype(np.uint8),
        "rock_phase_labels.raw": region["rock_labels"],
        "flow_model_labels.raw": region["flow_labels"],
        "porosity_map.raw": region["porosity"],
        "permeability_map.raw": np.stack([region["kxx"], region["kyy"], region["kzz"]], axis=-1),
    }
    dx, dy, dz = (float(v) for v in volume.manifest.spacing_m_xyz)
    tmp = os.path.join(os.path.dirname(os.path.abspath(args.out)), "bench_tmp")
    if os.path.isdir(tmp):
        shutil.rmtree(tmp)
    os.makedirs(tmp)
    results = {"created_at": datetime.now().isoformat(), "project": project.root_dir,
               "crop_side": side, "shape_zyx": list(shape), "spacing_m_xyz": [dx, dy, dz],
               "formats": {}}
    try:
        # A) multi-array ASCII VTI (current default geometry.vti)
        vti_path = os.path.join(tmp, "geometry.vti")
        _, t_write = timed(lambda: exporter.write_vti(
            vti_path, {name: (arr, exporter.VTK_UINT8 if arr.dtype == np.uint8
                              else exporter.VTK_FLOAT32)
                       for name, arr in arrays.items()}, shape, (dx, dy, dz),
            binary=False))
        _, t_read = timed(lambda: exporter.read_vti_arrays(vti_path))
        results["formats"]["ascii_vti_multi"] = {
            "bytes": os.path.getsize(vti_path), "write_s": round(t_write, 3),
            "read_s": round(t_read, 3), "voxels": int(np.prod(shape)),
            "write_MBps": round(os.path.getsize(vti_path) / 1e6 / max(t_write, 1e-9), 1),
            "read_MBps": round(os.path.getsize(vti_path) / 1e6 / max(t_read, 1e-9), 1),
        }

        # A2) single-scalar ASCII VTI (OpenLB entry point)
        vti1 = os.path.join(tmp, "geometry_single.vti")
        _, t_write1 = timed(lambda: exporter.write_vti_single(
            vti1, (region["flow_labels"] == 10).astype(np.float32), "ctpro_pore",
            shape, (dx, dy, dz), binary=False))
        _, t_read1 = timed(lambda: exporter.read_vti_arrays(vti1))
        results["formats"]["ascii_vti_single"] = {
            "bytes": os.path.getsize(vti1), "write_s": round(t_write1, 3),
            "read_s": round(t_read1, 3),
        }

        # B) binary RAW (uint8 labels + float32 maps)
        raw_dir = os.path.join(tmp, "raw")
        os.makedirs(raw_dir)

        def write_raws():
            for name, arr in raw_arrays.items():
                exporter.write_raw(os.path.join(raw_dir, name), arr)

        _, t_write2 = timed(write_raws)
        total_raw = sum(os.path.getsize(os.path.join(raw_dir, n)) for n in raw_arrays)

        def read_raws():
            out = {}
            for name in raw_arrays:
                dtype = np.uint8 if np.dtype(raw_arrays[name].dtype) == np.uint8 else "<f4"
                out[name] = np.fromfile(os.path.join(raw_dir, name), dtype=dtype)
            return out

        _, t_read2 = timed(read_raws)
        results["formats"]["binary_raw"] = {
            "bytes": total_raw, "write_s": round(t_write2, 3), "read_s": round(t_read2, 3),
            "write_MBps": round(total_raw / 1e6 / max(t_write2, 1e-9), 1),
            "read_MBps": round(total_raw / 1e6 / max(t_read2, 1e-9), 1),
        }

        # C) compressed npz (deflate) as a transport alternative
        npz = os.path.join(tmp, "arrays.npz")
        _, t_write3 = timed(lambda: np.savez_compressed(npz, **raw_arrays))
        _, t_read3 = timed(lambda: dict(np.load(npz)))
        results["formats"]["npz_compressed"] = {
            "bytes": os.path.getsize(npz), "write_s": round(t_write3, 3),
            "read_s": round(t_read3, 3),
        }

        base = results["formats"]["ascii_vti_multi"]
        results["ratio_vs_ascii"] = {
            "binary_raw_bytes": round(total_raw / base["bytes"], 4),
            "npz_bytes": round(os.path.getsize(npz) / base["bytes"], 4),
            "binary_raw_write": round(t_write2 / max(base["write_s"], 1e-9), 3),
            "npz_write": round(t_write3 / max(base["write_s"], 1e-9), 3),
        }
        results["recommendation"] = {
            "default_unchanged": "ascii_vti (not transitioned without verification of B machine reader)",
            "candidate_for_large_roi": "binary_raw + SHA256 + Contract metadata",
            "blocking_condition": "Require B to actually read a reply before changing the default format",
        }
        results["openlb_import_status"] = "not_tested_on_A"
    finally:
        shutil.rmtree(tmp, ignore_errors=True)

    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    with open(args.out, "x", encoding="utf-8", newline="\n") as f:
        json.dump(results, f, ensure_ascii=False, indent=2)
        f.write("\n")
    print(json.dumps(results, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
