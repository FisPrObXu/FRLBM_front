"""4 mm ROI resource / export stress test with mandatory pre-estimation.

Steps:
 1. estimate bytes, ASCII volume, peak memory and disk budget BEFORE touching data;
 2. load the existing 4 mm ROI gray+envelope read-only, rebuild labels and maps;
 3. measure wall time and peak RSS;
 4. write binary RAW arrays to a temporary directory, read them back, then delete;
 5. never writes the full ASCII VTI (that volume is only extrapolated).
"""
from __future__ import annotations

import argparse
import ctypes
import ctypes.wintypes as wt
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
from frreact_workbench.core.histogram import Histogram
from frreact_workbench.core.pipeline import build_model_from_histogram
from frreact_workbench.core.labels import build_flow_labels, build_rock_labels
from frreact_workbench.core.flow import AssignmentContext

ROI_DIR = os.path.join("intermediate", "roi")
TARGET = "roi2_pore_4mm_20261107_125722"


class PROCESS_MEMORY_COUNTERS_EX(ctypes.Structure):
    _fields_ = [("cb", wt.DWORD), ("PageFaultCount", wt.DWORD),
                ("PeakWorkingSetSize", ctypes.c_size_t),
                ("WorkingSetSize", ctypes.c_size_t),
                ("QuotaPeakPagedPoolUsage", ctypes.c_size_t),
                ("QuotaPagedPoolUsage", ctypes.c_size_t),
                ("QuotaPeakNonPagedPoolUsage", ctypes.c_size_t),
                ("QuotaNonPagedPoolUsage", ctypes.c_size_t),
                ("PagefileUsage", ctypes.c_size_t),
                ("PeakPagefileUsage", ctypes.c_size_t),
                ("PrivateUsage", ctypes.c_size_t)]


def peak_working_set_mb() -> float:
    counters = PROCESS_MEMORY_COUNTERS_EX()
    counters.cb = ctypes.sizeof(PROCESS_MEMORY_COUNTERS_EX)
    kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
    kernel32.GetCurrentProcess.restype = wt.HANDLE
    kernel32.GetCurrentProcess.argtypes = []
    try:
        fn = kernel32.K32GetProcessMemoryInfo
    except AttributeError:
        fn = ctypes.WinDLL("psapi", use_last_error=True).GetProcessMemoryInfo
    fn.restype = wt.BOOL
    fn.argtypes = [wt.HANDLE, ctypes.POINTER(PROCESS_MEMORY_COUNTERS_EX), wt.DWORD]
    ok = fn(kernel32.GetCurrentProcess(), ctypes.byref(counters), counters.cb)
    if not ok:
        return float("nan")
    return counters.PeakWorkingSetSize / 1e6


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", default=os.path.join("artifacts", "stress_4mm_report.json"))
    parser.add_argument("--ascii-bytes-per-voxel", type=float, default=22.77,
                        help="Measured ASCII bytes per voxel.")
    parser.add_argument("--ascii-write-MBps", type=float, default=12.1,
                        help="Measured ASCII write throughput in MB/s.")
    args = parser.parse_args()

    npz = os.path.join(ROI_DIR, TARGET + "_fields.npz")
    meta_path = os.path.join(ROI_DIR, TARGET + "_meta.json")
    with open(meta_path, "r", encoding="utf-8-sig") as f:
        meta = json.load(f)
    shape = tuple(int(v) for v in meta["shape_zyx"])
    voxels = int(np.prod(shape))
    dx = float(meta["spacing_mm_inferred"]) * 1e-3

    out_arrays = {  # bytes per voxel
        "pore_u8.raw": 1, "rock_phase_labels.raw": 1, "flow_model_labels.raw": 1,
        "porosity_map.raw": 4, "permeability_map.raw": 12,
        "evidence_code.raw": 1, "pore_evidence_code.raw": 1,
    }
    raw_bytes = sum(voxels * b for b in out_arrays.values())
    ascii_multi = int(voxels * args.ascii_bytes_per_voxel)
    ascii_single = int(voxels * 2)
    free_gb = shutil.disk_usage(os.path.dirname(os.path.abspath(args.out))).free / 1e9
    estimate = {
        "roi": TARGET, "shape_zyx": list(shape), "voxels": voxels,
        "spacing_m": dx, "node_span_m": [(n - 1) * dx for n in reversed(shape)],
        "voxel_support_m": [n * dx for n in reversed(shape)],
        "raw_bytes": raw_bytes, "raw_MB": round(raw_bytes / 1e6, 1),
        "ascii_multi_estimate_bytes": ascii_multi,
        "ascii_multi_estimate_MB": round(ascii_multi / 1e6, 1),
        "ascii_single_estimate_MB": round(ascii_single / 1e6, 1),
        "peak_memory_estimate_MB": round(
            voxels * (2 + 1 + 1 + 1 + 4 + 4 + 4 + 1 + 1) / 1e6 * 3.0 + 400, 0),
        "peak_memory_estimate_note": ("Coefficient 3.0 is calibrated by a measured peak of 348 ⁇ 3 2817.8 MB;"
                                      "It contains a photocopy of the snapshot and the Hash buffer."),
        "free_disk_GB": round(free_gb, 1),
        "disk_budget_ok": free_gb > raw_bytes / 1e9 * 3 + 2,
    }
    print(json.dumps({"pre_estimate": estimate}, ensure_ascii=False, indent=2), flush=True)
    if not estimate["disk_budget_ok"]:
        print("Insufficient disk budget, end pressure test (not included in any data)")
        return 1

    t0 = time.perf_counter()
    with np.load(npz) as z:
        gray = z["gray"]
        env = z["envelope"]
        e = env != 0
        hist_counts = np.histogram(gray[e], bins=1024, range=(0, 65535))[0]
        hist = Histogram(hist_counts, np.linspace(0, 65535, 1025))
        model, rec = build_model_from_histogram(hist, classes=3)
        model.set_flow(model.sorted_phases()[0].phase_id, 10)
        flow_assignment = default_regions(model, source="manual")
        rock = build_rock_labels(gray, e, model)
        flow = build_flow_labels(rock, model)
        ctx = AssignmentContext(gray=gray, roi_mask=e, rock_labels=rock,
                                flow_labels=flow, spacing_m_xyz=(dx, dx, dx), model=model)
        maps = flow_assignment.apply(ctx)
    t_compute = time.perf_counter() - t0
    peak_after_compute = peak_working_set_mb()

    tmp = os.path.join("artifacts", "_stress_tmp")
    if os.path.isdir(tmp):
        shutil.rmtree(tmp)
    os.makedirs(tmp)
    write_times = {}
    try:
        arrays = {
            "pore_u8.raw": (maps["flow_labels"] == 10).astype(np.uint8),
            "rock_phase_labels.raw": rock,
            "flow_model_labels.raw": maps["flow_labels"],
            "porosity_map.raw": maps["porosity"],
            "permeability_map.raw": np.stack([maps["kxx"], maps["kyy"], maps["kzz"]], axis=-1),
            "evidence_code.raw": maps["evidence_code"],
            "pore_evidence_code.raw": maps["pore_evidence_code"],
        }
        t0 = time.perf_counter()
        for name, arr in arrays.items():
            exporter.write_raw(os.path.join(tmp, name), arr)
        t_write = time.perf_counter() - t0
        total_written = sum(os.path.getsize(os.path.join(tmp, n)) for n in arrays)
        t0 = time.perf_counter()
        for name in arrays:
            dtype = np.uint8 if arrays[name].dtype == np.uint8 else "<f4"
            np.fromfile(os.path.join(tmp, name), dtype=dtype)
        t_read = time.perf_counter() - t0
        write_times = {"write_s": round(t_write, 2), "read_s": round(t_read, 2),
                       "bytes": total_written,
                       "write_MBps": round(total_written / 1e6 / max(t_write, 1e-9), 1),
                       "read_MBps": round(total_written / 1e6 / max(t_read, 1e-9), 1)}
    finally:
        shutil.rmtree(tmp, ignore_errors=True)

    peak = peak_working_set_mb()
    report = {
        "created_at": datetime.now().isoformat(),
        "pre_estimate": estimate,
        "measured": {
            "compute_s": round(t_compute, 2),
            "peak_working_set_MB": round(peak, 1),
            "peak_after_compute_MB": round(peak_after_compute, 1),
            "binary_export": write_times,
            "ascii_multi_estimate_write_s": round(
                estimate["ascii_multi_estimate_MB"] / max(args.ascii_write_MBps, 1e-9), 1),
        },
        "thresholds_multi_otsu": rec["multi_otsu"]["thresholds"],
        "threshold_note": ("The pressure test uses ROI histogram Multi - Otsu as a split scenario."
                           "For resource measurement purposes only, and not for formal pore determination."),
        "counts": {"pore_voxels": int(arrays["pore_u8.raw"].sum()),
                   "flow_label_counts": {str(k): int(v) for k, v in
                                         zip(*np.unique(maps["flow_labels"], return_counts=True))}},
        "pore_status": maps["pore_status"],
        "decision": {
            "format_default": "unchanged (ascii_vti)",
            "binary_exports_written_persistently": False,
            "reason": "This benchmark measures resource use and throughput. Changing formats requires downstream reader support.",
        },
        "openlb_import_status": "not_tested_on_A",
    }
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    with open(args.out, "x", encoding="utf-8", newline="\n") as f:
        json.dump(report, f, ensure_ascii=False, indent=2)
        f.write("\n")
    print(json.dumps(report, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
