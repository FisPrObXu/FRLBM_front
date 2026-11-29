"""Real native Dagonfly -> A -> FRLBM readback acceptance.

This script uses the current live FRLBM bridge and a real 300x300x300 subset of
the 60R source volume.  It does not create a synthetic CT image.  The subset is
loaded into Dragonfly as a diagnostic Channel by an allowlisted bridge action
only because the source Dragonfly session was restarted during plugin work.
"""
from __future__ import annotations

import hashlib
import json
import os
import shutil
import sys
from datetime import datetime, timezone

import numpy as np

PACKAGE_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if PACKAGE_ROOT not in sys.path:
    sys.path.insert(0, PACKAGE_ROOT)

from ctpro_workbench.core import backend as backend_probe
from ctpro_workbench.core import native_backend
from ctpro_workbench.core.dataset import DatasetManifest, sha256_file
from ctpro_workbench.core.frlbm_reader import read_structure_package
from ctpro_workbench.core.labels import RockPhase
from ctpro_workbench.core.project import create_project
from ctpro_workbench.core.roi import ROI
from ctpro_workbench.core.structure_export import export_structure_package

SOURCE_RAW = os.path.join(PACKAGE_ROOT, "projects", "60R-1W98-101",
                          "dataset", "source_dragonfly.raw")
SOURCE_SHAPE = (2300, 1800, 500)
SOURCE_BBOX = (1000, 1300, 750, 1050, 100, 400)
SPACING = (9.31149e-06, 9.31149e-06, 9.31149e-06)
SOURCE_ORIGIN = (-4.655745e-06, -4.655745e-06, -4.655745e-06)
SOURCE_GUID = "01E8832479EC4519A46FDEAC82046631CxvChannel"
OUT_ROOT = os.path.join(PACKAGE_ROOT, "artifacts", "frlbm_native")


def _utc():
    return datetime.now(timezone.utc).isoformat()


def _write(path, payload):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "x", encoding="utf-8", newline="\n") as handle:
        json.dump(payload, handle, ensure_ascii=False, indent=2)
        handle.write("\n")


def _copy_real_subset(target_raw):
    os.makedirs(os.path.dirname(target_raw), exist_ok=True)
    src = np.memmap(SOURCE_RAW, dtype="<u2", mode="r", shape=SOURCE_SHAPE,
                    order="C")
    z0, z1, y0, y1, x0, x1 = SOURCE_BBOX
    subset = np.ascontiguousarray(src[z0:z1, y0:y1, x0:x1])
    with open(target_raw, "xb") as handle:
        handle.write(subset.tobytes(order="C"))
    return subset


def main() -> int:
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    run_dir = os.path.join(OUT_ROOT, "run_" + stamp)
    os.makedirs(run_dir, exist_ok=False)
    project_root = os.path.join(PACKAGE_ROOT, "projects", "60R_native_" + stamp)
    raw_path = os.path.join(project_root, "dataset", "source_native_roi300.raw")
    os.makedirs(os.path.dirname(raw_path), exist_ok=True)
    subset = _copy_real_subset(raw_path)
    source_sha = sha256_file(raw_path)

    client = backend_probe.active_bridge_client(timeout=10.0)
    capabilities = native_backend.capabilities()
    # The bridge diagnostic action only accepts RAW files inside its own
    # exchange directory.  Copy the already validated real subset there so a
    # fresh Dragonfly session can be verified without a manual Channel import.
    diag_dir = os.path.join(client.exchange_dir, "output", "native_accept_input_" + stamp)
    os.makedirs(diag_dir, exist_ok=False)
    diag_raw = os.path.join(diag_dir, "source_native_roi300.raw")
    shutil.copyfile(raw_path, diag_raw)
    origin = (SOURCE_ORIGIN[0] + SOURCE_BBOX[4] * SPACING[0],
              SOURCE_ORIGIN[1] + SOURCE_BBOX[2] * SPACING[1],
              SOURCE_ORIGIN[2] + SOURCE_BBOX[0] * SPACING[2])
    diagnostic_payload = client.request(
        "diagnostic_create_channel_from_raw",
        {"raw_path": diag_raw, "shape_zyx": [300, 300, 300],
         "dtype": "uint16", "spacing_xyz_m": list(SPACING),
         "origin_xyz_m": list(origin),
         "title": "FRLBM_diag_60R_roi300_" + stamp},
        timeout=240)["result"]
    diagnostic = diagnostic_payload.get("channel") or {}
    channel_guid = diagnostic.get("guid")
    if not channel_guid:
        raise RuntimeError("Diagnostic Channel creation failed: %s" % diagnostic_payload)
    bbox = [[0, 300], [0, 300], [0, 300]]
    threshold = native_backend.threshold_roi(
        channel_guid, bbox, 0, 13312,
        name="FRLBM_accept_threshold_0_13312_" + stamp)
    threshold_roi = threshold["roi"]["guid"]
    client.request("select_object", {"guid": threshold_roi}, timeout=15)
    mask_payload = client.request("export_selected_roi", {}, timeout=180)["result"]
    components = native_backend.connected_components(
        threshold_roi, consider_diagonal=False)
    multi_guid = (components.get("multi_roi") or {}).get("guid")
    multi_export = None
    if multi_guid:
        try:
            multi_export = native_backend.export_multiroi(multi_guid)
        except Exception as exc:  # noqa: BLE001
            multi_export = {"error": "%s: %s" % (type(exc).__name__, exc)}
    otsu = native_backend.local_otsu(
        channel_guid, bbox, bins=256, select="below",
        range_min=0, range_max=16640,
        name="FRLBM_accept_otsu_0_16640_" + stamp)
    otsu_roi = (otsu.get("roi") or {}).get("guid")
    boolean = native_backend.roi_boolean(
        threshold_roi, "intersection", roi_b_guid=otsu_roi,
        name="FRLBM_accept_boolean_" + stamp)

    # Independent count from the real RAW.  Dragonfly's range API may include
    # the upper boundary, so do not assume the A-side half-open interval.
    raw_threshold_half_open = int(np.count_nonzero(
        (subset >= 0) & (subset < 13312)))
    raw_threshold_closed = int(np.count_nonzero(
        (subset >= 0) & (subset <= 13312)))
    raw_threshold_boundary = int(np.count_nonzero(subset == 13312))
    native_threshold_count = int(threshold.get("voxel_count") or 0)
    otsu_value = float(otsu.get("otsu_threshold") or 0.0)
    raw_otsu_below = int(np.count_nonzero(subset < otsu_value))
    raw_otsu_at_or_below = int(np.count_nonzero(subset <= otsu_value))
    native_otsu_count = int(otsu.get("voxel_count") or 0)

    # The native ROI payload uses the diagnostic channel's 300^3 index space.
    runs3d = mask_payload.get("mask_rle_3d") or []
    if not runs3d:
        raise RuntimeError("Dragonfly threshold ROI did not return mask_rle_3d")
    native_bbox = mask_payload.get("bbox_zyx_half_open") or bbox
    (z0, z1), (y0, y1), (x0, x1) = native_bbox
    if (z0, z1, y0, y1, x0, x1) != (0, 300, 0, 300, 0, 300):
        raise RuntimeError("Diagnosis ROI bbox is not the expected full 3003:%s" % (native_bbox,))

    # Physical origin of the first voxel in the exported 300³ subset.
    manifest = DatasetManifest(
        dataset_id="FdkRecon-ushort-500x1800x2300",
        path=raw_path, format="raw", dtype="uint16", endianness="<",
        header_bytes=0, shape_zyx=(300, 300, 300), order="C",
        spacing_m_xyz=SPACING, spacing_evidence="measured",
        origin_m_xyz=origin, origin_evidence="inferred",
        direction_evidence="unknown", unit="Density",
        notes="Real 60R data, 3003 primary validation subset; unsampled, unrotated uint8.",
        sha256=source_sha, source_bytes=os.path.getsize(raw_path),
        source_kind="dragonfly_channel", source_guid=SOURCE_GUID,
        source_title="FdkRecon-ushort-500x1800x2300",
        source_bbox_zyx_half_open=SOURCE_BBOX,
        source_shape_zyx=SOURCE_SHAPE, source_dtype="uint16",
        source_byte_order="<", source_shape_xyz=(500, 1800, 2300),
        source_t_size=2, source_t_index=0, import_scope="custom_roi",
        import_mode="FRLBM_NATIVE_ACCEPTANCE_SUBSET",
        total_bytes=os.path.getsize(raw_path),
        raw_file_size=os.path.getsize(raw_path),
        metadata_evidence="real_60R_project_raw_memmap_and_native_bridge",
        import_status="complete")
    project = create_project(project_root, "60R_native_acceptance", manifest)
    roi = ROI(
        roi_id="", name="Dragonfly_native_threshold_0_13312",
        shape_kind="custom",
        params={"x0": 0, "y0": 0, "x1": 300, "y1": 300, "runs": runs3d},
        z_start=0, z_end=300, dragonfly_roi_guid=str(mask_payload.get("guid") or ""),
        notes="Dragonfly native threshold ROI ; Autoreading from a bridge; no change in source greyscale.")
    project.rois.add(roi)
    project.model.phases = [
        RockPhase(1, "attenuation_class_01", 0, 13312, "#5dade2",
                  "multi_otsu", "low", "unvalidated_no_sem"),
        RockPhase(2, "attenuation_class_02", 13312, 16640, "#f5b041",
                  "multi_otsu", "low", "unvalidated_no_sem"),
        RockPhase(3, "attenuation_class_03", 16640, 35840, "#58d68d",
                  "multi_otsu", "low", "unvalidated_no_sem"),
        RockPhase(4, "attenuation_class_04", 35840, 65536, "#af7ac5",
                  "multi_otsu", "low", "unvalidated_no_sem"),
        RockPhase(5, "native_threshold_candidate", 0, 1, "#ec7063",
                  "imported", "low", "unvalidated_no_sem",
                  spatial_roi_ids=[roi.roi_id], spatial_only=True),
    ]
    project.model.phase_to_flow = {p.phase_id: 50 for p in project.model.phases}
    project.model.validate()
    project.save()

    package_dir = os.path.join(project_root, "structure_export_native_" + stamp)
    export = export_structure_package(package_dir, project)
    readback = read_structure_package(package_dir)
    summary = {
        "schema": "frlbm.native_acceptance/1",
        "created_at": _utc(),
        "project_root": project_root,
        "raw": {"path": raw_path, "bytes": os.path.getsize(raw_path),
                "sha256": source_sha, "shape_zyx": [300, 300, 300],
                "min": int(subset.min()), "max": int(subset.max())},
        "dragonfly": capabilities.get("dragonfly"),
        "native_capabilities": {
            "algorithms": [
                {key: item.get(key) for key in ("key", "label", "status", "reason")}
                for item in (capabilities.get("algorithms") or [])
            ],
            "plugins": [
                {key: item.get(key) for key in (
                    "key", "title", "plugin_class", "available", "startup")}
                for item in (capabilities.get("plugins") or [])
            ],
            "evidence": capabilities.get("evidence"),
        },
        "native_channel": diagnostic,
        "diagnostic_input": {
            "path": diag_raw,
            "bytes": os.path.getsize(diag_raw),
            "sha256": sha256_file(diag_raw),
            "sample_zyx": diagnostic_payload.get("sample_zyx"),
            "source_modified": diagnostic_payload.get("source_modified"),
        },
        "native_threshold": {
            "roi_guid": threshold_roi,
            "voxel_count": native_threshold_count,
            "lower": threshold.get("lower"), "upper": threshold.get("upper"),
            "mask_bbox_zyx_half_open": native_bbox,
            "mask_rle_3d_count": len(runs3d),
        },
        "raw_threshold_crosscheck": {
            "range": [0, 13312],
            "raw_half_open_upper": raw_threshold_half_open,
            "raw_closed_upper": raw_threshold_closed,
            "raw_boundary_value_count": raw_threshold_boundary,
            "native_count": native_threshold_count,
            "native_equals_half_open": native_threshold_count == raw_threshold_half_open,
            "native_equals_closed": native_threshold_count == raw_threshold_closed,
            "interpretation": ("Dragonfly Original Livelihoods in line with the upper boundary of the closed zone"
                               if native_threshold_count == raw_threshold_closed
                               else ("Dragonfly Original Livelihoods in line with Half-Awagon"
                                     if native_threshold_count == raw_threshold_half_open
                                     else "The original number of livelihoods is not consistent with both original counts and requires review")),
        },
        "native_components": {
            "multi_roi_guid": multi_guid,
            "label_count": components.get("label_count"),
            "top_labels": (components.get("labels") or {}).get("labels", [])[:10],
            "export": multi_export,
        },
        "native_local_otsu": {
            "roi_guid": otsu_roi,
            "voxel_count": native_otsu_count,
            "otsu_threshold": otsu.get("otsu_threshold"),
            "bins": otsu.get("bins"), "select": otsu.get("select"),
            "range_min": otsu.get("range_min"),
            "range_max": otsu.get("range_max"),
            "raw_below_threshold": raw_otsu_below,
            "raw_at_or_below_threshold": raw_otsu_at_or_below,
            "native_equals_below": native_otsu_count == raw_otsu_below,
            "native_equals_at_or_below": native_otsu_count == raw_otsu_at_or_below,
        },
        "native_roi_boolean": {
            "roi_guid": (boolean.get("roi") or {}).get("guid"),
            "operation": boolean.get("operation"),
            "voxel_count": (boolean.get("voxel_count")
                            or (boolean.get("roi") or {}).get("voxel_count")),
            "roi_a_guid": threshold_roi, "roi_b_guid": otsu_roi,
        },
        "project_spatial_phase": {
            "phase_id": 5, "roi_id": roi.roi_id,
            "spatial_only": True,
        },
        "structure_export": {
            "package": package_dir,
            "verification_all_ok": (export.get("verification") or {}).get("all_ok"),
            "pore_candidate_voxels": (export.get("counts") or {}).get(
                "pore_candidate_voxels"),
            "rock_label_counts": (export.get("counts") or {}).get(
                "rock_label_counts"),
        },
        "frlbm_readback": {
            "all_ok": readback.get("all_ok"),
            "shape_zyx": readback.get("shape_zyx"),
            "rock_label_counts": readback.get("rock_label_counts"),
            "hashes_verified": readback.get("hashes_verified"),
            "physical_coordinates": readback.get("physical_coordinates"),
        },
        "note": ("Original CT is 60R real data; original results are still candidate categories, not mineral designations,"
                 "Porosity or measured penetration has been verified."),
    }
    _write(os.path.join(run_dir, "native_acceptance.json"), summary)
    compact = {
        key: summary[key] for key in (
            "schema", "created_at", "project_root", "raw", "dragonfly",
            "native_capabilities", "native_channel", "diagnostic_input", "native_threshold",
            "raw_threshold_crosscheck", "native_local_otsu",
            "native_roi_boolean", "project_spatial_phase",
            "structure_export", "frlbm_readback", "note")
    }
    raw_components = summary.get("native_components") or {}
    export = raw_components.get("export") or {}
    export_meta = export.get("meta") or {}
    compact["native_components"] = {
        "multi_roi_guid": raw_components.get("multi_roi_guid"),
        "label_count": raw_components.get("label_count"),
        "top_labels": raw_components.get("top_labels"),
        "export": {
            "out_dir": export.get("out_dir"),
            "meta": {key: export_meta.get(key) for key in (
                "request_id", "multi_roi_guid", "source_title", "shape_zyx",
                "dtype", "endianness", "array_file", "bytes", "sha256",
                "spacing_xyz_m", "origin_xyz_m", "source_modified", "note")},
        },
    }
    _write(os.path.join(run_dir, "native_acceptance_summary.json"), compact)
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
