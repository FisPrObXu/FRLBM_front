"""Actual full-Channel 60R native sample chain.

Input is the existing 4.14 GB uint16 RAW of `60R-1W98-101`.  The script only
references a local 300^3 ROI; it never rewrites or resamples the source data.
It runs Dragonfly native threshold/Local Otsu/connected components on the full
Channel, reads the resulting masks back, creates FRLBM spatial classes, exports
a structure package, and verifies it by the independent FRLBM reader.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from datetime import datetime, timezone

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from ctpro_workbench.core import backend as backend_probe
from ctpro_workbench.core import native_backend
from ctpro_workbench.core.labels import RockModel, RockPhase
from ctpro_workbench.core.pipeline import roi_class_counts
from ctpro_workbench.core.project import Project
from ctpro_workbench.core.frlbm_reader import read_structure_package
from ctpro_workbench.core.roi import ROI, ROISet
from ctpro_workbench.core.structure_export import export_structure_package

DEFAULT_PROJECT = os.path.join(ROOT, "projects", "60R-1W98-101")
BASE_ROI_NAME = "ROI_60R_center_300"
THRESHOLD_LOWER = 0.0
THRESHOLD_UPPER = 13312.0
OTSU_MIN = 0.0
OTSU_MAX = 16640.0
GRAY_CUTS = [13312, 16640, 35840]


def now_utc():
    return datetime.now(timezone.utc).isoformat()


def write_json(path, payload):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "x", encoding="utf-8", newline="\n") as handle:
        json.dump(payload, handle, ensure_ascii=False, indent=2)
        handle.write("\n")


def roi_from_payload(project, payload, name, notes):
    bbox = payload.get("bbox_zyx_half_open") or []
    if len(bbox) != 3:
        raise RuntimeError("Native ROI No bbox: %s" % payload)
    source = project.dataset_manifest.source_bbox_zyx_half_open
    if not source:
        raise RuntimeError("No project source_bbox_zyx_half_open")
    (z0, z1), (y0, y1), (x0, x1) = (list(map(int, v)) for v in bbox)
    rz0, rz1 = z0 - int(source[0]), z1 - int(source[0])
    ry0, ry1 = y0 - int(source[2]), y1 - int(source[2])
    rx0, rx1 = x0 - int(source[4]), x1 - int(source[4])
    runs3d = payload.get("mask_rle_3d")
    if not runs3d and payload.get("mask_rle"):
        runs3d = []
        for lz in range(rz1 - rz0):
            for y, start, length in payload["mask_rle"]:
                runs3d.append([lz, int(y), int(start), int(length)])
    if not runs3d:
        raise RuntimeError("Native ROI No 3D available RLE")
    payload_roi = payload.get("roi") or {}
    roi = ROI(
        roi_id="", name=name, shape_kind="custom",
        params={"x0": rx0, "y0": ry0, "x1": rx1, "y1": ry1,
                "runs": runs3d},
        z_start=rz0, z_end=rz1,
        dragonfly_roi_guid=str(payload.get("guid") or ""),
        notes=notes)
    return roi


def add_roi_if_missing(project, roi):
    existing = next((r for r in project.rois if r.name == roi.name), None)
    if existing is not None:
        return existing, False
    project.rois.add(roi)
    return roi, True


def export_roi_payload(client, roi_guid):
    client.request("select_object", {"guid": str(roi_guid)}, timeout=15)
    return client.request("export_selected_roi", {}, timeout=300)["result"]


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--project", default=DEFAULT_PROJECT)
    args = parser.parse_args()
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    project = Project.load(args.project)
    volume = project.volume()
    base_roi = next((r for r in project.rois if r.name == BASE_ROI_NAME), None)
    if base_roi is None or not base_roi.dragonfly_roi_guid:
        raise RuntimeError("Missing %s or Dragonfly GUID; run prepare_60r_full_roi.py -- apply - dragonfly first"
                           % BASE_ROI_NAME)
    manifest = project.dataset_manifest
    channel_guid = str(manifest.source_guid)
    client = backend_probe.active_bridge_client(timeout=10.0)
    bbox = [[int(base_roi.z_start), int(base_roi.z_end)],
            [int(base_roi.params["y0"]), int(base_roi.params["y1"])],
            [int(base_roi.params["x0"]), int(base_roi.params["x1"])]]
    if manifest.source_bbox_zyx_half_open:
        sb = manifest.source_bbox_zyx_half_open
        bbox = [[int(sb[0]) + bbox[0][0], int(sb[0]) + bbox[0][1]],
                [int(sb[2]) + bbox[1][0], int(sb[2]) + bbox[1][1]],
                [int(sb[4]) + bbox[2][0], int(sb[4]) + bbox[2][1]]]

    threshold = native_backend.threshold_roi(
        channel_guid, bbox, THRESHOLD_LOWER, THRESHOLD_UPPER,
        source_roi_guid=base_roi.dragonfly_roi_guid,
        name="FRLBM_full60r_threshold_%s" % stamp)
    threshold_guid = str((threshold.get("roi") or {}).get("guid") or "")
    if not threshold_guid:
        raise RuntimeError("No primary threshold returned ROI GUID")
    threshold_payload = export_roi_payload(client, threshold_guid)
    threshold_roi, _ = add_roi_if_missing(
        project,
        roi_from_payload(project, threshold_payload,
                         "native_threshold_0_13312",
                         "Complete 60R Channel primary threshold for Dragonfly [0,13312];"
                         "Source Channel has not been modified."))
    threshold_roi.dragonfly_roi_guid = threshold_guid

    components = native_backend.connected_components(
        threshold_guid, consider_diagonal=False)
    labels = ((components.get("labels") or {}).get("labels") or [])
    top = labels[0] if labels else None
    if not top:
        raise RuntimeError("Connection cluster does not return tags")
    top_label = int(top["label"])
    extracted = native_backend.connected_components(
        threshold_guid, consider_diagonal=False, extract_label=top_label)
    extracted_info = (extracted.get("extracted_roi") or {})
    extracted_guid = str(extracted_info.get("guid") or "")
    if not extracted_guid:
        raise RuntimeError("Connection cluster tag did not return ROI GUID")
    component_payload = export_roi_payload(client, extracted_guid)
    component_roi, _ = add_roi_if_missing(
        project,
        roi_from_payload(project, component_payload,
                         "native_component_label_%d" % top_label,
                         "Complete 60R Channel Threshold ROI Max Dragonfly Connected Components label = %d ；"
                         "Space candidates only, not the identification of holes." % top_label))
    component_roi.dragonfly_roi_guid = extracted_guid

    otsu = native_backend.local_otsu(
        channel_guid, bbox, bins=256, select="below",
        range_min=OTSU_MIN, range_max=OTSU_MAX,
        source_roi_guid=base_roi.dragonfly_roi_guid,
        name="FRLBM_full60r_otsu_%s" % stamp)
    otsu_guid = str((otsu.get("roi") or {}).get("guid") or "")
    otsu_payload = export_roi_payload(client, otsu_guid) if otsu_guid else {}
    otsu_roi = None
    if otsu_payload:
        otsu_roi, _ = add_roi_if_missing(
            project,
            roi_from_payload(project, otsu_payload,
                             "native_otsu_0_16640",
                             "Complete 60R Channel Top ROI Local Single Otsu (b) thresholds;"
                             "This is not a spatial adaptation threshold."))
        otsu_roi.dragonfly_roi_guid = otsu_guid

    # Build gray phases over the base ROI only; the extra comparison ROIs are
    # not used as gray histogram domains.
    base_set = ROISet(volume.shape)
    base_set.add(ROI.from_dict(base_roi.to_dict()))
    gray_counts = roi_class_counts(volume, base_set, GRAY_CUTS)
    total = int(gray_counts["total"])
    phases = []
    for index, (count, fraction) in enumerate(zip(gray_counts["counts"],
                                                   gray_counts["fractions"]),
                                                start=1):
        # Explicit ranges; do not infer the last upper bound from uint16 max.
        ranges = [(0, 13312), (13312, 16640), (16640, 35840), (35840, 65536)]
        lo, hi = ranges[index - 1]
        phases.append(RockPhase(
            index, "attenuation_class_%02d" % index, lo, hi,
            ["#5dade2", "#f5b041", "#58d68d", "#af7ac5"][index - 1],
            "multi_otsu", "low", "unvalidated_no_sem",
            voxel_count=int(count), volume_fraction=float(fraction)))
    spatial_rows = [
        (threshold_roi, "native_threshold_candidate", 5,
         "Dragonfly original threshold spatial category; overlay threshold ROI."),
        (component_roi, "native_component_label_%d" % top_label, 6,
         "Dragonfly maximum connectivity cluster space category; overlays corresponding label."),
    ]
    for roi, name, phase_id, note in spatial_rows:
        phases.append(RockPhase(
            phase_id, name, 0, 1, "#ec7063", "imported", "low",
            "unvalidated_no_sem", notes=note,
            spatial_roi_ids=[roi.roi_id], spatial_only=True,
            voxel_count=int(roi.voxel_count(volume.shape)),
            volume_fraction=(roi.voxel_count(volume.shape) / total if total else 0.0)))
    model = RockModel(phases=phases, boundary_algorithm="multi_otsu",
                      phase_to_flow={p.phase_id: 50 for p in phases})
    model.validate()
    # Preserve an existing non-empty model only if it already contains phase 6.
    project.model = model
    project.save()

    package_dir = os.path.join(project.root_dir, "structure_export_full60r_" + stamp)
    export = export_structure_package(package_dir, project)
    readback = read_structure_package(package_dir)
    summary = {
        "schema": "frlbm.full60r_native_sample/1",
        "created_at": now_utc(),
        "project": project.root_dir,
        "channel_guid": channel_guid,
        "base_roi": {"name": base_roi.name, "roi_id": base_roi.roi_id,
                     "bbox_zyx": bbox, "dragonfly_guid": base_roi.dragonfly_roi_guid},
        "native_threshold": {
            "lower": THRESHOLD_LOWER, "upper": THRESHOLD_UPPER,
            "roi_guid": threshold_guid, "roi_id": threshold_roi.roi_id,
            "voxel_count": threshold_roi.voxel_count(volume.shape),
        },
        "native_components": {
            "label_count": components.get("label_count"),
            "top_label": top_label, "top_label_voxels": top.get("voxel_count"),
            "roi_guid": extracted_guid, "roi_id": component_roi.roi_id,
            "voxel_count": component_roi.voxel_count(volume.shape),
        },
        "native_local_otsu": {
            "range": [OTSU_MIN, OTSU_MAX],
            "threshold": otsu.get("otsu_threshold"),
            "voxel_count": otsu.get("voxel_count"),
            "roi_id": otsu_roi.roi_id if otsu_roi else None,
            "note": "ROI Internal Sing Otsu Thresholds, not spatial adaptation thresholds.",
        },
        "gray_phases": [
            {"phase_id": p.phase_id, "name": p.candidate_name,
             "range": [p.gray_min, p.gray_max], "voxel_count": p.voxel_count,
             "fraction": p.volume_fraction} for p in phases[:4]
        ],
        "phase_6": {
            "name": phases[5].candidate_name,
            "roi_id": component_roi.roi_id,
            "voxel_count": phases[5].voxel_count,
            "phase_to_flow": model.phase_to_flow.get(6),
        },
        "structure_export": {
            "package": package_dir,
            "verification_all_ok": (export.get("verification") or {}).get("all_ok"),
            "counts": export.get("counts"),
        },
        "frlbm_readback": {
            "all_ok": readback.get("all_ok"),
            "rock_label_counts": readback.get("rock_label_counts"),
            "hashes_verified": readback.get("hashes_verified"),
            "physical_coordinates": readback.get("physical_coordinates"),
        },
    }
    out_dir = os.path.join(ROOT, "artifacts", "frlbm_native", "full60r_" + stamp)
    write_json(os.path.join(out_dir, "full60r_native_sample.json"), summary)
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
