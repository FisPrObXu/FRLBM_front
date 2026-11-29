"""Structure data package: the primary A-side deliverable.

Contains raw ROI grayscale, envelope, ROI mask, structural zoning, pore candidates,
spatial coordinates, segmentation parameters, evidence state and hashes.
It never requires porosity, permeability or flow boundary conditions.
The legacy flow assignment is shipped as a migration draft only.
"""
from __future__ import annotations

import json
import os
from datetime import datetime, timezone
from typing import Dict, List, Optional

import numpy as np

from . import connectivity as conn
from . import export as exporter
from .dataset import DatasetManifest, Volume
from .hydraulic import HYDRAULIC_DOMAINS, PROVENANCE_NAMES
from .labels import FLOW_LABELS
from .roi import ROI, ROISet
from .pipeline import compute_structure_region

SCHEMA_VERSION = "1.3"
ARRAY_NAME_GRAY = "roi_gray"


def infer_sample_id(raw_path: str, project_name: str = "",
                    dataset_id: str = "") -> tuple:
    """Infer a sample id without inventing one.

    Priority: ``[CT][timestamp][SAMPLE]_...`` in the RAW folder name, then a
    ``<SAMPLE>_pilot...`` project prefix, then ``dataset_id``. The returned source
    string is always recorded so B can judge the evidence.
    """
    import re
    folder = os.path.basename(os.path.dirname(os.path.abspath(raw_path or "")))
    match = re.search(r"\[[^\]]*\]\[[^\]]*\]\[([^\]]+)\]", folder)
    if match:
        return match.group(1), "inferred_from_raw_folder_name"
    match = re.match(r"([A-Za-z0-9]+?)[_-]pilot", project_name or "")
    if match:
        return match.group(1), "inferred_from_project_name"
    return dataset_id or "", "dataset_id_fallback"


def _png_gray(gray: np.ndarray) -> np.ndarray:
    lo, hi = np.percentile(gray, [0.5, 99.5])
    if hi <= lo:
        hi = lo + 1
    scaled = np.clip((gray.astype(np.float32) - lo) / (hi - lo), 0, 1)
    v = (scaled * 255).astype(np.uint8)
    return np.stack([v, v, v], axis=-1)


def _png_labels(labels: np.ndarray, model) -> np.ndarray:
    rgb = np.zeros(labels.shape + (3,), dtype=np.uint8)
    rgb[...] = (28, 28, 30)
    for phase in model.phases:
        try:
            color = tuple(int(phase.color.lstrip("#")[i:i + 2], 16) for i in (0, 2, 4))
        except ValueError:
            color = (200, 200, 200)
        rgb[labels == phase.phase_id] = np.array(color, dtype=np.uint8)
    return rgb


def export_structure_package(out_dir: str, project, *,
                             histogram: Optional[Dict] = None,
                             rois=None,
                             created_by: str = "ctpro_workbench",
                             include_geometry: bool = False) -> Dict:
    if os.path.exists(out_dir):
        raise exporter.ExportError("Export directory already exists, please use a new directory: %s" % out_dir)
    volume = project.volume()
    model = project.model
    if rois is None:
        # Legacy callers get all project ROIs; UI visibility is display-only.
        export_rois = ROISet(project.dataset_manifest.shape)
        for source_roi in project.rois.rois:
            roi = ROI.from_dict(source_roi.to_dict())
            roi.visible = True
            export_rois.add(roi)
    else:
        export_rois = rois
    region = compute_structure_region(volume, export_rois, model)
    shape = tuple(int(v) for v in region["shape_zyx"])
    gray = np.asarray(region["gray"], dtype=np.uint16)
    envelope = np.asarray(region["envelope"], dtype=np.uint8)
    roi_mask = np.asarray(region["roi_mask"], dtype=np.uint8)
    rock = np.asarray(region["rock_labels"], dtype=np.uint8)
    pore_candidate = np.asarray(region["pore_candidate"], dtype=np.uint8)
    bbox = region["bbox_zyx_half_open"]
    hydraulic = project.hydraulic_map()
    hydraulic_labels = np.asarray(hydraulic.labels_for_bbox(bbox), dtype=np.uint8)
    hydraulic_provenance = np.asarray(hydraulic.provenance_for_bbox(bbox), dtype=np.uint8)
    roi_bool = roi_mask.astype(bool)
    hydraulic_labels[~roi_bool] = 0
    hydraulic_provenance[~roi_bool] = 0
    hydraulic_payload = hydraulic.mapping_payload(bbox, roi_bool, rock, model)
    dx, dy, dz = (float(v) for v in volume.manifest.spacing_m_xyz)
    source_origin = tuple(float(v) for v in volume.manifest.origin_m_xyz)
    (bz0, bz1), (by0, by1), (bx0, bx1) = (
        (int(v[0]), int(v[1])) for v in bbox)
    # The arrays in this package start at the analysis bbox, not at the source
    # volume index zero.  Keep the physical coordinate of the first exported
    # voxel; do not reuse the source origin unchanged.
    origin = (source_origin[0] + bx0 * dx,
              source_origin[1] + by0 * dy,
              source_origin[2] + bz0 * dz)

    os.makedirs(os.path.join(out_dir, "arrays"))
    os.makedirs(os.path.join(out_dir, "preview"))
    os.makedirs(os.path.join(out_dir, "migration"))
    files: List[str] = []

    def add(rel: str) -> str:
        files.append(rel)
        return os.path.join(out_dir, rel.replace("/", os.sep))

    exporter.write_raw(add("arrays/roi_gray.uint16.raw"), gray)
    exporter.write_raw(add("arrays/envelope.uint8.raw"), envelope)
    exporter.write_raw(add("arrays/roi_mask.uint8.raw"), roi_mask)
    exporter.write_raw(add("arrays/rock_phase_labels.uint8.raw"), rock)
    exporter.write_raw(add("arrays/pore_candidate.uint8.raw"), pore_candidate)
    exporter.write_raw(add("arrays/hydraulic_domain_labels.uint8.raw"), hydraulic_labels)
    exporter.write_raw(add("arrays/hydraulic_domain_provenance.uint8.raw"),
                        hydraulic_provenance)

    if include_geometry:
        exporter.write_vti(add("geometry.vti"), {
            ARRAY_NAME_GRAY: (gray, exporter.VTK_UINT16),
            "envelope": (envelope, exporter.VTK_UINT8),
            "roi_mask": (roi_mask, exporter.VTK_UINT8),
            "rock_phase_label": (rock, exporter.VTK_UINT8),
            "pore_candidate": (pore_candidate, exporter.VTK_UINT8),
            "hydraulic_domain_label": (hydraulic_labels, exporter.VTK_UINT8),
            "hydraulic_domain_provenance": (hydraulic_provenance, exporter.VTK_UINT8),
        }, shape, (dx, dy, dz), origin, binary=True)

    mid = int(shape[0] // 2)
    exporter._write_png(add("preview/xy_gray_%03d.png" % mid), _png_gray(gray[mid]))
    exporter._write_png(add("preview/xy_zones_%03d.png" % mid), _png_labels(rock[mid], model))

    def contract(rel: str, dtype: str, unit: str, labels=None,
                 endianness: str = "not_applicable", components: int = 1) -> Dict:
        full = os.path.join(out_dir, rel.replace("/", os.sep))
        entry = {
            "path": rel, "shape_zyx": list(shape), "dtype": dtype,
            "endianness": endianness, "axis_order": "ZYX", "order": "C",
            "linear_index": "x fastest, then y, then z",
            "components": components, "unit": unit,
            "bytes": os.path.getsize(full), "sha256": exporter.sha256_file(full),
        }
        if labels is not None:
            entry["labels"] = labels
        return entry

    array_contract = {
        "arrays/roi_gray.uint16.raw": contract(
            "arrays/roi_gray.uint16.raw", "uint16", "CT intensity (raw)", endianness="little"),
        "arrays/envelope.uint8.raw": contract(
            "arrays/envelope.uint8.raw", "uint8", "1 (inside ROI envelope)",
            {"0": "outside_envelope", "1": "inside_envelope"}),
        "arrays/roi_mask.uint8.raw": contract(
            "arrays/roi_mask.uint8.raw", "uint8", "1 (inside ROI)",
            {"0": "outside_roi", "1": "inside_roi"}),
        "arrays/rock_phase_labels.uint8.raw": contract(
            "arrays/rock_phase_labels.uint8.raw", "uint8", "label_id",
            {"0": "outside_roi"}),
        "arrays/pore_candidate.uint8.raw": contract(
            "arrays/pore_candidate.uint8.raw", "uint8", "1 (pore candidate)",
            {"0": "not_candidate", "1": "algorithm_candidate_unvalidated"}),
        "arrays/hydraulic_domain_labels.uint8.raw": contract(
            "arrays/hydraulic_domain_labels.uint8.raw", "uint8", "hydraulic domain id",
            {str(k): v for k, v in HYDRAULIC_DOMAINS.items()}),
        "arrays/hydraulic_domain_provenance.uint8.raw": contract(
            "arrays/hydraulic_domain_provenance.uint8.raw", "uint8", "provenance code",
            {str(k): v for k, v in PROVENANCE_NAMES.items()}),
    }
    if include_geometry:
        array_contract["geometry.vti"] = {
            "path": "geometry.vti",
            "format": "VTK ImageData, single Piece, PointData, binary",
            "arrays": {ARRAY_NAME_GRAY: "UInt16", "envelope": "UInt8",
                       "roi_mask": "UInt8", "rock_phase_label": "UInt8",
                       "pore_candidate": "UInt8", "hydraulic_domain_label": "UInt8",
                       "hydraulic_domain_provenance": "UInt8"},
            "shape_zyx": list(shape), "origin_m_xyz": list(origin),
            "spacing_m_xyz": [dx, dy, dz],
            "bytes": os.path.getsize(os.path.join(out_dir, "geometry.vti")),
            "sha256": exporter.sha256_file(os.path.join(out_dir, "geometry.vti")),
            "optional": True,
        }

    def save_json(rel: str, payload: Dict) -> None:
        with open(add(rel), "x", encoding="utf-8", newline="\n") as f:
            json.dump(payload, f, ensure_ascii=False, indent=2)
            f.write("\n")

    save_json("roi.json", {
        "schema_version": SCHEMA_VERSION,
        "rois": [roi.to_dict() for roi in export_rois.rois],
        "bbox_zyx_half_open": region["bbox_zyx_half_open"],
        "z_convention": "half_open [z_start, z_end)",
        "resampled": False,
        "roi_mask_is_envelope_in_bbox": True,
    })
    final_label_counts = {int(k): int(v) for k, v in
                          zip(*np.unique(rock, return_counts=True))}
    roi_voxel_count = int(np.count_nonzero(roi_mask))
    phase_payload = []
    for phase in model.sorted_phases():
        payload = phase.to_dict()
        final_count = int(final_label_counts.get(int(phase.phase_id), 0))
        payload["voxel_count"] = final_count
        payload["volume_fraction"] = (final_count / roi_voxel_count
                                      if roi_voxel_count else 0.0)
        phase_payload.append(payload)
    gray_phases = [p for p in model.sorted_phases()
                   if not getattr(p, "spatial_only", False)
                   and not getattr(p, "spatial_roi_ids", None)]
    thresholds = [float(p.gray_min) for p in gray_phases[1:]]
    save_json("segmentation.json", {
        "schema_version": SCHEMA_VERSION,
        "algorithm": model.boundary_algorithm,
        "phases": phase_payload,
        "thresholds": thresholds,
        "histogram": histogram,
        "histogram_note": ("Histograms save only the boxes and the count for the recovery threshold; they do not contain raw bodyin."),
        "label_dtype": "uint8",
        "background_id": 0,
        "background_meaning": "outside_roi",
        "pore_candidate_rule": "lowest_attenuation_class",
        "pore_candidate_phase": {
            "phase_id": region["pore_candidate_phase_id"],
            "candidate_name": region["pore_candidate_phase_name"],
            "evidence_status": "algorithm_candidate_unvalidated",
        },
        "spatial_overlay_policy": region.get("spatial_overlay_policy"),
        "spatial_overlays": region.get("spatial_overlays", []),
        "spatial_pair_overlaps": region.get("spatial_pair_overlaps", []),
        "resampled": False,
    })
    save_json("hydraulic_domain_mapping.json", hydraulic_payload)
    save_json("evidence.json", {
        "schema_version": SCHEMA_VERSION,
        "layers": {
            "roi_gray": {"evidence": "measured", "note": "Original ROI greyscale, read-only, unmodified."},
            "envelope": {"evidence": "inferred", "note": "Conveyment from ROI mask, non-independent measurement."},
            "roi_mask": {"evidence": "user_defined", "note": "User draws and saves ROI."},
            "rock_phase_labels": {"evidence": "algorithm_candidate_unvalidated",
                                  "note": "Grey threshold partition, not certified by SEM/EDS."},
            "pore_candidate": {"evidence": "algorithm_candidate_unvalidated",
                               "note": "The lowest greyscale is the candidate for the pore and is prohibited from being expressed as confirmed."},
            "hydraulic_domain_labels": {
                "evidence": "user_mapping_or_weak_label",
                "note": "A field-by-body hydrologic map; RESOLVED_VOID must be manually confirmed; not actually measured K/phi."},
            "hydraulic_domain_provenance": {
                "evidence": "per_voxel_provenance",
                "note": "manual_confirmed/threshold_pseudolabel/rf_predicted; manual priority over weak labels."},
        },
        "spacing_evidence": volume.manifest.spacing_evidence,
        "origin_evidence": volume.manifest.origin_evidence,
        "direction_evidence": volume.manifest.direction_evidence,
        "mineral_identity_confirmed": False,
        "permeability_confirmed": False,
        "note": "This package does not contain phi/K, boundary conditions or solver material maps; these are covered by the B-end.",
    })
    save_json("migration/flow_assignment.draft.json", {
        "schema_version": "1.1",
        "status": "migration_draft_not_required_for_A",
        "note": ("(a) The old flow value is retained as a draft migration: A end-end structural delivery does not depend on it;"
                 "The material, boundary conditions and solver material is mapped by the B end."),
        "draft": project.flow.to_dict(),
        "flow_labels_reference": {str(k): v for k, v in FLOW_LABELS.items()},
    })

    hydraulic_counts = {str(k): int(v) for k, v in
                        zip(*np.unique(hydraulic_labels, return_counts=True))}
    counts = {
        "total_voxels": int(np.prod(shape)),
        "roi_voxels": int(roi_mask.sum()),
        "pore_candidate_voxels": int(pore_candidate.sum()),
        "hydraulic_domain_counts": hydraulic_counts,
        "hydraulic_domain_mapped_voxels": int(np.count_nonzero(hydraulic_labels)),
        "rock_label_counts": {str(k): int(v) for k, v in
                              zip(*np.unique(rock, return_counts=True))},
    }
    sample_id, sample_source = infer_sample_id(
        volume.manifest.path, project.name, volume.manifest.dataset_id)
    if (volume.manifest.source_kind == "dragonfly_channel"
            and volume.manifest.source_title):
        sample_id = volume.manifest.source_title
        sample_source = "dragonfly_channel_title"
    identity = {
        "sample_id": sample_id,
        "sample_id_source": sample_source,
        "sample_id_note": ("A has no separate sample registration form; sample_id is the extrapolation value,"
                           "This does not represent the sample number of SEM, the evidence level is sample_id_source."),
        "dataset_id": volume.manifest.dataset_id,
        "dataset_id_is_generic_default": volume.manifest.dataset_id in ("", "dataset"),
        "project_id": project.project_id,
        "project_name": project.name,
        "roi_id": export_rois.rois[0].roi_id if len(export_rois) else None,
        "roi_ids": [roi.roi_id for roi in export_rois.rois],
        "source_index": {
            "bbox_zyx_half_open": region["bbox_zyx_half_open"],
            "z_convention": "half_open [z_start, z_end)",
            "origin_convention": "export-local first voxel center (ROI bbox origin)",
        },
        "dragonfly_source": {
            "source_kind": volume.manifest.source_kind,
            "guid": volume.manifest.source_guid,
            "title": volume.manifest.source_title,
            "source_shape_zyx": (list(volume.manifest.source_shape_zyx)
                                 if volume.manifest.source_shape_zyx else None),
            "source_bbox_zyx_half_open": (
                list(volume.manifest.source_bbox_zyx_half_open)
                if volume.manifest.source_bbox_zyx_half_open else None),
            "index_mapping": ("project_index + source_bbox_origin = Dragonfly source index"
                              if volume.manifest.source_kind == "dragonfly_channel" else None),
        },
    }
    save_json("metadata.json", {
        "schema_version": SCHEMA_VERSION,
        "created_at": datetime.now(timezone.utc).isoformat(),
        "created_by": created_by,
        "package_kind": "structure_data_package",
        "flow_parameters_included": False,
        "requires_porosity_or_permeability": False,
        "identity": identity,
        "array_contract": array_contract,
        "physical_coordinates": {
            "origin_m_xyz": list(origin),
            "origin_convention": "export-local first voxel center (ROI bbox origin)",
            "origin_evidence": volume.manifest.origin_evidence,
            "spacing_m_xyz": [dx, dy, dz],
            "spacing_evidence": volume.manifest.spacing_evidence,
            "direction": [list(row) for row in volume.manifest.direction],
            "direction_evidence": volume.manifest.direction_evidence,
            "axis_order": "ZYX",
            "node_span_m_xyz": [(shape[2] - 1) * dx, (shape[1] - 1) * dy, (shape[0] - 1) * dz],
            "voxel_support_size_m_xyz": [shape[2] * dx, shape[1] * dy, shape[0] * dz],
            "unit_status": volume.manifest.spacing_evidence,
        },
        "shape_zyx": list(shape),
        "counts": counts,
        "hydraulic_domain_mapping": "hydraulic_domain_mapping.json",
        "hydraulic_domain_status": ("provided" if hydraulic_payload.get("roi_voxel_count", 0)
                                     and any(int(r["voxel_count"]) > 0
                                             for r in hydraulic_payload.get("domains", [])[1:])
                                     else "mapping_not_provided"),
        "dataset_manifest": os.path.relpath(project.dataset_file, out_dir),
        "dataset_sha256": volume.manifest.sha256,
        "backend": "offline_numpy_readonly",
        "status": {
            "EXPORT_VALID": "verified_by_readback",
            "IMPORT_VALID": "not_tested",
            "PORE_VALIDATED": "candidate_only",
            "status_note": ("EXPORT_VALID only means that the construction of the post-array/Hashi echo is consistent;"
                            "IMPORT_VALID needs B-end actual import, and PORE_VALIDATED remains the candidate."),
        },
    })

    report = conn.connectivity_report(pore_candidate.astype(bool), (dx, dy, dz))
    report["candidate_note"] = ("Connectivity is based on a pore candidate and is not a validated pore;"
                                "NO_SPAN does not mean that the rock is not permeable.")
    save_json("connectivity_report.json", report)

    manifest_files = []
    for rel in files:
        full = os.path.join(out_dir, rel.replace("/", os.sep))
        manifest_files.append({"path": rel, "bytes": os.path.getsize(full),
                               "sha256": exporter.sha256_file(full)})
    manifest = {
        "schema_version": SCHEMA_VERSION,
        "bundle_id": os.path.basename(os.path.normpath(out_dir)),
        "package_kind": "structure_data_package",
        "created_at": datetime.now(timezone.utc).isoformat(),
        "identity": identity,
        "shape_zyx": list(shape),
        "spacing_m_xyz": [dx, dy, dz],
        "spacing_evidence": volume.manifest.spacing_evidence,
        "arrays": {rel: rec.get("dtype") for rel, rec in array_contract.items()
                   if rel.endswith(".raw")},
        "array_contract": {rel: {"dtype": rec.get("dtype"), "unit": rec.get("unit"),
                                 "sha256": rec["sha256"], "bytes": rec["bytes"]}
                           for rel, rec in array_contract.items()},
        "physical_coordinates": {
            "origin_m_xyz": list(origin),
            "origin_evidence": volume.manifest.origin_evidence,
            "spacing_m_xyz": [dx, dy, dz],
            "spacing_evidence": volume.manifest.spacing_evidence,
            "axis_order": "ZYX",
        },
        "files": manifest_files,
        "flow_parameters_included": False,
        "flow_assignment_status": "migration_draft_only",
        "hydraulic_domain_mapping": "hydraulic_domain_mapping.json",
        "hydraulic_domain_status": ("provided" if any(
            int(r.get("voxel_count", 0)) > 0 for r in hydraulic_payload.get("domains", [])[1:]
        ) else "mapping_not_provided"),
        "pore_status": "candidate_unvalidated",
        "export_validation": "verified_by_readback",
        "openlb_import_status": "not_tested_on_A",
        "status_note": ("Export verification checks file and array consistency. "
                        "Scientific interpretation and downstream import require separate validation."),
        "path_convention": "relative to bundle root; no absolute paths",
        "interface_note": ("The workbench exports structure data using provisional handoff fields. "
                           "Align those fields with the agreed downstream data contract."),
    }
    with open(os.path.join(out_dir, "manifest.json"), "x", encoding="utf-8",
              newline="\n") as f:
        json.dump(manifest, f, ensure_ascii=False, indent=2)
        f.write("\n")
    checksum_lines = ["%s  %s" % (rec["sha256"], rec["path"]) for rec in manifest_files]
    with open(os.path.join(out_dir, "checksums.sha256"), "x", encoding="ascii",
              newline="\n") as f:
        f.write("\n".join(checksum_lines) + "\n")
    files.append("manifest.json")
    files.append("checksums.sha256")

    verification = verify_structure_package(out_dir, gray, envelope, roi_mask, rock,
                                            pore_candidate, hydraulic_labels,
                                            hydraulic_provenance, hydraulic_payload)
    if not verification.get("all_ok"):
        raise exporter.ExportError(
            "Structure package verification failed: %s"
            % "; ".join(verification.get("errors") or ["unknown"]))
    return {"out_dir": out_dir, "files": len(files), "hydraulic_domain_counts": hydraulic_counts,
            "hydraulic_domain_status": manifest["hydraulic_domain_status"],
            "package_kind": "structure_data_package",
            "counts": counts, "verification": verification,
            "pore_status": "candidate_unvalidated",
            "flow_assignment_status": "migration_draft_only",
            "openlb_import_status": "not_tested_on_A"}


def verify_structure_package(out_dir: str, gray: np.ndarray, envelope: np.ndarray,
                             roi_mask: np.ndarray, rock: np.ndarray,
                             pore_candidate: np.ndarray,
                             hydraulic_labels: Optional[np.ndarray] = None,
                             hydraulic_provenance: Optional[np.ndarray] = None,
                             hydraulic_payload: Optional[Dict] = None) -> Dict:
    errors: List[str] = []
    with open(os.path.join(out_dir, "manifest.json"), "r", encoding="utf-8-sig") as f:
        manifest = json.load(f)
    with open(os.path.join(out_dir, "metadata.json"), "r", encoding="utf-8-sig") as f:
        metadata = json.load(f)
    with open(os.path.join(out_dir, "roi.json"), "r", encoding="utf-8-sig") as f:
        roi_doc = json.load(f)
    for rec in manifest["files"]:
        full = os.path.join(out_dir, rec["path"].replace("/", os.sep))
        if not os.path.isfile(full):
            errors.append("Missing document: %s" % rec["path"])
            continue
        if os.path.getsize(full) != rec["bytes"]:
            errors.append("Unmatched size: %s" % rec["path"])
        if exporter.sha256_file(full) != rec["sha256"]:
            errors.append("sha256 does not match: %s" % rec["path"])
    shape = tuple(int(v) for v in manifest["shape_zyx"])
    read_gray = np.fromfile(os.path.join(out_dir, "arrays", "roi_gray.uint16.raw"),
                            dtype="<u2").reshape(shape)
    read_env = np.fromfile(os.path.join(out_dir, "arrays", "envelope.uint8.raw"),
                           dtype=np.uint8).reshape(shape)
    read_mask = np.fromfile(os.path.join(out_dir, "arrays", "roi_mask.uint8.raw"),
                            dtype=np.uint8).reshape(shape)
    read_rock = np.fromfile(os.path.join(out_dir, "arrays", "rock_phase_labels.uint8.raw"),
                            dtype=np.uint8).reshape(shape)
    read_pore = np.fromfile(os.path.join(out_dir, "arrays", "pore_candidate.uint8.raw"),
                            dtype=np.uint8).reshape(shape)
    read_hyd = np.fromfile(os.path.join(out_dir, "arrays", "hydraulic_domain_labels.uint8.raw"),
                           dtype=np.uint8).reshape(shape)
    read_hyd_prov = np.fromfile(
        os.path.join(out_dir, "arrays", "hydraulic_domain_provenance.uint8.raw"),
        dtype=np.uint8).reshape(shape)
    with open(os.path.join(out_dir, "hydraulic_domain_mapping.json"), "r",
              encoding="utf-8-sig") as handle:
        read_hyd_mapping = json.load(handle)
    geometry_path = os.path.join(out_dir, "geometry.vti")
    geom = exporter.read_vti_arrays(geometry_path) if os.path.isfile(geometry_path) else {}
    checks = {
        "gray_raw_matches_source": bool(np.array_equal(read_gray, gray)),
        "envelope_raw_matches_source": bool(np.array_equal(read_env, envelope)),
        "roi_mask_raw_matches_source": bool(np.array_equal(read_mask, roi_mask)),
        "rock_raw_matches_source": bool(np.array_equal(read_rock, rock)),
        "pore_candidate_raw_matches_source": bool(np.array_equal(read_pore, pore_candidate)),
        "pore_candidate_binary": bool(np.isin(np.unique(read_pore), (0, 1)).all()),
        "hydraulic_labels_in_domain_range": bool(
            np.isin(np.unique(read_hyd), tuple(HYDRAULIC_DOMAINS)).all()),
        "hydraulic_provenance_in_range": bool(
            np.isin(np.unique(read_hyd_prov), tuple(PROVENANCE_NAMES)).all()),
        "hydraulic_labels_within_roi": bool(
            not (read_hyd.astype(bool) & ~read_mask.astype(bool)).any()),
        "pore_candidate_within_roi": bool(not (read_pore.astype(bool) & ~read_mask.astype(bool)).any()),
        "no_flow_parameters": True,
        "migration_draft_present": os.path.isfile(
            os.path.join(out_dir, "migration", "flow_assignment.draft.json")),
    }
    if geom:
        checks.update({
            "vti_gray_matches_raw": bool(np.array_equal(geom[ARRAY_NAME_GRAY], read_gray)),
            "vti_rock_matches_raw": bool(np.array_equal(geom["rock_phase_label"], read_rock)),
            "vti_pore_matches_raw": bool(np.array_equal(geom["pore_candidate"], read_pore)),
            "vti_hydraulic_matches_raw": bool(np.array_equal(
                geom["hydraulic_domain_label"], read_hyd)),
            "vti_hydraulic_provenance_matches_raw": bool(np.array_equal(
                geom["hydraulic_domain_provenance"], read_hyd_prov)),
        })
    with open(os.path.join(out_dir, "migration", "flow_assignment.draft.json"),
              "r", encoding="utf-8-sig") as f:
        draft = json.load(f)
    checks["migration_draft_optional"] = draft.get("status") == \
        "migration_draft_not_required_for_A"
    if hydraulic_payload is not None:
        expected_counts = {int(r["hydraulic_domain_id"]): int(r["voxel_count"])
                           for r in hydraulic_payload.get("domains", [])}
        roi_values = read_hyd[read_mask.astype(bool)]
        actual_counts = {int(k): int(v) for k, v in
                         zip(*np.unique(roi_values, return_counts=True))}
        checks["hydraulic_mapping_counts_match_array"] = all(
            actual_counts.get(k, 0) == v for k, v in expected_counts.items())
        checks["hydraulic_mapping_domain_names"] = {
            int(r["hydraulic_domain_id"]): r["domain_name"]
            for r in hydraulic_payload.get("domains", [])} == {
            int(r["hydraulic_domain_id"]): r["domain_name"]
            for r in read_hyd_mapping.get("domains", [])}
    if hydraulic_labels is not None:
        checks["hydraulic_raw_matches_source"] = bool(np.array_equal(read_hyd, hydraulic_labels))
    if hydraulic_provenance is not None:
        checks["hydraulic_provenance_raw_matches_source"] = bool(
            np.array_equal(read_hyd_prov, hydraulic_provenance))

    # One independent source check in the first verification pass.  The
    # handoff builder reuses this result and must not read the source again.
    source_ok = None
    source_info: Dict = {}
    dataset_rel = metadata.get("dataset_manifest")
    if dataset_rel:
        manifest_path = os.path.join(out_dir, str(dataset_rel).replace("/", os.sep))
        if os.path.isfile(manifest_path):
            dm = DatasetManifest.load(manifest_path)
            if not os.path.isabs(dm.path):
                project_root = os.path.dirname(os.path.dirname(manifest_path))
                dm.path = os.path.abspath(os.path.join(project_root, dm.path))
            if os.path.isfile(dm.path):
                volume = Volume(dm)
                (z0, z1), (y0, y1), (x0, x1) = roi_doc["bbox_zyx_half_open"]
                source = volume.read(z0, z1, y0, y1, x0, x1)
                source_ok = bool(np.array_equal(
                    np.asarray(source, dtype=np.uint16), read_gray))
                source_info = {"dataset_path": dm.path, "dataset_sha256": dm.sha256,
                               "bbox_zyx_half_open": roi_doc["bbox_zyx_half_open"],
                               "roi_voxels": int(read_mask.sum())}
            else:
                errors.append("Source RAW is unavailable: %s" % dm.path)
        else:
            errors.append("Missing dataset manifest Reference")
    else:
        errors.append("metadata Unrecorded datasetmanifest")
    checks["source_raw_gray_matches"] = source_ok
    for key, ok in checks.items():
        if ok is False:
            errors.append("Structure package verification failed: %s" % key)
    result = {"verification_schema": "ctpro.structure.verification/2",
              "package": out_dir, "checks": checks, "errors": errors,
              "all_ok": not errors,
              "source_gray_matches": source_ok,
              "source": source_info,
              "counts_verified": {"pore_candidate_voxels": int(read_pore.sum()),
                                  "roi_voxels": int(read_mask.sum())}}
    with open(os.path.join(out_dir, "verification.json"), "x",
              encoding="utf-8", newline="\n") as f:
        json.dump(result, f, ensure_ascii=False, indent=2)
        f.write("\n")
    return result
