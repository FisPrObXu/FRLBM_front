"""Large-ROI / whole-Channel structure export in chunks.

The legacy ``structure_export`` materialises five full arrays and an ASCII VTI;
that is unsuitable for multi-billion-voxel Channels.  This module writes the
same scientific layers as preallocated binary ZYX arrays, one core chunk at a
time, with a resumable journal and a relative-path manifest.  VTI is not written
for huge volumes because ASCII VTI would be larger than the measured data;
instead the package contains a VTI-compatible geometry contract and per-chunk
binary arrays that any VTK/NumPy reader can consume without resampling.
"""
from __future__ import annotations

import json
import os
from datetime import datetime, timezone
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

from . import connectivity as conn
from . import export as exporter
from .dataset import Volume
from .hydraulic import (DOMAIN_IDS, HYDRAULIC_DOMAINS, PROVENANCE_NAMES,
                        flatten_bbox_zyx)
from .labels import build_rock_labels
from .resources import ChunkPlan, choose_chunk_shape, measure_budget, output_capacity_check
from .streaming import (RawArrayWriter, TaskJournal, read_json, sha256_file,
                        write_json_atomic)

SCHEMA_VERSION = "1.3-stream"


def _now() -> str:
    return datetime.now(timezone.utc).isoformat()


def _roi_mask_core(project, core_bounds) -> np.ndarray:
    (z0, z1), (y0, y1), (x0, x1) = core_bounds
    ny, nx = project.dataset_manifest.shape[1], project.dataset_manifest.shape[2]
    out = np.zeros((z1 - z0, y1 - y0, x1 - x0), dtype=np.uint8)
    if len(project.rois) == 0:
        out[...] = 1
        return out
    for roi in project.rois:
        rz0, rz1 = roi.z_bounds(project.dataset_manifest.shape)
        for z in range(max(z0, rz0), min(z1, rz1)):
            out[z - z0] |= roi.mask_at_z(z, ny, nx)[y0:y1, x0:x1].astype(np.uint8)
    return out


def _analysis_bbox(project) -> Tuple[int, int, int, int, int, int]:
    nz, ny, nx = project.dataset_manifest.shape
    boxes = [roi.bbox_zyx((nz, ny, nx)) for roi in project.rois.rois]
    if boxes:
        return (min(b[0] for b in boxes), max(b[1] for b in boxes),
                min(b[2] for b in boxes), max(b[3] for b in boxes),
                min(b[4] for b in boxes), max(b[5] for b in boxes))
    return (0, nz, 0, ny, 0, nx)


def _gray_layout(dtype: str) -> Tuple[str, np.dtype, str]:
    dt = np.dtype(dtype)
    if dt == np.dtype("uint16"):
        return "uint16", np.dtype("uint16"), "<"
    if dt == np.dtype("uint8"):
        return "uint8", np.dtype("uint8"), "|"
    if dt == np.dtype("uint32"):
        return "uint32", np.dtype("uint32"), "<"
    if dt == np.dtype("float32"):
        return "float32", np.dtype("float32"), "<"
    raise ValueError("Stream structure export not supported source dtype = %s (retain original value, reject silent conversion)" % dtype)


def export_structure_stream(out_dir: str, project, *, config=None,
                            histogram: Optional[Dict] = None,
                            progress=None, resume: bool = False) -> Dict:
    from ..ase.pipeline import ASEConfig
    cfg = config or ASEConfig()
    volume = project.volume()
    model = project.model
    if not model.phases:
        raise ValueError("Structure flow export requires at least one structure partition")
    model.validate()
    bbox = _analysis_bbox(project)
    (z0, z1), (y0, y1), (x0, x1) = ((bbox[0], bbox[1]), (bbox[2], bbox[3]),
                                     (bbox[4], bbox[5]))
    shape = (z1 - z0, y1 - y0, x1 - x0)
    gray_label, gray_dtype, gray_endian = _gray_layout(volume.manifest.dtype)
    gray_name = "roi_gray.%s.raw" % gray_label
    array_specs = [
        (gray_name, gray_dtype, gray_endian, "CT intensity (raw, no rescaling)"),
        ("envelope.uint8.raw", np.dtype("uint8"), "|", "inside ROI envelope"),
        ("roi_mask.uint8.raw", np.dtype("uint8"), "|", "inside ROI mask"),
        ("rock_phase_labels.uint8.raw", np.dtype("uint8"), "|", "algorithmic attenuation class"),
        ("pore_candidate.uint8.raw", np.dtype("uint8"), "|", "lowest attenuation class candidate"),
        ("hydraulic_domain_labels.uint8.raw", np.dtype("uint8"), "|", "hydraulic domain id 0..5"),
        ("hydraulic_domain_provenance.uint8.raw", np.dtype("uint8"), "|",
         "per-voxel label provenance code"),
    ]
    planned_bytes = int(np.prod(shape, dtype=np.int64) *
                        sum(dt.itemsize for _, dt, _, _ in array_specs))
    output_capacity_check(os.path.dirname(os.path.abspath(out_dir)), planned_bytes,
                          reserve_fraction=0.10)
    if os.path.exists(out_dir) and not resume:
        raise ValueError("Export directory already exists, please use a new directory: %s" % out_dir)
    os.makedirs(out_dir, exist_ok=True)
    for sub in ("arrays", "preview"):
        os.makedirs(os.path.join(out_dir, sub), exist_ok=True)
    budget = measure_budget(out_dir)
    bytes_per_voxel = max(24, int(planned_bytes / max(1, int(np.prod(shape, dtype=np.int64)))))
    chunk = choose_chunk_shape(shape, budget, bytes_per_voxel, requested=None)
    plan = ChunkPlan(shape, chunk, (0, 0, 0), bytes_per_voxel)
    journal = TaskJournal(os.path.join(out_dir, "task_journal.json"),
                          total_chunks=plan.count,
                          parameters={"kind": "structure_stream",
                                      "shape_zyx": list(shape),
                                      "bbox_zyx_half_open": [list(v) for v in
                                                             ((z0, z1), (y0, y1), (x0, x1))],
                                      "plan": plan.to_dict()})
    writers = {}
    for name, dt, endian, _unit in array_specs:
        path = os.path.join(out_dir, "arrays", name)
        existing = os.path.isfile(path)
        if existing and not resume:
            raise ValueError("An array already exists: %s" % path)
        writers[name] = RawArrayWriter(path, shape, dt.name, endianness=endian,
                                       create=not existing, journal=journal if name == gray_name else None)
    hydraulic = project.hydraulic_map()
    hydraulic_counts = {str(k): 0 for k in DOMAIN_IDS}
    if any(getattr(p, "spatial_only", False) or getattr(p, "spatial_roi_ids", None)
           for p in model.phases):
        raise RuntimeError(
            "Fluid structure export not supporting primary space category; please first export a limited range containing this ROI"
            "(RAMS package) or try again after removing the space category. The program does not silently ignore the category.")
    hydraulic_source_classes = {int(k): set() for k in DOMAIN_IDS}
    counts = {"total_voxels": int(np.prod(shape, dtype=np.int64)), "roi_voxels": 0,
              "pore_candidate_voxels": 0,
              "hydraulic_domain_counts": hydraulic_counts,
              "rock_label_counts": {}}
    gray_sha = None
    processed = 0
    try:
        for idx in plan.chunks():
            if journal.is_complete(idx):
                # Counts cannot be reconstructed from the journal alone; a
                # resumed run recomputes them from the arrays after completion.
                continue
            core = plan.core_bounds(idx)
            g = volume.read(z0 + core[0][0], z0 + core[0][1],
                            y0 + core[1][0], y0 + core[1][1],
                            x0 + core[2][0], x0 + core[2][1])
            mask = _roi_mask_core(project, ((z0 + core[0][0], z0 + core[0][1]),
                                            (y0 + core[1][0], y0 + core[1][1]),
                                            (x0 + core[2][0], x0 + core[2][1])))
            rock = build_rock_labels(g, mask.astype(bool), model)
            low_id = model.sorted_phases()[0].phase_id
            mask_bool = mask.astype(bool)
            pore = ((rock == low_id) & mask_bool).astype(np.uint8)
            env = mask.copy()
            global_bbox = ((z0 + core[0][0], z0 + core[0][1]),
                           (y0 + core[1][0], y0 + core[1][1]),
                           (x0 + core[2][0], x0 + core[2][1]))
            hyd = np.asarray(hydraulic.labels_for_bbox(global_bbox), dtype=np.uint8)
            hyd_prov = np.asarray(hydraulic.provenance_for_bbox(global_bbox),
                                  dtype=np.uint8)
            hyd[~mask_bool] = 0
            hyd_prov[~mask_bool] = 0
            for k, v in zip(*np.unique(hyd[mask_bool], return_counts=True)):
                hydraulic_counts[str(int(k))] = (
                    hydraulic_counts.get(str(int(k)), 0) + int(v))
            for domain_id in DOMAIN_IDS:
                sel_domain = mask_bool & (hyd == int(domain_id))
                if sel_domain.any():
                    hydraulic_source_classes[int(domain_id)].update(
                        int(v) for v in np.unique(rock[sel_domain]) if int(v) > 0)
            writers[gray_name].write_core(idx, g, plan)
            writers["envelope.uint8.raw"].write_core(idx, env, plan)
            writers["roi_mask.uint8.raw"].write_core(idx, mask, plan)
            writers["rock_phase_labels.uint8.raw"].write_core(idx, rock, plan)
            writers["pore_candidate.uint8.raw"].write_core(idx, pore, plan)
            writers["hydraulic_domain_labels.uint8.raw"].write_core(idx, hyd, plan)
            writers["hydraulic_domain_provenance.uint8.raw"].write_core(
                idx, hyd_prov, plan)
            counts["roi_voxels"] += int(mask.sum())
            counts["pore_candidate_voxels"] += int(pore.sum())
            for k, v in zip(*np.unique(rock, return_counts=True)):
                counts["rock_label_counts"][str(int(k))] = (
                    counts["rock_label_counts"].get(str(int(k)), 0) + int(v))
            processed += 1
            if progress:
                progress({"chunk": list(idx), "processed": processed,
                          "total": plan.count, "shape": list(shape)})
            if processed % 8 == 0:
                journal.flush()
    except Exception:
        journal.finish(status="failed")
        raise
    finally:
        for writer in writers.values():
            writer.close()
    if journal.completed_count == plan.count:
        journal.finish(status="complete", processed=processed)
    else:
        journal.finish(status="partial", processed=processed)
        raise RuntimeError("Stream export incomplete: %d / %d block with resume = True"
                           % (journal.completed_count, plan.count))
    # If resumed, recount from completed arrays rather than trusting skipped blocks.
    if processed < plan.count:
        counts = _recount_arrays(out_dir, shape, array_specs, model)
        hydraulic_counts = counts["hydraulic_domain_counts"]
        hydraulic_source_classes = {
            int(k): {int(v) for v in vals}
            for k, vals in counts.get("hydraulic_source_classes", {}).items()}
    files = []
    for name, dt, endian, unit in array_specs:
        path = os.path.join(out_dir, "arrays", name)
        files.append({"path": "arrays/" + name, "dtype": dt.name,
                      "endianness": endian, "unit": unit,
                      "shape_zyx": list(shape), "axis_order": "ZYX",
                      "order": "C", "bytes": os.path.getsize(path),
                      "sha256": sha256_file(path)})
    gray_sha = next(item["sha256"] for item in files if item["path"].endswith(gray_name))
    dx, dy, dz = (float(v) for v in volume.manifest.spacing_m_xyz)
    src_origin = tuple(float(v) for v in volume.manifest.origin_m_xyz)
    local_origin = (src_origin[0] + x0 * dx, src_origin[1] + y0 * dy,
                    src_origin[2] + z0 * dz)
    hydraulic_payload = _stream_hydraulic_payload(
        hydraulic, shape, (z0, z1, y0, y1, x0, x1), hydraulic_counts,
        hydraulic_source_classes, model)
    hydraulic_mapping_path = os.path.join(out_dir, "hydraulic_domain_mapping.json")
    write_json_atomic(hydraulic_mapping_path, hydraulic_payload)
    mapping_sha = sha256_file(hydraulic_mapping_path)
    mapping_bytes = os.path.getsize(hydraulic_mapping_path)
    hydraulic_status = ("provided" if any(
        int(hydraulic_counts.get(str(k), 0)) > 0 for k in DOMAIN_IDS[1:])
        else "mapping_not_provided")
    metadata = {
        "schema_version": SCHEMA_VERSION,
        "created_at": _now(),
        "package_kind": "structure_data_package_streamed",
        "streamed": True,
        "shape_zyx": list(shape),
        "source_shape_zyx": list(volume.manifest.source_shape_zyx or volume.shape),
        "roi_bbox_in_source_zyx_half_open": [[z0, z1], [y0, y1], [x0, x1]],
        "source_origin_m_xyz": list(src_origin),
        "origin_m_xyz": list(local_origin),
        "origin_convention": "export-local first voxel center (ROI bbox origin)",
        "spacing_m_xyz": [dx, dy, dz],
        "spacing_evidence": volume.manifest.spacing_evidence,
        "origin_evidence": volume.manifest.origin_evidence,
        "direction": [list(row) for row in volume.manifest.direction],
        "direction_evidence": volume.manifest.direction_evidence,
        "axis_order": "ZYX", "order": "C", "resampled": False,
        "gray_dtype": gray_label, "gray_endianness": gray_endian,
        "dataset_manifest": os.path.relpath(project.dataset_file, out_dir),
        "dataset_sha256": volume.manifest.sha256,
        "source_guid": volume.manifest.source_guid,
        "source_title": volume.manifest.source_title,
        "chunk_plan": plan.to_dict(),
        "arrays": {item["path"]: {k: item[k] for k in
                                  ("dtype", "endianness", "unit", "bytes", "sha256")}
                   for item in files},
        "hydraulic_domain_mapping": "hydraulic_domain_mapping.json",
        "hydraulic_domain_mapping_sha256": mapping_sha,
        "hydraulic_domain_mapping_bytes": mapping_bytes,
        "hydraulic_domain_status": hydraulic_status,
        "counts": counts,
        "phases": [p.to_dict() for p in model.sorted_phases()],
        "pore_candidate_rule": "lowest_attenuation_class",
        "pore_candidate_phase_id": model.sorted_phases()[0].phase_id,
        "pore_candidate_status": "algorithm_candidate_unvalidated",
        "mineral_identity_confirmed": False,
        "permeability_confirmed": False,
        "vti_status": "not_written_for_large_volume; use arrays + geometry_contract.json",
        "validation_status": "EXPORT_VALID_pending_readback",
    }
    geometry = {
        "schema": "ctpro.geometry_contract/1",
        "format": "VTK ImageData compatible metadata; arrays are ZYX/C binary",
        "shape_zyx": list(shape), "origin_m_xyz": list(local_origin),
        "spacing_m_xyz": [dx, dy, dz], "direction": [list(row) for row in volume.manifest.direction],
        "point_data": {item["path"]: item["dtype"] for item in files},
        "extent_xyz": [0, shape[2] - 1, 0, shape[1] - 1, 0, shape[0] - 1],
        "note": "No resampling; VTI conversion must preserve this geometry contract.",
    }
    write_json_atomic(os.path.join(out_dir, "geometry_contract.json"), geometry)
    write_json_atomic(os.path.join(out_dir, "manifest.json"), metadata)
    checks = _verify_stream_package(out_dir, metadata)
    metadata["validation_status"] = ("EXPORT_VALID" if checks["all_ok"]
                                     else "EXPORT_INVALID")
    metadata["verification"] = checks
    write_json_atomic(os.path.join(out_dir, "manifest.json"), metadata)
    return {"out_dir": os.path.abspath(out_dir), "package_kind": metadata["package_kind"],
            "files": len(files) + 4, "counts": counts, "verification": checks,
            "chunk_plan": plan.to_dict(), "gray_sha256": gray_sha,
            "hydraulic_domain_status": hydraulic_status,
            "hydraulic_mapping_sha256": mapping_sha,
            "pore_status": "candidate_unvalidated", "streamed": True}


def _stream_hydraulic_payload(hydraulic, shape, bbox, counts, source_classes,
                              model) -> Dict:
    """Build the A/B mapping JSON without materialising the full volume."""
    bbox_flat = flatten_bbox_zyx(bbox)
    total = int(sum(int(counts.get(str(k), 0)) for k in DOMAIN_IDS))
    phase_names = {p.phase_id: p.candidate_name for p in model.sorted_phases()}
    records = []
    for domain_id in DOMAIN_IDS:
        count = int(counts.get(str(domain_id), 0))
        meta = dict(hydraulic.domain_meta.get(int(domain_id), {}))
        classes = sorted(int(v) for v in source_classes.get(int(domain_id), set()))
        if domain_id == 0:
            status = "outside_or_unassigned"
            meta = {"evidence_type": "not_applicable",
                    "evidence_source": "outside_roi_or_unassigned",
                    "spatial_scale": "not_applicable",
                    "notes": "ROI or not yet given a hydraulic domain."}
        elif count == 0:
            status = "not_provided"
        elif domain_id in (2, 3) and (
                meta.get("evidence_type") in ("unknown", "", None)
                or meta.get("spatial_scale") in ("unresolved", "", None)):
            status = "requires_review"
        else:
            status = "assigned"
        records.append({
            "hydraulic_domain_id": int(domain_id),
            "domain_name": HYDRAULIC_DOMAINS[int(domain_id)],
            "source_attenuation_classes": [
                {"phase_id": pid, "candidate_name": phase_names.get(pid, "unknown")}
                for pid in classes],
            "voxel_count": count,
            "volume_fraction": (float(count / total) if total else 0.0),
            "mapping_status": status,
            "evidence_type": meta.get("evidence_type", "unknown"),
            "evidence_source": meta.get("evidence_source", "unspecified"),
            "spatial_scale": meta.get("spatial_scale", "unresolved"),
            "label_provenance": meta.get("label_provenance", "unassigned"),
            "notes": meta.get("notes", ""),
        })
    return {
        "schema_version": "ctpro.hydraulic_mapping/1",
        "created_at": _now(),
        "shape_zyx": list(int(v) for v in shape),
        "bbox_zyx_half_open": list(bbox_flat),
        "roi_voxel_count": total,
        "domains": records,
        "assignments": list(hydraulic.assignments),
        "label_encoding": {
            "labels": "0..5 (uint8)",
            "names": {str(k): v for k, v in HYDRAULIC_DOMAINS.items()},
            "provenance_codes": {str(k): v for k, v in PROVENANCE_NAMES.items()},
            "provenance_priority": "manual_confirmed > rf_predicted > threshold_pseudolabel",
        },
        "evidence_boundary": (
            "Hydrological structure domains are the interpretation/magnification results and are not mineral identities, measured perforation or measured penetration rates;"
            "A End does not write K, phi, fluidity or boundary conditions."),
    }


def _recount_arrays(out_dir: str, shape, array_specs, model) -> Dict:
    counts = {"total_voxels": int(np.prod(shape, dtype=np.int64)), "roi_voxels": 0,
              "pore_candidate_voxels": 0, "rock_label_counts": {},
              "hydraulic_domain_counts": {str(k): 0 for k in DOMAIN_IDS},
              "hydraulic_source_classes": {str(k): [] for k in DOMAIN_IDS}}
    mask = np.memmap(os.path.join(out_dir, "arrays", "roi_mask.uint8.raw"),
                     dtype=np.uint8, mode="r", shape=shape)
    pore = np.memmap(os.path.join(out_dir, "arrays", "pore_candidate.uint8.raw"),
                     dtype=np.uint8, mode="r", shape=shape)
    rock = np.memmap(os.path.join(out_dir, "arrays", "rock_phase_labels.uint8.raw"),
                     dtype=np.uint8, mode="r", shape=shape)
    hyd = np.memmap(os.path.join(out_dir, "arrays", "hydraulic_domain_labels.uint8.raw"),
                    dtype=np.uint8, mode="r", shape=shape)
    for z in range(shape[0]):
        m = mask[z].astype(bool)
        counts["roi_voxels"] += int(m.sum())
        counts["pore_candidate_voxels"] += int(pore[z].sum())
        for k, v in zip(*np.unique(rock[z], return_counts=True)):
            counts["rock_label_counts"][str(int(k))] = (
                counts["rock_label_counts"].get(str(int(k)), 0) + int(v))
        for k, v in zip(*np.unique(hyd[z][m], return_counts=True)):
            counts["hydraulic_domain_counts"][str(int(k))] = (
                counts["hydraulic_domain_counts"].get(str(int(k)), 0) + int(v))
        for domain_id in DOMAIN_IDS:
            sel = m & (hyd[z] == int(domain_id))
            if sel.any():
                vals = counts["hydraulic_source_classes"].setdefault(str(domain_id), [])
                vals.extend(int(v) for v in np.unique(rock[z][sel]) if int(v) > 0)
    for key, vals in counts["hydraulic_source_classes"].items():
        counts["hydraulic_source_classes"][key] = sorted(set(vals))
    return counts


def _verify_stream_package(out_dir: str, manifest: Dict) -> Dict:
    errors = []
    for rel, rec in manifest["arrays"].items():
        path = os.path.join(out_dir, rel.replace("/", os.sep))
        if not os.path.isfile(path):
            errors.append("Missing document: %s" % rel)
            continue
        if os.path.getsize(path) != rec["bytes"]:
            errors.append("Unmatched size: %s" % rel)
        if sha256_file(path) != rec["sha256"]:
            errors.append("SHA256 does not match: %s" % rel)
    shape = tuple(manifest["shape_zyx"])
    mask_path = os.path.join(out_dir, "arrays", "roi_mask.uint8.raw")
    pore_path = os.path.join(out_dir, "arrays", "pore_candidate.uint8.raw")
    hyd_path = os.path.join(out_dir, "arrays", "hydraulic_domain_labels.uint8.raw")
    hyd_prov_path = os.path.join(out_dir,
                                 "arrays", "hydraulic_domain_provenance.uint8.raw")
    mask = np.memmap(mask_path, dtype=np.uint8, mode="r", shape=shape)
    pore = np.memmap(pore_path, dtype=np.uint8, mode="r", shape=shape)
    hyd = np.memmap(hyd_path, dtype=np.uint8, mode="r", shape=shape)
    hyd_prov = np.memmap(hyd_prov_path, dtype=np.uint8, mode="r", shape=shape)
    mask_count = 0
    pore_count = 0
    hyd_counts = {int(k): 0 for k in DOMAIN_IDS}
    binary_ok = True
    within_ok = True
    hyd_range_ok = True
    hyd_prov_range_ok = True
    hyd_within_ok = True
    block_z = 16
    for z0 in range(0, shape[0], block_z):
        z1 = min(shape[0], z0 + block_z)
        m = np.asarray(mask[z0:z1])
        p = np.asarray(pore[z0:z1])
        h = np.asarray(hyd[z0:z1])
        hp = np.asarray(hyd_prov[z0:z1])
        mask_count += int(m.sum())
        pore_count += int(p.sum())
        binary_ok = binary_ok and bool(np.isin(p, (0, 1)).all())
        within_ok = within_ok and not bool((p.astype(bool) & ~m.astype(bool)).any())
        hyd_range_ok = hyd_range_ok and bool(np.isin(h, tuple(DOMAIN_IDS)).all())
        hyd_prov_range_ok = hyd_prov_range_ok and bool(
            np.isin(hp, tuple(PROVENANCE_NAMES)).all())
        hyd_within_ok = hyd_within_ok and not bool(
            (h.astype(bool) & ~m.astype(bool)).any())
        for k, v in zip(*np.unique(h[m.astype(bool)], return_counts=True)):
            hyd_counts[int(k)] = hyd_counts.get(int(k), 0) + int(v)
    mapping_path = os.path.join(out_dir, "hydraulic_domain_mapping.json")
    mapping_exists = os.path.isfile(mapping_path)
    mapping_sha_ok = bool(
        mapping_exists
        and sha256_file(mapping_path) == manifest.get("hydraulic_domain_mapping_sha256"))
    mapping_counts_ok = False
    if mapping_exists:
        with open(mapping_path, "r", encoding="utf-8-sig") as handle:
            mapping = json.load(handle)
        mapping_counts_ok = all(
            int(record.get("voxel_count", 0)) == hyd_counts.get(
                int(record.get("hydraulic_domain_id", -1)), -1)
            for record in mapping.get("domains", []))
    checks = {
        "all_array_sizes": not errors,
        "pore_candidate_binary": binary_ok,
        "pore_candidate_within_roi": within_ok,
        "hydraulic_labels_in_domain_range": hyd_range_ok,
        "hydraulic_provenance_in_range": hyd_prov_range_ok,
        "hydraulic_labels_within_roi": hyd_within_ok,
        "hydraulic_mapping_exists": mapping_exists,
        "hydraulic_mapping_sha256": mapping_sha_ok,
        "hydraulic_mapping_counts_match_array": mapping_counts_ok,
        "roi_voxels_match_manifest": mask_count == int(manifest["counts"]["roi_voxels"]),
        "pore_voxels_match_manifest": pore_count == int(manifest["counts"]["pore_candidate_voxels"]),
        "no_permeability": manifest.get("permeability_confirmed") is False,
        "no_mineral_identity": manifest.get("mineral_identity_confirmed") is False,
    }
    for key, ok in checks.items():
        if not ok:
            errors.append("Structure flow verification failed: %s" % key)
    result = {"all_ok": not errors, "checks": checks, "errors": errors,
              "hydraulic_domain_counts": {str(k): int(v) for k, v in hyd_counts.items()},
              "readback_bytes": int(sum(os.path.getsize(os.path.join(
                  out_dir, rel.replace("/", os.sep))) for rel in manifest["arrays"]))}
    write_json_atomic(os.path.join(out_dir, "verification.json"), result)
    return result
