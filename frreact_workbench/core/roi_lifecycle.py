"""ROI deletion with dependent hydraulic/annotation cleanup.

A hydraulic assignment is replayed from its recorded target mask and source ROI
IDs.  Legacy assignments that predate those fields cannot be attributed safely;
the caller receives an explicit unresolved report instead of a guessed cleanup.
"""
from __future__ import annotations

import copy
import os
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np

from .hydraulic import (HYDRAULIC_DOMAINS, PROVENANCE_IDS, decode_target_runs,
                        flatten_bbox_zyx, _decode, _encode)


def _bbox_union(boxes: Iterable[Sequence]) -> Optional[Tuple[int, int, int, int, int, int]]:
    values = [flatten_bbox_zyx(b) for b in boxes if b is not None]
    if not values:
        return None
    return (min(v[0] for v in values), max(v[1] for v in values),
            min(v[2] for v in values), max(v[3] for v in values),
            min(v[4] for v in values), max(v[5] for v in values))


def _roi_bbox(roi, shape) -> Tuple[int, int, int, int, int, int]:
    return tuple(int(v) for v in roi.bbox_zyx(shape))


def _roi_mask_in_bbox(roi, bbox, shape) -> np.ndarray:
    z0, z1, y0, y1, x0, x1 = bbox
    out = np.zeros((z1 - z0, y1 - y0, x1 - x0), dtype=bool)
    rz0, rz1 = roi.z_bounds(shape)
    for z in range(max(z0, rz0), min(z1, rz1)):
        out[z - z0] = roi.mask_at_z(z, shape[1], shape[2])[y0:y1, x0:x1]
    return out


def _union_masks(rois, bbox, shape) -> Tuple[np.ndarray, Dict[str, np.ndarray]]:
    masks = {roi.roi_id: _roi_mask_in_bbox(roi, bbox, shape) for roi in rois}
    total = np.zeros((bbox[1] - bbox[0], bbox[3] - bbox[2],
                      bbox[5] - bbox[4]), dtype=bool)
    for mask in masks.values():
        total |= mask
    return total, masks


def _record_bbox(record: Dict) -> Optional[Tuple[int, int, int, int, int, int]]:
    try:
        return flatten_bbox_zyx(record["bbox_zyx_half_open"])
    except Exception:  # noqa: BLE001
        return None


def _clear_all_codes(codes, chunk_z: int = 16) -> int:
    """Clear every hydraulic code after the last ROI is deleted."""
    nz = int(codes.shape[0])
    cleared = 0
    step = max(1, int(chunk_z))
    for z0 in range(0, nz, step):
        z1 = min(nz, z0 + step)
        block = codes[z0:z1]
        cleared += int(np.count_nonzero(block))
        block[...] = 0
    return cleared


def _clear_outside_valid_sources(codes, assignments, remaining_rois,
                                 shape) -> int:
    """Clear assignment bboxes outside the surviving ROI union.

    This is an exact mask operation, not a bbox blanket clear: voxels inside a
    surviving ROI are never changed.  It removes legacy labels that no longer
    have any valid ROI source (for example, a deleted older ROI box).
    """
    cleared = 0
    for rec in assignments:
        rb = _record_bbox(rec)
        if rb is None:
            continue
        y0, y1, x0, x1 = rb[2], rb[3], rb[4], rb[5]
        for z in range(rb[0], rb[1]):
            local = codes[z, y0:y1, x0:x1]
            valid = np.zeros((y1 - y0, x1 - x0), dtype=bool)
            for roi in remaining_rois:
                rz0, rz1 = roi.z_bounds(shape)
                if rz0 <= z < rz1:
                    valid |= roi.mask_at_z(z, shape[1], shape[2])[y0:y1, x0:x1]
            invalid = ~valid
            if invalid.any():
                cleared += int(np.count_nonzero(local[invalid]))
                local[invalid] = 0
    return cleared


def _translate_mask(mask: np.ndarray, source_bbox, target_bbox) -> Optional[np.ndarray]:
    """Place a mask from source_bbox into target_bbox, returning None if disjoint."""
    z0, z1, y0, y1, x0, x1 = source_bbox
    tz0, tz1, ty0, ty1, tx0, tx1 = target_bbox
    az0, az1 = max(z0, tz0), min(z1, tz1)
    ay0, ay1 = max(y0, ty0), min(y1, ty1)
    ax0, ax1 = max(x0, tx0), min(x1, tx1)
    if az0 >= az1 or ay0 >= ay1 or ax0 >= ax1:
        return None
    out = np.zeros((tz1 - tz0, ty1 - ty0, tx1 - tx0), dtype=bool)
    out[az0 - tz0:az1 - tz0, ay0 - ty0:ay1 - ty0,
        ax0 - tx0:ax1 - tx0] = mask[az0 - z0:az1 - z0, ay0 - y0:ay1 - y0,
                                   ax0 - x0:ax1 - x0]
    return out


def _apply_record(block: np.ndarray, record: Dict, target_bbox, valid_mask,
                  source_masks: Dict[str, np.ndarray]) -> bool:
    """Apply one assignment/clear to the local block; False means unresolved."""
    rb = _record_bbox(record)
    if rb is None:
        return False
    local = decode_target_runs(record, (rb[1] - rb[0], rb[3] - rb[2],
                                        rb[5] - rb[4]))
    if local is None:
        return False
    target = _translate_mask(local, rb, target_bbox)
    if target is None:
        return True
    source_ids = [str(v) for v in (record.get("source_roi_ids") or [])]
    if not source_ids:
        return False
    source = np.zeros_like(valid_mask)
    for roi_id in source_ids:
        mask = source_masks.get(roi_id)
        if mask is not None:
            source |= mask
    target &= valid_mask & source
    if not target.any():
        return True
    if record.get("operation") == "clear":
        block[target] = 0
        return True
    try:
        domain_id = int(record["domain_id"])
        prov = PROVENANCE_IDS[str(record.get("provenance"))]
    except Exception:  # noqa: BLE001
        return False
    if domain_id == 0:
        block[target] = 0
        return True
    if prov != 1:
        _, old_prov = _decode(block)
        target &= old_prov != 1
    block[target] = np.uint8(_encode(domain_id, prov))
    return True


def _rebuild_derived_arrays(project) -> str:
    """Remove stale exported arrays, then rebuild them from current ROIs/phases."""
    names = ("rock_phase_labels.raw", "flow_model_labels.raw",
             "porosity_map.raw", "permeability_map.raw")
    for name in names:
        path = os.path.join(project.rock_model_dir, name)
        if os.path.isfile(path):
            try:
                os.remove(path)
            except OSError:
                pass
    if not project.model.phases or not len(project.rois):
        return "removed_no_roi_or_model"
    try:
        from .pipeline import compute_region
        region = compute_region(project.volume(), project.rois, project.model,
                                project.flow)
        project.save_rock_model_arrays({
            "rock_phase_labels": region["rock_labels"],
            "flow_model_labels": region["flow_labels"],
            "porosity_map": region["porosity"],
            "permeability_map": np.stack([region["kxx"], region["kyy"],
                                          region["kzz"]], axis=-1),
        })
        return "rebuilt"
    except Exception:  # noqa: BLE001
        return "removed_rebuild_failed"


def audit_hydraulic_residuals(project, chunk_z: int = 16) -> Dict:
    """Read-only audit of hydraulic codes against the current ROI union."""
    shape = tuple(int(v) for v in project.dataset_manifest.shape)
    hm = project.hydraulic_map()
    path = getattr(hm, "codes_path", None)
    result = {
        "shape_zyx": list(shape),
        "roi_ids": [roi.roi_id for roi in project.rois],
        "codes_file": path,
        "codes_file_exists": bool(path and os.path.isfile(path)),
        "nonzero_voxels": 0,
        "outside_roi_nonzero_voxels": 0,
        "domain_counts": {},
        "outside_domain_counts": {},
        "assignments": [],
    }
    if not result["codes_file_exists"]:
        return result
    codes = np.memmap(path, dtype=np.uint8, mode="r", shape=shape)
    counts = np.zeros(8, dtype=np.int64)
    outside_counts = np.zeros(8, dtype=np.int64)
    step = max(1, int(chunk_z))
    for z0 in range(0, shape[0], step):
        z1 = min(shape[0], z0 + step)
        block = np.asarray(codes[z0:z1])
        valid = np.zeros(block.shape, dtype=bool)
        for roi in project.rois:
            rz0, rz1 = roi.z_bounds(shape)
            for z in range(max(z0, rz0), min(z1, rz1)):
                valid[z - z0] |= roi.mask_at_z(z, shape[1], shape[2])
        inside = block[valid]
        outside = block[~valid]
        counts += np.bincount((inside & 0x07).ravel(), minlength=8)[:8]
        outside_counts += np.bincount((outside & 0x07).ravel(), minlength=8)[:8]
        result["nonzero_voxels"] += int(np.count_nonzero(inside))
        result["outside_roi_nonzero_voxels"] += int(np.count_nonzero(outside))
    result["domain_counts"] = {str(i): int(counts[i]) for i in range(8)}
    result["outside_domain_counts"] = {str(i): int(outside_counts[i]) for i in range(8)}
    for rec in hm.assignments:
        rb = _record_bbox(rec)
        intersects = False
        if rb is not None:
            for roi in project.rois:
                if _roi_mask_in_bbox(roi, rb, shape).any():
                    intersects = True
                    break
        result["assignments"].append({
            "assignment_id": rec.get("assignment_id") or rec.get("edit_id"),
            "domain_id": rec.get("domain_id"),
            "bbox_zyx_half_open": list(rb) if rb else None,
            "source_roi_ids": list(rec.get("source_roi_ids") or []),
            "has_target_mask": decode_target_runs(
                rec, (rb[1] - rb[0], rb[3] - rb[2], rb[5] - rb[4])
            ) is not None if rb else False,
            "bbox_intersects_current_roi": intersects,
            "legacy_unattributed": bool(rec.get("legacy_unattributed")),
        })
    return result


def cleanup_outside_roi_codes(project, *, chunk_z: int = 16,
                              save: bool = True) -> Dict:
    """Remove hydraulic codes that lie outside every current ROI.

    Only voxels with no surviving ROI source are cleared; no class/colour
    inference and no whole-bbox blanket clear are used.  Legacy assignment
    records whose bbox no longer intersects a valid ROI are retired.
    """
    audit_before = audit_hydraulic_residuals(project, chunk_z=chunk_z)
    path = getattr(project.hydraulic_map(), "codes_path", None)
    if not path or not os.path.isfile(path):
        return {"audit_before": audit_before, "cleared_voxels": 0,
                "retired_assignments": [], "audit_after": audit_before}
    shape = tuple(int(v) for v in project.dataset_manifest.shape)
    codes = np.memmap(path, dtype=np.uint8, mode="r+", shape=shape)
    cleared = 0
    step = max(1, int(chunk_z))
    for z0 in range(0, shape[0], step):
        z1 = min(shape[0], z0 + step)
        block = codes[z0:z1]
        valid = np.zeros(block.shape, dtype=bool)
        for roi in project.rois:
            rz0, rz1 = roi.z_bounds(shape)
            for z in range(max(z0, rz0), min(z1, rz1)):
                valid[z - z0] |= roi.mask_at_z(z, shape[1], shape[2])
        invalid = ~valid
        if invalid.any() and np.any(block[invalid] != 0):
            cleared += int(np.count_nonzero(block[invalid]))
            block[invalid] = 0
    codes.flush()
    hm = project.hydraulic_map()
    retired = []
    kept = []
    for rec in hm.assignments:
        rb = _record_bbox(rec)
        intersects = any(_roi_mask_in_bbox(roi, rb, shape).any()
                         for roi in project.rois) if rb is not None else False
        if not intersects:
            retired.append(rec.get("assignment_id") or rec.get("edit_id"))
        else:
            rec = copy.deepcopy(rec)
            if not rec.get("source_roi_ids"):
                rec["legacy_unattributed"] = True
                rec["deletion_review"] = (
                    "History is missing source_roi_ids/target_runs; ROI has been cleared,"
                    "Internal ROI attributions are still subject to manual review and are not assumed by greyscale category.")
                rb = _record_bbox(rec)
                current = 0
                if rb is not None:
                    domain_id = int(rec.get("domain_id", -1))
                    for z in range(rb[0], rb[1]):
                        mask = np.zeros((rb[3] - rb[2], rb[5] - rb[4]), dtype=bool)
                        for roi in project.rois:
                            rz0, rz1 = roi.z_bounds(shape)
                            if rz0 <= z < rz1:
                                mask |= roi.mask_at_z(z, shape[1], shape[2])[
                                    rb[2]:rb[3], rb[4]:rb[5]]
                        current += int(np.count_nonzero(
                            (codes[z, rb[2]:rb[3], rb[4]:rb[5]][mask]
                             & 0x07) == domain_id))
                rec.setdefault("voxel_count_original", rec.get("voxel_count"))
                rec["current_voxel_count_in_roi"] = current
                rec["count_scope"] = "current_roi_domain_pixels_not_exclusive"
            kept.append(rec)
    hm.assignments = kept
    hm.clear_history = []
    hm.clear_history_index = 0
    hm.save_mapping_metadata()
    derived_status = "not_rebuilt"
    if save:
        project.save()
        derived_status = _rebuild_derived_arrays(project)
    return {"audit_before": audit_before, "cleared_voxels": cleared,
            "retired_assignments": retired, "derived_arrays": derived_status,
            "audit_after": audit_hydraulic_residuals(project, chunk_z=chunk_z)}


def delete_rois(project, roi_ids: Sequence[str], *, volume=None,
                save: bool = True) -> Dict:
    """Delete ROI(s) and rebuild the hydraulic layer from surviving sources.

    Returns an evidence dictionary.  ``hydraulic_mode`` is ``rebuilt`` only when
    every affected assignment had a target mask and source ROI IDs; otherwise
    the safe ``legacy_exclusive_clear`` fallback is used and the unresolved
    records are listed for review.
    """
    wanted = [str(v) for v in roi_ids]
    before = {roi.roi_id: roi for roi in project.rois.rois}
    removed = [before[k] for k in wanted if k in before]
    if not removed:
        return {"deleted_roi_ids": [], "already_absent": wanted,
                "hydraulic_mode": "no_op", "unresolved_assignments": [],
                "warnings": ["Specifies that ROI does not exist, no item has been modified."]}
    shape = tuple(int(v) for v in project.dataset_manifest.shape)
    old_rois = project.rois.rois
    remaining_rois = [r for r in old_rois if r.roi_id not in wanted]
    old_bbox = _bbox_union(_roi_bbox(r, shape) for r in old_rois)
    remaining_bbox = _bbox_union(_roi_bbox(r, shape) for r in remaining_rois)
    affected = _bbox_union([old_bbox, remaining_bbox])
    hm = project.hydraulic_map()
    if affected is None:
        affected = (0, 1, 0, 1, 0, 1)
    # Include assignment bboxes that mention a removed ROI; this also catches
    # stale legacy regions outside the currently visible ROI union.
    for rec in hm.assignments:
        ids = {str(v) for v in (rec.get("source_roi_ids") or [])}
        rb = _record_bbox(rec)
        if rb and (ids & set(wanted) or (ids and not ids <= {r.roi_id for r in remaining_rois})):
            affected = _bbox_union([affected, rb])
    affected = _bbox_union([affected, old_bbox])
    z0, z1, y0, y1, x0, x1 = affected
    local_shape = (z1 - z0, y1 - y0, x1 - x0)
    old_mask, old_masks = _union_masks(removed, affected, shape)
    remaining_mask, remaining_masks = _union_masks(remaining_rois, affected, shape)
    removed_ids = set(wanted)
    remaining_ids = {r.roi_id for r in remaining_rois}

    # Determine whether every record touching the deleted ROI has enough
    # attribution for exact replay.
    affected_records = []
    unresolved = []
    for rec in hm.assignments:
        rb = _record_bbox(rec)
        if rb is None:
            continue
        ids = {str(v) for v in (rec.get("source_roi_ids") or [])}
        local = decode_target_runs(rec, (rb[1] - rb[0], rb[3] - rb[2],
                                         rb[5] - rb[4]))
        translated = _translate_mask(local, rb, affected) if local is not None else None
        bbox_intersects = not (rb[0] >= affected[1] or affected[0] >= rb[1]
                               or rb[2] >= affected[3] or affected[2] >= rb[3]
                               or rb[4] >= affected[5] or affected[4] >= rb[5])
        touches = bool(ids & removed_ids)
        if not touches and translated is not None:
            touches = bool(np.any(translated & old_mask))
        elif not touches and local is None and bbox_intersects:
            # No target mask: conservatively treat overlap with the deleted ROI
            # bounding region as affected, but never infer its exact voxels.
            touches = True
        if not touches:
            continue
        affected_records.append(rec)
        if local is None or not ids:
            unresolved.append(rec.get("assignment_id") or rec.get("edit_id") or "unknown")
    mode = "legacy_exclusive_clear" if unresolved else "rebuilt"
    codes = hm.ensure_codes()
    before_block = np.asarray(codes[z0:z1, y0:y1, x0:x1]).copy()
    assignments_before = copy.deepcopy(hm.assignments)
    meta_before = copy.deepcopy(hm.domain_meta)
    history_before = copy.deepcopy(hm.clear_history)
    index_before = int(hm.clear_history_index)
    try:
        if mode == "rebuilt":
            block = np.zeros(local_shape, dtype=np.uint8)
            replay_ok = True
            for rec in hm.assignments:
                # Records that do not touch the affected block are harmless.
                if not _apply_record(block, rec, affected, remaining_mask,
                                     remaining_masks):
                    if _record_bbox(rec) is not None:
                        replay_ok = False
                        break
            if not replay_ok:
                mode = "legacy_exclusive_clear"
                block = before_block.copy()
                unresolved.append("replay_failed")
        if mode == "rebuilt":
            codes[z0:z1, y0:y1, x0:x1] = block
        else:
            exclusive = old_mask & ~remaining_mask
            codes[z0:z1, y0:y1, x0:x1][exclusive] = 0
        cleared_outside = _clear_outside_valid_sources(
            codes, hm.assignments, remaining_rois, shape)
        if not remaining_rois:
            # No ROI means every hydraulic code is an orphan, including any
            # legacy code outside all surviving assignment bboxes.
            cleared_outside += _clear_all_codes(codes)
        if hasattr(codes, "flush"):
            codes.flush()
        # Remove records that only belonged to deleted ROIs; for partial records
        # keep the surviving IDs and mark legacy records for review.
        kept = []
        for rec in hm.assignments:
            ids = {str(v) for v in (rec.get("source_roi_ids") or [])}
            if ids and not (ids & remaining_ids):
                continue
            if not ids:
                rb = _record_bbox(rec)
                if not remaining_rois:
                    continue
                if rb is not None and not any(
                        _roi_mask_in_bbox(roi, rb, shape).any()
                        for roi in remaining_rois):
                    continue
            if ids:
                rec = copy.deepcopy(rec)
                rec["source_roi_ids"] = sorted(ids & remaining_ids)
                if mode == "rebuilt":
                    rb = _record_bbox(rec)
                    local = decode_target_runs(
                        rec, (rb[1] - rb[0], rb[3] - rb[2], rb[5] - rb[4])) if rb else None
                    target = _translate_mask(local, rb, affected) if local is not None else None
                    if target is not None:
                        valid = np.zeros_like(target)
                        for rid in rec["source_roi_ids"]:
                            valid |= remaining_masks.get(rid, np.zeros_like(valid))
                        rec["voxel_count"] = int((target & remaining_mask & valid).sum())
            else:
                rec = copy.deepcopy(rec)
                rec["legacy_unattributed"] = True
                rec["deletion_review"] = "Missing source_roi_ids or target_runs"
            kept.append(rec)
        hm.assignments = kept
        # A deleted ROI must not be resurrected by an old hydraulic clear undo.
        hm.clear_history = []
        hm.clear_history_index = 0
        for domain_id in HYDRAULIC_DOMAINS:
            if not any(int(r.get("domain_id", -1)) == int(domain_id)
                       for r in hm.assignments if r.get("operation") != "clear"):
                if domain_id:
                    hm.domain_meta[domain_id] = {
                        "evidence_type": "not_provided",
                        "evidence_source": "roi_deleted",
                        "spatial_scale": "not_applicable",
                        "notes": "There are no remaining sources in the domain.",
                        "label_provenance": "unassigned",
                    }
        hm.save_mapping_metadata()
    except Exception:
        codes[z0:z1, y0:y1, x0:x1] = before_block
        if hasattr(codes, "flush"):
            codes.flush()
        hm.assignments = assignments_before
        hm.domain_meta = meta_before
        hm.clear_history = history_before
        hm.clear_history_index = index_before
        raise

    # Remove ROIs only after hydraulic state has been rebuilt.
    for roi_id in wanted:
        if any(r.roi_id == roi_id for r in project.rois.rois):
            try:
                project.rois.remove(roi_id)
            except Exception:  # noqa: BLE001
                pass
    if hasattr(project.rois, "clear_undo"):
        project.rois.clear_undo()
    retired_regions: List[str] = []
    try:
        retired_regions = project.annotation_store().remove_regions_by_source_roi(wanted)
    except Exception as exc:  # noqa: BLE001
        unresolved.append("annotation_cleanup_failed:%s" % exc)
    # Derived arrays are not authoritative after the ROI set changes.
    for name in ("rock_phase_labels.raw", "flow_model_labels.raw",
                 "porosity_map.raw", "permeability_map.raw"):
        path = os.path.join(project.rock_model_dir, name)
        if os.path.isfile(path):
            try:
                os.remove(path)
            except OSError:
                pass
    if save:
        project.save()
    warnings = []
    if unresolved:
        if remaining_rois:
            detail = ("source_roi_ids/target_runs is missing from the following historical hydro history:"
                      "Unable to accurately recalculate; area detached from ROI has been removed, overlapping area retained"
                      "Pending manual review: %s" % ", ".join(map(str, unresolved)))
        else:
            detail = ("source_roi_ids/target_runs is missing from the following historical hydro history:"
                      "Could not reset accurately by source; no ROI left after deletion, no associated body matter is cleared,"
                      "Record removed: %s" % ", ".join(map(str, unresolved)))
        warnings.append(detail)
    return {"deleted_roi_ids": [r.roi_id for r in removed],
            "already_absent": [v for v in wanted if v not in before],
            "hydraulic_mode": mode,
            "affected_bbox_zyx_half_open": list(affected),
            "removed_assignment_count": len(assignments_before) - len(hm.assignments),
            "cleared_outside_valid_source_voxels": cleared_outside,
            "unresolved_assignments": unresolved,
            "retired_annotation_regions": retired_regions,
            "remaining_roi_ids": sorted(remaining_ids),
            "warnings": warnings}
