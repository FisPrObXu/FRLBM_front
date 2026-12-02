"""End-to-end pipeline shared by the GUI and the CLI (single source of truth)."""

from __future__ import annotations

import os
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

from . import export as exporter
from .dataset import DatasetManifest, Volume
from .flow import AssignmentContext, FlowAssignment
from .histogram import (Histogram, integer_phase_ranges, normalize_integer_thresholds,
                        recommend)
from .labels import (FLOW_LABELS, RockModel, RockPhase, build_flow_labels,
                     build_rock_labels, PHASE_COLORS)
from .roi import ROI, ROISet

# No fixed workspace voxel cap.  Full-region operations are limited only by a
# measured memory budget; large volumes must use the streamed structure exporter
# or the chunked ASE pipeline.


class PipelineError(RuntimeError):
    pass


def _analysis_rois(rois: ROISet) -> ROISet:
    """Science uses every ROI; ``visible`` is a display-only flag."""
    out = ROISet(rois.shape_zyx)
    for source in rois.rois:
        roi = ROI.from_dict(source.to_dict())
        roi.visible = True
        out.add(roi)
    return out


def roi_histogram(volume: Volume, rois: ROISet, bins: int = 4096,
                  chunk_z: int = 32) -> Histogram:
    """Histogram over all ROIs, read inside the ROI bounding box only."""
    if len(rois) == 0:
        raise PipelineError("At least one ROI is required to calculate histogram")
    rois = _analysis_rois(rois)
    nz, ny, nx = volume.shape
    z0, z1, y0, y1, x0, x1 = rois.bbox_volume()
    masks: Dict[int, np.ndarray] = {}
    for roi in rois:
        rz0, rz1 = roi.z_bounds(volume.shape)
        for z in range(max(z0, rz0), min(z1, rz1)):
            m2d = roi.mask_at_z(z, ny, nx)[y0:y1, x0:x1]
            masks[z] = (masks[z] | m2d) if z in masks else m2d.copy()
    if not masks:
        raise PipelineError("All ROIs are empty")
    lo, hi = volume.value_range()
    if not hi > lo:
        hi = lo + 1.0
    counts = np.zeros(bins, dtype=np.int64)
    chunk = max(1, int(chunk_z))
    for zz0 in range(z0, z1, chunk):
        zz1 = min(z1, zz0 + chunk)
        block = volume.read(zz0, zz1, y0, y1, x0, x1)
        trimmed = block[: zz1 - zz0]
        keep = np.zeros(trimmed.shape, dtype=bool)
        for i, z in enumerate(range(zz0, zz1)):
            m = masks.get(z)
            if m is not None:
                keep[i] = m
        values = trimmed[keep]
        if values.size:
            counts += np.histogram(values, bins=bins, range=(lo, hi))[0]
    edges = np.linspace(lo, hi, bins + 1)
    return Histogram(counts, edges)


def roi_class_counts(volume: Volume, rois: ROISet,
                     thresholds: Sequence[int], chunk_z: int = 32) -> Dict:
    """Exact per-class voxel counts and fractions inside the full ROI union.

    Denominator is the number of ROI voxels with a finite value read from the
    volume, never the bounding-box volume.  Bins are half-open integer ranges:
    [lo, t1), [t1, t2), ..., [tN-1, hi+1).
    """
    if len(rois) == 0:
        raise PipelineError("At least one ROI is required to measure the type body")
    rois = _analysis_rois(rois)
    cuts = [int(t) for t in thresholds]
    if any(b <= a for a, b in zip(cuts, cuts[1:])):
        raise PipelineError("Thresholds must be strictly increased: %s" % cuts)
    nz, ny, nx = volume.shape
    lo, hi = volume.value_range()
    edges = [int(np.floor(lo))] + cuts + [int(np.ceil(hi)) + 1]
    if any(b <= a for a, b in zip(edges, edges[1:])):
        raise PipelineError("Threshold exceeding active greyscale: edges = %s" % edges)
    z0, z1, y0, y1, x0, x1 = rois.bbox_volume()
    masks: Dict[int, np.ndarray] = {}
    for roi in rois:
        rz0, rz1 = roi.z_bounds(volume.shape)
        for z in range(max(z0, rz0), min(z1, rz1)):
            m2d = roi.mask_at_z(z, ny, nx, nz)[y0:y1, x0:x1]
            masks[z] = (masks[z] | m2d) if z in masks else m2d.copy()
    counts = np.zeros(len(edges) - 1, dtype=np.int64)
    chunk = max(1, int(chunk_z))
    for zz0 in range(z0, z1, chunk):
        zz1 = min(z1, zz0 + chunk)
        block = volume.read(zz0, zz1, y0, y1, x0, x1)
        trimmed = np.asarray(block[: zz1 - zz0])
        keep = np.zeros(trimmed.shape, dtype=bool)
        for i, z in enumerate(range(zz0, zz1)):
            m = masks.get(z)
            if m is not None:
                keep[i] = m
        values = trimmed[keep]
        if values.size:
            counts += np.histogram(values, bins=edges)[0].astype(np.int64)
    total = int(counts.sum())
    fractions = [float(c / total) if total else 0.0 for c in counts]
    return {"thresholds": cuts, "counts": [int(c) for c in counts],
            "total": total, "fractions": fractions,
            "edges": [int(e) for e in edges],
            "empty_classes": [i + 1 for i, c in enumerate(counts) if c == 0]}


def phases_from_thresholds(thresholds: Sequence[float], lo: float, hi: float,
                           algorithm: str, confidence: str = "low") -> List[RockPhase]:
    """Build N contiguous phases from exactly N-1 integer thresholds.

    GUI acceptance requires no overlap, no gap and no empty class.  Empty
    classes are validated against the analysis histogram by the caller.
    """
    cuts = normalize_integer_thresholds(thresholds, len(thresholds) + 1, lo, hi)
    ranges = integer_phase_ranges(cuts, lo, hi)
    phases = []
    for i, (a, b) in enumerate(ranges, start=1):
        phases.append(RockPhase(
            phase_id=i,
            candidate_name="attenuation_class_%02d" % i,
            gray_min=float(a), gray_max=float(b),
            color=PHASE_COLORS[(i - 1) % len(PHASE_COLORS)],
            algorithm=algorithm, confidence=confidence,
            validation_status="unvalidated_no_sem",
            notes="Generated by a grey-scale histogram; cannot be considered a specific mineral without SEM/EDS evidence."))
    return phases


def build_model_from_histogram(hist: Histogram, classes: int = 3,
                               method: str = "multi_otsu") -> Tuple[RockModel, Dict]:
    rec = recommend(hist, classes=classes, gmm_components=classes)
    key = "multi_otsu" if method == "multi_otsu" else "gmm"
    payload = rec.get(key, {})
    thresholds = payload.get("integer_thresholds") or []
    if not thresholds:
        raise PipelineError("Algorithm %s Unable to give %d Category required %d Legitimate integer threshold: %s"
                            % (method, classes, classes - 1,
                               payload.get("thresholds")
                               or payload.get("error")
                               or payload.get("integer_threshold_error")))
    phases = phases_from_thresholds(thresholds, hist.lo, hist.hi, method)
    model = RockModel(phases=phases, boundary_algorithm=method,
                      source_histogram={"counts": hist.counts.tolist(),
                                        "edges": hist.edges.tolist()})
    model.phase_to_flow = {p.phase_id: 50 for p in phases}
    model.validate()
    fractions = model.volume_fractions(hist.counts, hist.edges)
    for phase in model.phases:
        phase.volume_fraction = fractions.get(phase.phase_id, 0.0)
    return model, rec


def _spatial_phase_masks(rois: ROISet, model: RockModel, bbox, shape) -> Dict[int, np.ndarray]:
    """Build overlays for native spatial classes inside the analysis bbox."""
    if len(bbox) == 3 and isinstance(bbox[0], (list, tuple)):
        (z0, z1), (y0, y1), (x0, x1) = (
            (int(v[0]), int(v[1])) for v in bbox)
    else:
        z0, z1, y0, y1, x0, x1 = (int(v) for v in bbox)
    out: Dict[int, np.ndarray] = {}
    by_id = {roi.roi_id: roi for roi in rois}
    for phase in model.phases:
        if not getattr(phase, "spatial_only", False) and not getattr(
                phase, "spatial_roi_ids", None):
            continue
        if not phase.spatial_roi_ids:
            raise PipelineError("Space Category %s No Reference ROI" % phase.candidate_name)
        mask = np.zeros(tuple(int(v) for v in shape), dtype=bool)
        found = False
        for roi_id in phase.spatial_roi_ids:
            roi = by_id.get(str(roi_id))
            if roi is None:
                raise PipelineError("Spatial class %s references an ROI that does not exist: %s"
                                    % (phase.candidate_name, roi_id))
            # bbox upper bounds are within the source volume; using them keeps
            # XZ/YZ normal-axis indexing in global coordinates without reading
            # the full volume shape here.
            rz0, rz1 = roi.z_bounds((z1, y1, x1))
            zs, ze = max(z0, rz0), min(z1, rz1)
            if ze <= zs:
                continue
            for z in range(zs, ze):
                m2d = roi.mask_at_z(z, y1, x1)[y0:y1, x0:x1]
                mask[z - z0] |= m2d
                found = True
        if not found or not mask.any():
            raise PipelineError("Space class %s does not have physiology in ROIbbox"
                               % phase.candidate_name)
        out[int(phase.phase_id)] = mask
    return out


def _region_inputs(volume: Volume, rois: ROISet) -> Dict:
    """Read the ROI bounding box and build per-voxel masks shared by all exporters."""
    if len(rois) == 0:
        raise PipelineError("At least one ROI.")
    rois = _analysis_rois(rois)
    z0, z1, y0, y1, x0, x1 = rois.bbox_volume()
    shape = (z1 - z0, y1 - y0, x1 - x0)
    from .resources import measure_budget
    budget = measure_budget(os.path.dirname(volume.manifest.path))
    # Estimate the full-region working set (gray + rock + flow + several float
    # maps).  This is a resource check, not a fixed voxel cap; the streamed
    # exporter is the supported path when the measured budget is insufficient.
    required = int(np.prod(shape, dtype=np.int64)) * (
        np.dtype(volume.manifest.dtype).itemsize + 8 * 4)
    if budget.ram_working_bytes and required > budget.ram_working_bytes:
        raise PipelineError(
            "The full memory calculation for ROI encirclement box %s requires %.2f GiB, exceeding the current working memory budget %.2f GiB;"
            "Use current structure to export (structure_stream) or reduce ROI. The program will not be silently reduced by ROI."
            % (shape, required / 2**30, budget.ram_working_bytes / 2**30))
    ny, nx = y1 - y0, x1 - x0
    z_masks: Dict[int, np.ndarray] = {}
    for roi in rois:
        rz0, rz1 = roi.z_bounds(volume.shape)
        for z in range(max(z0, rz0), min(z1, rz1)):
            m2d = roi.mask_at_z(z, volume.shape[1], volume.shape[2])[y0:y1, x0:x1]
            key = z - z0
            z_masks[key] = (z_masks[key] | m2d) if key in z_masks else m2d.copy()
    gray = volume.read(z0, z1, y0, y1, x0, x1)
    roi_mask = np.zeros(shape, dtype=bool)
    for key, m in z_masks.items():
        roi_mask[key] = m
    roi_union: Dict[str, np.ndarray] = {}
    for roi in rois:
        m = np.zeros(shape, dtype=bool)
        rz0, rz1 = roi.z_bounds(volume.shape)
        for z in range(max(z0, rz0), min(z1, rz1)):
            m[z - z0] = roi.mask_at_z(z, volume.shape[1], volume.shape[2])[y0:y1, x0:x1]
        roi_union[roi.roi_id] = m
    return {"bbox_zyx_half_open": [[z0, z1], [y0, y1], [x0, x1]],
            "shape_zyx": list(shape), "gray": gray, "roi_mask": roi_mask,
            "roi_union": roi_union}


def compute_region(volume: Volume, rois: ROISet, model: RockModel,
                   flow: FlowAssignment, *,
                   allow_anisotropic_average: bool = False,
                   chunk_z: int = 16) -> Dict:
    """Compute labels and flow maps on the union ROI bounding box."""
    inputs = _region_inputs(volume, rois)
    shape = tuple(inputs["shape_zyx"])
    gray = inputs["gray"]
    roi_mask = inputs["roi_mask"]
    overlays = _spatial_phase_masks(rois, model, inputs["bbox_zyx_half_open"],
                                    inputs["shape_zyx"])
    rock = build_rock_labels(gray, roi_mask, model, spatial_masks=overlays)
    flow_labels = build_flow_labels(rock, model)
    ctx = AssignmentContext(gray=gray, roi_mask=roi_mask, rock_labels=rock,
                            flow_labels=flow_labels,
                            spacing_m_xyz=tuple(volume.manifest.spacing_m_xyz),
                            model=model)
    maps = flow.apply(ctx, roi_union=inputs["roi_union"],
                      allow_anisotropic_average=allow_anisotropic_average)
    return {
        "bbox_zyx_half_open": inputs["bbox_zyx_half_open"],
        "shape_zyx": list(shape),
        "gray": gray,
        "roi_mask": roi_mask,
        "rock_labels": rock,
        "flow_labels": maps["flow_labels"],
        "base_flow_labels": flow_labels,
        "porosity": maps["porosity"],
        "kxx": maps["kxx"], "kyy": maps["kyy"], "kzz": maps["kzz"],
        "evidence_code": maps["evidence_code"],
        "pore_evidence_code": maps["pore_evidence_code"],
        "diagnostics": maps["diagnostics"],
        "summary": maps["summary"],
        "snapshot": maps.get("snapshot"),
        "overlap_voxels": maps.get("overlap_voxels", 0),
        "resolution_rule": maps.get("resolution_rule"),
        "pore_status": maps.get("pore_status"),
    }


def compute_structure_region(volume: Volume, rois: ROISet,
                             model: RockModel) -> Dict:
    """Structure-only region: raw gray, ROI mask/envelope and rock labels (no phi/K)."""
    inputs = _region_inputs(volume, rois)
    gray = inputs["gray"]
    roi_mask = inputs["roi_mask"]
    if not model.phases:
        raise PipelineError("Structural data packs require at least one structural partition (rock phase category)")
    overlays = _spatial_phase_masks(rois, model, inputs["bbox_zyx_half_open"],
                                    inputs["shape_zyx"])
    gray_only = build_rock_labels(gray, roi_mask, model)
    rock = build_rock_labels(gray, roi_mask, model, spatial_masks=overlays)
    spatial_overlays = []
    for phase_id, overlay in overlays.items():
        m = np.asarray(overlay, dtype=bool) & roi_mask
        before = gray_only[m]
        before_counts = {int(k): int(v) for k, v in
                         zip(*np.unique(before, return_counts=True)) if int(k) != 0}
        spatial_overlays.append({
            "phase_id": int(phase_id),
            "overlay_voxels": int(m.sum()),
            "overwrites_gray_phase_counts": before_counts,
            "overwrites_gray_phase_ids": sorted(before_counts),
            "final_phase_voxels": int((rock == int(phase_id)).sum()),
            "overwrites_non_spatial_voxels": int(sum(before_counts.values())),
        })
    spatial_ids = sorted(overlays)
    spatial_pair_overlaps = []
    for index, left in enumerate(spatial_ids):
        for right in spatial_ids[index + 1:]:
            count = int((overlays[left] & overlays[right] & roi_mask).sum())
            if count:
                spatial_pair_overlaps.append({
                    "left_phase": int(left), "right_phase": int(right),
                    "overlap_voxels": count,
                    "winner": int(max(left, right)),
                })
    lowest = model.sorted_phases()[0]
    pore_candidate = (rock == lowest.phase_id).astype(np.uint8)
    return {
        "bbox_zyx_half_open": inputs["bbox_zyx_half_open"],
        "shape_zyx": inputs["shape_zyx"],
        "gray": gray,
        "roi_mask": roi_mask,
        "envelope": roi_mask.astype(np.uint8),
        "rock_labels": rock,
        "pore_candidate": pore_candidate,
        "pore_candidate_phase_id": lowest.phase_id,
        "pore_candidate_phase_name": lowest.candidate_name,
        "spatial_overlays": spatial_overlays,
        "spatial_pair_overlaps": spatial_pair_overlaps,
        "spatial_overlay_policy": ("spatial classes are applied after gray classes; "
                                    "higher phase_id wins on overlap"),
        "roi_union": inputs["roi_union"],
    }


def export_project(project, out_dir: str, *,
                   allow_anisotropic_average: bool = False) -> Dict:
    """Compute region + export + verify; returns the verification summary."""
    volume = Volume(project.dataset_manifest)
    region = compute_region(volume, project.rois, project.model, project.flow,
                            allow_anisotropic_average=allow_anisotropic_average)
    maps = {
        "porosity": region["porosity"], "kxx": region["kxx"],
        "kyy": region["kyy"], "kzz": region["kzz"],
        "evidence_code": region["evidence_code"],
        "pore_evidence_code": region["pore_evidence_code"],
        "summary": region["summary"], "diagnostics": region["diagnostics"],
        "snapshot": region.get("snapshot"),
        "overlap_voxels": region.get("overlap_voxels", 0),
        "pore_status": region.get("pore_status"),
    }
    summary = exporter.export_package(
        out_dir,
        shape_zyx=region["shape_zyx"],
        spacing_m_xyz=volume.manifest.spacing_m_xyz,
        origin_m_xyz=volume.manifest.origin_m_xyz,
        spacing_evidence=volume.manifest.spacing_evidence,
        dataset_manifest_path=project.dataset_file,
        dataset_sha256=volume.manifest.sha256,
        rois=project.rois.rois,
        model=project.model,
        rock_labels=region["rock_labels"],
        flow_labels=region["flow_labels"],
        maps=maps,
        roi_mask=region["roi_mask"],
        gray=region["gray"])
    verification = exporter.verify_package(out_dir)
    summary["verification"] = verification
    summary["region_summary"] = region["summary"]
    summary["bbox_zyx_half_open"] = region["bbox_zyx_half_open"]
    summary["pore_status"] = region.get("pore_status")
    summary["snapshot_fingerprint"] = (region.get("snapshot") or {}).get("fingerprint")
    return summary
