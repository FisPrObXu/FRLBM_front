"""Hydraulic material-domain mapping for FRReact A.

This module stores a *per-voxel* hydraulic label layer independent of the rock
phase labels.  A single attenuation class may therefore be split into several
hydraulic domains (for example, resolved void versus unresolved microporosity).

Labels 0..5 are the A-side interface.  The project file stores a compact code
byte: low three bits = domain id, upper two bits = provenance id.  The exported
``hydraulic_domain_labels`` array contains only the domain id (0..5).

No permeability, porosity, fluid property or boundary condition is written by
this module.  Those remain B-side inputs.
"""
from __future__ import annotations

import copy
import json
import os
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np

from .selection import SelectionError, mask_to_runs, runs_to_mask

HYDRAULIC_DOMAINS: Dict[int, str] = {
    0: "OUTSIDE_OR_UNASSIGNED",
    1: "RESOLVED_VOID",
    2: "HIGH_K_POROUS",
    3: "LOW_K_POROUS",
    4: "IMPERMEABLE_SOLID",
    5: "UNCERTAIN",
}
DOMAIN_IDS = tuple(sorted(HYDRAULIC_DOMAINS))
DOMAIN_NAME_TO_ID = {v: k for k, v in HYDRAULIC_DOMAINS.items()}

PROVENANCE_NAMES: Dict[int, str] = {
    0: "unassigned",
    1: "manual_confirmed",
    2: "threshold_pseudolabel",
    3: "rf_predicted",
}
PROVENANCE_IDS = {v: k for k, v in PROVENANCE_NAMES.items()}
MANUAL_PROVENANCE = 1
_DOMAIN_MASK = 0x07
_PROVENANCE_SHIFT = 5
_CLEAR_CHUNK_Z = 32


class HydraulicError(RuntimeError):
    pass


def _now() -> str:
    return datetime.now(timezone.utc).isoformat()


def encode_target_runs(runs: Sequence[Sequence[int]]) -> str:
    """Encode assignment runs compactly for exact ROI-deletion replay."""
    import base64
    import zlib
    raw = json.dumps([[int(v) for v in run] for run in runs],
                     ensure_ascii=False, separators=(",", ":")).encode("utf-8")
    return base64.b64encode(zlib.compress(raw, 6)).decode("ascii")


def decode_target_runs(record: Dict, shape_zyx: Sequence[int]) -> Optional[np.ndarray]:
    """Decode an assignment target mask, or return None for legacy records."""
    import base64
    import zlib
    runs = record.get("target_runs")
    encoded = record.get("target_runs_zlib")
    if not runs and encoded:
        try:
            runs = json.loads(zlib.decompress(
                base64.b64decode(str(encoded))).decode("utf-8"))
        except Exception:  # noqa: BLE001
            return None
    if not runs:
        return None
    try:
        return runs_to_mask(runs, shape_zyx)
    except Exception:  # noqa: BLE001
        return None


def _decode(code: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    return (np.asarray(code, dtype=np.uint8) & _DOMAIN_MASK,
            (np.asarray(code, dtype=np.uint8) >> _PROVENANCE_SHIFT) & 0x03)


def _encode(domain: int, provenance: int) -> int:
    return int(domain) | (int(provenance) << _PROVENANCE_SHIFT)


def provenance_name(value: int) -> str:
    return PROVENANCE_NAMES.get(int(value), "unknown")


def provenance_priority(value: int) -> int:
    return {1: 3, 3: 2, 2: 1}.get(int(value), 0)


def flatten_bbox_zyx(bbox_zyx: Sequence) -> Tuple[int, int, int, int, int, int]:
    """Accept [z0,z1,y0,y1,x0,x1] or [[z0,z1],[y0,y1],[x0,x1]]."""
    if len(bbox_zyx) == 3:
        pairs = list(bbox_zyx)
        if all(hasattr(pair, "__len__") and len(pair) == 2 for pair in pairs):
            return (int(pairs[0][0]), int(pairs[0][1]),
                    int(pairs[1][0]), int(pairs[1][1]),
                    int(pairs[2][0]), int(pairs[2][1]))
    if len(bbox_zyx) == 6:
        return tuple(int(v) for v in bbox_zyx)  # type: ignore[return-value]
    raise HydraulicError("bbox must be 6 semi-open space value or 3 [start, end]")


@dataclass
class HydraulicDomainMap:
    """Lazy memmap-backed hydraulic labels for one project/volume."""

    shape_zyx: Tuple[int, int, int]
    codes_path: Optional[str] = None
    mapping_path: Optional[str] = None
    domain_meta: Dict[int, Dict] = field(default_factory=dict)
    assignments: List[Dict] = field(default_factory=list)
    clear_history: List[Dict] = field(default_factory=list)
    clear_history_index: int = 0
    mapping_context: Dict = field(default_factory=dict)
    _codes: Optional[np.ndarray] = field(default=None, init=False, repr=False)

    def __post_init__(self):
        self.shape_zyx = tuple(int(v) for v in self.shape_zyx)
        if len(self.shape_zyx) != 3:
            raise HydraulicError("shape_zyx must be 3D")
        if self.codes_path:
            self.codes_path = os.path.abspath(self.codes_path)
        if self.mapping_path:
            self.mapping_path = os.path.abspath(self.mapping_path)
        if self.mapping_path and os.path.isfile(self.mapping_path):
            self._load_mapping()

    # -- storage ---------------------------------------------------------
    @property
    def nbytes(self) -> int:
        return int(np.prod(self.shape_zyx, dtype=np.int64))

    def ensure_codes(self) -> np.ndarray:
        if self._codes is not None:
            return self._codes
        if not self.codes_path:
            self._codes = np.zeros(self.shape_zyx, dtype=np.uint8)
            return self._codes
        os.makedirs(os.path.dirname(self.codes_path), exist_ok=True)
        if not os.path.isfile(self.codes_path):
            with open(self.codes_path, "wb") as handle:
                handle.truncate(self.nbytes)
        self._codes = np.memmap(self.codes_path, dtype=np.uint8, mode="r+",
                                shape=self.shape_zyx, order="C")
        return self._codes

    def codes_for_bbox(self, bbox_zyx: Sequence[int]) -> np.ndarray:
        z0, z1, y0, y1, x0, x1 = flatten_bbox_zyx(bbox_zyx)
        # Reading a project must not create a full-volume sparse file merely
        # because the hydraulic tab was opened.  Edits call ensure_codes()
        # explicitly; absent storage is a valid "all unassigned" state.
        if self._codes is None and (
                not self.codes_path or not os.path.isfile(self.codes_path)):
            return np.zeros((z1 - z0, y1 - y0, x1 - x0), dtype=np.uint8)
        return np.asarray(self.ensure_codes()[z0:z1, y0:y1, x0:x1])

    def labels_for_bbox(self, bbox_zyx: Sequence[int]) -> np.ndarray:
        return (_decode(self.codes_for_bbox(bbox_zyx))[0]).astype(np.uint8)

    def provenance_for_bbox(self, bbox_zyx: Sequence[int]) -> np.ndarray:
        return (_decode(self.codes_for_bbox(bbox_zyx))[1]).astype(np.uint8)

    # -- editing ---------------------------------------------------------
    def _meta(self, domain_id: int) -> Dict:
        return self.domain_meta.setdefault(int(domain_id), {
            "evidence_type": "unknown",
            "evidence_source": "unspecified",
            "spatial_scale": "unresolved",
            "notes": "",
        })

    def set_mask(self, mask: np.ndarray, bbox_zyx: Sequence[int], domain_id: int,
                 provenance: str = "manual_confirmed", *,
                 evidence_type: str = "unknown",
                 evidence_source: str = "unspecified",
                 spatial_scale: str = "unresolved",
                 notes: str = "",
                 confirm_resolved_void: bool = False,
                 source_attenuation_classes: Optional[Sequence[int]] = None,
                 source_description: str = "",
                 source_roi_ids: Optional[Sequence[str]] = None,
                 selection_kind: str = "") -> Dict:
        """Assign a local ROI-bbox mask; returns the assignment record.

        Manual provenance wins over threshold/RF provenance.  Weak labels never
        overwrite a manual voxel.  RESOLVED_VOID requires explicit user
        confirmation and manual provenance.
        """
        domain_id = int(domain_id)
        prov = PROVENANCE_IDS.get(str(provenance))
        if domain_id not in DOMAIN_IDS:
            raise HydraulicError("Unknown hydraulicdomain: %s" % domain_id)
        if prov is None:
            raise HydraulicError("Unknown labelprovenance: %s" % provenance)
        if domain_id == 1 and (prov != MANUAL_PROVENANCE or not confirm_resolved_void):
            raise HydraulicError(
                "RESOLVED_VOID has to be confirmed by a user visible (manual_confirmed+confirm_resolved_void)")
        arr = np.asarray(mask, dtype=bool)
        z0, z1, y0, y1, x0, x1 = flatten_bbox_zyx(bbox_zyx)
        expected = (z1 - z0, y1 - y0, x1 - x0)
        if arr.shape != expected:
            raise HydraulicError("Selection shape %s does not match bbox %s" % (arr.shape, expected))
        if not arr.any():
            raise HydraulicError("Selection is empty")
        codes = self.ensure_codes()[z0:z1, y0:y1, x0:x1]
        old = np.asarray(codes)
        old_domain, old_prov = _decode(old)
        if prov != MANUAL_PROVENANCE:
            arr = arr & ~(old_prov == MANUAL_PROVENANCE)
            if not arr.any():
                raise HydraulicError("All electoral districts are protected by manual_confirmed labels, not covered")
        if domain_id == 0:
            codes[arr] = 0
        else:
            codes[arr] = np.uint8(_encode(domain_id, prov))
        if hasattr(codes, "flush"):
            codes.flush()
        meta = self._meta(domain_id)
        meta.update({"evidence_type": str(evidence_type or "unknown"),
                     "evidence_source": str(evidence_source or "unspecified"),
                     "spatial_scale": str(spatial_scale or "unresolved"),
                     "notes": str(notes or ""),
                     "label_provenance": provenance_name(prov)})
        target_runs = mask_to_runs(arr)
        record = {
            "assignment_id": "hyd_%s" % datetime.now(timezone.utc).strftime(
                "%Y%m%dT%H%M%S%f"),
            "domain_id": domain_id,
            "domain_name": HYDRAULIC_DOMAINS[domain_id],
            "provenance": provenance_name(prov),
            "voxel_count": int(arr.sum()),
            "bbox_zyx_half_open": [z0, z1, y0, y1, x0, x1],
            "evidence_type": meta["evidence_type"],
            "evidence_source": meta["evidence_source"],
            "spatial_scale": meta["spatial_scale"],
            "source_attenuation_classes": list(source_attenuation_classes or []),
            "source_description": str(source_description or ""),
            "source_roi_ids": sorted({str(v) for v in (source_roi_ids or [])}),
            "selection_kind": str(selection_kind or ""),
            "target_runs_zlib": encode_target_runs(target_runs),
            "notes": str(notes or ""),
            "runs_count": len(target_runs),
            "timestamp": _now(),
        }
        self.assignments.append(record)
        if self.clear_history_index < len(self.clear_history):
            # A new assignment invalidates redo after an earlier undo.
            self.clear_history = self.clear_history[:self.clear_history_index]
        self.save_mapping_metadata()
        return record

    @staticmethod
    def _runs_by_code(codes: np.ndarray, target: np.ndarray) -> Dict[str, List[List[int]]]:
        """Compressed delta of non-zero codes inside ``target``.

        Only hydraulic codes are journaled; raw CT is never copied.  Processing
        is chunked along Z so a full-ROI clear does not require a second
        full-volume boolean/int64 copy.
        """
        out: Dict[str, List[List[int]]] = {}
        for z0 in range(0, int(target.shape[0]), _CLEAR_CHUNK_Z):
            z1 = min(z0 + _CLEAR_CHUNK_Z, int(target.shape[0]))
            sub_codes = np.asarray(codes[z0:z1])
            sub_target = np.asarray(target[z0:z1], dtype=bool)
            if not sub_target.any():
                continue
            values = np.unique(sub_codes[sub_target])
            for value in values:
                if int(value) == 0:
                    continue
                runs = mask_to_runs((sub_codes == value) & sub_target)
                for run in runs:
                    run[0] = int(run[0]) + z0
                out.setdefault(str(int(value)), []).extend(runs)
        return out

    @staticmethod
    def _counts_dict(labels: np.ndarray, mask: np.ndarray) -> Dict[int, int]:
        values = np.asarray(labels, dtype=np.uint8)[np.asarray(mask, dtype=bool)]
        counts = np.bincount(values.reshape(-1), minlength=6)[:6]
        return {int(i): int(v) for i, v in enumerate(counts) if int(v) > 0}

    def preview_clear(self, mask: np.ndarray, bbox_zyx: Sequence[int], *,
                      domain_filter: Optional[int] = None) -> Dict:
        """Count what a clear would affect without changing any byte."""
        z0, z1, y0, y1, x0, x1 = flatten_bbox_zyx(bbox_zyx)
        expected = (z1 - z0, y1 - y0, x1 - x0)
        target = np.asarray(mask, dtype=bool).copy()
        if target.shape != expected:
            raise HydraulicError("Clearing Selection shape %s does not match bbox %s"
                                 % (target.shape, expected))
        labels, provenance = _decode(self.codes_for_bbox(bbox_zyx))
        if domain_filter is not None:
            domain_filter = int(domain_filter)
            if domain_filter not in DOMAIN_IDS or domain_filter == 0:
                raise HydraulicError("Clearing the specified field must be 1.5")
            target &= labels == domain_filter
        target_count = int(target.sum())
        domain_counts = self._counts_dict(labels, target)
        prov_counts = {
            provenance_name(k): int(v)
            for k, v in self._counts_dict(provenance, target).items()
        }
        mapped = int(np.count_nonzero(labels[target]))
        return {
            "target_voxel_count": target_count,
            "cleared_assigned_voxels": mapped,
            "cleared_unassigned_voxels": target_count - mapped,
            "affected_domain_counts": domain_counts,
            "affected_provenance_counts": prov_counts,
            "bbox_zyx_half_open": [z0, z1, y0, y1, x0, x1],
            "domain_filter": domain_filter,
        }

    def clear_mask(self, mask: np.ndarray, bbox_zyx: Sequence[int], *,
                   scope: str = "selection", domain_filter: Optional[int] = None,
                   reason: str = "",
                   source_roi_ids: Optional[Sequence[str]] = None) -> Dict:
        """Clear hydraulic assignments in ``mask`` to 0/UNASSIGNED.

        The operation is explicit and always wins over manual_confirmed labels;
        it never changes rock phases, raw gray, ROI or training annotations.
        A compressed before-image and the exact target are kept in
        ``clear_history`` so undo/redo survives project save/reopen.
        """
        z0, z1, y0, y1, x0, x1 = flatten_bbox_zyx(bbox_zyx)
        expected = (z1 - z0, y1 - y0, x1 - x0)
        target = np.asarray(mask, dtype=bool).copy()
        if target.shape != expected:
            raise HydraulicError("Clearing Selection shape %s does not match bbox %s"
                                 % (target.shape, expected))
        if domain_filter is not None:
            domain_filter = int(domain_filter)
            if domain_filter not in DOMAIN_IDS or domain_filter == 0:
                raise HydraulicError("Clearing the specified field must be 1.5")
        codes = self.ensure_codes()[z0:z1, y0:y1, x0:x1]
        labels, provenance = _decode(codes)
        if domain_filter is not None:
            target &= labels == domain_filter
        if not target.any():
            raise HydraulicError("Clear range is empty: no removable hydropower value")
        stats = self.preview_clear(target, bbox_zyx)
        before_runs = self._runs_by_code(codes, target)
        target_runs = mask_to_runs(target)
        affected = sorted(int(v) for v in np.unique(labels[target]) if int(v) > 0)
        before_meta = {
            str(d): copy.deepcopy(self.domain_meta.get(d, {}))
            for d in affected
        }
        meta_before_all = copy.deepcopy(self.domain_meta)
        history_before = list(self.clear_history)
        index_before = int(self.clear_history_index)
        assignments_before = len(self.assignments)
        try:
            codes[target] = 0
            if hasattr(codes, "flush"):
                codes.flush()
            remaining = _decode(codes)[0]
            after_meta: Dict[str, Dict] = {}
            for d in affected:
                if not np.any(remaining == d):
                    self.domain_meta[d] = {
                        "evidence_type": "not_provided",
                        "evidence_source": "cleared_by_user",
                        "spatial_scale": "not_applicable",
                        "notes": ("The field is currently non-bodyised; history assignment is only audited, and the country is not in a state where it is not."
                                  "This does not represent current valid evidence."),
                        "label_provenance": "unassigned",
                    }
                after_meta[str(d)] = copy.deepcopy(self.domain_meta.get(d, {}))
            edit = {
                "edit_id": "hydclear_%s" % datetime.now(timezone.utc).strftime(
                    "%Y%m%dT%H%M%S%f"),
                "operation": "clear",
                "scope": str(scope),
                "reason": str(reason),
                "source_roi_ids": sorted({str(v) for v in (source_roi_ids or [])}),
                "bbox_zyx_half_open": [z0, z1, y0, y1, x0, x1],
                "target_runs": target_runs,
                "before_runs": before_runs,
                "before_domain_meta": before_meta,
                "after_domain_meta": after_meta,
                **stats,
                "affected_domains": affected,
                "timestamp": _now(),
            }
            self.clear_history = self.clear_history[:self.clear_history_index]
            self.clear_history.append(edit)
            self.clear_history_index = len(self.clear_history)
            self.assignments.append({
                "assignment_id": edit["edit_id"],
                "operation": "clear",
                "scope": edit["scope"],
                "reason": edit["reason"],
                "source_roi_ids": edit["source_roi_ids"],
                "domain_id": domain_filter if domain_filter is not None else -1,
                "domain_name": (HYDRAULIC_DOMAINS[domain_filter]
                                if domain_filter is not None else "ALL_IN_SCOPE"),
                "provenance": "unassigned",
                "voxel_count": int(stats["cleared_assigned_voxels"]),
                "cleared_total_voxels": int(stats["target_voxel_count"]),
                "affected_domain_counts": stats["affected_domain_counts"],
                "bbox_zyx_half_open": edit["bbox_zyx_half_open"],
                "timestamp": edit["timestamp"],
            })
            self.save_mapping_metadata()
            return edit
        except Exception:
            # Fail closed: restore the code bytes and in-memory audit state so
            # a failed save cannot leave a half-cleared project.
            codes[target] = 0
            for code, runs in before_runs.items():
                mask = runs_to_mask(runs, expected)
                codes[mask] = np.uint8(int(code))
            if hasattr(codes, "flush"):
                codes.flush()
            self.domain_meta = meta_before_all
            self.clear_history = history_before
            self.clear_history_index = index_before
            del self.assignments[assignments_before:]
            raise

    def clear_domain_in_roi(self, bbox_zyx: Sequence[int], roi_mask: np.ndarray,
                            domain_id: int, *, reason: str = "",
                            source_roi_ids: Optional[Sequence[str]] = None) -> Dict:
        z0, z1, y0, y1, x0, x1 = flatten_bbox_zyx(bbox_zyx)
        roi = np.asarray(roi_mask, dtype=bool)
        expected = (z1 - z0, y1 - y0, x1 - x0)
        if roi.shape != expected:
            raise HydraulicError("ROI mask does not match bbox shape")
        labels = self.labels_for_bbox(bbox_zyx)
        target = roi & (labels == int(domain_id))
        return self.clear_mask(target, bbox_zyx, scope="roi_domain",
                               domain_filter=int(domain_id), reason=reason,
                               source_roi_ids=source_roi_ids)

    def clear_roi(self, bbox_zyx: Sequence[int], roi_mask: np.ndarray, *,
                  reason: str = "",
                  source_roi_ids: Optional[Sequence[str]] = None) -> Dict:
        z0, z1, y0, y1, x0, x1 = flatten_bbox_zyx(bbox_zyx)
        roi = np.asarray(roi_mask, dtype=bool)
        expected = (z1 - z0, y1 - y0, x1 - x0)
        if roi.shape != expected:
            raise HydraulicError("ROI mask does not match bbox shape")
        return self.clear_mask(roi, bbox_zyx, scope="roi_all", reason=reason,
                               source_roi_ids=source_roi_ids)

    def _apply_clear_record(self, record: Dict, *, undo: bool) -> None:
        z0, z1, y0, y1, x0, x1 = flatten_bbox_zyx(
            record["bbox_zyx_half_open"])
        shape = (z1 - z0, y1 - y0, x1 - x0)
        target = runs_to_mask(record["target_runs"], shape)
        codes = self.ensure_codes()[z0:z1, y0:y1, x0:x1]
        codes[target] = 0
        if undo:
            for code, runs in (record.get("before_runs") or {}).items():
                mask = runs_to_mask(runs, shape)
                codes[mask] = np.uint8(int(code))
        if hasattr(codes, "flush"):
            codes.flush()
        meta_key = "before_domain_meta" if undo else "after_domain_meta"
        for key, meta in (record.get(meta_key) or {}).items():
            d = int(key)
            if meta:
                self.domain_meta[d] = copy.deepcopy(meta)
            else:
                self.domain_meta.pop(d, None)

    def undo_last_clear(self) -> Optional[Dict]:
        if self.clear_history_index <= 0 or not self.clear_history:
            return None
        record = self.clear_history[self.clear_history_index - 1]
        old_index = self.clear_history_index
        self._apply_clear_record(record, undo=True)
        self.clear_history_index -= 1
        try:
            self.save_mapping_metadata()
        except Exception:
            self._apply_clear_record(record, undo=False)
            self.clear_history_index = old_index
            raise
        return record

    def redo_last_clear(self) -> Optional[Dict]:
        if self.clear_history_index >= len(self.clear_history):
            return None
        record = self.clear_history[self.clear_history_index]
        old_index = self.clear_history_index
        self._apply_clear_record(record, undo=False)
        self.clear_history_index += 1
        try:
            self.save_mapping_metadata()
        except Exception:
            self._apply_clear_record(record, undo=True)
            self.clear_history_index = old_index
            raise
        return record

    def set_mapping_context(self, context: Dict) -> None:
        self.mapping_context = dict(context or {})

    def undo_depth(self) -> int:
        return max(0, int(self.clear_history_index))

    def redo_depth(self) -> int:
        return max(0, len(self.clear_history) - int(self.clear_history_index))

    def clear_all(self) -> Dict:
        nz, ny, nx = self.shape_zyx
        return self.clear_roi([0, nz, 0, ny, 0, nx], np.ones(self.shape_zyx,
                                                          dtype=bool),
                              reason="clear_all")

    # -- mapping ---------------------------------------------------------
    def _domain_counts(self, labels: np.ndarray, roi_mask: Optional[np.ndarray] = None
                       ) -> Tuple[np.ndarray, int]:
        values = labels
        if roi_mask is not None:
            values = np.asarray(labels)[np.asarray(roi_mask, dtype=bool)]
        counts = np.bincount(np.asarray(values, dtype=np.uint8).reshape(-1),
                             minlength=6)[:6]
        total = int(np.asarray(roi_mask, dtype=bool).sum()) if roi_mask is not None \
            else int(counts.sum())
        return counts, total

    def _source_classes(self, labels: np.ndarray, rock_labels: np.ndarray,
                        model, domain_id: int) -> List[Dict]:
        if model is None:
            return []
        phase_names = {p.phase_id: p.candidate_name for p in model.phases}
        sel = (np.asarray(labels) == int(domain_id))
        values = np.asarray(rock_labels)[sel]
        values = values[values > 0]
        unique = sorted(set(int(v) for v in np.unique(values)))
        return [{"phase_id": v, "candidate_name": phase_names.get(v, "unknown")}
                for v in unique]

    def mapping_payload(self, bbox_zyx: Sequence[int], roi_mask: np.ndarray,
                        rock_labels: np.ndarray, model=None) -> Dict:
        bbox_flat = flatten_bbox_zyx(bbox_zyx)
        labels = self.labels_for_bbox(bbox_flat)
        provenance = self.provenance_for_bbox(bbox_flat)
        roi = np.asarray(roi_mask, dtype=bool)
        if roi.shape != labels.shape:
            raise HydraulicError("ROI mask does not match hydraulic bbox shape")
        counts, total = self._domain_counts(labels, roi)
        bbox_total = int(np.asarray(labels).size)
        outside_roi = bbox_total - int(total)
        records = []
        for domain_id in DOMAIN_IDS:
            sel = roi & (labels == domain_id)
            prov = provenance[sel]
            prov_names = sorted({provenance_name(int(v)) for v in np.unique(prov)
                                 if int(v) != 0})
            meta = self._meta(domain_id) if domain_id else {
                "evidence_type": "not_applicable",
                "evidence_source": "outside_roi_or_unassigned",
                "spatial_scale": "not_applicable",
                "notes": "ROI or not yet given a hydraulic domain.",
            }
            assignment_sources = []
            if domain_id:
                for rec in self.assignments:
                    if int(rec.get("domain_id", -1)) != int(domain_id):
                        continue
                    if rec.get("operation") == "clear":
                        continue
                    assignment_sources.append({
                        "assignment_id": rec.get("assignment_id"),
                        "evidence_type": rec.get("evidence_type", "unknown"),
                        "evidence_source": rec.get("evidence_source", "unspecified"),
                        "spatial_scale": rec.get("spatial_scale", "unresolved"),
                        "provenance": rec.get("provenance", "unknown"),
                        "timestamp": rec.get("timestamp"),
                    })
            distinct_evidence = sorted({
                (src["evidence_type"], src["evidence_source"], src["spatial_scale"])
                for src in assignment_sources
            })
            if domain_id == 0:
                status = "outside_or_unassigned"
            elif counts[domain_id] == 0:
                status = "not_provided"
            elif domain_id in (2, 3) and (
                    meta.get("evidence_type") in ("unknown", "", None)
                    or meta.get("spatial_scale") in ("unresolved", "", None)):
                status = "requires_review"
            else:
                status = "assigned"
            evidence_type = meta.get("evidence_type", "unknown")
            evidence_source = meta.get("evidence_source", "unspecified")
            spatial_scale = meta.get("spatial_scale", "unresolved")
            mixed = bool(len(distinct_evidence) > 1 and counts[domain_id] > 0)
            if mixed:
                evidence_type = "mixed"
                evidence_source = "mixed (see assignment_sources)"
                spatial_scale = "mixed"
            records.append({
                "hydraulic_domain_id": int(domain_id),
                "domain_name": HYDRAULIC_DOMAINS[domain_id],
                "source_attenuation_classes": self._source_classes(
                    labels, rock_labels, model, domain_id),
                "voxel_count": int(counts[domain_id]),
                "volume_fraction": (float(counts[domain_id] / total) if total else 0.0),
                "mapping_status": status,
                "evidence_type": evidence_type,
                "evidence_source": evidence_source,
                "spatial_scale": spatial_scale,
                "label_provenance": ",".join(prov_names) if prov_names else "unassigned",
                "notes": meta.get("notes", ""),
                "assignment_sources": assignment_sources,
                "evidence_is_mixed": mixed,
                "outside_roi_voxels": outside_roi if domain_id == 0 else 0,
                "unassigned_in_roi_voxels": int(counts[0]) if domain_id == 0 else 0,
            })
        return {
            "schema_version": "ctpro.hydraulic_mapping/1",
            "created_at": _now(),
            "shape_zyx": list(self.shape_zyx),
            "bbox_zyx_half_open": list(bbox_flat),
            "roi_voxel_count": int(total),
            "bbox_voxel_count": bbox_total,
            "outside_roi_voxels": outside_roi,
            "unassigned_in_roi_voxels": int(counts[0]),
            "clear_history_index": int(self.clear_history_index),
            "undo_depth": int(self.undo_depth()),
            "redo_depth": int(self.redo_depth()),
            "mapping_context": dict(self.mapping_context),
            "domains": records,
            "assignments": list(self.assignments),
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

    def save_mapping_metadata(self) -> None:
        if not self.mapping_path:
            return
        os.makedirs(os.path.dirname(self.mapping_path), exist_ok=True)
        payload = {
            "schema_version": "ctpro.hydraulic_mapping/1",
            "updated_at": _now(),
            "shape_zyx": list(self.shape_zyx),
            "domains": {str(k): self._meta(k) for k in DOMAIN_IDS if k in self.domain_meta},
            "assignments": list(self.assignments),
            "clear_history": list(self.clear_history),
            "clear_history_index": int(self.clear_history_index),
            "mapping_context": dict(self.mapping_context),
            "note": ("Body-level hydraulic_domain_labels generated during export; evidence is saved here, operation history is saved"
                     "and the avoidable removal difference; clear_history Medium undone Records are only used for redaction/audit."),
        }
        tmp = self.mapping_path + ".tmp"
        with open(tmp, "w", encoding="utf-8", newline="\n") as handle:
            json.dump(payload, handle, ensure_ascii=False, indent=2)
            handle.write("\n")
        os.replace(tmp, self.mapping_path)

    def save(self) -> None:
        if self._codes is not None:
            if hasattr(self._codes, "flush"):
                self._codes.flush()
            if self.codes_path and not os.path.isfile(self.codes_path):
                # in-memory test stores still get a file on explicit save
                np.asarray(self._codes).astype(np.uint8).tofile(self.codes_path)
        self.save_mapping_metadata()

    def _load_mapping(self) -> None:
        try:
            with open(self.mapping_path, "r", encoding="utf-8-sig") as handle:
                payload = json.load(handle)
        except Exception:  # noqa: BLE001
            return
        for key, value in (payload.get("domains") or {}).items():
            try:
                self.domain_meta[int(key)] = dict(value)
            except (TypeError, ValueError):
                continue
        self.assignments = list(payload.get("assignments") or [])
        self.clear_history = list(payload.get("clear_history") or [])
        self.mapping_context = dict(payload.get("mapping_context") or {})
        try:
            idx = int(payload.get("clear_history_index", len(self.clear_history)))
        except (TypeError, ValueError):
            idx = len(self.clear_history)
        self.clear_history_index = max(0, min(idx, len(self.clear_history)))


def empty_hydraulic_map(shape_zyx: Sequence[int], codes_path: Optional[str] = None,
                        mapping_path: Optional[str] = None) -> HydraulicDomainMap:
    return HydraulicDomainMap(tuple(int(v) for v in shape_zyx),
                              codes_path=codes_path, mapping_path=mapping_path)
