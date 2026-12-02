"""Rock-phase (attenuation class / mineral candidate) and flow-model label layers.

The two layers are deliberately independent:
  * ``rock_phase_labels``  - one byte per voxel, phase ids 1..N, 0 = outside ROI;
  * ``flow_model_labels``  - one byte per voxel carrying the flow ids 10/20/30/40/50.
Changing rock phases never mutates an existing flow-label array and vice versa.
"""
from __future__ import annotations

import uuid
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from typing import Dict, Iterable, List, Optional, Sequence

import numpy as np

FLOW_LABELS: Dict[int, str] = {
    10: "RESOLVED_VOID",
    20: "HIGH_K_POROUS",
    30: "LOW_K_POROUS",
    40: "IMPERMEABLE_SOLID",
    50: "UNCERTAIN",
}
FLOW_NAME_TO_ID = {v: k for k, v in FLOW_LABELS.items()}
FLOW_IDS = tuple(sorted(FLOW_LABELS))

PHASE_COLORS = ["#5dade2", "#f5b041", "#58d68d", "#af7ac5", "#ec7063",
                "#48c9b0", "#f4d03f", "#aab7b8", "#e59866", "#7d3c98"]
CONFIDENCE_LEVELS = ("high", "medium", "low")
VALIDATION_STATUS = ("unvalidated_no_sem", "sem_eds_supported", "user_confirmed", "rejected")
ALGORITHMS = ("manual", "multi_otsu", "gmm", "watershed", "random_forest", "imported")

DISPLAY_NAME_RULE = ("Use attenuation-class or mineral-candidate names until "
                     "SEM/EDS evidence supports a mineral identity.")


class LabelError(RuntimeError):
    pass


def _new_id(prefix: str) -> str:
    return "%s_%s" % (prefix, uuid.uuid4().hex[:8])


@dataclass
class RockPhase:
    phase_id: int
    candidate_name: str
    gray_min: float
    gray_max: float
    color: str = "#5dade2"
    algorithm: str = "manual"
    confidence: str = "low"
    validation_status: str = "unvalidated_no_sem"
    evidence_refs: List[str] = field(default_factory=list)
    volume_fraction: float = 0.0
    voxel_count: int = 0
    notes: str = ""
    # Native spatial classes are represented by one or more FRReact project ROI
    # ids.  Their labels are applied as an overlay after gray-based classes;
    # they are never silently converted into global gray thresholds.
    spatial_roi_ids: List[str] = field(default_factory=list)
    spatial_only: bool = False

    def validate(self) -> None:
        if self.phase_id < 1 or self.phase_id > 255:
            raise LabelError("phase_id must be in the range 1–255, got %s" % self.phase_id)
        if not self.candidate_name.strip():
            raise LabelError("Enter a rock phase name.")
        if self.spatial_only:
            if not self.spatial_roi_ids:
                raise LabelError("Space class %s must quote at least one ROI"
                                 % self.candidate_name)
        elif not float(self.gray_max) > float(self.gray_min):
            raise LabelError("Unlawful Greyscale Area of Rock-Photo %s: [%s, %s]"
                             % (self.phase_id, self.gray_min, self.gray_max))
        if self.confidence not in CONFIDENCE_LEVELS:
            raise LabelError("confidence must be %s" % (CONFIDENCE_LEVELS,))
        if self.validation_status not in VALIDATION_STATUS:
            raise LabelError("validation_status must be %s" % (VALIDATION_STATUS,))
        if self.algorithm not in ALGORITHMS:
            raise LabelError("algorithm must be %s" % (ALGORITHMS,))
        lowered = self.candidate_name.lower()
        if self.validation_status != "sem_eds_supported" and any(
                token in lowered for token in ("\u77f3\u82f1", "quartz", "\u65b9\u89e3\u77f3", "calcite", "\u957f\u77f3", "feldspar")):
            raise LabelError("No specific mineral name may be used without SEM/EDS support: %s" % self.candidate_name)

    def to_dict(self) -> Dict:
        return asdict(self)

    @classmethod
    def from_dict(cls, d: Dict) -> "RockPhase":
        d = dict(d)
        d.setdefault("voxel_count", 0)
        d.setdefault("spatial_roi_ids", [])
        d.setdefault("spatial_only", False)
        return cls(**d)


@dataclass
class RockModel:
    phases: List[RockPhase] = field(default_factory=list)
    boundary_algorithm: str = "multi_otsu"
    source_histogram: Optional[Dict] = None
    phase_to_flow: Dict[int, int] = field(default_factory=dict)
    created_at: str = field(default_factory=lambda: datetime.now(timezone.utc).isoformat())

    # -- phase management ------------------------------------------------
    def sorted_phases(self) -> List[RockPhase]:
        return sorted(self.phases, key=lambda p: p.phase_id)

    def next_phase_id(self) -> int:
        used = {p.phase_id for p in self.phases}
        for i in range(1, 256):
            if i not in used:
                return i
        raise LabelError("The number of rock-phases has reached the limit of 255.")

    def validate(self) -> None:
        if not self.phases:
            raise LabelError("At least one of those rocks.")
        ids = [p.phase_id for p in self.phases]
        if len(set(ids)) != len(ids):
            raise LabelError("phase_id Repeat: %s" % ids)
        for p in self.phases:
            p.validate()
        ordered = sorted((p for p in self.phases if not p.spatial_only),
                         key=lambda p: (p.gray_min, p.gray_max))
        for a, b in zip(ordered, ordered[1:]):
            if b.gray_min < a.gray_max:
                raise LabelError("Duplication between the ashscale of rock: %s [%s, %s] and %s [%s, %s]" % (
                    a.candidate_name, a.gray_min, a.gray_max,
                    b.candidate_name, b.gray_min, b.gray_max))
            if b.gray_min > a.gray_max:
                raise LabelError("There is a gap between the rock-phase greyscale: %s End %.6f < %s Start %.6f"
                                 % (a.candidate_name, a.gray_max,
                                    b.candidate_name, b.gray_min))
        seen_rois = set()
        for p in self.phases:
            for roi_id in p.spatial_roi_ids:
                if roi_id in seen_rois:
                    raise LabelError("Space ROI is repeated by multiple categories: %s" % roi_id)
                seen_rois.add(roi_id)
        for pid in self.phase_to_flow:
            if pid not in ids:
                raise LabelError("phase_to_flow points to non-existent phase_id=%s" % pid)
        for pid, flow in self.phase_to_flow.items():
            if flow not in FLOW_LABELS:
                raise LabelError("Illegal flow label %s (phase %s)" % (flow, pid))

    def default_flow_for(self, phase: RockPhase) -> int:
        if phase.phase_id in self.phase_to_flow:
            return self.phase_to_flow[phase.phase_id]
        return 50  # UNCERTAIN is the safe default until the user decides

    def set_flow(self, phase_id: int, flow_id: int) -> None:
        if flow_id not in FLOW_LABELS:
            raise LabelError("Illegal flow label: %s" % flow_id)
        if phase_id not in {p.phase_id for p in self.phases}:
            raise LabelError("phase_id: %s" % phase_id)
        self.phase_to_flow[phase_id] = int(flow_id)

    def add_phase(self, name: str, gray_min: float, gray_max: float,
                  color: Optional[str] = None, algorithm: str = "manual",
                  confidence: str = "low", *, spatial_roi_ids: Optional[List[str]] = None,
                  spatial_only: bool = False) -> RockPhase:
        phase = RockPhase(
            phase_id=self.next_phase_id(), candidate_name=name,
            gray_min=float(gray_min), gray_max=float(gray_max),
            color=color or PHASE_COLORS[len(self.phases) % len(PHASE_COLORS)],
            algorithm=algorithm, confidence=confidence,
            spatial_roi_ids=list(spatial_roi_ids or []),
            spatial_only=bool(spatial_only))
        self.phases.append(phase)
        return phase

    def remove_phase(self, phase_id: int) -> None:
        before = len(self.phases)
        self.phases = [p for p in self.phases if p.phase_id != phase_id]
        self.phase_to_flow.pop(phase_id, None)
        if len(self.phases) == before:
            raise LabelError("No geometry found %s" % phase_id)

    def merge_phases(self, keep_id: int, merge_id: int) -> RockPhase:
        keep = next((p for p in self.phases if p.phase_id == keep_id), None)
        other = next((p for p in self.phases if p.phase_id == merge_id), None)
        if keep is None or other is None:
            raise LabelError("Merge target does not exist")
        keep.gray_min = min(keep.gray_min, other.gray_min)
        keep.gray_max = max(keep.gray_max, other.gray_max)
        keep.volume_fraction += other.volume_fraction
        keep.spatial_roi_ids = list(dict.fromkeys(
            list(keep.spatial_roi_ids) + list(other.spatial_roi_ids)))
        keep.spatial_only = bool(keep.spatial_only or other.spatial_only)
        self.phases = [p for p in self.phases if p.phase_id != merge_id]
        self.phase_to_flow.pop(merge_id, None)
        return keep

    def split_phase(self, phase_id: int, at_gray: float) -> tuple:
        phase = next((p for p in self.phases if p.phase_id == phase_id), None)
        if phase is None:
            raise LabelError("No geometry found %s" % phase_id)
        if not (phase.gray_min < at_gray < phase.gray_max):
            raise LabelError("The split point must be within the rock’s grey zone.")
        new = RockPhase(
            phase_id=self.next_phase_id(),
            candidate_name=phase.candidate_name + "_b",
            gray_min=float(at_gray), gray_max=phase.gray_max,
            color=PHASE_COLORS[len(self.phases) % len(PHASE_COLORS)],
            algorithm=phase.algorithm, confidence=phase.confidence,
            validation_status=phase.validation_status,
            evidence_refs=list(phase.evidence_refs))
        phase.gray_max = float(at_gray)
        self.phases.append(new)
        if phase_id in self.phase_to_flow:
            self.phase_to_flow[new.phase_id] = self.phase_to_flow[phase_id]
        return phase, new

    # -- serialisation ---------------------------------------------------
    def to_dict(self) -> Dict:
        return {
            "phases": [p.to_dict() for p in self.phases],
            "boundary_algorithm": self.boundary_algorithm,
            "source_histogram": self.source_histogram,
            "phase_to_flow": {str(k): int(v) for k, v in self.phase_to_flow.items()},
            "created_at": self.created_at,
            "display_name_rule": DISPLAY_NAME_RULE,
        }

    @classmethod
    def from_dict(cls, d: Dict) -> "RockModel":
        model = cls(
            phases=[RockPhase.from_dict(p) for p in d.get("phases", [])],
            boundary_algorithm=d.get("boundary_algorithm", "multi_otsu"),
            source_histogram=d.get("source_histogram"),
            phase_to_flow={int(k): int(v) for k, v in d.get("phase_to_flow", {}).items()},
            created_at=d.get("created_at", datetime.now(timezone.utc).isoformat()))
        return model

    def volume_fractions(self, hist_counts: np.ndarray, hist_edges: np.ndarray) -> Dict[int, float]:
        centers = 0.5 * (hist_edges[:-1] + hist_edges[1:])
        total = float(np.asarray(hist_counts, dtype=float).sum())
        out = {}
        if total <= 0:
            return {p.phase_id: 0.0 for p in self.phases}
        for p in self.phases:
            sel = (centers >= p.gray_min) & (centers < p.gray_max)
            out[p.phase_id] = float(np.asarray(hist_counts, dtype=float)[sel].sum() / total)
        return out


def build_rock_labels(gray_block: np.ndarray, roi_mask: np.ndarray,
                      model: RockModel,
                      spatial_masks: Optional[Dict[int, np.ndarray]] = None
                      ) -> np.ndarray:
    """uint8 rock-phase labels for a block; 0 = outside ROI, 1..N = phase ids.

    ``spatial_masks`` are overlays produced by native ROI read-back.  They are
    applied after contiguous gray classes and only inside ``roi_mask``.  This
    keeps arbitrary native 3D ROIs as spatial classes without pretending they
    are global gray thresholds.
    """
    model.validate()
    gray = np.asarray(gray_block)
    roi = np.asarray(roi_mask, dtype=bool)
    if gray.shape != roi.shape:
        raise LabelError("The grey mass does not match the shape of the ROI mask: %s vs %s" % (gray.shape, roi.shape))
    labels = np.zeros(gray.shape, dtype=np.uint8)
    for phase in model.sorted_phases():
        if phase.spatial_only:
            continue
        sel = roi & (gray >= phase.gray_min) & (gray < phase.gray_max)
        labels[sel] = np.uint8(phase.phase_id)
    for phase_id, mask in (spatial_masks or {}).items():
        if phase_id not in {p.phase_id for p in model.phases}:
            raise LabelError("Space mask points to non-existent phase_id = %s" % phase_id)
        m = np.asarray(mask, dtype=bool)
        if m.shape != labels.shape:
            raise LabelError("Space Category Mask shape = %s does not match label %s"
                             % (m.shape, labels.shape))
        labels[m & roi] = np.uint8(phase_id)
    return labels


def build_flow_labels(rock_labels: np.ndarray, model: RockModel) -> np.ndarray:
    """uint8 flow labels from rock labels; 0 stays 0 (outside ROI)."""
    lut = np.zeros(256, dtype=np.uint8)
    for phase in model.phases:
        lut[phase.phase_id] = np.uint8(model.default_flow_for(phase))
    out = lut[rock_labels]
    out[rock_labels == 0] = 0
    return out


def label_counts(labels: np.ndarray) -> Dict[int, int]:
    if labels.size == 0:
        return {}
    counts = np.bincount(labels.reshape(-1), minlength=256)
    return {int(i): int(c) for i, c in enumerate(counts) if c}


def flow_label_table() -> List[Dict]:
    return [{"id": k, "name": v} for k, v in sorted(FLOW_LABELS.items())]
