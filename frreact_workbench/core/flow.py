"""Flow-model assignment: selectors, five flow models, porosity / permeability maps.

Hard rules (see 01_SCIENTIFIC_AND_SOFTWARE_SPEC.md and 04_DATA_SCHEMA_AND_ACCEPTANCE.md):
  * RESOLVED_VOID is solved by explicit geometry - no manual local K;
  * IMPERMEABLE_SOLID is the only zero-permeability class;
  * HIGH_K_POROUS / LOW_K_POROUS require phi in (0,1) and K > 0 with recorded evidence;
  * UNCERTAIN keeps explicit scenarios and is never silently folded into another class;
  * anisotropic tensors are refused by an isotropic solver instead of being averaged.
"""
from __future__ import annotations

import hashlib
import uuid
from dataclasses import asdict, dataclass, field
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

from . import connectivity as conn
from .labels import FLOW_LABELS, FLOW_NAME_TO_ID, VALIDATION_STATUS, RockModel

EVIDENCE_LEVELS = ("measured", "inferred", "assumed", "unknown")
CONFIDENCE_LEVELS = ("high", "medium", "low")
FLOW_MODELS = ("RESOLVED_VOID", "HIGH_K_POROUS", "LOW_K_POROUS",
               "IMPERMEABLE_SOLID", "UNCERTAIN")
SELECTOR_KEYS = {"roi_ids", "rock_phase_ids", "gray_range", "spatial_mask",
                 "porosity_range", "connectivity", "throat_range"}
POROUS_MODELS = ("HIGH_K_POROUS", "LOW_K_POROUS")
# Record who makes the decision: algorithm default, manual, import, visible command line switches
ASSIGNMENT_SOURCES = ("algorithm_default", "manual", "imported", "explicit_cli_flag")
# pore evidence: 0 non-pore; 1 algorithm candidate (uncertified); 2 manual confirmation; 3 SEM/EDS support
PORE_EVIDENCE_CODES = {0: "not_pore", 1: "algorithm_candidate_unvalidated",
                       2: "user_confirmed", 3: "sem_eds_supported"}
VALIDATION_TO_PORE_EVIDENCE = {"unvalidated_no_sem": 1, "user_confirmed": 2,
                               "sem_eds_supported": 3, "rejected": 0}


class FlowAssignmentError(RuntimeError):
    pass


def _new_id(prefix: str) -> str:
    return "%s_%s" % (prefix, uuid.uuid4().hex[:8])


@dataclass
class Permeability:
    tensor_m2: List[List[float]]
    evidence: str = "assumed"
    range_min_m2: Optional[float] = None
    range_max_m2: Optional[float] = None
    notes: str = ""

    def validate(self) -> None:
        t = np.asarray(self.tensor_m2, dtype=float)
        if t.shape != (3, 3):
            raise FlowAssignmentError("permeability tensor must be 3x3")
        if not np.isfinite(t).all():
            raise FlowAssignmentError("permeability tensor contains non-limited values")
        if np.any(np.diag(t) <= 0):
            raise FlowAssignmentError("permeability diagonal must > 0 (m2)")
        if not np.allclose(t, t.T, rtol=1e-9, atol=0.0):
            raise FlowAssignmentError("permeability tensor must be stated")
        if self.evidence not in EVIDENCE_LEVELS:
            raise FlowAssignmentError("permeability evidence It must be. %s" % (EVIDENCE_LEVELS,))
        if self.range_min_m2 is not None and self.range_max_m2 is not None:
            if not self.range_max_m2 > self.range_min_m2:
                raise FlowAssignmentError("permeability range shall max > min")

    @property
    def is_isotropic(self) -> bool:
        t = np.asarray(self.tensor_m2, dtype=float)
        diag = np.diag(t)
        off = t - np.diag(diag)
        return bool(np.allclose(diag, diag[0], rtol=1e-9, atol=0.0)
                    and np.allclose(off, 0.0, rtol=0.0, atol=0.0))

    def scalar_isotropic_m2(self) -> float:
        if not self.is_isotropic:
            raise FlowAssignmentError("K does not allow silent averages for all opposites")
        return float(self.tensor_m2[0][0])


@dataclass
class FlowRegion:
    region_id: str
    name: str
    selector: Dict
    flow_model: str
    effective_porosity: Optional[float] = None
    permeability: Optional[Permeability] = None
    confidence: str = "low"
    scenario: Optional[str] = None
    notes: str = ""
    created_at: str = ""
    priority: int = 0
    assignment_source: str = "manual"
    validation_status: str = "unvalidated_no_sem"

    def validate(self, solver_isotropic_only: bool = True,
                 allow_anisotropic_average: bool = False) -> None:
        if self.flow_model not in FLOW_MODELS:
            raise FlowAssignmentError("Unknown flowmodel: %s" % self.flow_model)
        if self.confidence not in CONFIDENCE_LEVELS:
            raise FlowAssignmentError("confidence must be %s" % (CONFIDENCE_LEVELS,))
        if self.assignment_source not in ASSIGNMENT_SOURCES:
            raise FlowAssignmentError("assignment_source must be %s" % (ASSIGNMENT_SOURCES,))
        if self.validation_status not in VALIDATION_STATUS:
            raise FlowAssignmentError("validation_status must be %s" % (VALIDATION_STATUS,))
        if not isinstance(self.priority, int):
            raise FlowAssignmentError("priority must be integer")
        sel = self.selector or {}
        unknown = set(sel) - SELECTOR_KEYS
        if unknown:
            raise FlowAssignmentError("Unrealized selector field: %s" % sorted(unknown))
        if not any(sel.get(k) not in (None, [], {}, "") for k in SELECTOR_KEYS):
            raise FlowAssignmentError("region %s does not have any filter conditions" % self.region_id)
        if self.flow_model == "RESOLVED_VOID":
            if self.assignment_source == "algorithm_default":
                raise FlowAssignmentError(
                    "Prohibits the algorithm from by default recognizing a category as RESOLVED_VOID;"
                    "This must be specified by a manual (manual) or a visible switch (explicit_cli_flag).")
            if self.validation_status == "rejected":
                raise FlowAssignmentError("validation_status = rejected area cannot be RESOLVED_VOID")
            if self.permeability is not None:
                raise FlowAssignmentError("RESOLVED_VOID does not allow manually specified local K (suggested by geometry)")
            if self.effective_porosity not in (None, 1.0):
                raise FlowAssignmentError("RESOLVED_VOID It’s... effective_porosity ♪ And only for ♪ None or 1.0")
        elif self.flow_model == "IMPERMEABLE_SOLID":
            if self.effective_porosity not in (None, 0.0):
                raise FlowAssignmentError("IMPERMEABLE_SOLID porosity can only be 0")
        elif self.flow_model in POROUS_MODELS:
            if self.effective_porosity is None or not (0.0 < float(self.effective_porosity) < 1.0):
                raise FlowAssignmentError("%s requires 0 < effective_porosity < 1" % self.flow_model)
            if self.permeability is None:
                raise FlowAssignmentError("%s requires permeability" % self.flow_model)
            self.permeability.validate()
            if solver_isotropic_only and not self.permeability.is_isotropic:
                if not allow_anisotropic_average:
                    raise FlowAssignmentError(
                        "The current solver supports only K; %s needs to solve the different genders."
                        "No silent average is allowed. Please allow visible permission or change to a solver that has all the support of the opposite sex." % self.region_id)
        elif self.flow_model == "UNCERTAIN":
            if not self.scenario:
                raise FlowAssignmentError("UNCERTAIN must record scenario")
            if self.permeability is not None:
                self.permeability.validate()

    def to_dict(self) -> Dict:
        d = asdict(self)
        if self.permeability is not None:
            d["permeability"] = asdict(self.permeability)
        return d

    @classmethod
    def from_dict(cls, d: Dict) -> "FlowRegion":
        d = dict(d)
        perm = d.get("permeability")
        if isinstance(perm, dict):
            d["permeability"] = Permeability(
                tensor_m2=[list(map(float, row)) for row in perm["tensor_m2"]],
                evidence=perm.get("evidence", "assumed"),
                range_min_m2=perm.get("range_min_m2"),
                range_max_m2=perm.get("range_max_m2"),
                notes=perm.get("notes", ""))
        d.setdefault("created_at", "")
        return cls(**{k: v for k, v in d.items()
                      if k in cls.__dataclass_fields__})


@dataclass
class AssignmentContext:
    gray: np.ndarray
    roi_mask: np.ndarray
    rock_labels: np.ndarray
    flow_labels: np.ndarray
    spacing_m_xyz: Tuple[float, float, float]
    model: RockModel
    _component_ids: Optional[np.ndarray] = None
    _thickness: Optional[np.ndarray] = None

    @property
    def shape(self):
        return self.gray.shape

    def void_mask(self) -> np.ndarray:
        return self.flow_labels == FLOW_NAME_TO_ID["RESOLVED_VOID"]

    def component_ids(self) -> np.ndarray:
        if self._component_ids is None:
            labels, _ = conn.label_components(self.void_mask(), 6)
            self._component_ids = labels
        return self._component_ids

    def thickness(self) -> np.ndarray:
        if self._thickness is None:
            self._thickness = conn.local_thickness(self.void_mask(), self.spacing_m_xyz)
        return self._thickness


@dataclass(frozen=True)
class MetricSnapshot:
    """Immutable metrics computed once before any assignment.

    Every selector is evaluated against this snapshot, never against partially
    written maps, which makes the final maps independent of region order.
    """
    shape_zyx: Tuple[int, int, int]
    gray: np.ndarray
    rock_labels: np.ndarray
    roi_mask: np.ndarray
    base_flow_labels: np.ndarray
    initial_porosity: np.ndarray
    component_ids: np.ndarray
    largest_component_id: int
    thickness: np.ndarray
    spacing_m_xyz: Tuple[float, float, float]
    fingerprint: str

    def to_dict(self) -> Dict:
        return {
            "shape_zyx": list(self.shape_zyx),
            "spacing_m_xyz": list(self.spacing_m_xyz),
            "fingerprint": self.fingerprint,
            "largest_component_id": self.largest_component_id,
            "initial_porosity_rule": ("RESOLVED_VOID = 1.0; IMPERMEABLE_SOLID = 0.0; the rest = NaN;"
                                      "The value is the same."),
            "arrays_readonly": True,
        }


def build_metric_snapshot(ctx: "AssignmentContext") -> MetricSnapshot:
    """Compute and freeze gray / labels / porosity / connectivity / thickness metrics."""
    gray = np.ascontiguousarray(ctx.gray)
    rock = np.ascontiguousarray(ctx.rock_labels)
    roi = np.ascontiguousarray(ctx.roi_mask)
    base = np.ascontiguousarray(ctx.flow_labels)
    void_id = FLOW_NAME_TO_ID["RESOLVED_VOID"]
    solid_id = FLOW_NAME_TO_ID["IMPERMEABLE_SOLID"]
    void = base == void_id
    solid = base == solid_id
    phi0 = np.full(base.shape, np.nan, dtype=np.float32)
    phi0[void] = 1.0
    phi0[solid] = 0.0
    labels, count = conn.label_components(void, 6)
    largest_id = 0
    if count:
        sizes = np.bincount(labels.reshape(-1))
        sizes[0] = 0
        largest_id = int(sizes.argmax()) if sizes.size > 1 else 0
    thickness = conn.local_thickness(void, ctx.spacing_m_xyz)
    for arr in (gray, rock, roi, base, phi0, labels, thickness):
        arr.setflags(write=False)
    digest = hashlib.blake2b(digest_size=16)
    digest.update(repr((base.shape, str(gray.dtype), str(rock.dtype))).encode("ascii"))
    for arr in (gray, rock, roi, base, phi0, labels, thickness):
        digest.update(np.ascontiguousarray(arr).tobytes())
    return MetricSnapshot(
        shape_zyx=tuple(int(v) for v in base.shape),
        gray=gray, rock_labels=rock, roi_mask=roi, base_flow_labels=base,
        initial_porosity=phi0, component_ids=labels,
        largest_component_id=largest_id, thickness=thickness,
        spacing_m_xyz=tuple(float(v) for v in ctx.spacing_m_xyz),
        fingerprint=digest.hexdigest())


class FlowAssignment:
    def __init__(self, regions: Optional[List[FlowRegion]] = None,
                 solver_isotropic_only: bool = True):
        self.regions: List[FlowRegion] = regions or []
        self.solver_isotropic_only = bool(solver_isotropic_only)

    # -- editing ---------------------------------------------------------
    def add_region(self, region: FlowRegion) -> FlowRegion:
        if not region.region_id:
            region.region_id = _new_id("region")
        if not region.created_at:
            from datetime import datetime, timezone
            region.created_at = datetime.now(timezone.utc).isoformat()
        region.validate(self.solver_isotropic_only)
        self.regions.append(region)
        return region

    def remove_region(self, region_id: str) -> None:
        before = len(self.regions)
        self.regions = [r for r in self.regions if r.region_id != region_id]
        if len(self.regions) == before:
            raise FlowAssignmentError("region%s not found" % region_id)

    def validate(self, allow_anisotropic_average: bool = False) -> None:
        for r in self.regions:
            r.validate(self.solver_isotropic_only, allow_anisotropic_average)

    # -- selector evaluation ---------------------------------------------
    def _selector_mask(self, region: FlowRegion, snap: MetricSnapshot,
                       roi_union: Dict[str, np.ndarray]) -> np.ndarray:
        sel = region.selector
        mask = np.ones(snap.shape_zyx, dtype=bool)
        applied = False
        if sel.get("include_all"):
            applied = True
        roi_ids = sel.get("roi_ids") or []
        if roi_ids:
            sub = np.zeros(snap.shape_zyx, dtype=bool)
            for rid in roi_ids:
                if rid not in roi_union:
                    raise FlowAssignmentError("selector Quote Unknown ROI: %s" % rid)
                sub |= roi_union[rid]
            mask &= sub
            applied = True
        phase_ids = sel.get("rock_phase_ids") or []
        if phase_ids:
            mask &= np.isin(snap.rock_labels, np.asarray(phase_ids, dtype=np.uint8))
            applied = True
        gray_range = sel.get("gray_range")
        if gray_range:
            lo, hi = (float(v) for v in gray_range)
            mask &= (snap.gray >= lo) & (snap.gray < hi)
            applied = True
        if sel.get("spatial_mask"):
            import os
            path = sel["spatial_mask"]
            if not os.path.isfile(path):
                raise FlowAssignmentError("spatial_mask file does not exist: %s" % path)
            arr = np.load(path, mmap_mode="r")
            if tuple(arr.shape) != tuple(snap.shape_zyx):
                raise FlowAssignmentError("spatial_mask shape does not match: %s vs %s"
                                          % (arr.shape, snap.shape_zyx))
            mask &= np.asarray(arr, dtype=bool)
            applied = True
        porosity_range = sel.get("porosity_range")
        if porosity_range:
            lo = float(porosity_range.get("min", 0.0))
            hi = float(porosity_range.get("max", 1.0))
            current = snap.initial_porosity
            with np.errstate(invalid="ignore"):
                selected = (current >= lo) & (current <= hi)
            mask &= selected
            applied = True
        conn_sel = sel.get("connectivity")
        if conn_sel:
            labels = snap.component_ids
            if conn_sel.get("largest_only"):
                mask &= (labels == snap.largest_component_id) if snap.largest_component_id else mask
            min_vox = conn_sel.get("min_component_voxels")
            if min_vox:
                sizes = np.bincount(labels.reshape(-1))
                keep = np.zeros(sizes.size, dtype=bool)
                keep[1:] = sizes[1:] >= int(min_vox)
                mask &= keep[labels]
            applied = True
        throat = sel.get("throat_range")
        if throat:
            thickness = snap.thickness
            lo = float(throat.get("min_m", 0.0))
            hi = float(throat.get("max_m", np.inf))
            mask &= (thickness >= lo) & (thickness <= hi)
            applied = True
        if not applied:
            raise FlowAssignmentError("region %s It’s... selector No condition matched" % region.region_id)
        return mask & snap.roi_mask

    # -- application -----------------------------------------------------
    def apply(self, ctx: AssignmentContext,
              roi_union: Optional[Dict[str, np.ndarray]] = None,
              allow_anisotropic_average: bool = False,
              snapshot: Optional[MetricSnapshot] = None) -> Dict:
        """Order-independent assignment.

        All selectors read the immutable :class:`MetricSnapshot`; overlapping
        regions are resolved by ``(priority, region_id)`` so that permuting the
        region list yields byte-identical flow/porosity/permeability maps.
        """
        self.validate(allow_anisotropic_average)
        roi_union = roi_union or {}
        snap = snapshot if snapshot is not None else build_metric_snapshot(ctx)
        if tuple(snap.shape_zyx) != tuple(ctx.shape):
            raise FlowAssignmentError("snapshot shape %s does not match context %s"
                                      % (snap.shape_zyx, ctx.shape))
        shape = snap.shape_zyx
        order = sorted(range(len(self.regions)),
                       key=lambda i: (self.regions[i].priority, self.regions[i].region_id))
        masks: Dict[int, np.ndarray] = {}
        overlap_count = np.zeros(shape, dtype=np.uint8)
        for idx in order:
            m = self._selector_mask(self.regions[idx], snap, roi_union)
            m.setflags(write=False)
            masks[idx] = m
            overlap_count += m.astype(np.uint8)
        winner = np.full(shape, -1, dtype=np.int32)
        for idx in order:
            winner[masks[idx]] = np.int32(idx)
        porosity = np.full(shape, np.nan, dtype=np.float32)
        kxx = np.full(shape, np.nan, dtype=np.float32)
        kyy = np.full(shape, np.nan, dtype=np.float32)
        kzz = np.full(shape, np.nan, dtype=np.float32)
        evidence_code = np.zeros(shape, dtype=np.uint8)  # 0 unknown 1 assumed 2 inferred 3 measured
        pore_evidence = np.zeros(shape, dtype=np.uint8)  # 0 not pore 1 candidate 2 confirmed 3 sem
        code = {"unknown": 0, "assumed": 1, "inferred": 2, "measured": 3}
        flow = np.array(snap.base_flow_labels, copy=True)
        diagnostics: List[Dict] = [None] * len(self.regions)
        for idx in order:
            region = self.regions[idx]
            sel = masks[idx] & (winner == idx)
            n = int(np.count_nonzero(sel))
            diag = {"region_id": region.region_id, "flow_model": region.flow_model,
                    "priority": region.priority,
                    "assignment_source": region.assignment_source,
                    "validation_status": region.validation_status,
                    "voxels": n,
                    "overlap_voxels": int(np.count_nonzero(masks[idx] & (overlap_count > 1)))}
            diagnostics[idx] = diag
            if n == 0:
                diag["warning"] = "selector is empty or all covered by higher priority areas"
                continue
            fid = np.uint8(FLOW_NAME_TO_ID[region.flow_model])
            flow[sel] = fid
            if region.flow_model == "RESOLVED_VOID":
                porosity[sel] = 1.0
                kxx[sel] = np.nan
                kyy[sel] = np.nan
                kzz[sel] = np.nan
                evidence_code[sel] = 0
                pore_evidence[sel] = np.uint8(
                    VALIDATION_TO_PORE_EVIDENCE.get(region.validation_status, 1))
                diag["k_source"] = "geometry_solved_not_assigned"
                diag["pore_evidence"] = PORE_EVIDENCE_CODES[int(pore_evidence[sel][0])] \
                    if n else "not_pore"
            elif region.flow_model == "IMPERMEABLE_SOLID":
                porosity[sel] = 0.0
                kxx[sel] = 0.0
                kyy[sel] = 0.0
                kzz[sel] = 0.0
                evidence_code[sel] = np.uint8(code["unknown"])
            elif region.flow_model in POROUS_MODELS:
                permeability = region.permeability
                assert permeability is not None
                if self.solver_isotropic_only and not permeability.is_isotropic:
                    raise FlowAssignmentError(
                        "solver Just support the same-sex K, refuse to put %s It’s... tensor Average" % region.region_id)
                t = np.asarray(permeability.tensor_m2, dtype=float)
                porosity[sel] = float(region.effective_porosity)
                kxx[sel] = t[0, 0]
                kyy[sel] = t[1, 1]
                kzz[sel] = t[2, 2]
                evidence_code[sel] = np.uint8(code[permeability.evidence])
                diag["evidence"] = permeability.evidence
                diag["assumed_k"] = permeability.evidence != "measured"
            else:  # UNCERTAIN
                porosity[sel] = np.nan
                kxx[sel] = np.nan
                kyy[sel] = np.nan
                kzz[sel] = np.nan
                evidence_code[sel] = 0
                diag["scenario"] = region.scenario
        pore_mask = flow == FLOW_NAME_TO_ID["RESOLVED_VOID"]
        unvalidated_pore = int(np.count_nonzero(pore_mask & (pore_evidence <= 1)))
        confirmed_pore = int(np.count_nonzero(pore_mask & (pore_evidence >= 2)))
        if pore_mask.any() and confirmed_pore == 0:
            pore_status = "candidate_unvalidated"
        elif confirmed_pore and unvalidated_pore == 0:
            pore_status = "validated"
        elif confirmed_pore:
            pore_status = "partially_validated"
        else:
            pore_status = "no_pore_assigned"
        return {
            "porosity": porosity,
            "kxx": kxx, "kyy": kyy, "kzz": kzz,
            "flow_labels": flow,
            "evidence_code": evidence_code,
            "pore_evidence_code": pore_evidence,
            "diagnostics": diagnostics,
            "solver_isotropic_only": self.solver_isotropic_only,
            "snapshot_fingerprint": snap.fingerprint,
            "snapshot": snap.to_dict(),
            "overlap_voxels": int(np.count_nonzero(overlap_count > 1)),
            "resolution_rule": "priority_then_region_id",
            "pore_status": pore_status,
            "summary": {
                "porous_voxels": int(np.count_nonzero(np.isin(
                    flow, [np.uint8(FLOW_NAME_TO_ID[m]) for m in POROUS_MODELS]))),
                "void_voxels": int(np.count_nonzero(pore_mask)),
                "solid_voxels": int(np.count_nonzero(flow == FLOW_NAME_TO_ID["IMPERMEABLE_SOLID"])),
                "uncertain_voxels": int(np.count_nonzero(flow == FLOW_NAME_TO_ID["UNCERTAIN"])),
                "assumed_k_voxels": int(np.count_nonzero(evidence_code == 1)),
                "pore_candidate_unvalidated_voxels": unvalidated_pore,
                "pore_confirmed_voxels": confirmed_pore,
                "pore_status": pore_status,
            },
        }

    # -- serialisation ---------------------------------------------------
    def to_dict(self) -> Dict:
        return {
            "schema_version": "1.1",
            "solver_isotropic_only": self.solver_isotropic_only,
            "regions": [r.to_dict() for r in self.regions],
            "flow_models": list(FLOW_MODELS),
            "resolution_rule": "priority_then_region_id",
            "resolution_note": ("Overlapping areas are analysed by the (priority, region_id) order, not related to the list order of the areas;"
                                "selector All read unchangeable MetricSnapshot."),
            "assignment_sources": list(ASSIGNMENT_SOURCES),
            "pore_evidence_codes": {str(k): v for k, v in PORE_EVIDENCE_CODES.items()},
            "note": ("pixel level K does not manually assign value to RESOLVED_VOID; unmarked K always marks assumed;"
                     "Algorithms default that categories cannot be recognized as RESOLVED_VOID."),
        }

    @classmethod
    def from_dict(cls, d: Dict) -> "FlowAssignment":
        return cls(regions=[FlowRegion.from_dict(r) for r in d.get("regions", [])],
                   solver_isotropic_only=d.get("solver_isotropic_only", True))


def default_regions(model: RockModel, source: str = "algorithm_default") -> FlowAssignment:
    """One region per rock phase, derived from the explicit phase->flow mapping.

    ``source`` records who made the decision. ``algorithm_default`` may never
    produce RESOLVED_VOID: a low-attenuation class is only a *candidate* until a
    human (``manual``) or an explicit switch (``explicit_cli_flag``) says otherwise.
    """
    if source not in ASSIGNMENT_SOURCES:
        raise FlowAssignmentError("source must be %s" % (ASSIGNMENT_SOURCES,))
    void_id = FLOW_NAME_TO_ID["RESOLVED_VOID"]
    solid_id = FLOW_NAME_TO_ID["IMPERMEABLE_SOLID"]
    porous_ids = (FLOW_NAME_TO_ID["HIGH_K_POROUS"], FLOW_NAME_TO_ID["LOW_K_POROUS"])
    explicit = source in ("manual", "explicit_cli_flag", "imported")
    regions = []
    for phase in model.sorted_phases():
        flow_id = model.phase_to_flow.get(phase.phase_id)
        selector = {"rock_phase_ids": [phase.phase_id]}
        if flow_id == void_id and explicit:
            regions.append(FlowRegion(
                region_id=_new_id("region"),
                name="%s resolved void" % phase.candidate_name,
                selector=selector, flow_model="RESOLVED_VOID",
                effective_porosity=1.0, confidence="low",
                assignment_source=source,
                validation_status="unvalidated_no_sem",
                notes="Discretionable pore candidate (not independently validated): Local K solves by geometric flow, not given here."))
        elif flow_id == void_id:
            regions.append(FlowRegion(
                region_id=_new_id("region"),
                name="%s pore candidate pending" % phase.candidate_name,
                selector=selector, flow_model="UNCERTAIN",
                scenario="pore_candidate_requires_explicit_assignment",
                confidence="low", assignment_source=source,
                notes="Algorithms are recognized as low-gray candidate, but are not manually or independently validated, and the default RESOLVED_VOID is prohibited."))
        elif flow_id == solid_id:
            regions.append(FlowRegion(
                region_id=_new_id("region"),
                name="%s impermeable" % phase.candidate_name,
                selector=selector, flow_model="IMPERMEABLE_SOLID",
                effective_porosity=0.0, confidence="low",
                assignment_source=source,
                notes="Current scales are treated as impermeable solids."))
        elif flow_id in porous_ids:
            regions.append(FlowRegion(
                region_id=_new_id("region"),
                name="%s pending phi/K" % phase.candidate_name,
                selector=selector, flow_model="UNCERTAIN",
                scenario="needs_phi_and_permeability_for_%s" % FLOW_LABELS[flow_id],
                confidence="low", assignment_source=source,
                notes="Marked as a multi-pore medium, but without a valid pore and K, keep UNCERTAIN and do not forge a value."))
        else:
            regions.append(FlowRegion(
                region_id=_new_id("region"),
                name="%s unassigned" % phase.candidate_name,
                selector=selector, flow_model="UNCERTAIN",
                scenario="unassigned_default", confidence="low",
                assignment_source=source,
                notes="Initial Default: Keep UNCERTAIN when no mobile model is specified, and not quietly assigned to other categories."))
    return FlowAssignment(regions=regions)
