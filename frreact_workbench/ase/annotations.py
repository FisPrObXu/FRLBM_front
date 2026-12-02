"""Sparse 3D annotations, durable JSONL history and spatial splits.

Annotations are stored in *original volume* ZYX voxel coordinates, never in a
display-resampled or ROI-local coordinate system.  A JSONL history is append-only
so an active-learning round cannot silently erase earlier labels.
"""
from __future__ import annotations

import hashlib
import json
import os
import uuid
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np


class AnnotationError(RuntimeError):
    pass


def _now() -> str:
    return datetime.now(timezone.utc).isoformat()


@dataclass
class AnnotationStroke:
    """One sparse human brush stroke; not a full-volume mask."""
    stroke_id: str
    label: str
    plane: str
    slice_index: int
    voxels: List[List[int]]
    class_id: int = 0
    brush_radius: int = 2
    brush_diameter: int = 5
    brush_depth: int = 1
    brush_mode: str = "2D"
    color: str = "#f5b041"
    erase: bool = False
    provenance: str = "manual_confirmed"
    training_weight: float = 1.0
    source: str = "gui_brush"
    note: str = ""
    timestamp: str = field(default_factory=_now)

    def validate(self, shape_zyx: Optional[Sequence[int]] = None) -> None:
        if not self.stroke_id:
            raise AnnotationError("stroke_id cannot be empty")
        if int(self.class_id) < 0:
            raise AnnotationError("class_id cannot be negative")
        if not self.label:
            raise AnnotationError("stroke label cannot be empty")
        if self.plane not in ("XY", "XZ", "YZ"):
            raise AnnotationError("stroke plane It must be. XY/XZ/YZ")
        if self.brush_radius < 0 or self.brush_diameter < 1 or self.brush_depth < 1:
            raise AnnotationError("Brush parameters must be positive")
        if self.provenance not in ("manual_confirmed", "threshold_pseudolabel",
                                   "rf_predicted"):
            raise AnnotationError("Unknown label source: %s" % self.provenance)
        if not (0.0 < float(self.training_weight) <= 1.0):
            raise AnnotationError("training_weight must be (0,1)")
        nz, ny, nx = (tuple(int(v) for v in shape_zyx)
                      if shape_zyx is not None else (1 << 30, 1 << 30, 1 << 30))
        if not self.voxels:
            raise AnnotationError("stroke cannot be empty")
        for item in self.voxels:
            if len(item) != 3:
                raise AnnotationError("stroke voxel shall be [x,y,z]")
            x, y, z = (int(v) for v in item)
            if not (0 <= x < nx and 0 <= y < ny and 0 <= z < nz):
                raise AnnotationError("stroke voxel Cross-border: %s" % (item,))

    def to_dict(self) -> Dict:
        return asdict(self)

    @classmethod
    def from_dict(cls, d: Dict) -> "AnnotationStroke":
        known = {f.name for f in cls.__dataclass_fields__.values()}
        d = {k: v for k, v in d.items() if k in known}
        d.setdefault("stroke_id", "stroke_" + uuid.uuid4().hex[:10])
        return cls(**d)


@dataclass
class AnnotationRegion:
    """Compressed selected mask (local bbox runs) added to RF training."""
    region_id: str
    label: str
    plane: str
    bbox_zyx: List[int]
    runs: List[List[int]]
    class_id: int = 0
    provenance: str = "manual_confirmed"
    training_weight: float = 1.0
    source: str = "smart_selection"
    source_roi_ids: List[str] = field(default_factory=list)
    note: str = ""
    timestamp: str = field(default_factory=_now)

    def validate(self, shape_zyx: Optional[Sequence[int]] = None) -> None:
        from ..core.selection import runs_to_mask
        if not self.region_id or not self.label:
            raise AnnotationError("region_id/label cannot be empty")
        if self.provenance not in ("manual_confirmed", "threshold_pseudolabel",
                                   "rf_predicted"):
            raise AnnotationError("Unknown regionprovenance: %s" % self.provenance)
        if not (0.0 < float(self.training_weight) <= 1.0):
            raise AnnotationError("region training_weight must be (0,1)")
        if len(self.bbox_zyx) != 6:
            raise AnnotationError("region bbox must be the 6-and-a-half starting point")
        z0, z1, y0, y1, x0, x1 = (int(v) for v in self.bbox_zyx)
        if not (0 <= z0 < z1 and 0 <= y0 < y1 and 0 <= x0 < x1):
            raise AnnotationError("region bbox Illegal: %s" % self.bbox_zyx)
        if not self.runs:
            raise AnnotationError("region runs cannot be empty")
        local = runs_to_mask(self.runs, (z1 - z0, y1 - y0, x1 - x0))
        if shape_zyx is not None:
            nz, ny, nx = (int(v) for v in shape_zyx)
            if z1 > nz or y1 > ny or x1 > nx:
                raise AnnotationError("region Excess: %s" % self.bbox_zyx)
        if not local.any():
            raise AnnotationError("region is empty")

    def to_dict(self) -> Dict:
        return asdict(self)

    @classmethod
    def from_dict(cls, d: Dict) -> "AnnotationRegion":
        known = {f.name for f in cls.__dataclass_fields__.values()}
        d = {k: v for k, v in d.items() if k in known}
        d.setdefault("region_id", "region_" + uuid.uuid4().hex[:10])
        return cls(**d)


@dataclass
class Annotation:
    x: int
    y: int
    z: int
    label: str
    confidence: float = 1.0
    provenance: str = "manual_confirmed"
    training_weight: float = 1.0
    source: str = "manual"
    note: str = ""
    annotation_id: str = field(default_factory=lambda: "ann_" + uuid.uuid4().hex[:10])
    created_at: str = field(default_factory=_now)

    def validate(self, shape_zyx: Optional[Sequence[int]] = None) -> None:
        self.x, self.y, self.z = int(self.x), int(self.y), int(self.z)
        if self.x < 0 or self.y < 0 or self.z < 0:
            raise AnnotationError("not negative: %s" % ((self.z, self.y, self.x),))
        if not self.label or not str(self.label).strip():
            raise AnnotationError("Mark label as empty")
        if not (0.0 <= float(self.confidence) <= 1.0):
            raise AnnotationError("confidence must be [0,1]")
        if self.provenance not in ("manual_confirmed", "threshold_pseudolabel",
                                   "rf_predicted"):
            raise AnnotationError("Unknown annotationprovenance: %s" % self.provenance)
        if not (0.0 < float(self.training_weight) <= 1.0):
            raise AnnotationError("annotation training_weight must be (0,1)")
        if shape_zyx is not None:
            nz, ny, nx = (int(v) for v in shape_zyx)
            if not (0 <= self.z < nz and 0 <= self.y < ny and 0 <= self.x < nx):
                raise AnnotationError("Mark in excess of volume: zyx = %s shape = %s"
                                      % ((self.z, self.y, self.x), (nz, ny, nx)))

    def to_dict(self) -> Dict:
        return asdict(self)

    @classmethod
    def from_dict(cls, d: Dict) -> "Annotation":
        known = {f.name for f in cls.__dataclass_fields__.values()}
        return cls(**{k: v for k, v in d.items() if k in known})


class AnnotationStore:
    """Append-only JSONL annotation history for one project."""

    def __init__(self, path: str, shape_zyx: Optional[Sequence[int]] = None):
        self.path = os.path.abspath(path)
        self.shape_zyx = tuple(int(v) for v in shape_zyx) if shape_zyx else None
        self._items: List[Annotation] = []
        self._strokes: List[AnnotationStroke] = []
        self._regions: List[AnnotationRegion] = []
        self._undone: set = set()
        self.load()

    def load(self) -> List[Annotation]:
        items: List[Annotation] = []
        strokes: List[AnnotationStroke] = []
        regions: List[AnnotationRegion] = []
        undone: set = set()
        if os.path.isfile(self.path):
            with open(self.path, "r", encoding="utf-8") as handle:
                for line_no, line in enumerate(handle, start=1):
                    line = line.strip()
                    if not line:
                        continue
                    try:
                        doc = json.loads(line)
                        record_type = doc.get("record_type")
                        if record_type == "stroke":
                            item = AnnotationStroke.from_dict(doc)
                            item.validate(self.shape_zyx)
                            strokes.append(item)
                        elif record_type == "region":
                            item = AnnotationRegion.from_dict(doc)
                            item.validate(self.shape_zyx)
                            regions.append(item)
                        elif record_type == "undo":
                            undone.add(str(doc.get("stroke_id")))
                        elif record_type == "redo":
                            undone.discard(str(doc.get("stroke_id")))
                        elif record_type == "remove_region":
                            undone.add(str(doc.get("region_id")))
                        else:
                            item = Annotation.from_dict(doc)
                            item.validate(self.shape_zyx)
                            items.append(item)
                    except Exception as exc:  # noqa: BLE001
                        raise AnnotationError("Note Number %d Line invalid: %s" % (line_no, exc))
        self._items = items
        self._strokes = strokes
        self._regions = regions
        self._undone = undone
        return list(items)

    @property
    def items(self) -> List[Annotation]:
        """Legacy per-voxel annotations; strokes are exposed separately."""
        return list(self._items)

    @property
    def strokes(self) -> List[AnnotationStroke]:
        return [s for s in self._strokes if s.stroke_id not in self._undone]

    @property
    def all_strokes(self) -> List[AnnotationStroke]:
        return list(self._strokes)

    @property
    def regions(self) -> List[AnnotationRegion]:
        return [r for r in self._regions if r.region_id not in self._undone]

    @property
    def all_regions(self) -> List[AnnotationRegion]:
        return list(self._regions)

    def active_voxel_count(self) -> int:
        return len(self.materialized())

    def _append_record(self, doc: Dict) -> None:
        os.makedirs(os.path.dirname(self.path), exist_ok=True)
        with open(self.path, "a", encoding="utf-8", newline="\n") as handle:
            handle.write(json.dumps(doc, ensure_ascii=False) + "\n")
            handle.flush()
            os.fsync(handle.fileno())

    def remove_regions_by_source_roi(self, roi_ids: Sequence[str]) -> List[str]:
        """Permanently retire RF regions whose only source ROI was deleted.

        The JSONL history remains append-only: a ``remove_region`` record hides
        the region on subsequent loads instead of rewriting historical lines.
        Regions without source attribution are deliberately left untouched.
        """
        removed = set(str(v) for v in roi_ids)
        retired: List[str] = []
        for region in self._regions:
            sources = {str(v) for v in (region.source_roi_ids or [])}
            if not sources or not (sources & removed):
                continue
            if region.region_id in self._undone:
                continue
            self._append_record({"record_type": "remove_region",
                                 "region_id": region.region_id,
                                 "source_roi_ids": sorted(sources),
                                 "reason": "source_roi_deleted",
                                 "timestamp": _now()})
            self._undone.add(region.region_id)
            retired.append(region.region_id)
        return retired

    def add_stroke(self, stroke: AnnotationStroke) -> AnnotationStroke:
        stroke.validate(self.shape_zyx)
        doc = stroke.to_dict()
        doc["record_type"] = "stroke"
        self._append_record(doc)
        self._strokes.append(stroke)
        self._undone.discard(stroke.stroke_id)
        return stroke

    def add_region(self, region: AnnotationRegion) -> AnnotationRegion:
        region.validate(self.shape_zyx)
        doc = region.to_dict()
        doc["record_type"] = "region"
        self._append_record(doc)
        self._regions.append(region)
        self._undone.discard(region.region_id)
        return region

    def undo_stroke(self) -> Optional[AnnotationStroke]:
        active = self.strokes
        if not active:
            return None
        stroke = active[-1]
        self._append_record({"record_type": "undo", "stroke_id": stroke.stroke_id,
                             "timestamp": _now()})
        self._undone.add(stroke.stroke_id)
        return stroke

    def redo_stroke(self) -> Optional[AnnotationStroke]:
        candidates = [s for s in self._strokes if s.stroke_id in self._undone]
        if not candidates:
            return None
        stroke = candidates[-1]
        self._append_record({"record_type": "redo", "stroke_id": stroke.stroke_id,
                             "timestamp": _now()})
        self._undone.discard(stroke.stroke_id)
        return stroke

    @staticmethod
    def _priority(provenance: str) -> int:
        return {"manual_confirmed": 3, "rf_predicted": 2,
                "threshold_pseudolabel": 1}.get(str(provenance), 0)

    def _put(self, out: Dict, key: Tuple[int, int, int], value: Dict) -> None:
        old = out.get(key)
        if old is None or self._priority(value.get("provenance", "manual_confirmed")) >= \
                self._priority(old.get("provenance", "manual_confirmed")):
            out[key] = value

    def materialized(self, *, include_regions: bool = True) -> Dict[Tuple[int, int, int], Dict]:
        """Apply records in creation order, then provenance precedence.

        Applying all strokes before all regions made an older region reappear
        after a later erase stroke.  The append-only JSONL is chronological, so
        replay the three record types by timestamp; an explicit eraser removes
        the addressed voxel regardless of the erased label's provenance.

        ``include_regions=False`` is for slice display: bulk RF training
        regions can contain millions of voxels and must not be materialized on
        every view refresh.  Training and counting keep the default.
        """
        from ..core.selection import runs_to_mask

        events = []
        for order, item in enumerate(self._items):
            events.append((str(getattr(item, "created_at", "")), order, "annotation", item))
        for order, stroke in enumerate(self.strokes):
            events.append((str(getattr(stroke, "timestamp", "")), order, "stroke", stroke))
        if include_regions:
            for order, region in enumerate(self.regions):
                events.append((str(getattr(region, "timestamp", "")), order, "region", region))
        events.sort(key=lambda event: (event[0], event[1]))

        out: Dict[Tuple[int, int, int], Dict] = {}
        for _stamp, _order, kind, item in events:
            if kind == "annotation":
                self._put(out, (item.z, item.y, item.x), {
                    "label": item.label, "color": None, "source": item.source,
                    "provenance": item.provenance,
                    "training_weight": float(item.training_weight),
                    "stroke_id": item.annotation_id})
            elif kind == "stroke":
                for x, y, z in item.voxels:
                    key = (int(z), int(y), int(x))
                    if item.erase:
                        # An explicit eraser must also remove a manual label.
                        out.pop(key, None)
                    else:
                        self._put(out, key, {
                            "label": item.label, "color": item.color,
                            "source": item.source, "provenance": item.provenance,
                            "training_weight": float(item.training_weight),
                            "stroke_id": item.stroke_id})
            else:
                z0, z1, y0, y1, x0, x1 = (int(v) for v in item.bbox_zyx)
                local = runs_to_mask(item.runs, (z1 - z0, y1 - y0, x1 - x0))
                for lz, ly, lx in zip(*np.nonzero(local)):
                    self._put(out, (int(lz + z0), int(ly + y0), int(lx + x0)), {
                        "label": item.label, "color": None,
                        "source": item.source, "provenance": item.provenance,
                        "training_weight": float(item.training_weight),
                        "stroke_id": item.region_id})
        return out

    def latest_by_coord(self) -> Dict[Tuple[int, int, int], Annotation]:
        out = {}
        for (z, y, x), val in self.materialized().items():
            out[(z, y, x)] = Annotation(x=x, y=y, z=z, label=val["label"],
                                        source=val.get("source", "materialized"))
        return out

    def add(self, annotation: Annotation, persist: bool = True) -> Annotation:
        annotation.validate(self.shape_zyx)
        os.makedirs(os.path.dirname(self.path), exist_ok=True)
        if persist:
            with open(self.path, "a", encoding="utf-8", newline="\n") as handle:
                handle.write(json.dumps(annotation.to_dict(), ensure_ascii=False) + "\n")
                handle.flush()
                os.fsync(handle.fileno())
        self._items.append(annotation)
        return annotation

    def add_many(self, annotations: Iterable[Annotation]) -> int:
        items = list(annotations)
        for item in items:
            item.validate(self.shape_zyx)
        if not items:
            return 0
        os.makedirs(os.path.dirname(self.path), exist_ok=True)
        with open(self.path, "a", encoding="utf-8", newline="\n") as handle:
            for item in items:
                handle.write(json.dumps(item.to_dict(), ensure_ascii=False) + "\n")
            handle.flush()
            os.fsync(handle.fileno())
        self._items.extend(items)
        return len(items)

    def add_xyz_rows(self, rows: Iterable[Sequence], label: str,
                     source: str = "manual") -> int:
        items = []
        for row in rows:
            if len(row) != 3:
                raise AnnotationError("The coordinates shall be [x, y, z]")
            items.append(Annotation(x=int(row[0]), y=int(row[1]), z=int(row[2]),
                                    label=str(label), source=source))
        return self.add_many(items)

    def labels(self) -> List[str]:
        return sorted({item["label"] for item in self.materialized().values()})

    def counts(self) -> Dict[str, int]:
        out: Dict[str, int] = {}
        for item in self.materialized().values():
            out[item["label"]] = out.get(item["label"], 0) + 1
        return dict(sorted(out.items()))

    def arrays(self) -> Tuple[np.ndarray, np.ndarray]:
        """Return (coords_zyx, labels) after paint/erase/regions are applied."""
        latest = self.materialized()
        coords = []
        labels = []
        for (z, y, x), item in sorted(latest.items()):
            coords.append((z, y, x))
            labels.append(item["label"])
        return np.asarray(coords, dtype=np.int64), np.asarray(labels, dtype=object)

    def training_arrays(self) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Return coords, labels and sample weights for weighted RF training."""
        latest = self.materialized()
        coords, labels, weights = [], [], []
        for (z, y, x), item in sorted(latest.items()):
            coords.append((z, y, x))
            labels.append(item["label"])
            weights.append(float(item.get("training_weight", 1.0)))
        return (np.asarray(coords, dtype=np.int64),
                np.asarray(labels, dtype=object),
                np.asarray(weights, dtype=np.float32))

    def provenance_counts(self) -> Dict[str, int]:
        out: Dict[str, int] = {}
        for item in self.materialized().values():
            key = str(item.get("provenance", "manual_confirmed"))
            out[key] = out.get(key, 0) + 1
        return dict(sorted(out.items()))

    def to_dict(self) -> Dict:
        return {"schema": "ctpro.annotations/3", "path": self.path,
                "legacy_count": len(self._items),
                "stroke_count": len(self.strokes),
                "region_count": len(self.regions),
                "active_voxel_count": self.active_voxel_count(),
                "counts": self.counts(),
                "provenance_counts": self.provenance_counts(),
                "shape_zyx": list(self.shape_zyx) if self.shape_zyx else None,
                "items": [item.to_dict() for item in self._items],
                "strokes": [s.to_dict() for s in self.strokes],
                "regions": [r.to_dict() for r in self.regions]}


def sample_features(feature_stack: np.ndarray, coords_zyx: np.ndarray,
                    origin_zyx: Sequence[int] = (0, 0, 0)) -> np.ndarray:
    """Sample feature vectors at global coordinates.

    ``feature_stack`` covers a block.  ``origin_zyx`` maps block-local indices to
    global coordinates; coordinates outside the block are rejected rather than
    silently wrapped.
    """
    stack = np.asarray(feature_stack)
    if stack.ndim != 4:
        raise AnnotationError("feature_stack must be (F, Z, Y, X)")
    coords = np.asarray(coords_zyx, dtype=np.int64)
    if coords.ndim != 2 or coords.shape[1] != 3:
        raise AnnotationError("coords_zyx must be (N, 3)")
    origin = tuple(int(v) for v in origin_zyx)
    local = coords - np.asarray(origin, dtype=np.int64)
    if local.size and (local < 0).any():
        raise AnnotationError("There are coordinates below the block starting point")
    nz, ny, nx = stack.shape[1:]
    if local.size and ((local[:, 0] >= nz) | (local[:, 1] >= ny) | (local[:, 2] >= nx)).any():
        raise AnnotationError("There are coordinates beyond the feature block range")
    return stack[:, local[:, 0], local[:, 1], local[:, 2]].T


def spatial_split(coords_zyx: np.ndarray, labels: np.ndarray,
                  block_zyx: Sequence[int] = (32, 32, 32),
                  train_fraction: float = 0.7, val_fraction: float = 0.15,
                  seed: int = 0) -> Dict[str, np.ndarray]:
    """Split by spatial blocks, not random voxels, to limit leakage.

    Returns boolean masks for ``train``, ``val`` and ``test``.  Every block is
    assigned as a whole; blocks are ordered by a stable hash so the split is
    reproducible across runs and machines.
    """
    coords = np.asarray(coords_zyx, dtype=np.int64)
    labels = np.asarray(labels, dtype=object)
    if coords.shape[0] != labels.shape[0]:
        raise AnnotationError("Coordinates do not match the number of labels")
    if coords.shape[0] == 0:
        empty = np.zeros(0, dtype=bool)
        return {"train": empty, "val": empty, "test": empty}
    block = tuple(max(1, int(v)) for v in block_zyx)
    if len(block) != 3:
        raise AnnotationError("block_zyx must have 3 items")
    block_ids = {tuple((coords[i] // np.asarray(block, dtype=np.int64)).tolist())
                 for i in range(coords.shape[0])}
    ordered = sorted(block_ids, key=lambda b: hashlib.sha256(
        ("%s|%s" % (seed, b)).encode("utf-8")).hexdigest())
    n = len(ordered)
    n_train = max(1, int(round(n * train_fraction))) if n >= 3 else n
    n_val = max(0, int(round(n * val_fraction))) if n >= 3 else 0
    if n_train + n_val >= n:
        n_train = max(1, n - 1)
        n_val = max(0, n - n_train - 1)
    train_blocks = set(ordered[:n_train])
    val_blocks = set(ordered[n_train:n_train + n_val])
    test_blocks = set(ordered[n_train + n_val:])
    masks = {"train": [], "val": [], "test": []}
    for i in range(coords.shape[0]):
        key = tuple((coords[i] // np.asarray(block, dtype=np.int64)).tolist())
        if key in train_blocks:
            masks["train"].append(True)
        else:
            masks["train"].append(False)
        masks["val"].append(key in val_blocks)
        masks["test"].append(key in test_blocks)
    out = {k: np.asarray(v, dtype=bool) for k, v in masks.items()}
    if not out["train"].any():
        # Degenerate tiny sets still need a train sample; record the compromise.
        out["train"][0] = True
        out["val"][0] = False
        out["test"][0] = False
    return out
