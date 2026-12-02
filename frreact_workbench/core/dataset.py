"""Dataset manifest and read-only volume access.

Scientific rules enforced here:
  * raw data is opened read-only (memmap), never rewritten;
  * dtype / byte order / header / shape / order are explicit, never guessed at load time;
  * spacing / origin / direction each carry their own evidence level.
"""
from __future__ import annotations

import hashlib
import json
import os
import xml.etree.ElementTree as ET
from collections import OrderedDict
from dataclasses import asdict, dataclass, field
from typing import Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np

EVIDENCE_LEVELS = ("measured", "inferred", "assumed", "unknown")
SUPPORTED_FORMATS = ("raw", "npy", "tiff", "vti", "linked")
SUPPORTED_DTYPES = ("uint8", "uint16", "int16", "uint32", "float32")


class DatasetError(RuntimeError):
    pass


def _triple(values, name: str, positive: bool = True) -> Tuple[float, float, float]:
    vals = tuple(float(v) for v in values)
    if len(vals) != 3:
        raise DatasetError("%s has to be 3 length. Copy %r" % (name, values))
    if positive and not all(v > 0 for v in vals):
        raise DatasetError("%s It has to be positive. Copy that. %r" % (name, values))
    return vals


@dataclass
class DatasetManifest:
    dataset_id: str
    path: str
    format: str
    dtype: str
    endianness: str
    header_bytes: int
    shape_zyx: Tuple[int, int, int]
    order: str
    spacing_m_xyz: Tuple[float, float, float]
    spacing_evidence: str = "unknown"
    origin_m_xyz: Tuple[float, float, float] = (0.0, 0.0, 0.0)
    origin_evidence: str = "unknown"
    direction: Tuple[Tuple[float, float, float], ...] = (
        (1.0, 0.0, 0.0), (0.0, 1.0, 0.0), (0.0, 0.0, 1.0))
    direction_evidence: str = "unknown"
    value_range: Optional[Tuple[float, float]] = None
    unit: str = "intensity"
    notes: str = ""
    sha256: Optional[str] = None
    source_bytes: Optional[int] = None
    source_kind: str = "file"
    source_guid: Optional[str] = None
    source_title: Optional[str] = None
    source_bbox_zyx_half_open: Optional[Tuple[int, int, int, int, int, int]] = None
    source_shape_zyx: Optional[Tuple[int, int, int]] = None
    source_dtype: str = ""
    source_byte_order: str = ""
    source_shape_xyz: Optional[Tuple[int, int, int]] = None
    source_t_size: Optional[int] = None
    source_t_index: Optional[int] = None
    import_scope: str = ""
    import_mode: str = ""
    chunk_voxels: Optional[int] = None
    total_bytes: Optional[int] = None
    raw_file_size: Optional[int] = None
    metadata_evidence: str = "unknown"
    import_status: str = "unknown"

    def validate(self) -> None:
        if self.format not in SUPPORTED_FORMATS:
            raise DatasetError("Unsupported format: %s" % self.format)
        if self.dtype not in SUPPORTED_DTYPES:
            raise DatasetError("Unsupported dtype: %s" % self.dtype)
        if self.endianness not in ("<", ">", "|"):
            raise DatasetError("endianness must be `or’. Copy %r" % self.endianness)
        if self.header_bytes < 0:
            raise DatasetError("header_bytes cannot be negative")
        shape = tuple(int(v) for v in self.shape_zyx)
        if len(shape) != 3 or not all(v > 0 for v in shape):
            raise DatasetError("shape_zyx Three positive numbers. Copy that. %r" % (self.shape_zyx,))
        if self.order != "C":
            raise DatasetError("Current only C sequence supported. Received %r" % self.order)
        _triple(self.spacing_m_xyz, "spacing_m_xyz")
        for name in ("spacing_evidence", "origin_evidence", "direction_evidence"):
            level = getattr(self, name)
            if level not in EVIDENCE_LEVELS:
                raise DatasetError("%s must be %s. Copy %r" % (name, EVIDENCE_LEVELS, level))
        direction = np.asarray(self.direction, dtype=float)
        if direction.shape != (3, 3):
            raise DatasetError("direction must be 3x3")
        if not np.isfinite(direction).all():
            raise DatasetError("direction contains non-limited values")
        if self.value_range is not None:
            lo, hi = (float(v) for v in self.value_range)
            if not hi > lo:
                raise DatasetError("value_range must hi > lo")
        if self.source_bbox_zyx_half_open is not None:
            bbox = tuple(int(v) for v in self.source_bbox_zyx_half_open)
            if len(bbox) != 6:
                raise DatasetError("source_bbox_zyx_half_open must be 6 integers")
            sz0, sz1, sy0, sy1, sx0, sx1 = bbox
            if not (0 <= sz0 < sz1 and 0 <= sy0 < sy1 and 0 <= sx0 < sx1):
                raise DatasetError("source_bbox_zyx_half_open Illegal: %r" % (bbox,))
            nz, ny, nx = self.shape
            if (sz1 - sz0, sy1 - sy0, sx1 - sx0) != (nz, ny, nx):
                raise DatasetError("The size of source_bbox does not match the size of shape_zyx: %r vs %r"
                                   % (bbox, self.shape))
        if self.source_shape_zyx is not None:
            sshape = tuple(int(v) for v in self.source_shape_zyx)
            if len(sshape) != 3 or not all(v > 0 for v in sshape):
                raise DatasetError("source_shape_zyx must be three positive integers")
        if self.source_shape_xyz is not None:
            sshape_xyz = tuple(int(v) for v in self.source_shape_xyz)
            if len(sshape_xyz) != 3 or not all(v > 0 for v in sshape_xyz):
                raise DatasetError("source_shape_xyz must be three positive integers")
        if self.source_t_size is not None and int(self.source_t_size) < 1:
            raise DatasetError("source_t_size must be positive")
        if self.source_t_index is not None and int(self.source_t_index) < 0:
            raise DatasetError("source_t_index cannot be negative")
        if self.total_bytes is not None and int(self.total_bytes) < 0:
            raise DatasetError("total_bytes cannot be negative")
        if self.raw_file_size is not None and int(self.raw_file_size) < 0:
            raise DatasetError("raw_file_size cannot be negative")

    @property
    def shape(self) -> Tuple[int, int, int]:
        return tuple(int(v) for v in self.shape_zyx)

    @property
    def total_voxels(self) -> int:
        nz, ny, nx = self.shape
        return nz * ny * nx

    @property
    def voxel_bytes(self) -> int:
        return np.dtype(self.dtype).itemsize

    @property
    def expected_bytes(self) -> int:
        return self.header_bytes + self.total_voxels * self.voxel_bytes

    def node_span_m_xyz(self) -> Tuple[float, float, float]:
        nz, ny, nx = self.shape
        dx, dy, dz = self.spacing_m_xyz
        return ((nx - 1) * dx, (ny - 1) * dy, (nz - 1) * dz)

    def voxel_support_m_xyz(self) -> Tuple[float, float, float]:
        nz, ny, nx = self.shape
        dx, dy, dz = self.spacing_m_xyz
        return (nx * dx, ny * dy, nz * dz)

    def numpy_dtype(self) -> np.dtype:
        base = np.dtype(self.dtype)
        if base.itemsize == 1 or self.endianness == "|":
            return base
        return base.newbyteorder(self.endianness)

    def to_dict(self) -> Dict:
        d = asdict(self)
        d["shape_zyx"] = list(self.shape)
        d["spacing_m_xyz"] = list(self.spacing_m_xyz)
        d["origin_m_xyz"] = list(self.origin_m_xyz)
        d["direction"] = [list(row) for row in self.direction]
        d["value_range"] = list(self.value_range) if self.value_range else None
        if self.source_bbox_zyx_half_open is not None:
            d["source_bbox_zyx_half_open"] = list(self.source_bbox_zyx_half_open)
        if self.source_shape_zyx is not None:
            d["source_shape_zyx"] = list(self.source_shape_zyx)
        if self.source_shape_xyz is not None:
            d["source_shape_xyz"] = list(self.source_shape_xyz)
        return d

    @classmethod
    def from_dict(cls, d: Dict) -> "DatasetManifest":
        d = dict(d)
        d["shape_zyx"] = tuple(int(v) for v in d["shape_zyx"])
        d["spacing_m_xyz"] = tuple(float(v) for v in d["spacing_m_xyz"])
        d["origin_m_xyz"] = tuple(float(v) for v in d.get("origin_m_xyz", (0, 0, 0)))
        d["direction"] = tuple(tuple(float(v) for v in row) for row in d.get(
            "direction", ((1, 0, 0), (0, 1, 0), (0, 0, 1))))
        if d.get("value_range") is not None:
            d["value_range"] = tuple(float(v) for v in d["value_range"])
        if d.get("source_bbox_zyx_half_open") is not None:
            d["source_bbox_zyx_half_open"] = tuple(
                int(v) for v in d["source_bbox_zyx_half_open"])
        if d.get("source_shape_zyx") is not None:
            d["source_shape_zyx"] = tuple(int(v) for v in d["source_shape_zyx"])
        if d.get("source_shape_xyz") is not None:
            d["source_shape_xyz"] = tuple(int(v) for v in d["source_shape_xyz"])
        known = {f.name for f in cls.__dataclass_fields__.values()}
        return cls(**{k: v for k, v in d.items() if k in known})

    def save(self, path: str) -> None:
        self.validate()
        os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
        with open(path, "w", encoding="utf-8", newline="\n") as f:
            json.dump(self.to_dict(), f, ensure_ascii=False, indent=2)
            f.write("\n")

    @classmethod
    def load(cls, path: str) -> "DatasetManifest":
        with open(path, "r", encoding="utf-8-sig") as f:
            man = cls.from_dict(json.load(f))
        man.validate()
        return man


def sha256_file(path: str, chunk: int = 1 << 22) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while True:
            b = f.read(chunk)
            if not b:
                break
            h.update(b)
    return h.hexdigest()


class Volume:
    """Read-only, chunk-friendly access to a volumetric dataset."""

    def __init__(self, manifest: DatasetManifest):
        manifest.validate()
        if not os.path.isfile(manifest.path):
            raise DatasetError("Data file does not exist: %s" % manifest.path)
        self.manifest = manifest
        self._data = None
        self._slice_cache: "OrderedDict[tuple, np.ndarray]" = OrderedDict()
        self._slice_cache_max = 8
        self._open()

    # -- opening ---------------------------------------------------------
    def _open(self) -> None:
        m = self.manifest
        if m.format == "raw":
            actual = os.path.getsize(m.path)
            if actual != m.expected_bytes:
                raise DatasetError(
                    "RAW size does not match: file %d bytes, manifest expects %d bytes "
                    "(header=%d, shape=%s, dtype=%s)" % (
                        actual, m.expected_bytes, m.header_bytes, m.shape, m.dtype))
            self._data = np.memmap(m.path, dtype=m.numpy_dtype(), mode="r",
                                   offset=m.header_bytes, shape=m.shape, order="C")
        elif m.format == "npy":
            self._data = np.load(m.path, mmap_mode="r")
            if tuple(self._data.shape) != m.shape:
                raise DatasetError("NPY shape does not match manifest: %s vs %s"
                                   % (self._data.shape, m.shape))
        elif m.format == "tiff":
            import tifffile
            self._data = tifffile.memmap(m.path, mode="r")
            if tuple(self._data.shape) != m.shape:
                raise DatasetError("TIFF shape does not match manifest: %s vs %s"
                                   % (self._data.shape, m.shape))
        elif m.format == "vti":
            self._data = _read_vti_scalar(m.path)
        elif m.format == "linked":
            raise DatasetError("The linked data set must be accessed through LinkedChannelVolume."
                               "You can’t press local RAW Open")
        else:  # pragma: no cover - validate() already blocks this
            raise DatasetError("Unsupported format: %s" % m.format)

    # -- access ----------------------------------------------------------
    @property
    def shape(self) -> Tuple[int, int, int]:
        return self.manifest.shape

    @property
    def dtype(self) -> np.dtype:
        return np.dtype(self._data.dtype)

    def read(self, z0: int, z1: int, y0: int, y1: int, x0: int, x1: int) -> np.ndarray:
        nz, ny, nx = self.shape
        if not (0 <= z0 < z1 <= nz and 0 <= y0 < y1 <= ny and 0 <= x0 < x1 <= nx):
            raise DatasetError("Read range cross-border: Z[%d, %d] y[%d, %d] x [%d, %d] shape = %s"
                               % (z0, z1, y0, y1, x0, x1, self.shape))
        block = np.array(self._data[z0:z1, y0:y1, x0:x1])
        return block

    def _cached_slice(self, key: tuple, loader: Callable[[], np.ndarray]) -> np.ndarray:
        cached = self._slice_cache.get(key)
        if cached is not None:
            self._slice_cache.move_to_end(key)
            return cached.copy()
        value = loader()
        self._slice_cache[key] = value
        self._slice_cache.move_to_end(key)
        while len(self._slice_cache) > self._slice_cache_max:
            self._slice_cache.popitem(last=False)
        return value.copy()

    def slice_xy(self, z: int) -> np.ndarray:
        return self._cached_slice(
            ("xy", int(z)),
            lambda: self.read(z, z + 1, 0, self.shape[1], 0, self.shape[2])[0])

    def slice_xz(self, y: int) -> np.ndarray:
        return self._cached_slice(
            ("xz", int(y)),
            lambda: self.read(0, self.shape[0], y, y + 1, 0, self.shape[2])[:, 0, :])

    def slice_yz(self, x: int) -> np.ndarray:
        return self._cached_slice(
            ("yz", int(x)),
            lambda: self.read(0, self.shape[0], 0, self.shape[1], x, x + 1)[:, :, 0])

    def all_slices(self, axis: str, index: int) -> np.ndarray:
        axis = axis.lower()
        if axis == "z":
            return self.slice_xy(index)
        if axis == "y":
            return self.slice_xz(index)
        if axis == "x":
            return self.slice_yz(index)
        raise DatasetError("axis must be z/ y/ x")

    # -- statistics ------------------------------------------------------
    def value_range(self, sample_limit: int = 2_000_000) -> Tuple[float, float]:
        if self.manifest.value_range is not None:
            return tuple(float(v) for v in self.manifest.value_range)
        nz, ny, nx = self.shape
        step = max(1, int(np.sqrt(self.manifest.total_voxels / float(sample_limit))))
        lo = np.inf
        hi = -np.inf
        for z in range(0, nz, max(1, nz // 64)):
            block = np.array(self._data[z, ::step, ::step])
            lo = min(lo, float(block.min()))
            hi = max(hi, float(block.max()))
        return (lo, hi)

    def histogram(self, bins: int = 4096, value_range: Optional[Sequence[float]] = None,
                  mask_fn: Optional[Callable[[int], Optional[np.ndarray]]] = None,
                  chunk_z: int = 32) -> Tuple[np.ndarray, np.ndarray]:
        """Streamed histogram. ``mask_fn(z)`` may return an XY boolean mask for slice z."""
        if bins < 2:
            raise DatasetError("bins must > = 2")
        lo, hi = (tuple(float(v) for v in value_range) if value_range is not None
                  else self.value_range())
        if not hi > lo:
            hi = lo + 1.0
        counts = np.zeros(bins, dtype=np.int64)
        nz = self.shape[0]
        for z0 in range(0, nz, chunk_z):
            z1 = min(nz, z0 + chunk_z)
            block = np.array(self._data[z0:z1])
            if mask_fn is not None:
                keep = np.zeros(block.shape, dtype=bool)
                for i, z in enumerate(range(z0, z1)):
                    m = mask_fn(z)
                    if m is not None:
                        keep[i] = m
                block = block[keep]
            else:
                block = block.reshape(-1)
            if block.size:
                counts += np.histogram(block, bins=bins, range=(lo, hi))[0]
        edges = np.linspace(lo, hi, bins + 1)
        return counts, edges

    def describe(self) -> Dict:
        m = self.manifest
        return {
            "dataset_id": m.dataset_id,
            "path": m.path,
            "format": m.format,
            "shape_zyx": list(m.shape),
            "dtype": str(self.dtype),
            "endianness": m.endianness,
            "header_bytes": m.header_bytes,
            "order": m.order,
            "total_voxels": m.total_voxels,
            "bytes_on_disk": os.path.getsize(m.path),
            "array_bytes": m.total_voxels * m.voxel_bytes,
            "spacing_m_xyz": list(m.spacing_m_xyz),
            "spacing_evidence": m.spacing_evidence,
            "origin_m_xyz": list(m.origin_m_xyz),
            "origin_evidence": m.origin_evidence,
            "direction_evidence": m.direction_evidence,
            "node_span_m_xyz": list(m.node_span_m_xyz()),
            "voxel_support_m_xyz": list(m.voxel_support_m_xyz()),
            "value_range": list(self.value_range()),
        }


def _read_vti_scalar(path: str) -> np.ndarray:
    """Read an uncompressed ASCII or AppendedRaw VTI with a single scalar array."""
    root = ET.parse(path).getroot()
    image = root.find("ImageData")
    if image is None:
        raise DatasetError("VTI Missing ImageData")
    pieces = image.findall("Piece")
    if len(pieces) != 1:
        raise DatasetError("Only single PieceVTI, actual %d" % len(pieces))
    extent = [int(v) for v in pieces[0].get("Extent").split()]
    nx = extent[1] - extent[0] + 1
    ny = extent[3] - extent[2] + 1
    nz = extent[5] - extent[4] + 1
    arrays = pieces[0].findall("PointData/DataArray")
    if len(arrays) != 1:
        raise DatasetError("Only support single VTI, actual %d array" % len(arrays))
    arr = arrays[0]
    fmt = arr.get("format", "ascii")
    text = arr.text or ""
    if fmt == "ascii":
        values = np.fromstring(text, sep=" ")
    else:
        raise DatasetError("VTI Read only ASCII (received format = %r)" % fmt)
    if values.size != nx * ny * nz:
        raise DatasetError("The number of VTI values does not match: %d!=%d" % (values.size, nx * ny * nz))
    return values.reshape((nz, ny, nx))
