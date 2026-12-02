"""Helpers for importing a bounded Dragonfly Channel subset into a FRReact project.

The source Channel is never modified. The bridge copies a requested ZYX/C subset
into the project's own RAW file; the manifest keeps the source GUID, source
shape and the exact half-open source bbox so every project index can be mapped
back to Dragonfly indices.
"""
from __future__ import annotations

import hashlib
import os
import shutil
from typing import Dict, Iterable, List, Sequence, Tuple

from .dataset import DatasetManifest


class DragonflyImportError(RuntimeError):
    pass


def sha256_file(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 22), b""):
            h.update(chunk)
    return h.hexdigest()


def center_bbox(shape_zyx: Sequence[int], size: int) -> List[List[int]]:
    nz, ny, nx = (int(v) for v in shape_zyx)
    size = max(1, int(size))
    z = min(size, nz)
    y = min(size, ny)
    x = min(size, nx)
    z0 = (nz - z) // 2
    y0 = (ny - y) // 2
    x0 = (nx - x) // 2
    return [[z0, z0 + z], [y0, y0 + y], [x0, x0 + x]]


def full_bbox(shape_zyx: Sequence[int]) -> List[List[int]]:
    nz, ny, nx = (int(v) for v in shape_zyx)
    return [[0, nz], [0, ny], [0, nx]]


def bbox_voxels(bbox: Sequence[Sequence[int]]) -> int:
    return int((bbox[0][1] - bbox[0][0]) * (bbox[1][1] - bbox[1][0]) *
               (bbox[2][1] - bbox[2][0]))


def validate_bbox(bbox: Sequence[Sequence[int]], shape_zyx: Sequence[int]) -> None:
    nz, ny, nx = (int(v) for v in shape_zyx)
    if len(bbox) != 3:
        raise DragonflyImportError("bbox shall be [[[z0, z1], [y0, y1], [x0, x1]]")
    (z0, z1), (y0, y1), (x0, x1) = (list(map(int, v)) for v in bbox)
    if not (0 <= z0 < z1 <= nz and 0 <= y0 < y1 <= ny and 0 <= x0 < x1 <= nx):
        raise DragonflyImportError("bbox exceeding source Channel: %r" % (bbox,))


def build_manifest(meta: Dict, raw_path: str) -> DatasetManifest:
    """Build a manifest only from measured bridge metadata; reject unknown dtype."""
    dtype = str(meta.get("dtype") or "")
    if dtype not in ("uint8", "uint16", "uint32", "float32"):
        raise DragonflyImportError("Unsupported Import dtype: %r" % dtype)
    shape = tuple(int(v) for v in (meta.get("shape_zyx") or []))
    if len(shape) != 3 or not all(v > 0 for v in shape):
        raise DragonflyImportError("Subset shape Incomplete: %r" % (shape,))
    spacing = meta.get("source_spacing_xyz_m") or {}
    try:
        spacing_xyz = tuple(float(spacing[k]) for k in ("x", "y", "z"))
    except Exception as exc:  # noqa: BLE001
        raise DragonflyImportError("Source spacing Incomplete: %r" % (spacing,)) from exc
    origin = meta.get("source_origin_xyz_m")
    if origin is None or len(origin) != 3:
        origin_xyz = (0.0, 0.0, 0.0)
        origin_evidence = "unknown"
    else:
        origin_xyz = tuple(float(v) for v in origin)
        origin_evidence = "measured"
    bbox = meta.get("bbox_zyx_half_open")
    (z0, _z1), (y0, _y1), (x0, _x1) = (list(map(int, v)) for v in bbox)
    dx, dy, dz = spacing_xyz
    # Channel axes are X/Y/Z; the subset's origin is the source origin plus the
    # source voxel offset. Direction remains unknown until explicitly measured.
    shifted_origin = (origin_xyz[0] + x0 * dx,
                      origin_xyz[1] + y0 * dy,
                      origin_xyz[2] + z0 * dz)
    source_shape = tuple(int(v) for v in (meta.get("source_shape_zyx") or []))
    source_bbox = (int(bbox[0][0]), int(bbox[0][1]), int(bbox[1][0]),
                   int(bbox[1][1]), int(bbox[2][0]), int(bbox[2][1]))
    return DatasetManifest(
        dataset_id=str(meta.get("source_title") or os.path.basename(raw_path)),
        path=os.path.abspath(raw_path), format="raw", dtype=dtype,
        endianness="<", header_bytes=0, shape_zyx=shape, order="C",
        spacing_m_xyz=spacing_xyz,
        spacing_evidence="measured",
        origin_m_xyz=shifted_origin,
        origin_evidence=origin_evidence,
        direction_evidence="unknown",
        unit=str(meta.get("source_data_unit") or "intensity"),
        notes=("Dragonfly Channel import limited subsets; source GUID = %s; source bbox ZYX = %s;"
               "Source shape ZYX = %s; source object not modified."
               % (meta.get("source_guid"), bbox, list(source_shape) or None)),
        sha256=str(meta.get("sha256") or ""),
        source_bytes=int(meta.get("bytes") or 0),
        source_kind="dragonfly_channel",
        source_guid=str(meta.get("source_guid") or ""),
        source_title=str(meta.get("source_title") or ""),
        source_bbox_zyx_half_open=source_bbox,
        source_shape_zyx=source_shape if len(source_shape) == 3 else None,
    )


def copy_verified_subset(out_dir: str, target_raw: str, meta: Dict) -> str:
    source = os.path.join(out_dir, "subset.raw")
    if not os.path.isfile(source):
        raise DragonflyImportError("Bridge output missing subset. raw: %s" % source)
    expected = int(meta.get("bytes") or 0)
    if os.path.getsize(source) != expected:
        raise DragonflyImportError("Bridge output does not match: %s! = %s"
                                   % (os.path.getsize(source), expected))
    actual_sha = sha256_file(source)
    if actual_sha != str(meta.get("sha256") or ""):
        raise DragonflyImportError("Bridge output does not match SHA256")
    os.makedirs(os.path.dirname(os.path.abspath(target_raw)), exist_ok=True)
    if os.path.exists(target_raw):
        raise DragonflyImportError("Target RAW already exists, denied: %s" % target_raw)
    shutil.copyfile(source, target_raw)
    if sha256_file(target_raw) != actual_sha:
        os.remove(target_raw)
        raise DragonflyImportError("RAW SHA256 does not match after copying")
    return actual_sha


def roi_runs_relative(mask) -> List[List[int]]:
    """RLE [y, x_start, length] relative to a 2-D boolean bbox mask."""
    import numpy as np
    arr = np.asarray(mask, dtype=bool)
    runs: List[List[int]] = []
    for y in range(arr.shape[0]):
        row = arr[y]
        if not row.any():
            continue
        padded = np.concatenate(([False], row, [False]))
        changes = np.flatnonzero(padded[1:] != padded[:-1])
        for start, end in zip(changes[0::2], changes[1::2]):
            runs.append([int(y), int(start), int(end - start)])
    return runs
