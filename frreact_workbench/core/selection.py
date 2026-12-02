"""Selection and connected-component helpers for smart ROIs and hydraulic mapping."""
from __future__ import annotations

from typing import Dict, Optional, Sequence, Tuple

import numpy as np
from scipy import ndimage as ndi


class SelectionError(RuntimeError):
    pass


def connectivity_structure(connectivity: int):
    connectivity = int(connectivity)
    if connectivity not in (6, 18, 26):
        raise SelectionError("connectivity must be 6/18/26")
    return ndi.generate_binary_structure(3, {6: 1, 18: 2, 26: 3}[connectivity])


def label_components(mask: np.ndarray, connectivity: int = 26,
                     max_voxels: Optional[int] = 800_000_000) -> Tuple[np.ndarray, int]:
    arr = np.asarray(mask, dtype=bool)
    if arr.ndim != 3:
        raise SelectionError("The connectivity field mask must be 3D ZYX")
    if max_voxels is not None and arr.size > int(max_voxels):
        raise SelectionError(
            "%.1f M bodyforms exceeding safety limit %.1f M; please reduce ROI or use a block selection"
            % (arr.size / 1e6, int(max_voxels) / 1e6))
    labels, count = ndi.label(arr, structure=connectivity_structure(connectivity))
    return labels.astype(np.int32, copy=False), int(count)


def component_at(mask: np.ndarray, seed_zyx: Sequence[int], connectivity: int = 26,
                 max_voxels: Optional[int] = 800_000_000) -> np.ndarray:
    """Return the connected component containing a ZYX seed (local bbox coords)."""
    z, y, x = (int(v) for v in seed_zyx)
    arr = np.asarray(mask, dtype=bool)
    if not (0 <= z < arr.shape[0] and 0 <= y < arr.shape[1] and 0 <= x < arr.shape[2]):
        raise SelectionError("seed Exceeding Electoral Numerics: %sZXZvsZ%s" % ((z, y, x), arr.shape))
    if not arr[z, y, x]:
        return np.zeros_like(arr, dtype=bool)
    labels, _ = label_components(arr, connectivity=connectivity, max_voxels=max_voxels)
    component = labels[z, y, x]
    return labels == component


def select_attenuation_class(rock_labels: np.ndarray, roi_mask: np.ndarray,
                             phase_id: int) -> np.ndarray:
    arr = np.asarray(rock_labels)
    roi = np.asarray(roi_mask, dtype=bool)
    if arr.shape != roi.shape:
        raise SelectionError("rock_labels does not match roi_mask shape")
    return (arr == int(phase_id)) & roi


def mask_to_runs(mask: np.ndarray) -> list:
    """Encode a local mask as [z, y, x_start, length] runs (C-order rows)."""
    arr = np.asarray(mask, dtype=bool)
    if arr.ndim != 3:
        raise SelectionError("mask_to_runs requires 3D mask")
    runs = []
    for z in range(arr.shape[0]):
        for y in range(arr.shape[1]):
            row = arr[z, y]
            if not row.any():
                continue
            padded = np.concatenate(([False], row, [False]))
            changes = np.flatnonzero(padded[1:] != padded[:-1])
            for start, end in zip(changes[0::2], changes[1::2]):
                runs.append([int(z), int(y), int(start), int(end - start)])
    return runs


def runs_to_mask(runs: Sequence[Sequence[int]], shape_zyx: Sequence[int]) -> np.ndarray:
    shape = tuple(int(v) for v in shape_zyx)
    out = np.zeros(shape, dtype=bool)
    for item in runs:
        if len(item) != 4:
            raise SelectionError("region run shall be [z, y, x_start, length]")
        z, y, start, length = (int(v) for v in item)
        if not (0 <= z < shape[0] and 0 <= y < shape[1]
                and 0 <= start < shape[2] and length > 0
                and start + length <= shape[2]):
            raise SelectionError("region run Cross-border: %r" % (item,))
        out[z, y, start:start + length] = True
    return out


def mask_bbox_zyx(mask: np.ndarray) -> Optional[Tuple[int, int, int, int, int, int]]:
    arr = np.asarray(mask, dtype=bool)
    if not arr.any():
        return None
    z = np.flatnonzero(arr.any(axis=(1, 2)))
    y = np.flatnonzero(arr.any(axis=(0, 2)))
    x = np.flatnonzero(arr.any(axis=(0, 1)))
    return (int(z[0]), int(z[-1]) + 1, int(y[0]), int(y[-1]) + 1,
            int(x[0]), int(x[-1]) + 1)


def selection_stats(mask: np.ndarray, roi_mask: np.ndarray,
                    bbox_zyx: Sequence[int],
                    spacing_m_xyz: Sequence[float]) -> Dict:
    """Counts use the ROI denominator; bbox is returned in global export coords."""
    arr = np.asarray(mask, dtype=bool)
    roi = np.asarray(roi_mask, dtype=bool)
    total = int(roi.sum())
    count = int((arr & roi).sum())
    local_bbox = mask_bbox_zyx(arr & roi)
    z0, y0, x0 = (int(bbox_zyx[0]), int(bbox_zyx[2]), int(bbox_zyx[4]))
    if local_bbox is None:
        global_bbox = None
    else:
        global_bbox = [local_bbox[0] + z0, local_bbox[1] + z0,
                       local_bbox[2] + y0, local_bbox[3] + y0,
                       local_bbox[4] + x0, local_bbox[5] + x0]
    dx, dy, dz = (float(v) for v in spacing_m_xyz)
    if global_bbox is None:
        extent = [0.0, 0.0, 0.0]
    else:
        extent = [(global_bbox[5] - global_bbox[4]) * dx,
                  (global_bbox[3] - global_bbox[2]) * dy,
                  (global_bbox[1] - global_bbox[0]) * dz]
    return {"voxel_count": count,
            "roi_voxel_count": total,
            "volume_fraction": (float(count / total) if total else 0.0),
            "bbox_zyx_half_open_global": global_bbox,
            "extent_m_xyz": extent}
