"""Connectivity and geometry metrics for pore/porosity masks.

6/18/26 neighbourhoods are reported separately; a 26-neighbourhood corner contact is
never silently promoted to a D3Q19 streaming path.
"""
from __future__ import annotations

from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import scipy.ndimage as ndi

NEIGHBORHOODS = {
    6: ndi.generate_binary_structure(3, 1),
    18: ndi.generate_binary_structure(3, 2),
    26: np.ones((3, 3, 3), dtype=bool),
}
AXES = ("z", "y", "x")


def structure(connectivity: int) -> np.ndarray:
    if connectivity not in NEIGHBORHOODS:
        raise ValueError("connectivity must be 6/18/26. Copy %s" % connectivity)
    return NEIGHBORHOODS[connectivity]


def label_components(mask: np.ndarray, connectivity: int = 6) -> Tuple[np.ndarray, int]:
    labels, count = ndi.label(np.asarray(mask, dtype=bool), structure=structure(connectivity))
    return labels, int(count)


def component_stats(mask: np.ndarray, connectivity: int = 6,
                    top_n: int = 10) -> Dict:
    mask = np.asarray(mask, dtype=bool)
    fluid = int(np.count_nonzero(mask))
    labels, count = label_components(mask, connectivity)
    if count == 0:
        return {"connectivity": connectivity, "fluid_voxels": 0, "components": 0,
                "largest_component_voxels": 0, "largest_component_share": 0.0,
                "top_component_sizes": []}
    sizes = np.bincount(labels.reshape(-1))
    sizes[0] = 0
    order = np.argsort(sizes)[::-1]
    top = [(int(i), int(sizes[i])) for i in order[:top_n] if sizes[i] > 0]
    largest = int(sizes.max())
    return {
        "connectivity": connectivity,
        "fluid_voxels": fluid,
        "components": count,
        "largest_component_voxels": largest,
        "largest_component_share": round(largest / float(fluid), 8) if fluid else 0.0,
        "top_component_sizes": top,
    }


def spanning_axes(mask: np.ndarray, connectivity: int = 6) -> Dict[str, bool]:
    """True when ONE component touches both opposite faces of that axis."""
    mask = np.asarray(mask, dtype=bool)
    labels, count = label_components(mask, connectivity)
    out = {}
    for axis in range(3):
        if count == 0:
            out[AXES[axis]] = False
            continue
        low = labels[tuple([0 if i == axis else slice(None) for i in range(3)])]
        high = labels[tuple([-1 if i == axis else slice(None) for i in range(3)])]
        a = set(np.unique(low).tolist())
        b = set(np.unique(high).tolist())
        a.discard(0)
        b.discard(0)
        out[AXES[axis]] = bool(a & b)
    return out


def face_counts(mask: np.ndarray) -> Dict[str, Dict[str, int]]:
    mask = np.asarray(mask, dtype=bool)
    out = {}
    for axis in range(3):
        low = mask[tuple([0 if i == axis else slice(None) for i in range(3)])]
        high = mask[tuple([-1 if i == axis else slice(None) for i in range(3)])]
        out[AXES[axis]] = {"low": int(np.count_nonzero(low)),
                           "high": int(np.count_nonzero(high))}
    return out


def connectivity_report(mask: np.ndarray, spacing_m_xyz: Sequence[float]) -> Dict:
    mask = np.asarray(mask, dtype=bool)
    report = {
        "shape_zyx": list(mask.shape),
        "fluid_voxels": int(np.count_nonzero(mask)),
        "spacing_m_xyz": [float(v) for v in spacing_m_xyz],
        "face_fluid_counts": face_counts(mask),
        "neighborhoods": {},
    }
    for nb in (6, 18, 26):
        stats = component_stats(mask, nb)
        stats["spanning"] = spanning_axes(mask, nb)
        report["neighborhoods"][str(nb)] = stats
    s6 = report["neighborhoods"]["6"]["spanning"]
    s18 = report["neighborhoods"]["18"]["spanning"]
    diag = [ax for ax in AXES if not s6[ax] and s18[ax]]
    report["diagonal_only_axes"] = diag
    report["diagonal_only_flag"] = bool(diag)
    report["no_span"] = not any(ax for nb in ("6", "18", "26")
                                for ax in report["neighborhoods"][nb]["spanning"].values()
                                if ax)
    report["note"] = ("NO_SPAN indicates that there is no cross-sectional route under the current split/boundary agreement and does not mean that the sample does not permeaterate;"
                      "Only 26 Neighbourly corner point contacts cannot automatically be considered mobile routes.")
    return report


def distance_map(mask: np.ndarray, spacing_m_xyz: Sequence[float]) -> np.ndarray:
    """Euclidean distance (m) from each fluid voxel to the nearest solid voxel."""
    mask = np.asarray(mask, dtype=bool)
    if not mask.any():
        return np.zeros(mask.shape, dtype=np.float32)
    dz, dy, dx = (float(v) for v in spacing_m_xyz)
    return ndi.distance_transform_edt(mask, sampling=(dz, dy, dx)).astype(np.float32)


def local_thickness(mask: np.ndarray, spacing_m_xyz: Sequence[float]) -> np.ndarray:
    """Local pore diameter proxy (2 * distance to wall), in metres."""
    return (2.0 * distance_map(mask, spacing_m_xyz)).astype(np.float32)


def thickness_summary(thickness: np.ndarray, mask: np.ndarray) -> Dict:
    values = thickness[np.asarray(mask, dtype=bool)]
    if values.size == 0:
        return {"count": 0}
    q = np.percentile(values, [5, 25, 50, 75, 95])
    return {
        "count": int(values.size),
        "min_m": float(values.min()),
        "p05_m": float(q[0]),
        "p25_m": float(q[1]),
        "median_m": float(q[2]),
        "p75_m": float(q[3]),
        "p95_m": float(q[4]),
        "max_m": float(values.max()),
        "mean_m": float(values.mean()),
    }


def largest_component_mask(mask: np.ndarray, connectivity: int = 6) -> np.ndarray:
    labels, count = label_components(mask, connectivity)
    if count == 0:
        return np.zeros(np.asarray(mask).shape, dtype=bool)
    sizes = np.bincount(labels.reshape(-1))
    sizes[0] = 0
    return labels == int(sizes.argmax())
