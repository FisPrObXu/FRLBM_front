"""ROI geometry: rectangle / ellipse / polygon in XY plus a half-open Z range.

All coordinates are pixel indices (x = column, y = row). No resampling is performed.
"""
from __future__ import annotations

import copy
import json
import math
import uuid
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
from skimage.draw import ellipse as sk_ellipse
from skimage.draw import polygon as sk_polygon

ROI_KINDS = ("rectangle", "ellipse", "polygon", "quadrilateral", "freehand",
             "mask", "custom")
ROI_PLANES = ("XY", "XZ", "YZ")
PLANE_AXES = {
    # plane: (horizontal/u axis, vertical/v axis, normal/extrusion axis)
    "XY": ("X", "Y", "Z"),
    "XZ": ("X", "Z", "Y"),
    "YZ": ("Y", "Z", "X"),
}
PLANE_VIEW_AXIS = {"XY": "z", "XZ": "y", "YZ": "x"}


class ROIError(RuntimeError):
    pass


def _new_id(prefix: str = "roi") -> str:
    return "%s_%s" % (prefix, uuid.uuid4().hex[:8])


def _plane_dim_index(axis: str) -> int:
    return {"Z": 0, "Y": 1, "X": 2}[axis]


@dataclass
class ROI:
    roi_id: str
    name: str
    shape_kind: str
    # rectangle: {"x0","y0","x1","y1"}; ellipse: {"cx","cy","rx","ry"};
    # polygon: {"points": [[x,y], ...]}
    params: Dict[str, object]
    z_start: int
    z_end: int
    color: str = "#48c9b0"
    visible: bool = True
    notes: str = ""
    created_at: str = field(default_factory=lambda: datetime.now(timezone.utc).isoformat())
    # v1.2.1: the drawing plane and its normal half-open extrusion interval.
    # XY keeps the legacy z_start/z_end normal range.  XZ/YZ use normal_start/
    # normal_end for Y/X respectively; z_start/z_end remain a compatibility
    # placeholder (0/nz) and are not used for their extrusion.
    plane: str = "XY"
    normal_start: int = 0
    normal_end: int = 0
    # Geometry evidence copied from the dataset manifest at creation time.
    spacing_m_xyz: List[float] = field(default_factory=list)
    origin_m_xyz: List[float] = field(default_factory=list)
    direction: List[List[float]] = field(default_factory=list)
    direction_evidence: str = "unknown"
    spacing_evidence: str = "unknown"
    origin_evidence: str = "unknown"
    # Set only when this ROI was created in Dragonfly through the bridge.
    # It is an external object reference, not a replacement for roi_id.
    dragonfly_roi_guid: str = ""
    _shape_zyx: Optional[Tuple[int, int, int]] = field(
        default=None, init=False, repr=False, compare=False)

    # -- plane geometry --------------------------------------------------
    def plane_axes(self) -> Tuple[str, str, str]:
        if self.plane not in PLANE_AXES:
            raise ROIError("Unknown ROI plane: %s" % self.plane)
        return PLANE_AXES[self.plane]

    def plane_view_axis(self) -> str:
        return PLANE_VIEW_AXIS[self.plane]

    def plane_dims(self, shape_zyx: Optional[Sequence[int]] = None) -> Tuple[int, int]:
        nz, ny, nx = (tuple(int(v) for v in shape_zyx)
                      if shape_zyx is not None else (self._shape_zyx or (1, 1, 1)))
        u_axis, v_axis, _ = self.plane_axes()
        dims = {"Z": nz, "Y": ny, "X": nx}
        return int(dims[u_axis]), int(dims[v_axis])

    def normal_dim(self, shape_zyx: Optional[Sequence[int]] = None) -> int:
        nz, ny, nx = (tuple(int(v) for v in shape_zyx)
                      if shape_zyx is not None else (self._shape_zyx or (1, 1, 1)))
        axis = self.plane_axes()[2]
        return int({"Z": nz, "Y": ny, "X": nx}[axis])

    def normal_bounds(self, shape_zyx: Optional[Sequence[int]] = None) -> Tuple[int, int]:
        if self.plane == "XY":
            return int(self.z_start), int(self.z_end)
        return int(self.normal_start), int(self.normal_end)

    def linear_dim(self, shape_zyx: Optional[Sequence[int]] = None) -> int:
        return self.normal_dim(shape_zyx)

    # -- validation ------------------------------------------------------
    def _rect_uv(self) -> Tuple[float, float, float, float]:
        p = self.params
        if "u0" in p:
            keys = ("u0", "v0", "u1", "v1")
        else:
            keys = ("x0", "y0", "x1", "y1")
        for key in keys:
            if key not in p:
                raise ROIError("Rectangular Missing Parameters %s" % key)
        return tuple(float(p[k]) for k in keys)  # type: ignore[return-value]

    def _ellipse_uv(self) -> Tuple[float, float, float, float]:
        p = self.params
        if "cu" in p:
            keys = ("cu", "cv", "ru", "rv")
        else:
            keys = ("cx", "cy", "rx", "ry")
        for key in keys:
            if key not in p:
                raise ROIError("Ellipse Missing Parameters %s" % key)
        return tuple(float(p[k]) for k in keys)  # type: ignore

    def validate(self, shape_zyx: Sequence[int]) -> None:
        nz, ny, nx = (int(v) for v in shape_zyx)
        self._shape_zyx = (nz, ny, nx)
        if self.plane not in ROI_PLANES:
            raise ROIError("Unknown ROI plane: %s" % self.plane)
        if self.shape_kind not in ROI_KINDS:
            raise ROIError("Unknown ROI type: %s" % self.shape_kind)
        if self.shape_kind == "custom" and self.plane != "XY":
            raise ROIError("custom 3D ROI currently only XY plane sequence is supported")
        if self.plane == "XY":
            if not (0 <= self.z_start < self.z_end <= nz):
                raise ROIError("Z Semi-Sangular Illegal: [%s, %s] Excess0.%d"
                               % (self.z_start, self.z_end, nz))
        else:
            nd = self.normal_dim((nz, ny, nx))
            if not (0 <= self.normal_start < self.normal_end <= nd):
                raise ROIError("The %s method is illegal in the semi-open zone: [%s, %s] Excess0.%d"
                               % (self.plane_axes()[2], self.normal_start,
                                  self.normal_end, nd))
        u_dim, v_dim = self.plane_dims((nz, ny, nx))
        if self.shape_kind == "rectangle":
            u0, v0, u1, v1 = self._rect_uv()
            if not (0 <= u0 < u1 <= u_dim and 0 <= v0 < v1 <= v_dim):
                raise ROIError("Rectangle exceeding %s plane: u=[%s, %s] v=[%s, %s]"
                               % (self.plane, u0, u1, v0, v1))
        elif self.shape_kind == "mask":
            u0, v0, u1, v1 = self._bbox_uv((nz, ny, nx))
            if not (0 <= u0 < u1 <= u_dim and 0 <= v0 < v1 <= v_dim):
                raise ROIError("maskROI Surrounding Box Crossing: %s" % (self.params,))
            runs = self.params.get("runs")
            if not isinstance(runs, list) or not runs:
                raise ROIError("mask ROI requires non-empty runs")
            if len(runs) > 2_000_000:
                raise ROIError("mask ROI runs Too many: %d" % len(runs))
            for item in runs:
                if not (isinstance(item, (list, tuple)) and len(item) == 3):
                    raise ROIError("mask ROI run shall be [v, u_start, length]")
                vv, start, length = (int(v) for v in item)
                if vv < 0 or vv >= v1 - v0 or start < 0 or length <= 0 or \
                        start + length > u1 - u0:
                    raise ROIError("mask ROI run Crossing Border: %r" % (item,))
        elif self.shape_kind == "custom":
            # True 3-D custom ROI: [z, y, x_start, length] runs relative to the
            # ROI bbox and the half-open Z range.  Legacy XY serialization.
            for key in ("x0", "y0", "x1", "y1"):
                if key not in self.params:
                    raise ROIError("custom ROI Missing %s" % key)
            x0, y0, x1, y1 = (int(self.params[k]) for k in ("x0", "y0", "x1", "y1"))
            if not (0 <= x0 < x1 <= nx and 0 <= y0 < y1 <= ny):
                raise ROIError("customROI Surrounding Box Crossing: %s" % (self.params,))
            runs = self.params.get("runs")
            if not isinstance(runs, list) or not runs:
                raise ROIError("custom ROI requires non-empty 3D runs")
            if len(runs) > 4_000_000:
                raise ROIError("custom ROI runs Too many: %d" % len(runs))
            dz = self.z_end - self.z_start
            for item in runs:
                if not (isinstance(item, (list, tuple)) and len(item) == 4):
                    raise ROIError("custom ROI run shall be [z, y, x_start, length]")
                zz, yy, start, length = (int(v) for v in item)
                if zz < 0 or zz >= dz or yy < 0 or yy >= y1 - y0:
                    raise ROIError("custom ROI run Crossing Border: %r" % (item,))
                if start < 0 or length <= 0 or start + length > x1 - x0:
                    raise ROIError("custom ROI run X Cross-border: %r" % (item,))
        elif self.shape_kind == "ellipse":
            cu, cv, ru, rv = self._ellipse_uv()
            if ru <= 0 or rv <= 0:
                raise ROIError("The ellipse radius must be positive.")
            if not (0 <= cu - ru and cu + ru <= u_dim
                    and 0 <= cv - rv and cv + rv <= v_dim):
                if not (-0.5 <= cu - ru and cu + ru <= u_dim + 0.5
                        and -0.5 <= cv - rv and cv + rv <= v_dim + 0.5):
                    raise ROIError("Ellipse exceeding %s plane: %s" % (self.plane, self.params))
        else:
            pts = self.params.get("points") or []
            if len(pts) < 3:
                raise ROIError("Polygon requires at least 3 vertexes")
            arr = np.asarray(pts, dtype=float)
            if arr.ndim != 2 or arr.shape[1] != 2:
                raise ROIError("The polygonal dots must be [u, v] list")
            if not ((arr[:, 0] >= 0).all() and (arr[:, 0] <= u_dim).all()
                    and (arr[:, 1] >= 0).all() and (arr[:, 1] <= v_dim).all()):
                raise ROIError("Polygon vertex exceeding %s plane" % self.plane)

    # -- geometry --------------------------------------------------------
    def _bbox_uv(self, shape_zyx: Sequence[int]) -> Tuple[int, int, int, int]:
        u_dim, v_dim = self.plane_dims(shape_zyx)
        if self.shape_kind == "rectangle":
            u0f, v0f, u1f, v1f = self._rect_uv()
            u0, v0, u1, v1 = (int(math.floor(u0f)), int(math.floor(v0f)),
                              int(math.ceil(u1f)), int(math.ceil(v1f)))
        elif self.shape_kind == "mask":
            keys = ("u0", "v0", "u1", "v1") if "u0" in self.params else ("x0", "y0", "x1", "y1")
            u0, v0, u1, v1 = (int(self.params[k]) for k in keys)
        elif self.shape_kind == "ellipse":
            cu, cv, ru, rv = self._ellipse_uv()
            u0 = int(math.floor(cu - ru))
            v0 = int(math.floor(cv - rv))
            u1 = int(math.ceil(cu + ru)) + 1
            v1 = int(math.ceil(cv + rv)) + 1
        elif self.shape_kind == "custom":
            x0, y0, x1, y1 = (int(self.params[k]) for k in ("x0", "y0", "x1", "y1"))
            if self.plane != "XY":
                raise ROIError("custom ROI only supports XY plane")
            u0, v0, u1, v1 = x0, y0, x1, y1
        else:
            pts = np.asarray(self.params["points"], dtype=float)
            u0 = int(math.floor(pts[:, 0].min()))
            v0 = int(math.floor(pts[:, 1].min()))
            u1 = int(math.ceil(pts[:, 0].max())) + 1
            v1 = int(math.ceil(pts[:, 1].max())) + 1
        u0 = max(0, min(u_dim, u0))
        v0 = max(0, min(v_dim, v0))
        u1 = max(0, min(u_dim, u1))
        v1 = max(0, min(v_dim, v1))
        if u1 <= u0 or v1 <= v0:
            raise ROIError("ROI in %s plane surrounded box empty: %s" % (self.plane, self.params))
        return u0, v0, u1, v1

    def bbox_plane(self, shape_zyx: Sequence[int]) -> Tuple[int, int, int, int]:
        """Plane-coordinate bbox (u0, v0, u1, v1), half-open."""
        return self._bbox_uv(shape_zyx)

    def mask_plane(self, shape_zyx: Optional[Sequence[int]] = None) -> np.ndarray:
        """Boolean mask in the native plane orientation (v, u)."""
        shape = tuple(int(v) for v in (shape_zyx or self._shape_zyx or (1, 1, 1)))
        u_dim, v_dim = self.plane_dims(shape)
        if self.shape_kind == "custom":
            raise ROIError("custom ROI is a 3D mask; please use mask_at_z")
        u0, v0, u1, v1 = self._bbox_uv(shape)
        h, w = v1 - v0, u1 - u0
        yy, xx = np.mgrid[0:h, 0:w]
        us = xx + u0
        vs = yy + v0
        if self.shape_kind == "rectangle":
            inside = np.ones((h, w), dtype=bool)
        elif self.shape_kind == "mask":
            inside = np.zeros((h, w), dtype=bool)
            for item in self.params.get("runs") or []:
                vv, start, length = (int(v) for v in item)
                inside[vv, start:start + length] = True
        elif self.shape_kind == "ellipse":
            cu, cv, ru, rv = self._ellipse_uv()
            inside = (((us + 0.5 - cu) / ru) ** 2 + ((vs + 0.5 - cv) / rv) ** 2) <= 1.0
        else:
            pts = np.asarray(self.params["points"], dtype=float)
            inside = np.zeros((h, w), dtype=bool)
            rr, cc = sk_polygon(pts[:, 1] - v0, pts[:, 0] - u0, shape=(h, w))
            inside[rr, cc] = True
        if not inside.any():
            raise ROIError("ROI does not have any body matter on %s plane" % self.plane)
        out = np.zeros((v_dim, u_dim), dtype=bool)
        out[v0:v1, u0:u1] = inside
        return out

    def mask_bbox(self, ny: int, nx: int) -> np.ndarray:
        """Legacy XY projected mask on the ROI bbox."""
        if self.plane != "XY" or self.shape_kind == "custom":
            raise ROIError("mask_bbox only for XY projection ROI; please use mask_at_z")
        x0, y0, x1, y1 = self.bbox_xy((1, ny, nx))
        full = self.mask_plane((1, ny, nx))
        return full[y0:y1, x0:x1]

    def mask_at_z(self, z: int, ny: int, nx: int,
                  nz: Optional[int] = None) -> np.ndarray:
        """Full XY slice mask for original volume coordinate Z.

        XZ/YZ ROIs are evaluated at their plane coordinate z and extruded along
        Y/X respectively.  No array transpose or resampling is performed.
        """
        z = int(z)
        nz = int(nz or (self._shape_zyx[0] if self._shape_zyx else max(self.z_end, 1)))
        z0, z1 = self.z_bounds((nz, ny, nx))
        if not (z0 <= z < z1):
            raise ROIError("Z = %d is not in ROI [%d, %d]" % (z, z0, z1))
        if self.shape_kind == "custom":
            x0, y0, x1, y1 = self.bbox_xy((nz, ny, nx))
            out = np.zeros((ny, nx), dtype=bool)
            local_z = z - self.z_start
            for item in self.params.get("runs") or []:
                zz, yy, start, length = (int(v) for v in item)
                if zz == local_z:
                    out[y0 + yy, x0 + start:x0 + start + length] = True
            return out
        plane = self.mask_plane((nz, ny, nx))
        u_axis, v_axis, normal_axis = self.plane_axes()
        out = np.zeros((ny, nx), dtype=bool)
        n0, n1 = self.normal_bounds((nz, ny, nx))
        if self.plane == "XY":
            return plane
        if self.plane == "XZ":
            # plane rows are Z, columns are X; extrude across Y
            out[n0:n1, :] = plane[z, :]
        else:
            # plane rows are Z, columns are Y; extrude across X
            out[:, n0:n1] = np.repeat(plane[z, :][:, None], n1 - n0, axis=1)
        return out

    def mask_view(self, axis: str, index: int, shape_zyx: Sequence[int]) -> np.ndarray:
        """ROI mask for one displayed orthogonal slice.

        The returned orientation matches the GUI views:
        z -> (Y,X), y -> (Z,X), x -> (Z,Y).  Non-XY ROIs are extruded only
        inside their normal half-open interval; this avoids a per-Z loop for
        large volumes.
        """
        nz, ny, nx = (int(v) for v in shape_zyx)
        index = int(index)
        if self.shape_kind == "custom":
            if self.plane != "XY":
                raise ROIError("custom ROI only supports XY plane")
            if axis == "z":
                return self.mask_at_z(index, ny, nx, nz)
            x0, y0, x1, y1 = self.bbox_xy((nz, ny, nx))
            runs = np.asarray(self.params.get("runs") or [], dtype=np.int64)
            if axis == "y":
                out = np.zeros((nz, nx), dtype=bool)
            else:
                out = np.zeros((nz, ny), dtype=bool)
            if runs.size == 0:
                return out
            zz, yy, starts, lengths = runs.T
            if axis == "y":
                # Fixed Y: copy only the runs on that row.  Previously this
                # scanned every run once per Z (27M Python iterations for a
                # 300^3 ROI) and blocked the full-volume project on startup.
                local_y = int(index) - y0
                selected = yy == local_y
                for z_local, start, length in zip(zz[selected], starts[selected],
                                                  lengths[selected]):
                    z_index = self.z_start + int(z_local)
                    if 0 <= z_index < nz:
                        out[z_index, x0 + int(start):x0 + int(start + length)] = True
            else:
                # Fixed X: every run spanning that X contributes at (Z,Y).
                local_x = int(index) - x0
                selected = (local_x >= starts) & (local_x < starts + lengths)
                z_index = self.z_start + zz[selected]
                y_index = y0 + yy[selected]
                keep = ((z_index >= 0) & (z_index < nz)
                        & (y_index >= 0) & (y_index < ny))
                out[z_index[keep], y_index[keep]] = True
            return out
        plane = self.mask_plane((nz, ny, nx))
        z0, z1 = self.z_bounds((nz, ny, nx))
        n0, n1 = self.normal_bounds((nz, ny, nx))
        if self.plane == "XY":
            zsel = np.zeros(nz, dtype=bool)
            zsel[max(0, z0):min(nz, z1)] = True
            if axis == "z":
                if not (0 <= index < nz):
                    return np.zeros((ny, nx), dtype=bool)
                return plane if zsel[index] else np.zeros((ny, nx), dtype=bool)
            if axis == "y":
                row = plane.any(axis=0)
                return np.repeat(zsel[:, None], nx, axis=1) & row[None, :]
            col = plane.any(axis=1)
            return np.repeat(zsel[:, None], ny, axis=1) & col[None, :]
        if self.plane == "XZ":
            # plane rows z, columns x; extrusion across Y.
            if axis == "z":
                out = np.zeros((ny, nx), dtype=bool)
                if 0 <= index < nz and z0 <= index < z1:
                    out[n0:n1, :] = plane[index, :][None, :]
                return out
            if axis == "y":
                if not (n0 <= index < n1):
                    return np.zeros((nz, nx), dtype=bool)
                return plane
            out = np.zeros((nz, ny), dtype=bool)
            if 0 <= index < nx:
                col = plane[:, index]
                out[:, n0:n1] = np.repeat(col[:, None], n1 - n0, axis=1)
            return out
        # YZ: plane rows z, columns y; extrusion across X.
        if axis == "z":
            out = np.zeros((ny, nx), dtype=bool)
            if 0 <= index < nz and z0 <= index < z1:
                out[:, n0:n1] = np.repeat(plane[index, :][:, None], n1 - n0, axis=1)
            return out
        if axis == "y":
            out = np.zeros((nz, nx), dtype=bool)
            if 0 <= index < ny:
                col = plane[:, index]
                out[:, n0:n1] = np.repeat(col[:, None], n1 - n0, axis=1)
            return out
        if not (n0 <= index < n1):
            return np.zeros((nz, ny), dtype=bool)
        return plane

    def mask_slice(self, ny: int, nx: int) -> np.ndarray:
        """Legacy XY full-slice mask; non-XY ROIs require mask_at_z."""
        if self.plane != "XY":
            raise ROIError("%s ROI cannot fold into a single XY slice; please use mask_at_z" % self.plane)
        if self.shape_kind == "custom":
            raise ROIError("customROI changes with Z; please use mask_at_z (z, ny, nx)")
        return self.mask_plane((max(1, self.z_end), ny, nx))

    def z_bounds(self, shape_zyx: Sequence[int]) -> Tuple[int, int]:
        if self.shape_kind == "custom":
            return int(self.z_start), int(self.z_end)
        if self.plane == "XY":
            return int(self.z_start), int(self.z_end)
        _, _, normal_axis = self.plane_axes()
        u0, v0, u1, v1 = self._bbox_uv(shape_zyx)
        if self.plane == "XZ":
            return int(v0), int(v1)
        return int(v0), int(v1)

    def bbox_zyx(self, shape_zyx: Sequence[int]) -> Tuple[int, int, int, int, int, int]:
        """Volume bbox (z0,z1,y0,y1,x0,x1), half-open."""
        if self.shape_kind == "custom" or self.plane == "XY":
            x0, y0, x1, y1 = self.bbox_xy(shape_zyx)
            z0, z1 = self.z_bounds(shape_zyx)
            return z0, z1, y0, y1, x0, x1
        u0, v0, u1, v1 = self._bbox_uv(shape_zyx)
        n0, n1 = self.normal_bounds(shape_zyx)
        if self.plane == "XZ":
            # u=X, v=Z, normal=Y
            return int(v0), int(v1), int(n0), int(n1), int(u0), int(u1)
        # YZ: u=Y, v=Z, normal=X
        return int(v0), int(v1), int(u0), int(u1), int(n0), int(n1)

    def bbox_xy(self, shape_zyx: Sequence[int]) -> Tuple[int, int, int, int]:
        """Volume XY bbox (x0, y0, x1, y1), clipped."""
        nz, ny, nx = (int(v) for v in shape_zyx)
        if self.shape_kind == "custom":
            x0, y0, x1, y1 = (int(self.params[k]) for k in ("x0", "y0", "x1", "y1"))
        else:
            u0, v0, u1, v1 = self._bbox_uv(shape_zyx)
            n0, n1 = self.normal_bounds(shape_zyx)
            if self.plane == "XY":
                x0, y0, x1, y1 = u0, v0, u1, v1
            elif self.plane == "XZ":
                x0, x1, y0, y1 = u0, u1, n0, n1
            else:
                y0, y1, x0, x1 = u0, u1, n0, n1
        x0 = max(0, min(nx, x0)); x1 = max(0, min(nx, x1))
        y0 = max(0, min(ny, y0)); y1 = max(0, min(ny, y1))
        if x1 <= x0 or y1 <= y0:
            raise ROIError("ROI XY surround box empty")
        return x0, y0, x1, y1

    def voxel_count(self, shape_zyx: Sequence[int]) -> int:
        nz, ny, nx = (int(v) for v in shape_zyx)
        if self.shape_kind == "custom":
            return int(sum(int(self.mask_at_z(z, ny, nx, nz).sum())
                           for z in range(self.z_start, self.z_end)))
        area = int(self.mask_plane(shape_zyx).sum())
        n0, n1 = self.normal_bounds(shape_zyx)
        return area * (n1 - n0)

    def physical_extent_m(self, spacing_m_xyz: Sequence[float],
                          shape_zyx: Optional[Sequence[int]] = None) -> Dict[str, float]:
        dx, dy, dz = (float(v) for v in spacing_m_xyz)
        if shape_zyx is None:
            # Legacy fallback for callers without volume shape.
            x0, y0, x1, y1 = self.bbox_xy((max(1, self.z_end), 10 ** 6, 10 ** 6))
            return {"x_m": (x1 - x0) * dx, "y_m": (y1 - y0) * dy,
                    "z_m": (self.z_end - self.z_start) * dz}
        z0, z1, y0, y1, x0, x1 = self.bbox_zyx(shape_zyx)
        return {"x_m": (x1 - x0) * dx, "y_m": (y1 - y0) * dy,
                "z_m": (z1 - z0) * dz}

    def to_dict(self) -> Dict:
        d = asdict(self)
        d.pop("_shape_zyx", None)
        return d

    @classmethod
    def from_dict(cls, d: Dict) -> "ROI":
        d = dict(d)
        d.pop("_shape_zyx", None)
        d.setdefault("plane", "XY")
        d.setdefault("normal_start", 0)
        d.setdefault("normal_end", 0)
        d.setdefault("spacing_m_xyz", [])
        d.setdefault("origin_m_xyz", [])
        d.setdefault("direction", [])
        d.setdefault("direction_evidence", "unknown")
        d.setdefault("spacing_evidence", "unknown")
        d.setdefault("origin_evidence", "unknown")
        d.setdefault("dragonfly_roi_guid", "")
        known = {f.name for f in cls.__dataclass_fields__.values()
                 if f.init}
        return cls(**{k: v for k, v in d.items() if k in known})

    @classmethod
    def from_custom_mask(cls, mask_zyx: np.ndarray, name: str,
                         z_start: int = 0, color: str = "#48c9b0",
                         visible: bool = True, notes: str = "") -> "ROI":
        """Create a true 3-D custom ROI from a boolean mask.

        The mask may be a full-volume mask or a cropped block.  Its nonzero
        bounding box is encoded as [z,y,x_start,length] runs relative to that
        bbox; original Z coordinates are restored with ``z_start``.
        """
        arr = np.asarray(mask_zyx, dtype=bool)
        if arr.ndim != 3 or not arr.any():
            raise ROIError("custom ROI shall be a non-empty 3D Boolean array")
        zs = np.flatnonzero(arr.any(axis=(1, 2)))
        z0, z1 = int(zs.min()), int(zs.max()) + 1
        block = arr[z0:z1]
        ys = np.flatnonzero(block.any(axis=(0, 2)))
        xs = np.flatnonzero(block.any(axis=(0, 1)))
        y0, y1 = int(ys.min()), int(ys.max()) + 1
        x0, x1 = int(xs.min()), int(xs.max()) + 1
        runs = []
        for local_z in range(z1 - z0):
            for local_y in range(y1 - y0):
                row = block[local_z, y0 + local_y, x0:x1]
                if not row.any():
                    continue
                padded = np.concatenate(([False], row, [False]))
                changes = np.flatnonzero(padded[1:] != padded[:-1])
                for start, end in zip(changes[0::2], changes[1::2]):
                    runs.append([int(local_z), int(local_y), int(start),
                                 int(end - start)])
        return cls(roi_id="", name=str(name), shape_kind="custom",
                   params={"x0": x0, "y0": y0, "x1": x1, "y1": y1,
                           "runs": runs},
                   z_start=int(z_start) + z0, z_end=int(z_start) + z1,
                   color=color, visible=visible, notes=notes)


class ROISet:
    """Ordered ROI collection with undo/redo, serialisable to project JSON."""

    def __init__(self, shape_zyx: Sequence[int]):
        self.shape_zyx = tuple(int(v) for v in shape_zyx)
        self._rois: List[ROI] = []
        self._undo: List[List[ROI]] = []
        self._redo: List[List[ROI]] = []

    # -- state -----------------------------------------------------------
    def __len__(self) -> int:
        return len(self._rois)

    def __iter__(self):
        return iter(self._rois)

    def __getitem__(self, index: int) -> ROI:
        return self._rois[index]

    @property
    def rois(self) -> List[ROI]:
        return list(self._rois)

    def _snapshot(self) -> None:
        self._undo.append(copy.deepcopy(self._rois))
        self._redo.clear()

    def undo(self) -> bool:
        if not self._undo:
            return False
        self._redo.append(copy.deepcopy(self._rois))
        self._rois = self._undo.pop()
        return True

    def redo(self) -> bool:
        if not self._redo:
            return False
        self._undo.append(copy.deepcopy(self._rois))
        self._rois = self._redo.pop()
        return True

    def clear_undo(self) -> None:
        """Discard ROI undo/redo after a coordinated lifecycle operation.

        Restoring a deleted ROI through the standalone ROI undo stack would
        bypass hydraulic/annotation cleanup and resurrect stale dependencies.
        """
        self._undo.clear()
        self._redo.clear()

    # -- mutations -------------------------------------------------------
    def add(self, roi: ROI, allow_overlap: bool = True) -> ROI:
        roi.validate(self.shape_zyx)
        if not allow_overlap:
            for other in self._rois:
                if other.visible and self.overlaps(roi, other, self.shape_zyx):
                    raise ROIError("ROI overlaps with %s" % other.roi_id)
        self._snapshot()
        if not roi.roi_id:
            roi.roi_id = _new_id()
        if any(r.roi_id == roi.roi_id for r in self._rois):
            roi.roi_id = _new_id()
        self._rois.append(roi)
        return roi

    def replace(self, roi_id: str, roi: ROI) -> None:
        roi.validate(self.shape_zyx)
        self._snapshot()
        for i, r in enumerate(self._rois):
            if r.roi_id == roi_id:
                self._rois[i] = roi
                return
        raise ROIError("ROI not found: %s" % roi_id)

    def remove(self, roi_id: str) -> None:
        self._snapshot()
        before = len(self._rois)
        self._rois = [r for r in self._rois if r.roi_id != roi_id]
        if len(self._rois) == before:
            raise ROIError("ROI not found: %s" % roi_id)

    def duplicate(self, roi_id: str, new_name: Optional[str] = None) -> ROI:
        for r in self._rois:
            if r.roi_id == roi_id:
                dup = ROI.from_dict(r.to_dict())
                dup.roi_id = _new_id()
                dup.name = new_name or (r.name + "_copy")
                dup.created_at = datetime.now(timezone.utc).isoformat()
                self.add(dup)
                return dup
        raise ROIError("ROI not found: %s" % roi_id)

    # -- queries ---------------------------------------------------------
    @staticmethod
    def overlaps(a: ROI, b: ROI, shape_zyx: Sequence[int] = (1, 10 ** 6, 10 ** 6)) -> bool:
        za = a.z_bounds(shape_zyx)
        zb = b.z_bounds(shape_zyx)
        if za[1] <= zb[0] or zb[1] <= za[0]:
            return False
        z0, z1 = max(za[0], zb[0]), min(za[1], zb[1])
        nz, ny, nx = (int(v) for v in shape_zyx)
        for z in range(z0, z1):
            if np.any(a.mask_at_z(z, ny, nx, nz) & b.mask_at_z(z, ny, nx, nz)):
                return True
        return False

    def union_mask(self, shape_zyx: Optional[Sequence[int]] = None) -> np.ndarray:
        """Full-volume boolean mask of all visible ROIs (one byte per voxel)."""
        nz, ny, nx = (shape_zyx or self.shape_zyx)
        out = np.zeros((nz, ny, nx), dtype=bool)
        for roi in self._rois:
            if not roi.visible:
                continue
            z0, z1 = roi.z_bounds((nz, ny, nx))
            for z in range(z0, z1):
                out[z] |= roi.mask_at_z(z, ny, nx, nz)
        return out

    def bbox_volume(self) -> Tuple[int, int, int, int, int, int]:
        """Union bbox in volume coordinates (half-open), plane-aware."""
        if not self._rois:
            return (0, self.shape_zyx[0], 0, self.shape_zyx[1], 0, self.shape_zyx[2])
        boxes = [r.bbox_zyx(self.shape_zyx) for r in self._rois if r.visible]
        if not boxes:
            return (0, self.shape_zyx[0], 0, self.shape_zyx[1], 0, self.shape_zyx[2])
        return (min(b[0] for b in boxes), max(b[1] for b in boxes),
                min(b[2] for b in boxes), max(b[3] for b in boxes),
                min(b[4] for b in boxes), max(b[5] for b in boxes))

    # -- serialisation ---------------------------------------------------
    def to_list(self) -> List[Dict]:
        return [r.to_dict() for r in self._rois]

    def load_list(self, items: Sequence[Dict]) -> None:
        rois = []
        for item in items:
            roi = ROI.from_dict(item)
            roi.validate(self.shape_zyx)
            rois.append(roi)
        self._snapshot()
        self._rois = rois
