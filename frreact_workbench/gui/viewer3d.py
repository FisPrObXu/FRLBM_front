"""Embedded interactive 3-D viewer (VTK / PyVistaQt) for FRReact.

Two layers:

* ``ThreeDViewModel`` — renderer-independent state and math (stride, clip, camera,
  physical extents). Fully unit-testable without a GL context.
* ``Vtk3DView`` — Qt widget hosting a ``QtInteractor``. If VTK is missing or the
  render window cannot be created, it shows the real error text instead of a blank
  widget, and ``available`` is ``False``.

Axis contract: arrays are ZYX; VTK point data is x-fastest. Physical extents are
reported in metres with x from array axis 2, y from axis 1, z from axis 0.
"""
from __future__ import annotations

import hashlib
import json
import math
import os
import traceback
from typing import Dict, Optional, Tuple

import numpy as np
from PySide6.QtCore import Qt, Signal
from PySide6.QtGui import QColor
from PySide6.QtWidgets import QLabel, QSizePolicy, QVBoxLayout, QWidget

MODES = ("Greyscale", "Triangular slices", "Structure partitions", "Hydraulic Domains")
DEFAULT_CAMERA = {
    "position": (1.7, -1.7, 1.2),
    "focal_point": (0.0, 0.0, 0.0),
    "up": (0.0, 0.0, 1.0),
    "distance_scale": 1.0,
}


def _fmt(v: float) -> float:
    return round(float(v), 6)


class ThreeDViewModel:
    """State for the 3-D view; no Qt/VTK imports so it can be tested headless."""

    def __init__(self, shape_zyx, spacing_m_xyz):
        self.shape = tuple(int(v) for v in shape_zyx)
        self.spacing = tuple(float(v) for v in spacing_m_xyz)
        if len(self.shape) != 3 or len(self.spacing) != 3:
            raise ValueError("shape and spacing require 3 points")
        self.mode = MODES[0]
        self.stride = 1
        # clip fractions in index space, per ZYX axis: (start, stop) in [0,1]
        self.clip = {axis: (0.0, 1.0) for axis in ("z", "y", "x")}
        self.camera = json.loads(json.dumps(DEFAULT_CAMERA))
        self.has_gray = False
        self.has_labels = False
        self.last_error: Optional[str] = None

    # ---------------------------------------------------------- geometry
    def index_range(self, axis: str) -> Tuple[int, int]:
        idx = {"z": 0, "y": 1, "x": 2}[axis]
        n = self.shape[idx]
        lo, hi = self.clip[axis]
        # Fractions are half-open endpoints in index space.  Endpoint 1.0 means
        # the last voxel is included; it must never silently become a half cut.
        i0 = int(round(lo * n))
        i1 = int(round(hi * n))
        i0 = max(0, min(n - 1, i0))
        i1 = max(1, min(n, i1))
        if i1 <= i0:
            i1 = min(n, i0 + 1)
        return i0, i1

    def sliced_shape(self) -> Tuple[int, int, int]:
        z0, z1 = self.index_range("z")
        y0, y1 = self.index_range("y")
        x0, x1 = self.index_range("x")
        return (z1 - z0, y1 - y0, x1 - x0)

    def displayed_shape(self) -> Tuple[int, int, int]:
        """Shape after clipping then striding (what the viewer actually shows)."""
        shape = self.sliced_shape()
        s = max(1, int(self.stride))
        return tuple(max(1, (n + s - 1) // s) for n in shape)

    def physical_extent_m(self) -> Dict[str, Tuple[float, float]]:
        """Clipped physical extent in metres, keyed by x/y/z (display space)."""
        z0, z1 = self.index_range("z")
        y0, y1 = self.index_range("y")
        x0, x1 = self.index_range("x")
        sx, sy, sz = self.spacing
        return {
            "x": (_fmt(x0 * sx), _fmt(x1 * sx)),
            "y": (_fmt(y0 * sy), _fmt(y1 * sy)),
            "z": (_fmt(z0 * sz), _fmt(z1 * sz)),
        }

    def origin_m(self) -> Tuple[float, float, float]:
        z0, _ = self.index_range("z")
        y0, _ = self.index_range("y")
        x0, _ = self.index_range("x")
        sx, sy, sz = self.spacing
        return (_fmt(x0 * sx), _fmt(y0 * sy), _fmt(z0 * sz))

    def display_spacing_m(self) -> Tuple[float, float, float]:
        s = max(1, int(self.stride))
        sx, sy, sz = self.spacing
        return (_fmt(sx * s), _fmt(sy * s), _fmt(sz * s))

    def orientation_probe(self) -> Dict[str, str]:
        """Documents how array index axes map to physical axes."""
        return {"physical_x": "array axis 2 (x, fastest)",
                "physical_y": "array axis 1 (y)",
                "physical_z": "array axis 0 (z, slowest)"}

    # ---------------------------------------------------------- state
    def set_mode(self, mode: str) -> None:
        if mode not in MODES:
            raise ValueError("Unknown display mode: %s" % mode)
        self.mode = mode

    def set_stride(self, stride: int) -> None:
        self.stride = max(1, min(16, int(stride)))

    def set_clip(self, axis: str, lo: float, hi: float) -> None:
        if axis not in self.clip:
            raise ValueError("Unknown axis: %s" % axis)
        lo = min(max(0.0, float(lo)), 1.0)
        hi = min(max(0.0, float(hi)), 1.0)
        if hi <= lo:
            raise ValueError("The cut range must be hi > lo")
        self.clip[axis] = (lo, hi)

    def reset_clip(self) -> None:
        self.clip = {axis: (0.0, 1.0) for axis in ("z", "y", "x")}

    # ---------------------------------------------------------- camera
    def reset_camera(self) -> None:
        self.camera = json.loads(json.dumps(DEFAULT_CAMERA))

    def _spherical(self) -> Tuple[float, float, float]:
        pos = np.array(self.camera["position"], dtype=float)
        focal = np.array(self.camera["focal_point"], dtype=float)
        v = pos - focal
        r = float(np.linalg.norm(v)) or 1e-9
        theta = math.degrees(math.atan2(v[1], v[0]))
        phi = math.degrees(math.acos(max(-1.0, min(1.0, v[2] / r))))
        return r, theta, phi

    def rotate(self, delta_azimuth_deg: float, delta_elevation_deg: float) -> None:
        r, theta, phi = self._spherical()
        theta += float(delta_azimuth_deg)
        phi = min(179.0, max(1.0, phi - float(delta_elevation_deg)))
        tr, tp = math.radians(theta), math.radians(phi)
        focal = np.array(self.camera["focal_point"], dtype=float)
        pos = focal + r * np.array([math.sin(tp) * math.cos(tr),
                                    math.sin(tp) * math.sin(tr),
                                    math.cos(tp)])
        self.camera["position"] = tuple(_fmt(v) for v in pos)

    def zoom(self, factor: float) -> None:
        factor = float(factor)
        if factor <= 0:
            raise ValueError("The scaling factor must be positive.")
        focal = np.array(self.camera["focal_point"], dtype=float)
        pos = np.array(self.camera["position"], dtype=float)
        self.camera["position"] = tuple(_fmt(v) for v in focal + (pos - focal) / factor)
        self.camera["distance_scale"] = _fmt(self.camera.get("distance_scale", 1.0) * factor)

    def pan(self, dx: float, dy: float) -> None:
        pos = np.array(self.camera["position"], dtype=float)
        focal = np.array(self.camera["focal_point"], dtype=float)
        forward = focal - pos
        forward /= (np.linalg.norm(forward) or 1e-9)
        up = np.array(self.camera["up"], dtype=float)
        right = np.cross(forward, up)
        right /= (np.linalg.norm(right) or 1e-9)
        true_up = np.cross(right, forward)
        delta = right * float(dx) + true_up * float(dy)
        self.camera["position"] = tuple(_fmt(v) for v in pos + delta)
        self.camera["focal_point"] = tuple(_fmt(v) for v in focal + delta)

    def camera_state(self) -> Dict:
        return json.loads(json.dumps(self.camera))

    def set_camera_state(self, state: Dict) -> None:
        if not isinstance(state, dict):
            raise ValueError("camera state It must be. dict")
        merged = json.loads(json.dumps(DEFAULT_CAMERA))
        merged.update({k: tuple(v) if isinstance(v, list) else v
                       for k, v in state.items()})
        self.camera = merged

    # ---------------------------------------------------------- signature
    def signature(self) -> str:
        cam = self.camera_state()
        camera_for_hash = {k: [round(float(v), 6) for v in cam[k]]
                           for k in ("position", "focal_point", "up") if k in cam}
        payload = {
            "mode": self.mode, "stride": self.stride, "clip": self.clip,
            "camera": camera_for_hash, "shape": self.shape,
        }
        blob = json.dumps(payload, sort_keys=True).encode("utf-8")
        return hashlib.sha256(blob).hexdigest()[:16]

    def state(self) -> Dict:
        return {"mode": self.mode, "stride": self.stride,
                "clip": {k: list(v) for k, v in self.clip.items()},
                "camera": self.camera_state(),
                "displayed_shape": list(self.displayed_shape()),
                "physical_extent_m": self.physical_extent_m(),
                "spacing_m_xyz": list(self.spacing),
                "orientation": self.orientation_probe()}

    def apply_state(self, doc: Dict) -> None:
        if not isinstance(doc, dict):
            return
        if doc.get("mode") in MODES:
            self.set_mode(doc["mode"])
        if "stride" in doc:
            self.set_stride(doc["stride"])
        clip = doc.get("clip") or {}
        for axis in ("z", "y", "x"):
            if axis in clip:
                lo, hi = clip[axis]
                self.set_clip(axis, lo, hi)
        if doc.get("camera"):
            self.set_camera_state(doc["camera"])


def _to_vtk_order(array_zyx: np.ndarray) -> np.ndarray:
    """ZYX C-order -> VTK point order (x fastest)."""
    return np.ascontiguousarray(np.transpose(array_zyx, (2, 1, 0))).ravel(order="F")


class Vtk3DView(QWidget):
    """Qt widget with an embedded VTK render window (PyVistaQt)."""

    renderError = Signal(str)
    cameraChanged = Signal()

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Expanding)
        self.setMinimumSize(420, 320)
        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        self._label = QLabel("3D rendering not available: Initializing...")
        self._label.setAlignment(Qt.AlignCenter)
        self._label.setWordWrap(True)
        self._label.setStyleSheet("color:#c0392b; background:#1a1a1f;")
        layout.addWidget(self._label)
        self.plotter = None
        self.available = False
        self.headless = os.environ.get("QT_QPA_PLATFORM", "") in ("offscreen", "minimal")
        self._roi_actor = None
        self._scene_actors = []
        if self.headless:
            self.last_error = "headless platform does not create OpenGL context (automated test mode)"
            self._label.setText("Three-D rendering is not available: %s \n Real Start run_workbench.cmd Creates a time VTK window."
                                % self.last_error)
            self._pv = None
            return
        try:
            import pyvista as pv
            from pyvistaqt import QtInteractor
            self._pv = pv
            self.plotter = QtInteractor(self)
            self.plotter.set_background("#141418")
            layout.addWidget(self.plotter.interactor)
            self._label.hide()
            self.available = True
        except Exception as exc:  # noqa: BLE001
            self.last_error = "%s: %s" % (type(exc).__name__, exc)
            self._label.setText("Three-dimensional rendering is not available: %s \n%s" % (self.last_error,
                                                          traceback.format_exc(limit=3)))
            self._pv = None

    # --------------------------------------------------------------- scene
    def clear_scene(self) -> None:
        if not self.available:
            return
        try:
            self.plotter.clear()
            self._scene_actors = []
            self._roi_actor = None
        except Exception as exc:  # noqa: BLE001
            self._fail(exc)

    def _fail(self, exc: Exception) -> None:
        self.last_error = "%s: %s" % (type(exc).__name__, exc)
        self._label.setText("3D rendering failed: %s" % self.last_error)
        self._label.show()
        self.renderError.emit(self.last_error)

    def _grid(self, array_zyx: np.ndarray, model: ThreeDViewModel,
              stride: Optional[int] = None):
        pv = self._pv
        s = max(1, int(stride or model.stride))
        sub = array_zyx[::s, ::s, ::s]
        nz, ny, nx = sub.shape
        grid = pv.ImageData(dimensions=(nx, ny, nz))
        sx, sy, sz = model.spacing
        grid.spacing = (sx * s, sy * s, sz * s)
        grid.origin = model.origin_m()
        return grid, sub

    def show_gray(self, gray_zyx: np.ndarray, model: ThreeDViewModel,
                  opacity: float = 0.35) -> None:
        if not self.available:
            return
        try:
            self.clear_scene()
            grid, sub = self._grid(gray_zyx, model)
            grid.point_data["gray"] = _to_vtk_order(sub.astype(np.float32))
            lo, hi = float(np.percentile(sub, 1)), float(np.percentile(sub, 99))
            if hi <= lo:
                hi = lo + 1.0
            if model.mode == "Triangular slices":
                pv = self._pv
                for axis, idx in (("x", sub.shape[2] // 2),
                                  ("y", sub.shape[1] // 2),
                                  ("z", sub.shape[0] // 2)):
                    origin = list(model.origin_m())
                    spacing = grid.spacing
                    if axis == "x":
                        origin[0] += idx * spacing[0]
                        normal = (1, 0, 0)
                    elif axis == "y":
                        origin[1] += idx * spacing[1]
                        normal = (0, 1, 0)
                    else:
                        origin[2] += idx * spacing[2]
                        normal = (0, 0, 1)
                    sl = grid.slice(normal=normal, origin=origin)
                    self._scene_actors.append(
                        self.plotter.add_mesh(sl, cmap="gray", clim=(lo, hi),
                                              show_scalar_bar=False, lighting=False,
                                              name="slice_%s" % axis))
            else:
                self.plotter.add_volume(
                    grid, scalars="gray", cmap="gray", clim=(lo, hi),
                    opacity=[0.0, opacity * 0.35, opacity * 0.7, opacity],
                    show_scalar_bar=False, shade=False, blending="composite",
                    name="gray_volume")
            outline = grid.outline()
            self.plotter.add_mesh(outline, color="#7f8c8d", style="wireframe",
                                  name="extent_outline", line_width=1)
            self.plotter.reset_camera()
            self.plotter.view_isometric()
        except Exception as exc:  # noqa: BLE001
            self._fail(exc)

    def show_labels(self, labels_zyx: np.ndarray, model: ThreeDViewModel,
                    colors: Dict[int, QColor], max_points: int = 60_000) -> None:
        """Phase boundaries as translucent iso-surfaces.

        A dense point lattice aliases into moiré streaks on screen, so labels are
        rendered as surfaces instead.  No hidden cut-away is applied: the visible
        extent is exactly the clip selected by the user.
        """
        if not self.available:
            return
        try:
            self.clear_scene()
            grid, sub = self._grid(labels_zyx, model)
            added = 0
            for label, qcolor in colors.items():
                mask = (sub == label).astype(np.float32)
                if not mask.any():
                    continue
                work = grid.copy(deep=True)
                work.point_data["mask"] = _to_vtk_order(mask)
                surface = work.contour([0.5], scalars="mask")
                if surface.n_points == 0:
                    continue
                # Do not apply a hidden Z cut-away here.  The visible extent must
                # be exactly the user-selected clip (Z/Y/X); a hard-coded 0.55 Z
                # cut made every structure view look half-cut and ignored X/Y.
                self.plotter.add_mesh(
                    surface, color=(qcolor.redF(), qcolor.greenF(), qcolor.blueF()),
                    opacity=0.42, smooth_shading=True, show_edges=False,
                    name="phase_surface_%d" % int(label))
                added += 1
            if added == 0:
                self._label.setText("There are no non-zero labels in the current view.")
                self._label.show()
                return
            self.plotter.add_mesh(grid.outline(), color="#7f8c8d", style="wireframe",
                                  name="extent_outline", line_width=1)
            self.plotter.reset_camera()
            self.plotter.view_isometric()
        except Exception as exc:  # noqa: BLE001
            self._fail(exc)

    def show_roi_surface(self, mask_zyx: np.ndarray, model: ThreeDViewModel,
                         color: QColor) -> None:
        """Draw the exact ROI mask surface (XY shape + Z range) as a wireframe."""
        if not self.available:
            return
        try:
            if not np.any(mask_zyx):
                return
            grid, sub = self._grid(mask_zyx.astype(np.float32), model)
            grid.point_data["mask"] = _to_vtk_order(sub)
            surface = grid.contour([0.5], scalars="mask")
            if surface.n_points == 0:
                return
            self.plotter.add_mesh(surface, color=(color.redF(), color.greenF(),
                                                  color.blueF()),
                                  style="surface", opacity=0.12, line_width=1,
                                  name="roi_surface_%d" % id(mask_zyx))
        except Exception as exc:  # noqa: BLE001
            self._fail(exc)

    def show_roi_box(self, bounds_xyz: Tuple[float, float, float, float, float, float]) -> None:
        """Draw the ROI box outline; bounds are (x0,x1,y0,y1,z0,z1) in metres."""
        if not self.available:
            return
        try:
            if self._roi_actor is not None:
                try:
                    self.plotter.remove_actor(self._roi_actor)
                except Exception:  # noqa: BLE001
                    pass
            box = self._pv.Box(bounds=bounds_xyz)
            self._roi_actor = self.plotter.add_mesh(
                box, color="#f1c40f", style="wireframe", line_width=3, name="roi_box")
        except Exception as exc:  # noqa: BLE001
            self._fail(exc)

    # -------------------------------------------------------------- camera
    def apply_camera(self, state: Dict) -> None:
        if not self.available:
            return
        try:
            cam = self.plotter.camera
            cam.position = state["position"]
            cam.focal_point = state["focal_point"]
            cam.up = state.get("up", (0, 0, 1))
            self.plotter.render()
            self.cameraChanged.emit()
        except Exception as exc:  # noqa: BLE001
            self._fail(exc)

    def reset_camera(self) -> None:
        if not self.available:
            return
        self.plotter.reset_camera()
        self.plotter.view_isometric()
        self.plotter.render()
        self.cameraChanged.emit()

    def current_camera(self) -> Dict:
        if not self.available:
            return {}
        cam = self.plotter.camera
        return {"position": tuple(round(float(v), 6) for v in cam.position),
                "focal_point": tuple(round(float(v), 6) for v in cam.focal_point),
                "up": tuple(round(float(v), 6) for v in cam.up)}

    def screenshot(self, path: str) -> bool:
        if not self.available:
            return False
        try:
            self.plotter.screenshot(path)
            return True
        except Exception as exc:  # noqa: BLE001
            self._fail(exc)
            return False
