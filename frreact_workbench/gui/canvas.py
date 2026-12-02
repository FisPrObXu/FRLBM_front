"""Slice viewer with real mouse interaction: rectangle / ellipse / polygon ROI drawing."""
from __future__ import annotations

from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
from PySide6.QtCore import QPoint, QRect, Qt, Signal
from PySide6.QtGui import QColor, QImage, QPainter, QPen, QPolygon
from PySide6.QtWidgets import QSizePolicy, QWidget

CAPTION_HEIGHT = 22

AXIS_LABELS = {
    "z": ("x", "y", "XY slice"),
    "y": ("x", "z", "XZ slice"),
    "x": ("y", "z", "YZ slice"),
}


def _as_qimage(gray: np.ndarray, window: Tuple[float, float]) -> QImage:
    lo, hi = float(window[0]), float(window[1])
    data = np.asarray(gray, dtype=np.float32)
    if hi <= lo:
        hi = lo + 1.0
    scaled = np.clip((data - lo) / (hi - lo), 0.0, 1.0)
    buf = (scaled * 255.0).astype(np.uint8)
    buf = np.ascontiguousarray(buf)
    h, w = buf.shape
    return QImage(buf.data, w, h, w, QImage.Format_Grayscale8).copy()


def _mask_qimage(mask: np.ndarray, color: QColor, alpha: int = 90) -> QImage:
    mask = np.asarray(mask, dtype=bool)
    h, w = mask.shape
    rgba = np.zeros((h, w, 4), dtype=np.uint8)
    rgba[mask] = (color.red(), color.green(), color.blue(), alpha)
    rgba = np.ascontiguousarray(rgba)
    return QImage(rgba.data, w, h, 4 * w, QImage.Format_RGBA8888).copy()


class SliceView(QWidget):
    """One orthogonal slice with overlay support and ROI drawing."""

    roiDrawn = Signal(dict)
    roiPreview = Signal(dict)
    annotationPainted = Signal(dict)
    annotationFinished = Signal(dict)
    sliceClicked = Signal(dict)
    hoverInfo = Signal(str)
    sliceRequested = Signal(int)

    def __init__(self, axis: str = "z", parent=None):
        super().__init__(parent)
        self.axis = axis
        self._gray: Optional[np.ndarray] = None
        self._window = (0.0, 1.0)
        self._overlays: List[Tuple[np.ndarray, QColor, int]] = []
        self._tool = "navigate"
        self._vertical_arrow = "↓"
        self._vertical_flip = False
        self._drag_start: Optional[Tuple[float, float]] = None
        self._drag_now: Optional[Tuple[float, float]] = None
        self._polygon: List[Tuple[float, float]] = []
        self._brush_radius = 2
        self._brush_down = False
        self._brush_pos: Optional[Tuple[float, float]] = None
        self._brush_erase = False
        self._brush_color = QColor(255, 214, 102)
        self._freehand_points: List[Tuple[float, float]] = []
        self._zoom = 1.0
        self._pan = (0.0, 0.0)
        self._pan_start = None
        self._pan_origin = (0.0, 0.0)
        self._img_rect = QRect(0, 0, 1, 1)
        self._image_size = (1, 1)
        self._slice_index = 0
        self._slice_count = 1
        self.setMinimumSize(320, 240)
        self.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Expanding)
        self.setFocusPolicy(Qt.StrongFocus)
        self.setMouseTracking(True)

    # -- data ------------------------------------------------------------
    def set_slice(self, gray: np.ndarray, index: int, count: int,
                  window: Optional[Tuple[float, float]] = None) -> None:
        self._gray = np.asarray(gray)
        self._slice_index = int(index)
        self._slice_count = int(count)
        if window is not None:
            self._window = (float(window[0]), float(window[1]))
        self.update()

    def set_window(self, window: Tuple[float, float]) -> None:
        self._window = (float(window[0]), float(window[1]))
        self.update()

    def set_overlays(self, overlays: Sequence[Tuple[np.ndarray, QColor, int]]) -> None:
        self._overlays = list(overlays)
        self.update()

    def set_vertical_arrow(self, arrow: str) -> None:
        self._vertical_arrow = "↑" if arrow == "↑" else "↓"
        self.update()

    def set_vertical_flip(self, flip: bool) -> None:
        self._vertical_flip = bool(flip)
        self.update()

    def set_tool(self, tool: str) -> None:
        if tool not in ("navigate", "rectangle", "ellipse", "polygon",
                        "quadrilateral", "freehand", "annotation",
                        "component_select"):
            raise ValueError("Unknown tool: %s" % tool)
        self._tool = tool
        self._polygon.clear()
        self._freehand_points.clear()
        self._drag_start = None
        self._drag_now = None
        self.update()

    @property
    def tool(self) -> str:
        return self._tool

    def set_brush_radius(self, radius: int) -> None:
        self._brush_radius = max(0, int(radius))
        self.update()

    def set_brush_color(self, color: QColor) -> None:
        self._brush_color = QColor(color)
        self.update()

    def reset_view_transform(self) -> None:
        self._zoom = 1.0
        self._pan = (0.0, 0.0)
        self.update()

    def cancel_drawing(self) -> None:
        self._polygon.clear()
        self._drag_start = None
        self._drag_now = None
        self.update()

    # -- geometry helpers ------------------------------------------------
    def image_size(self) -> Tuple[int, int]:
        """(width, height) of the displayed slice."""
        return self._image_size

    def _compute_image_rect(self) -> QRect:
        if self._gray is None:
            return QRect(0, 0, 1, 1)
        h, w = self._gray.shape
        avail_w = max(1, self.width())
        avail_h = max(1, self.height() - CAPTION_HEIGHT)
        scale = min(avail_w / float(w), avail_h / float(h)) * self._zoom
        tw = max(1, int(w * scale))
        th = max(1, int(h * scale))
        left = (avail_w - tw) // 2 + int(self._pan[0])
        top = (avail_h - th) // 2 + int(self._pan[1])
        return QRect(left, top, tw, th)

    def widget_pos_for_image_point(self, x: float, y: float) -> QPoint:
        rect = self._img_rect
        w, h = self._image_size
        px = rect.left() + int(round(x * rect.width() / float(w)))
        py = rect.top() + int(round(y * rect.height() / float(h)))
        return QPoint(px, py)

    def image_point_for_widget_pos(self, pos) -> Optional[Tuple[float, float]]:
        rect = self._img_rect
        if not rect.contains(pos):
            return None
        w, h = self._image_size
        x = (pos.x() - rect.left()) * w / float(max(1, rect.width()))
        y = (pos.y() - rect.top()) * h / float(max(1, rect.height()))
        return (min(max(x, 0.0), w - 1e-6), min(max(y, 0.0), h - 1e-6))

    # -- painting --------------------------------------------------------
    def paintEvent(self, event) -> None:
        painter = QPainter(self)
        painter.fillRect(self.rect(), QColor(24, 24, 26))
        if self._gray is None:
            painter.setPen(QPen(QColor(180, 180, 180)))
            painter.drawText(self.rect(), Qt.AlignCenter, "Data not loaded")
            return
        self._img_rect = self._compute_image_rect()
        h, w = self._gray.shape
        self._image_size = (w, h)
        painter.drawImage(self._img_rect, _as_qimage(self._gray, self._window))
        for mask, color, alpha in self._overlays:
            if mask.shape != self._gray.shape:
                continue
            painter.drawImage(self._img_rect, _mask_qimage(mask, QColor(color), alpha))
        painter.setRenderHint(QPainter.Antialiasing, True)
        # in-progress shape
        pen = QPen(QColor(255, 214, 102), 2, Qt.DashLine)
        painter.setPen(pen)
        if self._drag_start and self._drag_now:
            p0 = self.widget_pos_for_image_point(*self._drag_start)
            p1 = self.widget_pos_for_image_point(*self._drag_now)
            if self._tool == "rectangle":
                painter.drawRect(QRect(p0, p1).normalized())
            elif self._tool == "ellipse":
                painter.drawEllipse(QRect(p0, p1).normalized())
        if self._polygon:
            poly = QPolygon([self.widget_pos_for_image_point(x, y) for x, y in self._polygon])
            painter.drawPolyline(poly)
            painter.setBrush(QColor(255, 214, 102, 120))
            for x, y in self._polygon:
                p = self.widget_pos_for_image_point(x, y)
                painter.drawEllipse(p, 3, 3)
        if self._freehand_points:
            poly = QPolygon([self.widget_pos_for_image_point(x, y)
                             for x, y in self._freehand_points])
            painter.drawPolyline(poly)
        if self._tool == "annotation" and self._brush_pos is not None:
            p = self.widget_pos_for_image_point(*self._brush_pos)
            radius_px = max(2, int(round(self._brush_radius *
                                          self._img_rect.width() /
                                          max(1, self._image_size[0]))))
            brush = QColor(236, 112, 99) if self._brush_erase else QColor(self._brush_color)
            painter.setPen(QPen(brush, 2))
            painter.setBrush(QColor(brush.red(), brush.green(), brush.blue(), 55))
            painter.drawEllipse(p, radius_px, radius_px)
        # caption
        xlab, ylab, name = AXIS_LABELS[self.axis]
        painter.setPen(QPen(QColor(220, 220, 220)))
        painter.drawText(6, self.height() - 6,
                         "%s %d / %d x→ %s y %s %s Tools = %s Scale = %.1f x"
                         % (name, self._slice_index + 1, self._slice_count,
                            xlab, self._vertical_arrow, ylab, self._tool,
                            self._zoom))

    # -- interaction -----------------------------------------------------
    def mousePressEvent(self, event) -> None:
        if self._gray is None:
            return
        pt = self.image_point_for_widget_pos(event.position().toPoint())
        if event.button() == Qt.MiddleButton:
            self._pan_start = event.position().toPoint()
            self._pan_origin = self._pan
            return
        if pt is None:
            return
        if self._tool == "component_select":
            if event.button() == Qt.LeftButton:
                self.sliceClicked.emit({"x": float(pt[0]), "y": float(pt[1]),
                                        "view_axis": self.axis,
                                        "slice_index": self._slice_index})
            return
        if event.button() == Qt.RightButton and self._tool == "polygon":
            self._finish_polygon()
            return
        if event.button() == Qt.RightButton and self._tool == "annotation":
            self._brush_down = True
            self._brush_erase = True
            self._brush_pos = pt
            self.annotationPainted.emit({"x": float(pt[0]), "y": float(pt[1]),
                                         "erase": True,
                                         "view_axis": self.axis,
                                         "slice_index": self._slice_index})
            self.update()
            return
        if event.button() != Qt.LeftButton:
            return
        if self._tool == "annotation":
            self._brush_down = True
            self._brush_erase = False
            self._brush_pos = pt
            self.annotationPainted.emit({"x": float(pt[0]), "y": float(pt[1]),
                                         "erase": False,
                                         "view_axis": self.axis,
                                         "slice_index": self._slice_index})
            self.update()
        elif self._tool in ("rectangle", "ellipse"):
            self._drag_start = pt
            self._drag_now = pt
            self.update()
        elif self._tool in ("polygon", "quadrilateral"):
            self._polygon.append(pt)
            if self._tool == "quadrilateral" and len(self._polygon) == 4:
                self._finish_polygon()
            self.update()
        elif self._tool == "freehand":
            self._freehand_points = [pt]
            self.update()

    def mouseMoveEvent(self, event) -> None:
        pt = self.image_point_for_widget_pos(event.position().toPoint())
        if pt is not None and self._gray is not None:
            col, display_row = int(pt[0]), int(pt[1])
            data_row = display_row
            if self._vertical_flip:
                data_row = self._gray.shape[0] - 1 - display_row
            value = int(self._gray[data_row, col])
            xlab, ylab, _ = AXIS_LABELS[self.axis]
            self.hoverInfo.emit("Index %s = %d %s ZXZ %d  ⁇  Greyscale %d"
                                % (xlab, col, ylab, data_row, value))
        if self._pan_start is not None:
            delta = event.position().toPoint() - self._pan_start
            self._pan = (self._pan_origin[0] + delta.x(),
                         self._pan_origin[1] + delta.y())
            self.update()
            return
        if self._tool == "annotation":
            self._brush_pos = pt
            if self._brush_down and pt is not None:
                self.annotationPainted.emit({"x": float(pt[0]), "y": float(pt[1]),
                                             "erase": self._brush_erase,
                                             "view_axis": self.axis,
                                             "slice_index": self._slice_index})
            self.update()
        elif self._tool == "freehand" and pt is not None and self._freehand_points:
            if (abs(pt[0] - self._freehand_points[-1][0]) +
                    abs(pt[1] - self._freehand_points[-1][1])) >= 1.0:
                self._freehand_points.append(pt)
            self.roiPreview.emit({"shape_kind": "freehand",
                                  "params": {"points": [[float(x), float(y)]
                                                        for x, y in self._freehand_points]},
                                  "view_axis": self.axis})
            self.update()
        if self._drag_start is not None and pt is not None:
            self._drag_now = pt
            self.roiPreview.emit({"shape_kind": self._tool,
                                  "params": {"x0": float(min(self._drag_start[0], pt[0])),
                                             "y0": float(min(self._drag_start[1], pt[1])),
                                             "x1": float(max(self._drag_start[0], pt[0])),
                                             "y1": float(max(self._drag_start[1], pt[1]))},
                                  "view_axis": self.axis})
            self.update()
        elif self._tool in ("polygon", "quadrilateral") and pt is not None and self._polygon:
            self.roiPreview.emit({"shape_kind": "polygon",
                                  "params": {"points": [[float(x), float(y)]
                                                        for x, y in self._polygon]},
                                  "view_axis": self.axis})

    def mouseReleaseEvent(self, event) -> None:
        if event.button() == Qt.MiddleButton:
            self._pan_start = None
            return
        if self._tool == "annotation":
            was_erase = bool(self._brush_erase)
            self._brush_down = False
            self._brush_erase = False
            self.update()
            self.annotationFinished.emit({"axis": self.axis,
                                          "slice_index": self._slice_index,
                                          "erase": was_erase})
            return
        if self._tool == "freehand":
            points = [[float(x), float(y)] for x, y in self._freehand_points]
            self._freehand_points = []
            self.update()
            if len(points) >= 3:
                self.roiDrawn.emit({"shape_kind": "freehand",
                                    "params": {"points": points},
                                    "view_axis": self.axis})
            return
        if self._tool not in ("rectangle", "ellipse"):
            return
        if self._drag_start is None or self._drag_now is None:
            return
        (x0, y0), (x1, y1) = self._drag_start, self._drag_now
        self._drag_start = None
        self._drag_now = None
        self.update()
        w, h = self._image_size
        x0, x1 = sorted((max(0.0, min(x0, w)), max(0.0, min(x1, w))))
        y0, y1 = sorted((max(0.0, min(y0, h)), max(0.0, min(y1, h))))
        if x1 - x0 < 2 or y1 - y0 < 2:
            return
        if self._tool == "rectangle":
            self.roiDrawn.emit({"shape_kind": "rectangle",
                                "params": {"x0": x0, "y0": y0, "x1": x1, "y1": y1},
                                "view_axis": self.axis})
        else:
            cx, cy = 0.5 * (x0 + x1), 0.5 * (y0 + y1)
            self.roiDrawn.emit({"shape_kind": "ellipse",
                                "params": {"cx": cx, "cy": cy,
                                           "rx": 0.5 * (x1 - x0),
                                           "ry": 0.5 * (y1 - y0)},
                                "view_axis": self.axis})

    def mouseDoubleClickEvent(self, event) -> None:
        if self._tool == "polygon" and len(self._polygon) >= 3:
            self._finish_polygon()

    def _finish_polygon(self) -> None:
        if len(self._polygon) < 3:
            self._polygon.clear()
            self.update()
            return
        points = [[float(x), float(y)] for x, y in self._polygon]
        self._polygon.clear()
        self.update()
        kind = "quadrilateral" if self._tool == "quadrilateral" else "polygon"
        self.roiDrawn.emit({"shape_kind": kind, "params": {"points": points},
                            "view_axis": self.axis})

    def wheelEvent(self, event) -> None:
        factor = 1.15 if event.angleDelta().y() > 0 else 1 / 1.15
        self._zoom = min(max(self._zoom * factor, 0.25), 20.0)
        self.update()

    def keyPressEvent(self, event) -> None:
        if event.key() == Qt.Key_Escape:
            self.cancel_drawing()
            return
        if event.key() in (Qt.Key_Return, Qt.Key_Enter) and self._tool == "polygon":
            self._finish_polygon()
            return
        super().keyPressEvent(event)
