"""Histogram view with draggable class boundaries and uncertainty bands."""
from __future__ import annotations

from typing import List, Optional, Sequence

import numpy as np
from PySide6.QtCore import QPointF, Qt, Signal
from PySide6.QtGui import QColor, QFont, QPainter, QPen
from PySide6.QtWidgets import QSizePolicy, QWidget

from ..core.histogram import Histogram

MARGIN_L = 46
MARGIN_R = 12
MARGIN_T = 18
MARGIN_B = 44


class HistogramView(QWidget):
    """Histogram with separate active and pending boundaries.

    Active thresholds describe the current rock phases.  Pending thresholds
    are only a recommendation/manual preview and never change labels until the
    user presses Apply in the main window.
    """

    boundaryDragged = Signal(int, float)  # pending boundary index, gray value

    def __init__(self, parent=None):
        super().__init__(parent)
        self._hist: Optional[Histogram] = None
        self._active: List[float] = []
        self._pending: List[float] = []
        self._bands: List[tuple] = []
        self._peaks: List[float] = []
        self._class_stats: List[dict] = []
        self._drag_index: Optional[int] = None
        self._log_scale = True
        self.setMinimumHeight(220)
        self.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Fixed)
        self.setMouseTracking(True)

    # -- data ------------------------------------------------------------
    def set_histogram(self, hist: Optional[Histogram],
                      boundaries: Optional[Sequence[float]] = None,
                      bands: Optional[Sequence[tuple]] = None,
                      peaks: Optional[Sequence[float]] = None,
                      active: Optional[Sequence[float]] = None,
                      class_stats: Optional[Sequence[dict]] = None) -> None:
        self._hist = hist
        self._pending = [float(v) for v in (boundaries or [])]
        self._active = [float(v) for v in (active or [])]
        self._bands = list(bands or [])
        self._peaks = [float(v) for v in (peaks or [])]
        self._class_stats = [dict(s) for s in (class_stats or [])]
        self.update()

    def set_data(self, hist: Optional[Histogram], active: Sequence[float],
                 pending: Sequence[float], bands: Sequence[tuple],
                 peaks: Sequence[float], class_stats: Sequence[dict],
                 log_scale: bool) -> None:
        self._hist = hist
        self._active = [float(v) for v in active]
        self._pending = [float(v) for v in pending]
        self._bands = list(bands)
        self._peaks = [float(v) for v in peaks]
        self._class_stats = [dict(s) for s in class_stats]
        self._log_scale = bool(log_scale)
        self.update()

    def set_boundaries(self, boundaries: Sequence[float]) -> None:
        self._pending = [float(v) for v in boundaries]
        self.update()

    def set_log_scale(self, enabled: bool) -> None:
        self._log_scale = bool(enabled)
        self.update()

    @property
    def boundaries(self) -> List[float]:
        return list(self._pending)

    @property
    def active_boundaries(self) -> List[float]:
        return list(self._active)

    # -- mapping ---------------------------------------------------------
    def _plot_rect(self):
        return (MARGIN_L, MARGIN_T + 16,
                max(1, self.width() - MARGIN_L - MARGIN_R),
                max(1, self.height() - MARGIN_T - 16 - MARGIN_B))

    def _gray_to_x(self, gray: float) -> float:
        x, y, w, h = self._plot_rect()
        lo, hi = self._hist.lo, self._hist.hi
        return x + (gray - lo) / max(1e-9, (hi - lo)) * w

    def _x_to_gray(self, pos_x: float) -> float:
        x, y, w, h = self._plot_rect()
        lo, hi = self._hist.lo, self._hist.hi
        frac = min(max((pos_x - x) / float(w), 0.0), 1.0)
        return lo + frac * (hi - lo)

    # -- painting --------------------------------------------------------
    def paintEvent(self, event) -> None:
        p = QPainter(self)
        p.fillRect(self.rect(), QColor(32, 32, 36))
        x, y, w, h = self._plot_rect()
        if self._hist is None or self._hist.total == 0:
            p.setPen(QPen(QColor(170, 170, 170)))
            p.drawText(self.rect(), Qt.AlignCenter, "No Histogram (please draw ROI first and count)")
            return
        # Class background colours and labels.
        boundaries = self._pending or self._active
        edges = [self._hist.lo] + [float(t) for t in boundaries] + [self._hist.hi]
        for i in range(len(edges) - 1):
            bx0 = self._gray_to_x(edges[i])
            bx1 = self._gray_to_x(edges[i + 1])
            stat = self._class_stats[i] if i < len(self._class_stats) else {}
            color = QColor(stat.get("color", "#5dade2"))
            color.setAlpha(28)
            p.fillRect(int(bx0), y, max(1, int(bx1 - bx0)), h, color)
        counts = self._hist.counts.astype(float)
        if self._log_scale:
            scale = np.log10(1.0 + counts)
            ylabel = "log Count"
        else:
            scale = counts
            ylabel = "Count"
        peak = max(1e-9, scale.max())
        p.setPen(QPen(QColor(90, 170, 230)))
        nb = counts.size
        for i in range(nb):
            bx = x + i * w / nb
            bh = scale[i] / peak * h
            p.drawLine(QPointF(bx, y + h), QPointF(bx, y + h - bh))
        for band in self._bands:
            lo = band.get("gray_min", band[0] if isinstance(band, tuple) else 0)
            hi = band.get("gray_max", band[1] if isinstance(band, tuple) else 0)
            rect_x0 = self._gray_to_x(lo)
            rect_x1 = self._gray_to_x(hi)
            p.fillRect(int(rect_x0), y, max(1, int(rect_x1 - rect_x0)), h,
                       QColor(236, 112, 99, 60))
        p.setPen(QPen(QColor(244, 208, 63), 1, Qt.DotLine))
        for gray in self._peaks:
            px = self._gray_to_x(gray)
            p.drawLine(QPointF(px, y), QPointF(px, y + h))
        # Active boundaries: solid green; pending: dashed orange.
        for i, gray in enumerate(self._active):
            p.setPen(QPen(QColor(88, 214, 141), 2, Qt.SolidLine))
            bx = self._gray_to_x(gray)
            p.drawLine(QPointF(bx, y), QPointF(bx, y + h))
            p.drawText(QPointF(bx + 2, y + h - 6), "A%d" % (i + 1))
        for i, gray in enumerate(self._pending):
            p.setPen(QPen(QColor(245, 176, 65), 2, Qt.DashLine))
            bx = self._gray_to_x(gray)
            p.drawLine(QPointF(bx, y), QPointF(bx, y + h))
            p.drawText(QPointF(bx + 2, y + 13 + (i % 2) * 12),
                       "P%d=%d" % (i + 1, int(round(gray))))
        # Stats text on the histogram canvas.
        stats_lines = []
        for i, stat in enumerate(self._class_stats):
            stats_lines.append("C%d=%d(%.1f%%)" % (
                i + 1, int(stat.get("count", 0)),
                float(stat.get("fraction", 0.0)) * 100.0))
        if stats_lines:
            p.setFont(QFont("Segoe UI", 7))
            p.setPen(QPen(QColor(230, 230, 230)))
            p.drawText(x + 4, y + h + 14, "  ".join(stats_lines[:6]))
        p.setPen(QPen(QColor(210, 210, 210)))
        p.drawText(x, y + h + 34, "Greyscale %d" % int(self._hist.lo))
        p.drawText(x + w - 70, y + h + 34, "Greyscale %d" % int(self._hist.hi))
        p.drawText(6, y + 12, ylabel)

    # -- interaction -----------------------------------------------------
    def mousePressEvent(self, event) -> None:
        if self._hist is None or not self._pending:
            return
        pos = event.position()
        best, best_dist = None, 12.0
        for i, gray in enumerate(self._pending):
            d = abs(self._gray_to_x(gray) - pos.x())
            if d < best_dist:
                best, best_dist = i, d
        self._drag_index = best

    def mouseMoveEvent(self, event) -> None:
        if self._hist is None or self._drag_index is None:
            return
        value = self._x_to_gray(event.position().x())
        self._pending[self._drag_index] = value
        self.update()
        self.boundaryDragged.emit(self._drag_index, value)

    def mouseReleaseEvent(self, event) -> None:
        if self._drag_index is not None:
            value = self._x_to_gray(event.position().x())
            self._pending[self._drag_index] = value
            self.boundaryDragged.emit(self._drag_index, value)
        self._drag_index = None
        self.update()
