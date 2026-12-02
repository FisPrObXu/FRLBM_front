"""3-D zone preview: isometric, depth-sorted voxel projection of label volumes."""
from __future__ import annotations

import math
from typing import Dict, Optional, Tuple

import numpy as np
from PySide6.QtCore import QPointF, Qt
from PySide6.QtGui import QColor, QPainter, QPen
from PySide6.QtWidgets import QSizePolicy, QWidget


class Preview3DWidget(QWidget):
    def __init__(self, parent=None):
        super().__init__(parent)
        self._labels: Optional[np.ndarray] = None
        self._colors: Dict[int, QColor] = {}
        self._azimuth = 35.0
        self._elevation = 25.0
        self._stride = 2
        self.setMinimumSize(480, 380)
        self.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Expanding)

    def set_labels(self, labels: np.ndarray, colors: Dict[int, QColor],
                   stride: Optional[int] = None) -> None:
        self._labels = np.asarray(labels)
        self._colors = colors
        if stride is not None:
            self._stride = max(1, int(stride))
        self.update()

    def set_view(self, azimuth: float, elevation: float, stride: int) -> None:
        self._azimuth = float(azimuth)
        self._elevation = float(elevation)
        self._stride = max(1, int(stride))
        self.update()

    @property
    def azimuth(self) -> float:
        return self._azimuth

    @property
    def elevation(self) -> float:
        return self._elevation

    @property
    def labels(self):
        return self._labels

    def _limits(self) -> int:
        if self._labels is None:
            return 20000
        return 60000

    def paintEvent(self, event) -> None:
        p = QPainter(self)
        p.fillRect(self.rect(), QColor(22, 22, 26))
        if self._labels is None:
            p.setPen(QPen(QColor(180, 180, 180)))
            p.drawText(self.rect(), Qt.AlignCenter, "No 3D data")
            return
        labels = self._labels
        nz, ny, nx = labels.shape
        stride = self._stride
        while (nz // stride) * (ny // stride) * (nx // stride) > self._limits() and stride < 64:
            stride += 1
        sub = labels[::stride, ::stride, ::stride]
        zz, yy, xx = np.nonzero(sub)
        if zz.size == 0:
            p.setPen(QPen(QColor(220, 120, 120)))
            p.drawText(self.rect(), Qt.AlignCenter, "Current tab is empty")
            return
        values = sub[zz, yy, xx]
        az = math.radians(self._azimuth)
        el = math.radians(self._elevation)
        cx, cy, cz = nx / 2.0, ny / 2.0, nz / 2.0
        xs = (xx - cx)
        ys = (yy - cy)
        zs = (zz - cz)
        # rotate about z then tilt
        rx = xs * math.cos(az) - ys * math.sin(az)
        ry = xs * math.sin(az) + ys * math.cos(az)
        screen_x = rx
        screen_y = zs * math.cos(el) - ry * math.sin(el)
        depth = zs * math.sin(el) + ry * math.cos(el)
        order = np.argsort(depth)
        scale = min(self.width() / (2.2 * max(nx, ny)),
                    self.height() / (2.2 * max(nz, ny))) * stride
        w = self.width() / 2.0
        h = self.height() / 2.0
        p.setPen(Qt.NoPen)
        for i in order:
            color = self._colors.get(int(values[i]))
            if color is None:
                continue
            size = max(1.0, scale * 1.1)
            p.setBrush(color)
            p.drawRect(int(w + screen_x[i] * scale), int(h + screen_y[i] * scale),
                       int(size), int(size))
        p.setPen(QPen(QColor(200, 200, 200)))
        p.drawText(8, 18, "Body Projection stride = %d az = %.0f ° el = %.0f ° shape = %s"
                   % (stride, self._azimuth, self._elevation, list(labels.shape)))
        p.drawText(8, self.height() - 8,
                   "Note: Preview is a lower sample projection, which is used only to view partitions and does not act as a geometry solver.")
