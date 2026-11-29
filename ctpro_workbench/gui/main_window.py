"""Main workbench window: CT Explorer + Rock Modeler."""
from __future__ import annotations

import os
import hashlib
import json
import shutil
import threading
import time
import uuid
from dataclasses import replace
from datetime import datetime
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
from PySide6.QtCore import Qt, QTimer, QUrl
from PySide6.QtGui import QAction, QColor, QDesktopServices, QKeySequence
from PySide6.QtWidgets import (QAbstractItemView, QApplication, QCheckBox, QColorDialog,
                               QComboBox, QDoubleSpinBox,
                               QFileDialog, QFormLayout, QGroupBox, QHBoxLayout,
                               QHeaderView, QInputDialog, QLabel, QLineEdit, QListWidget,
                               QListWidgetItem, QMainWindow, QMenu, QMessageBox,
                               QProgressDialog, QPushButton, QSlider, QSpinBox,
                               QSplitter, QStatusBar, QTabWidget, QTableWidget,
                               QTableWidgetItem, QTextEdit, QToolBar, QVBoxLayout,
                               QWidget)

from .. import APP_TITLE, DISPLAY_NAME, __version__
from ..core.dataset import DatasetManifest, Volume
from ..core import backend as backend_probe
from ..core.flow import default_regions
from ..core.histogram import (Histogram, integer_phase_ranges, normalize_integer_thresholds,
                              recommend)
from ..core.hydraulic import (DOMAIN_IDS, HYDRAULIC_DOMAINS, PROVENANCE_NAMES,
                              HydraulicError, flatten_bbox_zyx)
from ..core.labels import PHASE_COLORS, RockModel, RockPhase, build_rock_labels
from ..core.selection import (SelectionError, component_at, mask_to_runs,
                              runs_to_mask, select_attenuation_class,
                              selection_stats)
from ..core.pipeline import (PipelineError, build_model_from_histogram, compute_region,
                             compute_structure_region, export_project,
                             phases_from_thresholds, roi_class_counts, roi_histogram)
from ..core.project import Project, ProjectError, create_project
from ..core.resources import measure_budget
from ..core.roi import (PLANE_AXES, PLANE_VIEW_AXIS, ROI, ROIError, ROISet)
from ..core.roi_lifecycle import delete_rois
from ..core.structure_export import export_structure_package
from ..core import native_backend
from ..core.native_backend import NativeBackendError
from .canvas import SliceView
from .dialogs import (ASEDialog, DragonflyImportDialog, HydraulicClearDialog,
                      NewProjectDialog, StructureExportDialog)
from .histogram_view import HistogramView
from .viewer3d import MODES, ThreeDViewModel, Vtk3DView

ANNOTATION_CLASS_COLORS = {
    "Pore candidate": "#5dade2",
    "Attenuation A": "#f5b041",
    "Attenuation B": "#58d68d",
    "Attenuation C": "#af7ac5",
    "High attenuation inclusion": "#e74c3c",
    "Uncertain": "#a6acaf",
}
ANNOTATION_CLASS_IDS = {name: i + 1 for i, name in enumerate(ANNOTATION_CLASS_COLORS)}

HANDOFF_OUT_ROOT = os.path.abspath(os.path.join(
    os.path.dirname(__file__), os.pardir, os.pardir, "exports", "handoff"))
_HANDOFF_BUILDER = None


def _handoff_builder():
    """Reuse scripts/handoff_structure_package.py in-process (no second implementation)."""
    global _HANDOFF_BUILDER
    if _HANDOFF_BUILDER is None:
        import importlib.util
        path = os.path.abspath(os.path.join(
            os.path.dirname(__file__), os.pardir, os.pardir, "scripts",
            "handoff_structure_package.py"))
        if not os.path.isfile(path):
            raise RuntimeError("Hand over package script does not exist: %s" % path)
        spec = importlib.util.spec_from_file_location("ctpro_handoff_builder", path)
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        _HANDOFF_BUILDER = module
    return _HANDOFF_BUILDER
HYDRAULIC_COLORS = {0: "#a6acaf", 1: "#5dade2", 2: "#f5b041",
                    3: "#58d68d", 4: "#7f8c8d", 5: "#ec7063"}


def _preview_budget_voxels() -> int:
    """Resource-derived 3-D preview budget (not an import/analysis cap)."""
    budget = measure_budget(os.getcwd())
    # A surface/preview copy is several times heavier than one source voxel.
    return max(8_000_000, int(max(1, budget.ram_working_bytes) // 64))


def _phase_color(phase) -> QColor:
    try:
        return QColor(phase.color)
    except Exception:  # noqa: BLE001
        return QColor(200, 200, 200)


class WorkbenchWindow(QMainWindow):
    def __init__(self, project: Optional[Project] = None):
        super().__init__()
        self.setWindowTitle("%s — CT Explorer / Rock Modeler" % APP_TITLE)
        self.resize(1500, 940)
        self.project: Optional[Project] = None
        self.volume: Optional[Volume] = None
        self.hist: Optional[Histogram] = None
        self.last_recommendation: Optional[Dict] = None
        self._updating_table = False
        self.current_tool = "navigate"
        self._preview_roi: Optional[ROI] = None
        self._pending_thresholds: List[float] = []
        self._active_thresholds: List[float] = []
        self._last_bands: List[Dict] = []
        self._last_peaks: List[float] = []
        self._annotation_colors = dict(ANNOTATION_CLASS_COLORS)
        self._annotation_dirty = False
        self._pending_annotation: Optional[Dict] = None
        self._build_ui()
        self._build_actions()
        if project is not None:
            self.set_project(project)
        else:
            QTimer.singleShot(0, self.refresh_backend)

    # ------------------------------------------------------------------ UI
    def _build_ui(self) -> None:
        splitter = QSplitter(Qt.Horizontal)
        splitter.addWidget(self._build_left_panel())
        splitter.addWidget(self._build_center_panel())
        splitter.addWidget(self._build_right_panel())
        splitter.setSizes([330, 760, 420])
        self.setCentralWidget(splitter)
        self.setStatusBar(QStatusBar())
        self.statusBar().showMessage("Ready. Please create or open items.")

    def _build_left_panel(self) -> QWidget:
        panel = QWidget()
        layout = QVBoxLayout(panel)

        self.dataset_box = QGroupBox("Dataset")
        data_layout = QVBoxLayout(self.dataset_box)
        self.dataset_label = QLabel("No project loaded")
        self.dataset_label.setWordWrap(True)
        data_layout.addWidget(self.dataset_label)
        self.backend_label = QLabel("Backend: Testing...")
        self.backend_label.setWordWrap(True)
        self.backend_label.setStyleSheet("color: #b9770e;")
        data_layout.addWidget(self.backend_label)
        backend_row = QHBoxLayout()
        self.btn_backend_probe = QPushButton("Retest Backend")
        self.btn_bridge_info = QPushButton("Bridge diagnostics...")
        self.btn_bridge_info.setToolTip(
            "Check bridge status and control counter diagnostic orders; read daily Channel/ROI Here you go. Dragonfly Apply Inline Plugins")
        backend_row.addWidget(self.btn_backend_probe)
        backend_row.addWidget(self.btn_bridge_info)
        backend_row.addStretch(1)
        data_layout.addLayout(backend_row)
        self.btn_backend_probe.clicked.connect(self.refresh_backend)
        self.btn_bridge_info.clicked.connect(self.show_bridge_command)
        layout.addWidget(self.dataset_box)

        import_row = QHBoxLayout()
        self.btn_import_dragonfly = QPushButton("Import from Dragonfly...")
        self.btn_import_dragonfly.setToolTip("List real Channel, create a restricted subset after confirming source and space properties")
        import_row.addWidget(self.btn_import_dragonfly)
        import_row.addStretch(1)
        data_layout.addLayout(import_row)
        self.btn_import_dragonfly.clicked.connect(self.import_from_dragonfly)

        roi_box = QGroupBox("ROI (XY/XZ/YZ Three Directions)")
        roi_layout = QVBoxLayout(roi_box)
        plane_row = QHBoxLayout()
        plane_row.addWidget(QLabel("Draw Plane"))
        self.roi_plane_combo = QComboBox()
        self.roi_plane_combo.addItems(["XY", "XZ", "YZ"])
        self.roi_plane_combo.setToolTip(
            "XY sets depth along Z, XZ along Y, and YZ along X.")
        self.roi_plane_combo.currentTextChanged.connect(self.on_roi_plane_changed)
        plane_row.addWidget(self.roi_plane_combo)
        self.roi_plane_hint = QLabel("")
        self.roi_plane_hint.setWordWrap(True)
        plane_row.addWidget(self.roi_plane_hint, 1)
        self.btn_roi_help = QPushButton("ROI Help")
        self.btn_roi_help.clicked.connect(self.show_roi_help)
        plane_row.addWidget(self.btn_roi_help)
        roi_layout.addLayout(plane_row)

        tools = QHBoxLayout()
        self.btn_navigate = QPushButton("Selection")
        self.btn_rect = QPushButton("Draw Cube")
        self.btn_rect.setToolTip(
            "Drag the square square from the selected XY/XZ/YZ plane; square length equals length,"
            "Generates X/Y/Z index borders with equal cubes.")
        self.btn_rect_cuboid = QPushButton("Draw Cuboid")
        self.btn_rect_cuboid.setToolTip(
            "Free to drag rectangles on the selected plane; three axes may be different in length.")
        self.btn_annotate = QPushButton("Annotation Brush")
        self.btn_annotate.setToolTip(
            "Annotation Mode only: First class/diameter/2D or 3D, then draw, draw, draw, draw, draw, draw, draw, draw, draw, draw, draw, draw, draw, draw, draw, draw, draw, draw, draw, draw, draw, type, type, type, type, type, or 3D in any view"
            "Right-click erases; the left key is also erased after ticking ” Left-key = Erasing Mode ”. Middle-key smoothing, rolling-wheel scaling;"
            "The mouse is released to save a thin brush.")
        for btn in (self.btn_navigate, self.btn_rect, self.btn_rect_cuboid,
                    self.btn_annotate):
            btn.setCheckable(True)
            tools.addWidget(btn)
        self.btn_navigate.setChecked(True)
        roi_layout.addLayout(tools)
        self.btn_navigate.clicked.connect(lambda: self.set_tool("navigate"))
        self.btn_rect.clicked.connect(lambda: self.set_tool("rectangle"))
        self.btn_rect_cuboid.clicked.connect(lambda: self.set_tool("rectangle_cuboid"))
        self.btn_annotate.clicked.connect(lambda: self.set_tool("annotation"))

        fixed_row = QHBoxLayout()
        fixed_row.addWidget(QLabel("Current slice on the perpendicular axis"))
        self.fixed_index_spin = QSpinBox()
        self.fixed_index_spin.setRange(0, 0)
        self.fixed_index_spin.valueChanged.connect(self.on_fixed_index_changed)
        fixed_row.addWidget(self.fixed_index_spin)
        self.fixed_axis_label = QLabel("Z")
        fixed_row.addWidget(self.fixed_axis_label)
        roi_layout.addLayout(fixed_row)

        z_row = QHBoxLayout()
        self.z_start_spin = QSpinBox(); self.z_start_spin.setRange(0, 999999)
        self.z_end_spin = QSpinBox(); self.z_end_spin.setRange(1, 1000000)
        self.normal_start_label = QLabel("Start slice")
        self.normal_end_label = QLabel("End slice (exclusive)")
        z_row.addWidget(self.normal_start_label); z_row.addWidget(self.z_start_spin)
        z_row.addWidget(self.normal_end_label); z_row.addWidget(self.z_end_spin)
        roi_layout.addLayout(z_row)
        self.roi_name_edit = QLabel("Draw a shape, then set its depth to create a 3D ROI.")
        roi_layout.addWidget(self.roi_name_edit)

        annot_row = QHBoxLayout()
        annot_row.addWidget(QLabel("Annotation Class"))
        self.annotation_label = QComboBox()
        self.annotation_label.setEditable(True)
        self.annotation_label.addItems(list(ANNOTATION_CLASS_COLORS.keys()))
        self.annotation_label.setToolTip(
            "Category names may be edited; they may not be automatically written as mineral names only as monitoring training labels.")
        self.annotation_label.currentTextChanged.connect(
            lambda _text: self._apply_brush_radius())
        annot_row.addWidget(self.annotation_label, 1)
        self.btn_annotation_color = QPushButton("Colour...")
        self.btn_annotation_color.setToolTip("Change the colour of the current label category")
        self.btn_annotation_color.clicked.connect(self.choose_annotation_color)
        annot_row.addWidget(self.btn_annotation_color)
        self.btn_annotation_help = QPushButton("Brush Help")
        self.btn_annotation_help.clicked.connect(self.show_brush_help)
        annot_row.addWidget(self.btn_annotation_help)
        roi_layout.addLayout(annot_row)

        brush_row = QHBoxLayout()
        brush_row.addWidget(QLabel("Brush diameter (voxels)"))
        self.brush_spin = QSpinBox()
        self.brush_spin.setRange(1, 256)
        self.brush_spin.setValue(5)
        self.brush_spin.valueChanged.connect(self._apply_brush_radius)
        brush_row.addWidget(self.brush_spin)
        self.brush_size_label = QLabel("")
        brush_row.addWidget(self.brush_size_label, 1)
        roi_layout.addLayout(brush_row)
        brush_mode_row = QHBoxLayout()
        self.brush_mode_combo = QComboBox()
        self.brush_mode_combo.addItems(["2D Current Slice", "3D volume"])
        self.brush_mode_combo.setToolTip("Default 2D; 3D is written only at the depth set, without crowding out the whole volume.")
        self.brush_mode_combo.currentTextChanged.connect(self._apply_brush_radius)
        brush_mode_row.addWidget(self.brush_mode_combo)
        brush_mode_row.addWidget(QLabel("Brush depth (voxels)"))
        self.brush_depth_spin = QSpinBox()
        self.brush_depth_spin.setRange(1, 512)
        self.brush_depth_spin.setValue(1)
        self.brush_depth_spin.valueChanged.connect(self._apply_brush_radius)
        brush_mode_row.addWidget(self.brush_depth_spin)
        roi_layout.addLayout(brush_mode_row)
        self.annotation_erase_toggle = QCheckBox("Left = Eraser Mode")
        self.annotation_erase_toggle.setToolTip(
            "Left drags and removes the note after the ticking; left draws when not ticking, and right always erases.")
        roi_layout.addWidget(self.annotation_erase_toggle)
        provenance_row = QHBoxLayout()
        provenance_row.addWidget(QLabel("Annotation Source"))
        self.annotation_provenance_combo = QComboBox()
        for _key in (1, 2, 3):
            self.annotation_provenance_combo.addItem(PROVENANCE_NAMES[_key], _key)
        self.annotation_provenance_combo.setToolTip(
            "manual_confirmed has the highest priority; weak labels can use lower training weights.")
        provenance_row.addWidget(self.annotation_provenance_combo, 1)
        provenance_row.addWidget(QLabel("Training Weight"))
        self.annotation_weight_spin = QDoubleSpinBox()
        self.annotation_weight_spin.setRange(0.01, 1.0)
        self.annotation_weight_spin.setDecimals(2)
        self.annotation_weight_spin.setValue(1.0)
        provenance_row.addWidget(self.annotation_weight_spin)
        roi_layout.addLayout(provenance_row)
        self.roi_list = QListWidget()
        self.roi_list.setSelectionMode(QAbstractItemView.ExtendedSelection)
        self.roi_list.setContextMenuPolicy(Qt.CustomContextMenu)
        self.roi_list.customContextMenuRequested.connect(self._roi_list_context_menu)
        self.roi_delete_action = QAction(self.roi_list)
        self.roi_delete_action.setShortcut(QKeySequence.Delete)
        self.roi_delete_action.setShortcutContext(Qt.WidgetWithChildrenShortcut)
        self.roi_delete_action.triggered.connect(self.delete_selected_rois)
        self.roi_list.addAction(self.roi_delete_action)
        roi_layout.addWidget(self.roi_list)
        roi_btns = QHBoxLayout()
        self.btn_undo = QPushButton("Undo")
        self.btn_copy = QPushButton("Copy")
        self.btn_delete = QPushButton("Delete")
        for btn in (self.btn_undo, self.btn_copy, self.btn_delete):
            roi_btns.addWidget(btn)
        roi_layout.addLayout(roi_btns)
        self.btn_undo.clicked.connect(self.undo_roi)
        self.btn_copy.clicked.connect(self.duplicate_roi)
        self.btn_delete.clicked.connect(self.delete_roi)
        annot_undo_row = QHBoxLayout()
        self.btn_annotation_undo = QPushButton("Undo Stroke")
        self.btn_annotation_redo = QPushButton("Redo Stroke")
        self.btn_annotation_undo.clicked.connect(self.undo_annotation_stroke)
        self.btn_annotation_redo.clicked.connect(self.redo_annotation_stroke)
        annot_undo_row.addWidget(self.btn_annotation_undo)
        annot_undo_row.addWidget(self.btn_annotation_redo)
        roi_layout.addLayout(annot_undo_row)
        self.btn_roi_to_dragonfly = QPushButton("Create ROI in Dragonfly...")
        self.btn_roi_to_dragonfly.setToolTip("Put Current ROI It’s... XY Dum and Z semi-open map back source Channel")
        self.btn_roi_to_dragonfly.clicked.connect(self.send_roi_to_dragonfly)
        roi_layout.addWidget(self.btn_roi_to_dragonfly)
        layout.addWidget(roi_box)

        view_box = QGroupBox("Show windows")
        vform = QFormLayout(view_box)
        self.window_min = QDoubleSpinBox(); self.window_min.setRange(-1e6, 1e9); self.window_min.setDecimals(1)
        self.window_max = QDoubleSpinBox(); self.window_max.setRange(-1e6, 1e9); self.window_max.setDecimals(1)
        self.show_rock = QCheckBox("Rock-to-rock.")
        self.show_hydraulic = QCheckBox("Hydraulic structure supersizing")
        self.show_hydraulic.setToolTip(
            "Default closes; the applied hydro-area colour and yellow selection preview is displayed only after the ticking."
            "Hide both when closing; RF training area does not participate in the 2D fill display.")
        self.axis_up = QCheckBox("Axle Up (Y ⁇ / Z ⁇ )")
        self.axis_up.setChecked(True)
        self.axis_up.setToolTip("Tick the vertical coordinates of the two-dimensional view upwards to match the 3-D Z upwards; the uncheck shows down by array line")
        self.show_rock.setChecked(True)
        self.show_hydraulic.setChecked(False)
        self.window_min.setValue(0); self.window_max.setValue(65535)
        vform.addRow("Low Greyscale", self.window_min)
        vform.addRow("Grey Ceiling", self.window_max)
        vform.addRow(self.show_rock)
        vform.addRow(self.show_hydraulic)
        vform.addRow(self.axis_up)
        self.window_min.valueChanged.connect(self.refresh_views)
        self.window_max.valueChanged.connect(self.refresh_views)
        self.show_rock.stateChanged.connect(self.refresh_views)
        self.show_hydraulic.stateChanged.connect(self.refresh_views)
        self.axis_up.stateChanged.connect(self.refresh_views)
        layout.addWidget(view_box)
        layout.addStretch(1)
        return panel

    def _build_center_panel(self) -> QWidget:
        tabs = QTabWidget()
        self.views: Dict[str, SliceView] = {}
        self.sliders: Dict[str, QSlider] = {}
        for axis, label in (("z", "XY"), ("y", "XZ"), ("x", "YZ")):
            page = QWidget()
            vbox = QVBoxLayout(page)
            view = SliceView(axis)
            view.roiDrawn.connect(self.on_roi_drawn)
            view.roiPreview.connect(self.on_roi_preview)
            view.annotationPainted.connect(
                lambda payload, ax=axis: self.on_annotation_painted(ax, payload))
            view.annotationFinished.connect(
                lambda payload, ax=axis: self.finish_annotation_stroke(ax, payload))
            view.sliceClicked.connect(
                lambda payload, ax=axis: self.on_slice_clicked(ax, payload))
            view.hoverInfo.connect(self.statusBar().showMessage)
            slider = QSlider(Qt.Horizontal)
            slider.setRange(0, 0)
            slider.valueChanged.connect(lambda value, ax=axis: self.on_slice_changed(ax, value))
            view.sliceRequested.connect(slider.setValue)
            self.views[axis] = view
            self.sliders[axis] = slider
            vbox.addWidget(view, 1)
            vbox.addWidget(slider)
            tabs.addTab(page, "%s View" % label)
        preview_page = QWidget()
        pv = QVBoxLayout(preview_page)
        controls = QHBoxLayout()
        self.preview_mode_combo = QComboBox()
        self.preview_mode_combo.addItems(list(MODES))
        self.preview_mode_combo.setToolTip("Greyscale / triangulation slices can also be viewed without partitioning")
        self.preview_stride_spin = QSpinBox()
        self.preview_stride_spin.setRange(1, 16)
        self.preview_stride_spin.setValue(2)
        self.preview_opacity_slider = QSlider(Qt.Horizontal)
        self.preview_opacity_slider.setRange(5, 100)
        self.preview_opacity_slider.setValue(35)
        self.preview_opacity_slider.setFixedWidth(90)
        self.btn_preview_refresh = QPushButton("Refresh 3D")
        self.btn_preview_reset = QPushButton("Reset Camera")
        controls.addWidget(QLabel("Show"))
        controls.addWidget(self.preview_mode_combo)
        controls.addWidget(QLabel("Sampling Step"))
        controls.addWidget(self.preview_stride_spin)
        controls.addWidget(QLabel("Opacity"))
        controls.addWidget(self.preview_opacity_slider)
        controls.addWidget(self.btn_preview_refresh)
        controls.addWidget(self.btn_preview_reset)
        controls.addStretch(1)
        clip_row = QHBoxLayout()
        self.preview_clip_axis = QComboBox()
        self.preview_clip_axis.addItems(["Z (Standpoint)", "Y (line)", "X(column)"])
        self.preview_clip_lo = QDoubleSpinBox()
        self.preview_clip_hi = QDoubleSpinBox()
        for spin, value in ((self.preview_clip_lo, 0.0), (self.preview_clip_hi, 1.0)):
            spin.setRange(0.0, 1.0)
            spin.setSingleStep(0.05)
            spin.setDecimals(2)
            spin.setValue(value)
            spin.setFixedWidth(70)
        self.btn_preview_clip = QPushButton("Apply Crop")
        self.btn_preview_clip_reset = QPushButton("Clear Crop")
        self.btn_preview_clip.setToolTip("Decline only by current axis; switch the axis direction automatically removes the other axes")
        self.preview_clip_hint = QLabel(
            "Deciding range 0–1:0 = beginning end, 1 = end; default 0–1 indicates inflexibility, 0.5 is in the middle.")
        self.preview_clip_hint.setWordWrap(True)
        clip_row.addWidget(QLabel("Crop Axis"))
        clip_row.addWidget(self.preview_clip_axis)
        clip_row.addWidget(QLabel("Start (0-1)"))
        clip_row.addWidget(self.preview_clip_lo)
        clip_row.addWidget(QLabel("Stop (0-1)"))
        clip_row.addWidget(self.preview_clip_hi)
        clip_row.addWidget(self.btn_preview_clip)
        clip_row.addWidget(self.btn_preview_clip_reset)
        clip_row.addStretch(1)
        self.preview_status = QLabel("Open a project to view intensities or orthogonal slices. After segmentation, you can display structure phases and hydraulic domains.")
        self.preview_status.setWordWrap(True)
        self.viewer3d = Vtk3DView()
        self.viewer3d.renderError.connect(self._on_render_error)
        pv.addLayout(controls)
        pv.addLayout(clip_row)
        pv.addWidget(self.preview_clip_hint)
        pv.addWidget(self.viewer3d, 1)
        pv.addWidget(self.preview_status)
        self.btn_preview_refresh.clicked.connect(lambda: self.refresh_3d(force=True))
        self.btn_preview_reset.clicked.connect(self.reset_camera_3d)
        self.preview_mode_combo.currentIndexChanged.connect(lambda _: self.refresh_3d(force=True))
        self.preview_stride_spin.valueChanged.connect(lambda _: self.refresh_3d(force=True))
        self.preview_opacity_slider.valueChanged.connect(lambda _: self.refresh_3d(force=True))
        self.btn_preview_clip.clicked.connect(self.apply_clip_3d)
        self.btn_preview_clip_reset.clicked.connect(self.reset_clip_3d)
        # Switching the cut axis applies the current 0–1 range immediately and
        # clears the previous axis, so X/Y/Z clips cannot silently accumulate.
        self.preview_clip_axis.currentIndexChanged.connect(
            lambda _index: self.apply_clip_3d())
        self.preview_tab_index = tabs.addTab(preview_page, "3D Preview")
        tabs.currentChanged.connect(self._on_tab_changed)
        self.tabs = tabs
        return tabs

    def _on_tab_changed(self, index: int) -> None:
        axis_by_index = {0: "z", 1: "y", 2: "x"}
        if index in axis_by_index:
            self.refresh_view(axis_by_index[index])
            return
        if index == getattr(self, "preview_tab_index", -1):
            self.refresh_3d()

    def _verify_bridge_object_access(self, status):
        """Use a real list_channels request as the object-read proof.

        A plugin session may be UI-ready but not yet have ``object_access_ok`` in
        its capabilities file until it has read a native object.  Without this
        step the GUI shows only ”connected; objects not validated” even though the plugin works .
        """
        if not (status.transport_connected and status.ui_context_ok
                and not status.object_access_ok):
            return status
        try:
            client = backend_probe.active_bridge_client(timeout=8.0)
            client.request("list_channels", {})
            refreshed = backend_probe.bridge_status(probe=True, timeout=8.0)
            if refreshed.get("object_access_ok"):
                return replace(
                    status, kind="dragonfly_native_ready",
                    label="Dragonfly Native Available (Communication + Context + Object Validation)",
                    evidence="bridge_handshake_ui_context_and_object_access",
                    object_access_ok=True, native_backend_ready=True,
                    bridge=refreshed)
        except Exception as exc:  # noqa: BLE001
            status = replace(status, detail=status.detail + ";object reading authentication failed: %s"
                             % exc)
        return status

    def refresh_backend(self) -> None:
        status = backend_probe.current(refresh=True)
        status = self._verify_bridge_object_access(status)
        self.backend_status = status
        self.backend_label.setText(status.ui_text())
        bridge = status.bridge or {}
        flags = ("Communication = %s Context  ⁇ UI = %s Object Read %s  ⁇  Original %s"
                 % ("OK" if status.transport_connected else "Yes",
                    "OK" if status.ui_context_ok else "Yes",
                    "OK" if status.object_access_ok else "Unverified",
                    "OK" if status.native_backend_ready else "Yes"))
        tooltip = "%s｜%s\n%s" % (status.detail, status.evidence, flags)
        if bridge.get("state"):
            tooltip += "\n Bridge State: %s (%s)" % (bridge.get("state"),
                                              bridge.get("detail", ""))
        if bridge.get("load_command"):
            tooltip += "\n Load Command: %s" % bridge["load_command"]
        self.backend_label.setToolTip(tooltip)
        if status.native_backend_ready:
            color = "#1e8449"
        elif status.transport_connected or status.is_dragonfly:
            color = "#b9770e"
        else:
            color = "#b03a2e"
        self.backend_label.setStyleSheet("color: %s;" % color)
        self.statusBar().showMessage("%s｜%s" % (status.ui_text(), flags), 10000)

    def show_bridge_command(self) -> None:
        try:
            client = backend_probe.dragonfly_bridge.BridgeClient(create=True)
            command = client.load_command
            status = client.status(probe=False)
        except Exception as exc:  # noqa: BLE001
            QMessageBox.warning(self, "Dragonfly Bridge", "Could not create a bridge session: %s" % exc)
            return
        QApplication.clipboard().setText(command)
        QMessageBox.information(
            self, "Dragonfly Bridge Diagnostics",
            "Bridge status: %s (%s)\n\n"
            "For routine Channel and ROI access, start FRLBM Native Bridge from the "
            "Dragonfly Utilities menu. The console command below is for diagnostics. "
            "It has been copied to the clipboard.\n\n%s\n\n"
            "Native operations require a verified UI context and object access."
            % (status.get("state"), status.get("detail"), command))

    def _init_view3d_model(self) -> None:
        if self.volume is None:
            self.view3d_model = None
            return
        if self.project is not None and len(self.project.rois):
            self.view3d_bbox = self.project.rois.bbox_volume()
            self.view3d_auto_crop = False
        else:
            # No ROI yet: show a resource-derived centre window instead of
            # refusing or scanning the whole volume. This is a preview budget,
            # never an import or analysis limit.
            nz, ny, nx = self.volume.shape
            cap = max(32, int(round(_preview_budget_voxels() ** (1.0 / 3.0))))
            size = (min(cap, nz), min(cap, ny), min(cap, nx))
            starts = ((nz - size[0]) // 2, (ny - size[1]) // 2, (nx - size[2]) // 2)
            self.view3d_bbox = (starts[0], starts[0] + size[0],
                                starts[1], starts[1] + size[1],
                                starts[2], starts[2] + size[2])
            self.view3d_auto_crop = True
        z0, z1, y0, y1, x0, x1 = self.view3d_bbox
        shape = (z1 - z0, y1 - y0, x1 - x0)
        self.view3d_model = ThreeDViewModel(shape, self.volume.manifest.spacing_m_xyz)
        if self.project is not None and self.project.view3d and not getattr(
                self, "_view3d_reloading", False):
            try:
                self.view3d_model.apply_state(self.project.view3d)
            except Exception as exc:  # noqa: BLE001
                self.statusBar().showMessage("3D view restored: %s" % exc, 8000)

    def _reload_view3d_bounds(self) -> None:
        """Rebuild the 3-D bbox after ROI changes and refit the camera."""
        if self.volume is None:
            return
        self._view3d_reloading = True
        try:
            self._init_view3d_model()
        finally:
            self._view3d_reloading = False
        self._view3d_camera_ready = False
        self._view3d_pending_camera = False
        if self.project is not None:
            self.refresh_3d(force=True)

    def _on_render_error(self, message: str) -> None:
        self.preview_status.setText("3D rendering failed: %s" % message)
        self.statusBar().showMessage("3D rendering failed: %s" % message, 12000)

    def _roi_masks_for_view(self, shape, bbox):
        """Per-ROI boolean masks cropped to the current 3-D bbox (no full-volume alloc)."""
        if self.project is None or not len(self.project.rois):
            return []
        z0, z1, y0, y1, x0, x1 = bbox
        out = []
        ny, nx = self.volume.shape[1], self.volume.shape[2]
        for roi in self.project.rois.rois:
            try:
                rx0, ry0, rx1, ry1 = roi.bbox_xy((1, ny, nx))
            except Exception:  # noqa: BLE001
                continue
            full = np.zeros((z1 - z0, y1 - y0, x1 - x0), dtype=bool)
            rz0, rz1 = roi.z_bounds(self.volume.shape)
            zs, ze = max(z0, rz0), min(z1, rz1)
            if ze <= zs:
                continue
            ys, ye = max(y0, ry0), min(y1, ry1)
            xs, xe = max(x0, rx0), min(x1, rx1)
            if ye <= ys or xe <= xs:
                continue
            for z in range(zs, ze):
                sub = roi.mask_at_z(z, ny, nx)[ys:ye, xs:xe]
                full[z - z0, ys - y0:ye - y0, xs - x0:xe - x0] |= sub
            out.append((roi, full))
        return out

    def refresh_3d(self, force: bool = False) -> None:
        viewer = self.viewer3d
        if self.project is None or self.volume is None:
            viewer.clear_scene()
            self.preview_status.setText("No project loaded. Create or open one from the File menu.")
            return
        if not viewer.available:
            self.preview_status.setText(
                "3D rendering not available: %s (other functions are not affected)" % getattr(viewer, "last_error", "Unknown error"))
            return
        if getattr(self, "view3d_model", None) is None:
            self._init_view3d_model()
        model = self.view3d_model
        z0, z1, y0, y1, x0, x1 = self.view3d_bbox
        voxels = (z1 - z0) * (y1 - y0) * (x1 - x0)
        preview_limit = _preview_budget_voxels()
        if voxels > preview_limit:
            self.preview_status.setText(
                "ROI Encirclement Box %.1fM bodyware, exceeding the 3-D preview budget of the current machine %.1fM"
                "(calculated from available memory, not import caps); please increase step, cut or shrink ROI."
                "Quantitative analysis, segment export and complete Channel export are not subject to this preview budget."
                % (voxels / 1e6, preview_limit / 1e6))
            return
        model.set_stride(self.preview_stride_spin.value())
        mode = self.preview_mode_combo.currentText()
        model.set_mode(mode)
        if mode in ("Structure partitions", "Hydraulic Domains") and not len(self.project.rois):
            # Do not leave the previous ROI/phase surfaces on screen after the
            # last ROI is deleted.  There is no region to paint, so clear and
            # explain instead of reusing a stale scene.
            viewer.clear_scene()
            self.preview_status.setText(
                "Not yet. ROI _Other Organiser XY View Draw Cube ROI , re-apply the rock-phase partition."
                "The old 3D scene has been cleared to avoid showing expired ROI.")
            return
        cz0, cz1 = model.index_range("z")
        cy0, cy1 = model.index_range("y")
        cx0, cx1 = model.index_range("x")
        fallback_note = ""
        try:
            if mode in ("Greyscale", "Triangular slices"):
                block = self.volume.read(z0 + cz0, z0 + cz1, y0 + cy0, y0 + cy1,
                                         x0 + cx0, x0 + cx1)
                model.has_gray = True
                viewer.show_gray(block, model,
                                 opacity=self.preview_opacity_slider.value() / 100.0)
                kind = mode
            elif not self.project.model.phases:
                # A new ROI often exists before the first phase segmentation.
                # Show a gray volume in the current ROI bbox instead of leaving
                # the 3-D page blank; structure/flow is only available after
                # "Recommend Thresholds"+ "Application to rock phase".
                block = self.volume.read(z0 + cz0, z0 + cz1, y0 + cy0, y0 + cy1,
                                         x0 + cx0, x0 + cx1)
                model.has_gray = True
                model.has_labels = False
                viewer.show_gray(block, model,
                                 opacity=self.preview_opacity_slider.value() / 100.0)
                kind = "Greyscale (no partition retreat)"
                fallback_note = ("⁇  has not yet produced a rock phase partition, which has been receded to show a greyscale;"
                                 "The application of the rock phase allows the conversion of structural partitions.")
            else:
                region = compute_structure_region(self.volume, self.project.rois,
                                                  self.project.model)
                if mode == "Hydraulic Domains":
                    labels = np.asarray(
                        self.project.hydraulic_map().labels_for_bbox(
                            region["bbox_zyx_half_open"]), dtype=np.uint8).copy()
                    labels[~np.asarray(region["roi_mask"], dtype=bool)] = 0
                    colors = {k: QColor(v) for k, v in HYDRAULIC_COLORS.items()}
                    kind = "Hydraulic structure (0 = unencumbered)"
                else:
                    labels = region["rock_labels"]
                    colors = {p.phase_id: _phase_color(p) for p in self.project.model.phases}
                    kind = "Structure partitions"
                labels = labels[cz0:cz1, cy0:cy1, cx0:cx1]
                model.has_labels = True
                viewer.show_labels(labels, model, colors)
            for roi, mask in self._roi_masks_for_view(model.sliced_shape(),
                                                      (z0 + cz0, z0 + cz1, y0 + cy0,
                                                       y0 + cy1, x0 + cx0, x0 + cx1)):
                viewer.show_roi_surface(mask, model,
                                        QColor(roi.color) if roi.color else QColor("#f1c40f"))
            # camera scale: first build fits the real extent (metres), later builds
            # keep the user camera; a saved camera from project.json wins once.
            if getattr(self, "_view3d_pending_camera", False):
                viewer.apply_camera(model.camera_state())
                self._view3d_pending_camera = False
                self._view3d_camera_ready = True
            elif not getattr(self, "_view3d_camera_ready", False):
                cam = viewer.current_camera()
                if cam and cam.get("position"):
                    model.set_camera_state(cam)
                    self._view3d_camera_ready = True
                else:
                    viewer.apply_camera(model.camera_state())
            else:
                viewer.apply_camera(model.camera_state())
        except Exception as exc:  # noqa: BLE001
            # A failed rebuild must not leave an old ROI/phase scene visible.
            viewer.clear_scene()
            self.preview_status.setText("3D refresh failed: %s: %s"
                                        % (type(exc).__name__, exc))
            return
        extent = model.physical_extent_m()
        crop_note = ""
        if getattr(self, "view3d_auto_crop", False):
            crop_note = ("⁇  Undefined ROI: Show the volume centre window z=[%d, %d] y=[%d, %d] x=[%d, %d];"
                         "Draws ROI and automatically switches to ROI surrounding box."
                         % (z0, z1, y0, y1, x0, x1))
        self.preview_status.setText(
            "%s Show Zenium shape = %s (Screeching x step long) %d ), physical range x = %.3f – %.3f mm ，"
            "y=%.3f–%.3f mm，z=%.3f–%.3f mm；ROI Z=[%d,%d)。%s%s"
            "The view shows that the specific drop samples are not affected by quantitative analysis and export."
            % (kind, list(model.displayed_shape()), model.stride,
               extent["x"][0] * 1e3, extent["x"][1] * 1e3,
               extent["y"][0] * 1e3, extent["y"][1] * 1e3,
               extent["z"][0] * 1e3, extent["z"][1] * 1e3, z0, z1,
               crop_note, fallback_note))

    def reset_camera_3d(self) -> None:
        if getattr(self, "view3d_model", None) is None:
            return
        self.viewer3d.reset_camera()
        cam = self.viewer3d.current_camera()
        if cam and cam.get("position"):
            self.view3d_model.set_camera_state(cam)
            self._view3d_camera_ready = True
            self.preview_status.setText("Camera reset to frame the current scene.")

    def apply_clip_3d(self) -> None:
        if getattr(self, "view3d_model", None) is None:
            return
        axis = {"Z (Standpoint)": "z", "Y (line)": "y", "X(column)": "x"}[
            self.preview_clip_axis.currentText()]
        lo = self.preview_clip_lo.value()
        hi = self.preview_clip_hi.value()
        try:
            self.view3d_model.set_clip(axis, lo, hi)
            # The UI edits one axis at a time.  Reset the other axes so a prior
            # Z clip does not silently remain active when the user switches to X/Y.
            for other in ("z", "y", "x"):
                if other != axis:
                    self.view3d_model.set_clip(other, 0.0, 1.0)
        except Exception as exc:  # noqa: BLE001
            QMessageBox.warning(self, "Discretion invalid", str(exc))
            return
        self.refresh_3d(force=True)

    def reset_clip_3d(self) -> None:
        if getattr(self, "view3d_model", None) is None:
            return
        self.view3d_model.reset_clip()
        self.preview_clip_lo.setValue(0.0)
        self.preview_clip_hi.setValue(1.0)
        self.refresh_3d(force=True)

    def _preview_if_active(self) -> None:
        if getattr(self, "tabs", None) is not None and \
                self.tabs.currentIndex() == self.preview_tab_index:
            self.refresh_3d(force=True)

    def _build_right_panel(self) -> QWidget:
        panel = QWidget()
        layout = QVBoxLayout(panel)
        phase_page = QWidget()
        phase_page_layout = QVBoxLayout(phase_page)

        hist_box = QGroupBox("Grey Histogram & Threshold Recommended")
        hist_layout = QVBoxLayout(hist_box)
        self.hist_view = HistogramView()
        self.hist_view.boundaryDragged.connect(self.on_boundary_dragged)
        hist_layout.addWidget(self.hist_view)
        ctrl = QHBoxLayout()
        self.algorithm_combo = QComboBox()
        self.algorithm_combo.addItems(["multi_otsu", "gmm"])
        self.classes_spin = QSpinBox(); self.classes_spin.setRange(2, 12); self.classes_spin.setValue(3)
        self.btn_recommend = QPushButton("Recommend Thresholds")
        self.btn_apply = QPushButton("Apply to Rock Phases")
        ctrl.addWidget(QLabel("Algorithm")); ctrl.addWidget(self.algorithm_combo)
        ctrl.addWidget(QLabel("Number of Classes")); ctrl.addWidget(self.classes_spin)
        ctrl.addWidget(self.btn_recommend); ctrl.addWidget(self.btn_apply)
        hist_layout.addLayout(ctrl)
        manual_row = QHBoxLayout()
        manual_row.addWidget(QLabel("Manual Thresholds (integer, half-open intervals)"))
        self.manual_thresholds_edit = QLineEdit()
        self.manual_thresholds_edit.setPlaceholderText("For example, 12,000,24,000 means 3 categories; quantity must = number of categories-1")
        manual_row.addWidget(self.manual_thresholds_edit, 1)
        self.btn_manual_apply = QPushButton("Apply Manual Thresholds")
        manual_row.addWidget(self.btn_manual_apply)
        hist_layout.addLayout(manual_row)
        self.log_check = QCheckBox("Histogram logarithmic")
        self.log_check.setChecked(True)
        hist_layout.addWidget(self.log_check)
        self.rec_label = QLabel("Not recommended. Click ” Recommend Thresholds ” after drawing ROI.")
        self.rec_label.setWordWrap(True)
        hist_layout.addWidget(self.rec_label)
        self.threshold_state_label = QLabel("Activity thresholds: None; thresholds to be confirmed: none")
        self.threshold_state_label.setWordWrap(True)
        hist_layout.addWidget(self.threshold_state_label)
        self.btn_recommend.clicked.connect(self.run_recommendation)
        self.btn_apply.clicked.connect(self.apply_boundaries)
        self.btn_manual_apply.clicked.connect(self.apply_manual_thresholds)
        self.log_check.toggled.connect(
            lambda checked: self.hist_view.set_log_scale(bool(checked)))
        phase_page_layout.addWidget(hist_box)

        phase_box = QGroupBox("Rock sill (attenuation class/ mineral candidate)")
        phase_layout = QVBoxLayout(phase_box)
        self.phase_table = QTableWidget(0, 8)
        self.phase_table.setHorizontalHeaderLabels(
            ["Name", "Low Greyscale", "Grey Ceiling", "Voxel count", "Volume %",
             "Algorithm", "Confidence", "Verify Status/Colour"])
        self.phase_table.horizontalHeader().setSectionResizeMode(QHeaderView.Stretch)
        self.phase_table.itemChanged.connect(self.on_phase_item_changed)
        phase_layout.addWidget(self.phase_table)
        phase_btns = QHBoxLayout()
        self.btn_add_phase = QPushButton("Add")
        self.btn_del_phase = QPushButton("Delete")
        self.btn_merge_phase = QPushButton("Merge")
        self.btn_split_phase = QPushButton("Split")
        for btn in (self.btn_add_phase, self.btn_del_phase, self.btn_merge_phase,
                    self.btn_split_phase):
            phase_btns.addWidget(btn)
        phase_layout.addLayout(phase_btns)
        self.btn_add_phase.clicked.connect(self.add_phase)
        self.btn_del_phase.clicked.connect(self.remove_phase)
        self.btn_merge_phase.clicked.connect(self.merge_phases)
        self.btn_split_phase.clicked.connect(self.split_phase)
        phase_page_layout.addWidget(phase_box, 1)

        self.right_tabs = QTabWidget()
        self.right_tabs.addTab(phase_page, "Rock Phases and Thresholds")
        self.hydraulic_tab_index = self.right_tabs.addTab(
            self._build_hydraulic_page(), "Hydraulic Domains")
        self.right_tabs.addTab(self._build_native_page(), "Dragonfly Native")
        self.right_tabs.currentChanged.connect(self._on_right_tab_changed)
        layout.addWidget(self.right_tabs, 1)

        flow_box = QGroupBox("Delivery")
        flow_layout = QVBoxLayout(flow_box)
        self.btn_export_b = QPushButton("Export Structure Package…")
        self.btn_export_b.setToolTip(
            "Unified delivery portal: Select ROI range and by default generate ZIP+ with the same name SHA256;"
            "The same content is re-exported to reuse the validated package.")
        self.btn_view_recent = QPushButton("View Recent Delivery...")
        self.btn_view_recent.setToolTip("View the last verifiable delivery of ZIP, Hash and path.")
        flow_layout.addWidget(self.btn_export_b)
        flow_layout.addWidget(self.btn_view_recent)
        self.btn_export_b.clicked.connect(self.open_export_for_b_dialog)
        self.btn_view_recent.clicked.connect(self.view_recent_delivery)
        hint = QLabel("The package consists of original ROI greyscale, package, ROI mask, structure partition, pore candidate,"
                      "Hydrological structure domain, spatial coordinates, partition parameters, evidentiary status and Hash;"
                      "phi/K or fluid parameters are not required. Local packs are not equal to transfers to B.")
        hint.setWordWrap(True)
        flow_layout.addWidget(hint)
        layout.addWidget(flow_box)
        return panel

    def _build_hydraulic_page(self) -> QWidget:
        page = QWidget()
        form = QFormLayout(page)
        self.hyd_domain_combo = QComboBox()
        for domain_id in DOMAIN_IDS:
            self.hyd_domain_combo.addItem("%d  %s" % (domain_id, HYDRAULIC_DOMAINS[domain_id]),
                                          domain_id)
        form.addRow("Hydraulic Domains", self.hyd_domain_combo)
        self.hyd_provenance_combo = QComboBox()
        for key in (1, 2, 3):
            self.hyd_provenance_combo.addItem(PROVENANCE_NAMES[key], key)
        form.addRow("Annotation Source", self.hyd_provenance_combo)
        self.hyd_phase_combo = QComboBox()
        form.addRow("Target attenuation class", self.hyd_phase_combo)
        self.hyd_connectivity_combo = QComboBox()
        for value in (6, 18, 26):
            self.hyd_connectivity_combo.addItem("%d Neighbourhood" % value, value)
        self.hyd_connectivity_combo.setCurrentIndex(2)
        form.addRow("3D Connectivity", self.hyd_connectivity_combo)
        self.hyd_evidence_type = QLineEdit("unknown")
        self.hyd_evidence_source = QLineEdit("unspecified")
        self.hyd_spatial_scale = QLineEdit("unresolved")
        self.hyd_notes = QLineEdit("")
        form.addRow("Type of evidence", self.hyd_evidence_type)
        form.addRow("Sources of evidence", self.hyd_evidence_source)
        form.addRow("Applicable measures", self.hyd_spatial_scale)
        form.addRow("Remarks", self.hyd_notes)
        self.hyd_confirm_void = QCheckBox("Confirm RESOLVED_VOID (must be manually confirmed)")
        form.addRow("", self.hyd_confirm_void)
        self.hyd_training_weight = QDoubleSpinBox()
        self.hyd_training_weight.setRange(0.01, 1.0)
        self.hyd_training_weight.setDecimals(2)
        self.hyd_training_weight.setValue(1.0)
        form.addRow("Add RF weight", self.hyd_training_weight)

        self.hyd_operation_label = QLabel(
            "Current edit object: Hydropower performance (not a training label, nor a ROI display switch)")
        self.hyd_operation_label.setWordWrap(True)
        form.addRow(self.hyd_operation_label)
        buttons = QHBoxLayout()
        self.btn_hyd_pick = QPushButton("Pick 3D Connected Component")
        self.btn_hyd_class = QPushButton("Select Entire Attenuation Class")
        self.btn_hyd_clear = QPushButton("Clear Selection")
        self.btn_hyd_clear.setToolTip("Discard only the hydro-constituent that has not yet been applied; no saved tags are modified.")
        buttons.addWidget(self.btn_hyd_pick)
        buttons.addWidget(self.btn_hyd_class)
        buttons.addWidget(self.btn_hyd_clear)
        form.addRow(buttons)
        actions = QHBoxLayout()
        self.btn_hyd_apply = QPushButton("Apply Hydraulic Domain")
        self.btn_hyd_add_rf = QPushButton("Add Training Sample")
        self.btn_hyd_clear_mapping = QPushButton("Clear Hydraulic Assignment...")
        self.btn_hyd_clear_mapping.setToolTip(
            "Really removes the saved hydrolabel: the current constituency, the specified domain within ROI or all the values given in ROI;"
            "Only the hydraulic layer will be modified without changing the rock phase, greyscale or training labels.")
        actions.addWidget(self.btn_hyd_apply)
        actions.addWidget(self.btn_hyd_add_rf)
        actions.addWidget(self.btn_hyd_clear_mapping)
        form.addRow(actions)
        history = QHBoxLayout()
        self.btn_hyd_undo = QPushButton("Undo Clear")
        self.btn_hyd_redo = QPushButton("Redo Clear")
        self.btn_hyd_undo.setToolTip("Undo the last ”cleaning hydro-enrichment” value; restore the original field and provenance.")
        self.btn_hyd_redo.setToolTip("Redos the last cancelled removal operation.")
        self.btn_hyd_undo.setEnabled(False)
        self.btn_hyd_redo.setEnabled(False)
        history.addWidget(self.btn_hyd_undo)
        history.addWidget(self.btn_hyd_redo)
        form.addRow(history)
        edit_row = QHBoxLayout()
        self.hyd_edit_mode = QComboBox()
        self.hyd_edit_mode.addItem("Partial increase", "add")
        self.hyd_edit_mode.addItem("Local Erase", "erase")
        self.btn_hyd_brush = QPushButton("Refine Selection with Brush")
        edit_row.addWidget(self.hyd_edit_mode, 1)
        edit_row.addWidget(self.btn_hyd_brush)
        form.addRow(edit_row)
        self.hyd_selection_label = QLabel(
            "Select the whole greyscale first, or click on the 3D connectivity field on the slice; the constituency only affects the hydraulic area and does not change the rock phase.")
        self.hyd_selection_label.setWordWrap(True)
        form.addRow(self.hyd_selection_label)
        self.hyd_mapping_table = QTableWidget(0, 6)
        self.hyd_mapping_table.setHorizontalHeaderLabels(
            ["Domain", "Name", "Body", "Percentage", "Source / Evidence / Scale", "Status"])
        self.hyd_mapping_table.horizontalHeader().setSectionResizeMode(QHeaderView.Stretch)
        self.hyd_mapping_table.setToolTip(
            "Full evidence_type, evidence_source, spatial_scale and notes; see mappingZ JSON;"
            "Tables are suspended to see the source and the evidence.")
        form.addRow(self.hyd_mapping_table)
        self.btn_hyd_pick.clicked.connect(self.begin_hydraulic_component_pick)
        self.btn_hyd_class.clicked.connect(self.select_entire_hydraulic_class)
        self.btn_hyd_clear.clicked.connect(self.clear_hydraulic_selection)
        self.btn_hyd_apply.clicked.connect(self.apply_hydraulic_selection)
        self.btn_hyd_add_rf.clicked.connect(self.add_hydraulic_selection_to_rf)
        self.btn_hyd_clear_mapping.clicked.connect(self.open_hydraulic_clear_dialog)
        self.btn_hyd_undo.clicked.connect(self.undo_hydraulic_clear)
        self.btn_hyd_redo.clicked.connect(self.redo_hydraulic_clear)
        self.btn_hyd_brush.clicked.connect(self.toggle_hydraulic_local_correction)
        self.hyd_selection = None
        self.hyd_selection_bbox = None
        self.hyd_selection_phase = None
        self._hydraulic_region_cache = None
        self._hydraulic_edit_mode = None
        self._pending_hydraulic_voxels = None
        return page

    # -------------------------------------------------------- native backend
    def _build_native_page(self) -> QWidget:
        page = QWidget()
        layout = QVBoxLayout(page)
        backend_box = QGroupBox("Recognize calculation backend")
        backend_form = QFormLayout(backend_box)
        self.native_backend_combo = QComboBox()
        self.native_backend_combo.addItem("Dragonfly native (priority)", "native")
        self.native_backend_combo.addItem("FRLBM Independent Calculator (this algorithm)", "local")
        self.native_backend_combo.setToolTip(
            "Dragonfly Reuse original backend Dragonfly Installed ROI thresholds, Local Otsu 、"
            "Connect clusters and raw interactive tools; the independent backend executes FRLBM own algorithms only on other pages.")
        backend_form.addRow("Backend", self.native_backend_combo)
        self.native_status_label = QLabel("Dragonfly has not yet been tested.")
        self.native_status_label.setWordWrap(True)
        backend_form.addRow("Status", self.native_status_label)
        self.btn_native_refresh = QPushButton("Check Native Capabilities")
        self.btn_native_refresh.clicked.connect(self.refresh_native_capabilities)
        backend_form.addRow("", self.btn_native_refresh)
        layout.addWidget(backend_box)

        object_box = QGroupBox("Enter object with ROI")
        object_form = QFormLayout(object_box)
        self.native_auto_sync = QCheckBox("Automatically sync Dragonfly with the current ROI (read back and add items)")
        self.native_auto_sync.setToolTip(
            "Default closes; checking Dragonfly current selection every 2 s after opening, new ROI found "
            "Read back automatically. Source Channel will not be modified.")
        object_form.addRow("AutoSync", self.native_auto_sync)
        self.native_channel_combo = QComboBox()
        self.native_channel_combo.setMinimumContentsLength(28)
        object_form.addRow("Dragonfly Channel", self.native_channel_combo)
        self.native_roi_combo = QComboBox()
        self.native_roi_combo.setToolTip(
            "This list only lists current FRLBM Scientific research of the project ROI ;sending to Dragonfly After ROI GUID "
            "Will be used as source_roi_guid.")
        object_form.addRow("Current scientific research ROI", self.native_roi_combo)
        self.native_roi_b_combo = QComboBox()
        self.native_roi_b_combo.setToolTip(
            "ROI Boolean’s second. Dragonfly ROI ; listing only saved Dragonfly GUID Projects ROI 。")
        object_form.addRow("Second ROI (Bble)", self.native_roi_b_combo)
        self.native_phase_combo = QComboBox()
        object_form.addRow("Targets have been defined", self.native_phase_combo)
        self.native_multiroi_label_combo = QComboBox()
        self.native_multiroi_label_combo.setToolTip(
            "Click below to read ” Dragonfly Current ROI / MultiROI ”; MultiROI label by vernacular number"
            "Sorts. Select a label to read back to item 3D ROI and then apply to the space category.")
        object_form.addRow("MultiROI Label", self.native_multiroi_label_combo)
        self.btn_native_import_label = QPushButton(
            "Read back the selected MultiROI label as item ROI")
        self.btn_native_import_label.clicked.connect(
            self.import_native_multiroi_label)
        object_form.addRow("", self.btn_native_import_label)
        self.btn_native_read_selection = QPushButton("Read Current Dragonfly ROI or MultiROI")
        self.btn_native_read_selection.clicked.connect(self.read_native_selection)
        object_form.addRow("", self.btn_native_read_selection)
        layout.addWidget(object_box)

        alg_box = QGroupBox("Native algorithms available")
        alg_layout = QVBoxLayout(alg_box)
        self.native_algorithm_combo = QComboBox()
        self.native_algorithm_combo.setToolTip(
            "Shows only the ability of Dragonfly to actually return; interactive_required indicates the need for user presence"
            " Dragonfly Native interface completes the tag.")
        alg_layout.addWidget(self.native_algorithm_combo)
        par_row = QHBoxLayout()
        par_row.addWidget(QLabel("Thresholds/downlines"))
        self.native_lower_spin = QSpinBox()
        self.native_lower_spin.setRange(0, 1_000_000_000)
        self.native_lower_spin.setValue(0)
        self.native_lower_spin.setToolTip(
            "Global lower threshold; Local Otsu as the lower range of the greyscale (which reduces the range of the grey area).")
        par_row.addWidget(self.native_lower_spin)
        par_row.addWidget(QLabel("Thresholds/range upper bounds"))
        self.native_upper_spin = QSpinBox()
        self.native_upper_spin.setRange(0, 1_000_000_000)
        self.native_upper_spin.setValue(65535)
        par_row.addWidget(self.native_upper_spin)
        par_row.addWidget(QLabel("Otsu bins"))
        self.native_bins_spin = QSpinBox()
        self.native_bins_spin.setRange(2, 4096)
        self.native_bins_spin.setValue(256)
        par_row.addWidget(self.native_bins_spin)
        alg_layout.addLayout(par_row)
        otsu_row = QHBoxLayout()
        otsu_row.addWidget(QLabel("Otsu Selection"))
        self.native_otsu_select = QComboBox()
        self.native_otsu_select.addItem("Below threshold (dark ash)", "below")
        self.native_otsu_select.addItem("Above the threshold", "above")
        otsu_row.addWidget(self.native_otsu_select)
        otsu_row.addWidget(QLabel("Connectivity"))
        self.native_connectivity_combo = QComboBox()
        # Dragonfly's getConnectedComponent currently exposes only a boolean
        # diagonal flag, so 18-neighbourhood cannot be parameterised faithfully.
        for value, label in ((6, "6 Neighbourhood (Face)"), (26, "26 Neighbourhood (with diagonal)")):
            self.native_connectivity_combo.addItem(label, value)
        otsu_row.addWidget(self.native_connectivity_combo)
        alg_layout.addLayout(otsu_row)
        bool_row = QHBoxLayout()
        bool_row.addWidget(QLabel("ROI Boolean"))
        self.native_bool_combo = QComboBox()
        for label, value in (("Intersection", "intersection"), ("Sideset", "union"),
                             ("Discrepancies A-B", "difference"), ("Reverse of A", "reverse")):
            self.native_bool_combo.addItem(label, value)
        bool_row.addWidget(self.native_bool_combo)
        alg_layout.addLayout(bool_row)
        self.btn_native_run = QPushButton("Run Selected Native Algorithm")
        self.btn_native_run.clicked.connect(self.run_native_algorithm)
        alg_layout.addWidget(self.btn_native_run)
        layout.addWidget(alg_box)

        tool_box = QGroupBox("Dragonfly Native Interactive Tool")
        tool_layout = QVBoxLayout(tool_box)
        self.native_tool_combo = QComboBox()
        tool_layout.addWidget(self.native_tool_combo)
        tool_hint = QLabel(
            "Manually guided: Point & Click / Snap / Foreground Background Tag with Volume ROI Painter;"
            "Random Forest Use Machine Learning Trainer; use depth learning model "
            "Segmentation Wizard / Segment with AI. FRLBM only prepares Channel/ROI and reads back the results.")
        tool_hint.setWordWrap(True)
        tool_layout.addWidget(tool_hint)
        self.btn_native_open_tool = QPushButton("Open in Dragonfly")
        self.btn_native_open_tool.clicked.connect(self.open_native_tool)
        tool_layout.addWidget(self.btn_native_open_tool)
        self.btn_native_tool_status = QPushButton("Check Native Tool Status")
        self.btn_native_tool_status.clicked.connect(self.refresh_native_tool_status)
        tool_layout.addWidget(self.btn_native_tool_status)
        self.btn_native_show = QPushButton(
            "Yes. Dragonfly Show the current ROI / Space category")
        self.btn_native_show.clicked.connect(self.show_native_roi_in_dragonfly)
        tool_layout.addWidget(self.btn_native_show)
        self.btn_native_apply = QPushButton("Create Spatial Class from Current Result")
        self.btn_native_apply.clicked.connect(self.apply_native_result_as_phase)
        tool_layout.addWidget(self.btn_native_apply)
        self.btn_native_undo_apply = QPushButton("Undo Spatial Class")
        self.btn_native_undo_apply.clicked.connect(self.undo_native_phase)
        tool_layout.addWidget(self.btn_native_undo_apply)
        self.btn_native_redo_apply = QPushButton("Redo Spatial Class")
        self.btn_native_redo_apply.clicked.connect(self.redo_native_phase)
        self.btn_native_redo_apply.setEnabled(False)
        tool_layout.addWidget(self.btn_native_redo_apply)
        layout.addWidget(tool_box)

        self.native_log = QTextEdit()
        self.native_log.setReadOnly(True)
        self.native_log.setMinimumHeight(130)
        layout.addWidget(self.native_log, 1)
        self.native_backend_combo.currentIndexChanged.connect(
            lambda _index: self._update_native_buttons())
        self.native_algorithm_combo.currentIndexChanged.connect(
            lambda _index: self._update_native_buttons())
        self.native_multiroi_label_combo.currentIndexChanged.connect(
            lambda _index: self._update_native_buttons())
        self._native_capabilities = {}
        self._native_capability_attempted = False
        self._native_last_result = None
        self._native_last_multiroi = None
        self._native_last_roi_id = None
        self._native_last_phase_id = None
        self._native_phase_undo = None
        self._native_last_selected_guids = ()
        self._native_sync_timer = QTimer(self)
        self._native_sync_timer.setInterval(2000)
        self._native_sync_timer.timeout.connect(self._poll_native_selection)
        self._native_sync_timer.start()
        self._update_native_buttons()
        return page

    def _on_right_tab_changed(self, index: int) -> None:
        """Load heavy tab content only when that tab is actually shown."""
        if (index == getattr(self, "hydraulic_tab_index", -1)
                and self.project is not None):
            # Hydraulic counts scan the complete ROI envelope.  Defer until the
            # tab is visible so opening a full CT project does not block the
            # main window; the region cache keeps later switches cheap.
            QTimer.singleShot(0, self.refresh_hydraulic_table)
            return
        if index != 2 or not self._native_enabled():
            return
        if self._native_capability_attempted or self._native_capabilities:
            return
        QTimer.singleShot(0, self.refresh_native_capabilities)

    def _native_log(self, text: str) -> None:
        if hasattr(self, "native_log"):
            self.native_log.append(str(text))

    def _poll_native_selection(self) -> None:
        if not hasattr(self, "native_auto_sync") or not self.native_auto_sync.isChecked():
            return
        if not self._native_enabled() or self.project is None:
            return
        try:
            items = (native_backend.selected_objects().get("items") or [])
            guids = tuple(str(item.get("guid")) for item in items if item.get("guid"))
            if guids and guids != self._native_last_selected_guids:
                self._native_last_selected_guids = guids
                self._native_log("Dragonfly detected the current selection changes: %s; perform back-reading." % (guids,))
                self.read_native_selection()
            elif not guids:
                self._native_last_selected_guids = ()
        except Exception as exc:  # noqa: BLE001
            self._native_log("Auto-synchronous check failed: %s" % exc)

    def _native_enabled(self) -> bool:
        if not hasattr(self, "native_backend_combo"):
            return False
        return self.native_backend_combo.currentData() == "native"

    def _update_native_buttons(self) -> None:
        if not hasattr(self, "native_algorithm_combo"):
            return
        native = self._native_enabled()
        item = self.native_algorithm_combo.currentData() or {}
        status = str(item.get("status") or "")
        runnable = native and status == "available"
        self.btn_native_run.setEnabled(bool(runnable))
        self.btn_native_refresh.setEnabled(native)
        self.btn_native_read_selection.setEnabled(native)
        self.btn_native_import_label.setEnabled(
            bool(native and self._native_last_multiroi
                 and self.native_multiroi_label_combo.currentData()))
        self.btn_native_open_tool.setEnabled(native)
        self.btn_native_tool_status.setEnabled(native)
        self.btn_native_show.setEnabled(
            bool(native and self.project is not None
                 and len(self.project.rois) > 0))
        self.btn_native_apply.setEnabled(bool(self._native_last_roi_id))
        self.btn_native_undo_apply.setEnabled(
            self._native_last_phase_id is not None)
        self.btn_native_redo_apply.setEnabled(self._native_phase_undo is not None)
        if not native:
            self.native_status_label.setText(
                "Currently selects a stand-alone backend; this page does not call Dragonfly."
                "Please use the FRLBM-marked ZXX-QCLORSE page for your own algorithm.")
        elif status and status != "available":
            self.native_status_label.setText(
                "Current algorithm not implemented: %s (%s)" % (item.get("label"), item.get("reason") or status))

    def _native_channel_guid(self) -> Optional[str]:
        data = self.native_channel_combo.currentData()
        if data:
            return str(data)
        if self.project is not None and self.project.dataset_manifest.source_guid:
            return str(self.project.dataset_manifest.source_guid)
        return None

    def _native_selected_project_roi(self) -> Optional[ROI]:
        if self.project is None or not hasattr(self, "native_roi_combo"):
            return None
        roi_id = self.native_roi_combo.currentData()
        if not roi_id:
            return None
        for roi in self.project.rois:
            if roi.roi_id == roi_id:
                return roi
        return None

    def _native_bbox(self):
        roi = self._native_selected_project_roi() or self.current_roi()
        if roi is None or self.volume is None:
            raise NativeBackendError("Please select a FRLBM scientific ROI first.")
        z0, z1 = roi.z_bounds(self.volume.shape)
        if roi.plane == "XY":
            x0, y0, x1, y1 = roi.bbox_xy(self.volume.shape)
        else:
            u0, v0, u1, v1 = roi.bbox_plane(self.volume.shape)
            if roi.plane == "XZ":
                x0, x1 = u0, u1
                y0, y1 = roi.normal_bounds(self.volume.shape)
            else:
                y0, y1 = u0, u1
                x0, x1 = roi.normal_bounds(self.volume.shape)
        return [[int(z0), int(z1)], [int(y0), int(y1)], [int(x0), int(x1)]]

    def _populate_native_project_objects(self) -> None:
        if not hasattr(self, "native_roi_combo"):
            return
        current = self.native_roi_combo.currentData()
        self.native_roi_combo.blockSignals(True)
        self.native_roi_combo.clear()
        if self.project is not None:
            for roi in self.project.rois:
                self.native_roi_combo.addItem(
                    "%s  [%s]" % (roi.name, roi.roi_id), roi.roi_id)
        idx = self.native_roi_combo.findData(current)
        if idx >= 0:
            self.native_roi_combo.setCurrentIndex(idx)
        self.native_roi_combo.blockSignals(False)
        self.native_roi_b_combo.clear()
        if self.project is not None:
            for roi in self.project.rois:
                if roi.dragonfly_roi_guid:
                    self.native_roi_b_combo.addItem(
                        "%s  [%s]" % (roi.name, roi.dragonfly_roi_guid),
                        roi.dragonfly_roi_guid)
        self.native_phase_combo.clear()
        if self.project is not None:
            for phase in self.project.model.sorted_phases():
                self.native_phase_combo.addItem(
                    "%d  %s" % (phase.phase_id, phase.candidate_name), phase.phase_id)

    def refresh_native_capabilities(self) -> None:
        if not self._native_enabled():
            self._update_native_buttons()
            return
        self._native_capability_attempted = True
        try:
            result = native_backend.capabilities()
            clients = backend_probe.active_bridge_client(timeout=10.0)
            channels = clients.request("list_channels", {}, timeout=30)["result"].get("items") or []
        except Exception as exc:  # noqa: BLE001
            self._native_capabilities = {}
            self.native_status_label.setText("Native capability test failed: %s" % exc)
            self._native_log("Native capability test failed: %s" % exc)
            self._update_native_buttons()
            return
        self._native_capabilities = result
        self.native_channel_combo.clear()
        for channel in channels:
            if channel.get("guid"):
                self.native_channel_combo.addItem(
                    "%s  (ZYX=%s, %s, t=%s)" % (
                        channel.get("title"), channel.get("shape_zyx"),
                        channel.get("dtype_name"), channel.get("t_size")),
                    channel.get("guid"))
        if self.project is not None and self.project.dataset_manifest.source_guid:
            idx = self.native_channel_combo.findData(
                self.project.dataset_manifest.source_guid)
            if idx >= 0:
                self.native_channel_combo.setCurrentIndex(idx)
        self.native_algorithm_combo.clear()
        for algorithm in result.get("algorithms") or []:
            status = algorithm.get("status")
            label = "%s [%s]" % (algorithm.get("label"), status)
            self.native_algorithm_combo.addItem(label, dict(algorithm))
        self.native_tool_combo.clear()
        for tool in result.get("plugins") or []:
            self.native_tool_combo.addItem(
                "%s [%s]" % (tool.get("title"), "available" if tool.get("available")
                             else "unavailable"), tool)
        version = (result.get("dragonfly") or {}).get("version") or {}
        self.native_status_label.setText(
            "Dragonfly Primary capability detected: version = %s build = %s;"
            "Plugin = %d, algorithm = %d. The source is the actual API/ plugin count, not heartbeat."
            % (version.get("major"), version.get("build"),
               len(result.get("plugins") or []),
               len(result.get("algorithms") or [])))
        self._populate_native_project_objects()
        self._native_log("Proof of original capability: %s" % (
            (result.get("evidence") or {}).get("note") or ""))
        for algorithm in result.get("algorithms") or []:
            if algorithm.get("status") == "available":
                continue
            if algorithm.get("status") == "interactive_required":
                self._native_log("Interactive/unparallelized: %s — %s"
                                 % (algorithm.get("label"),
                                    algorithm.get("reason") or "interactive_required"))
            else:
                self._native_log("Unconnected/not available: %s — %s"
                                 % (algorithm.get("label"),
                                    algorithm.get("reason") or algorithm.get("status")))
        self._update_native_buttons()

    def _native_add_mask_payload(self, payload: Dict) -> Optional[ROI]:
        if self.project is None or self.volume is None:
            raise NativeBackendError("Please open the item first.")
        bbox = payload.get("bbox_zyx_half_open") or []
        runs3d = payload.get("mask_rle_3d")
        if not runs3d and payload.get("mask_rle") and len(bbox) == 3:
            dz = int(bbox[0][1]) - int(bbox[0][0])
            runs3d = []
            for zz in range(dz):
                runs3d.extend([[zz, int(y), int(start), int(length)]
                               for y, start, length in payload["mask_rle"]])
        if not runs3d or len(bbox) != 3:
            raise NativeBackendError("Dragonfly ROI did not return the 3D mask RLE available.")
        source = self.project.dataset_manifest.source_bbox_zyx_half_open or [
            0, self.volume.shape[0], 0, self.volume.shape[1], 0, self.volume.shape[2]]
        (z0, z1), (y0, y1), (x0, x1) = (list(map(int, v)) for v in bbox)
        rel_z0, rel_z1 = z0 - int(source[0]), z1 - int(source[0])
        rel_y0, rel_y1 = y0 - int(source[2]), y1 - int(source[2])
        rel_x0, rel_x1 = x0 - int(source[4]), x1 - int(source[4])
        if not (0 <= rel_z0 < rel_z1 <= self.volume.shape[0]
                and 0 <= rel_y0 < rel_y1 <= self.volume.shape[1]
                and 0 <= rel_x0 < rel_x1 <= self.volume.shape[2]):
            raise NativeBackendError("Dragonfly ROI bbox does not match the coordinates of the project: %s" % bbox)
        name = str(payload.get("title") or "Dragonfly_native_ROI")
        roi = ROI(roi_id="", name=name, shape_kind="custom",
                  params={"x0": rel_x0, "y0": rel_y0, "x1": rel_x1,
                          "y1": rel_y1, "runs": runs3d},
                  z_start=rel_z0, z_end=rel_z1,
                  dragonfly_roi_guid=str(payload.get("guid") or ""),
                  notes=("CUSTOM_ROI: Dragonfly raw results read back;"
                         "bbox is reserved with 3D RLE, not retraced."))
        self.project.rois.add(roi)
        self.project.save()
        self.refresh_roi_list()
        self._populate_native_project_objects()
        idx = self.native_roi_combo.findData(roi.roi_id)
        if idx >= 0:
            self.native_roi_combo.setCurrentIndex(idx)
        self._native_last_roi_id = roi.roi_id
        self._native_last_result = dict(payload)
        self._native_log("Reread Dragonfly ROI: %s, bodyin = %s, item ROI = %s"
                         % (name, payload.get("voxel_count"), roi.roi_id))
        self.refresh_views()
        self._reload_view3d_bounds()
        self._update_native_buttons()
        return roi

    def _read_native_roi_guid(self, guid: str, title: str = "") -> Optional[ROI]:
        client = backend_probe.active_bridge_client(timeout=10.0)
        client.request("select_object", {"guid": guid}, timeout=15)
        payload = client.request("export_selected_roi", {}, timeout=180)["result"]
        if title and not payload.get("title"):
            payload["title"] = title
        return self._native_add_mask_payload(payload)

    def run_native_algorithm(self) -> None:
        if not self._native_enabled():
            return
        item = self.native_algorithm_combo.currentData() or {}
        key = str(item.get("key") or "")
        if item.get("status") != "available":
            self._native_log("Algorithm is not enforceable: %s — %s"
                             % (item.get("label"), item.get("reason") or item.get("status")))
            return
        guid = self._native_channel_guid()
        if not guid:
            QMessageBox.warning(self, "Native recognition", "No DragonflyChannelGUID available.")
            return
        try:
            bbox = self._native_bbox()
            if key == "native_threshold":
                result = native_backend.threshold_roi(
                    guid, bbox, self.native_lower_spin.value(),
                    self.native_upper_spin.value(),
                    name="FRLBM_native_threshold_%s" % self.project.name
                    if self.project else "FRLBM_native_threshold")
            elif key == "native_local_otsu":
                result = native_backend.local_otsu(
                    guid, bbox, bins=self.native_bins_spin.value(),
                    select=str(self.native_otsu_select.currentData() or "below"),
                    range_min=float(self.native_lower_spin.value()),
                    range_max=float(self.native_upper_spin.value()),
                    name="FRLBM_native_otsu_%s" % self.project.name
                    if self.project else "FRLBM_native_otsu")
            elif key == "native_connected_components":
                roi_guid = (self._native_last_result or {}).get("roi", {}).get("guid")
                if not roi_guid:
                    raise NativeBackendError("Please start with the threshold or Local Otsu to generate the original ROI.")
                result = native_backend.connected_components(
                    roi_guid,
                    consider_diagonal=self.native_connectivity_combo.currentData() == 26)
            elif key == "native_roi_boolean":
                a = (self._native_last_result or {}).get("roi", {}).get("guid")
                selected_roi = self._native_selected_project_roi()
                if not a and selected_roi is not None:
                    a = selected_roi.dragonfly_roi_guid
                b = self.native_roi_b_combo.currentData()
                operation = str(self.native_bool_combo.currentData() or "intersection")
                if not a or (operation != "reverse" and not b):
                    raise NativeBackendError(
                        "ROI It takes two for the Boolean operation. Dragonfly ROI GUID ;read/send two first ROI 。")
                result = native_backend.roi_boolean(
                    a, operation, roi_b_guid=b)
            else:
                raise NativeBackendError("The algorithm does not have a parameterized portal on the current page.")
        except Exception as exc:  # noqa: BLE001
            QMessageBox.warning(self, "Native recognition failed", str(exc))
            self._native_log("Native recognition failed: %s" % exc)
            return
        roi = result.get("roi") or (result.get("extracted_roi") or {})
        if roi.get("guid"):
            try:
                self._read_native_roi_guid(str(roi["guid"]), str(roi.get("title") or ""))
            except Exception as exc:  # noqa: BLE001
                self._native_log("Original ROI created, but automatically readback failed: %s" % exc)
        self.native_status_label.setText(
            "Native algorithm complete: %s; threshold/parameter = %s"
            % (key, {k: result.get(k) for k in
                     ("lower", "upper", "otsu_threshold", "bins", "mode",
                      "select", "label_count") if k in result}))
        self._native_log("Outcome: %s" % {
            k: result.get(k) for k in ("algorithm", "voxel_count", "label_count",
                                        "labels") if k in result})

    def read_native_selection(self) -> None:
        if not self._native_enabled():
            return
        try:
            selected = native_backend.selected_objects()
            items = selected.get("items") or []
            if not items:
                raise NativeBackendError("Dragonfly No selection currently available ROI/MultiROI 。")
            roi_guids = {str(item.get("guid")) for item in
                         native_backend.list_native_objects("roi")}
            multi_guids = {str(item.get("guid")) for item in
                           native_backend.list_native_objects("multiroi")}
            multi_item = next((item for item in items
                               if str(item.get("guid")) in multi_guids), None)
            roi_item = next((item for item in items
                             if str(item.get("guid")) in roi_guids), None)
            if multi_item:
                multi = native_backend.export_multiroi(str(multi_item["guid"]))
                self._native_last_multiroi = multi
                self._native_last_result = {"multi_roi": multi}
                self._native_last_roi_id = None
                labels = (((multi.get("meta") or {}).get("labels") or {})
                          .get("labels") or [])
                self.native_multiroi_label_combo.blockSignals(True)
                self.native_multiroi_label_combo.clear()
                for record in labels:
                    self.native_multiroi_label_combo.addItem(
                        "label %s：%s voxels" % (
                            record.get("label"),
                            format(int(record.get("voxel_count") or 0), ",")),
                        dict(record))
                self.native_multiroi_label_combo.blockSignals(False)
                self._native_log(
                    "Dragonfly MultiROI label: %s; array = %s; class = %s;"
                    "Please select a label and read back to item ROI."
                    % (multi_item.get("title"),
                       (multi.get("meta") or {}).get("array_file"),
                       ((multi.get("meta") or {}).get("labels") or {}).get("label_count")))
                self._update_native_buttons()
                return
            if not roi_item:
                raise NativeBackendError("The current selection is not a readable Volume ROI.")
            payload = native_backend.export_selected_roi()
            self._native_add_mask_payload(payload)
        except Exception as exc:  # noqa: BLE001
            QMessageBox.warning(self, "Read Dragonfly Results", str(exc))
            self._native_log("Reading Dragonfly failed: %s" % exc)

    def import_native_multiroi_label(self) -> None:
        """Convert one selected MultiROI label into a project 3-D ROI.

        The label array is the bridge-exported uint32 file; no resampling or
        relabeling is performed.  The resulting project ROI is a spatial
        candidate and is not automatically a named mineral or confirmed pore.
        """
        if self.project is None or self.volume is None:
            QMessageBox.information(self, "MultiROI Label", "Please open the item first.")
            return
        multi = self._native_last_multiroi
        record = self.native_multiroi_label_combo.currentData()
        if not multi or not record:
            QMessageBox.information(self, "MultiROI Label",
                                    "Please read Dragonfly MultiROI and select the label.")
            return
        meta = multi.get("meta") or {}
        out_dir = str(multi.get("out_dir") or "")
        array_file = str(meta.get("array_file") or "")
        shape = tuple(int(v) for v in (meta.get("shape_zyx") or []))
        raw_path = os.path.join(out_dir, array_file)
        if not out_dir or not array_file or not os.path.isfile(raw_path):
            QMessageBox.warning(self, "MultiROI Label",
                                "MultiROI tag array does not exist: %s" % raw_path)
            return
        if len(shape) != 3:
            QMessageBox.warning(self, "MultiROI Label",
                                "MultiROI label shape incomplete: %s" % (shape,))
            return
        expected_size = int(np.prod(shape, dtype=np.int64)) * 4
        if os.path.getsize(raw_path) != expected_size:
            QMessageBox.warning(
                self, "MultiROI Label",
                "The size of the label array does not match: %s, expected shape = %s, uint32 (%sB)"
                % (os.path.getsize(raw_path), shape, expected_size))
            return
        label = int(record.get("label") or 0)
        if label <= 0:
            QMessageBox.warning(self, "MultiROI Label", "The label value must be positive integer.")
            return
        try:
            arr = np.memmap(raw_path, dtype="<u4", mode="r", shape=shape, order="C")
            mask = np.asarray(arr == label, dtype=bool)
            voxel_count = int(mask.sum())
            if voxel_count <= 0:
                raise NativeBackendError("Label %d is empty in the export array." % label)
            name = "FRLBM_multiroi_label_%d" % label
            roi = ROI.from_custom_mask(
                mask, name, z_start=0,
                notes=("Exporting array back reading by Dragonfly MultiROI label; label = %d;"
                       "MultiROI GUID = %s; non-resampling, unmarked; space only candidate ROI."
                       % (label, meta.get("multi_roi_guid") or "")))
            self.project.rois.add(roi)
            self.project.save()
            self.refresh_roi_list()
            self._populate_native_project_objects()
            idx = self.native_roi_combo.findData(roi.roi_id)
            if idx >= 0:
                self.native_roi_combo.setCurrentIndex(idx)
            self._native_last_roi_id = roi.roi_id
            self._native_last_result = {
                "roi": {"guid": "", "title": name, "voxel_count": voxel_count},
                "algorithm": "native_multiroi_label", "label": label,
            }
            self.native_status_label.setText(
                "Rereaded MultiROI label %d: %s bodyin; item ROI = %s."
                "It can continue ”Application to a new category (space ROI)."
                % (label, format(voxel_count, ","), roi.roi_id))
            self._native_log(
                "MultiROI Label Readback: label = %d, voxels = %s, ROI = %s, run Number ZXZ = %s"
                % (label, format(voxel_count, ","), roi.roi_id,
                   len(roi.params.get("runs") or [])))
            self.refresh_views()
            self._reload_view3d_bounds()
            self._update_native_buttons()
        except Exception as exc:  # noqa: BLE001
            QMessageBox.warning(self, "MultiROI Label", str(exc))
            self._native_log("MultiROI Label Reread Failed: %s" % exc)

    def _find_native_display_roi(self):
        """Choose a project ROI for Dragonfly display.

        If a spatial phase is selected in the phase combo, use its referenced
        ROI.  Otherwise use the current native/project ROI selection.
        """
        phase_id = self.native_phase_combo.currentData() if hasattr(
            self, "native_phase_combo") else None
        if phase_id is not None and self.project is not None:
            phase = next((p for p in self.project.model.phases
                          if p.phase_id == phase_id), None)
            if phase is not None and phase.spatial_roi_ids:
                for roi in self.project.rois:
                    if roi.roi_id in set(phase.spatial_roi_ids):
                        return roi
        return self._native_selected_project_roi() or self.current_roi()

    def _ensure_dragonfly_roi(self, roi) -> str:
        """Create/return a Dragonfly ROI for a project ROI without resampling."""
        if roi.dragonfly_roi_guid:
            return str(roi.dragonfly_roi_guid)
        if self.project is None or self.volume is None:
            raise NativeBackendError("Please open the item first.")
        manifest = self.project.dataset_manifest
        if (manifest.source_kind != "dragonfly_channel"
                or not manifest.source_guid):
            raise NativeBackendError("Current item is not Dragonfly Channel Project.")
        if not manifest.source_bbox_zyx_half_open:
            raise NativeBackendError("The project has no source bbox. It cannot be located at Dragonfly.")
        channel_guid = self._native_channel_guid()
        if not channel_guid:
            raise NativeBackendError("No DragonflyChannelGUID available.")
        sb = manifest.source_bbox_zyx_half_open
        ny, nx = self.volume.shape[1], self.volume.shape[2]
        if roi.shape_kind == "custom":
            px0, py0, px1, py1 = roi.params["x0"], roi.params["y0"], roi.params["x1"], roi.params["y1"]
            runs3d = roi.params.get("runs") or []
            if not runs3d:
                raise NativeBackendError("Space ROI does not have 3D runs.")
            args = {
                "guid": channel_guid,
                "bbox_zyx_half_open": [
                    [int(sb[0]) + int(roi.z_start), int(sb[0]) + int(roi.z_end)],
                    [int(sb[2]) + int(py0), int(sb[2]) + int(py1)],
                    [int(sb[4]) + int(px0), int(sb[4]) + int(px1)],
                ],
                "mask_rle_3d": runs3d,
                "name": "FRLBM_%s" % roi.name,
            }
        else:
            px0, py0, px1, py1 = roi.bbox_xy(self.volume.shape)
            from ..core.dragonfly_import import roi_runs_relative
            mask = roi.mask_bbox(ny, nx)
            args = {
                "guid": channel_guid,
                "bbox_zyx_half_open": [
                    [int(sb[0]) + int(roi.z_start), int(sb[0]) + int(roi.z_end)],
                    [int(sb[2]) + int(py0), int(sb[2]) + int(py1)],
                    [int(sb[4]) + int(px0), int(sb[4]) + int(px1)],
                ],
                "mask_rle": [[int(y), int(start), int(length)]
                             for y, start, length in roi_runs_relative(mask)],
                "name": "FRLBM_%s" % roi.name,
            }
        client = backend_probe.active_bridge_client(timeout=10.0)
        result = client.request("create_roi_from_mask", args, timeout=180)["result"]
        info = result.get("roi") or {}
        guid = str(info.get("guid") or "")
        if not guid:
            raise NativeBackendError("Dragonfly did not return the new ROI GUID.")
        roi.dragonfly_roi_guid = guid
        self.project.save()
        self._populate_native_project_objects()
        return guid

    def show_native_roi_in_dragonfly(self) -> None:
        """Show the selected spatial class/project ROI in Dragonfly views."""
        if not self._native_enabled():
            return
        try:
            roi = self._find_native_display_roi()
            if roi is None:
                raise NativeBackendError("Please select the item ROI or the space category first.")
            guid = self._ensure_dragonfly_roi(roi)
            client = backend_probe.active_bridge_client(timeout=10.0)
            client.request("select_object", {"guid": guid}, timeout=15)
            shown = client.request("show_roi", {"guid": guid}, timeout=30)["result"]
            self.native_status_label.setText(
                "Already Dragonfly Show %s （ ROI GUID = %s ）；"
                "Transparency, section and 3D view should be reconciled with the Dragonfly native interface."
                % (roi.name, guid))
            self._native_log("Dragonfly display ROI: %s; show_roi = %s"
                             % (guid, shown))
        except Exception as exc:  # noqa: BLE001
            QMessageBox.warning(self, "Show Dragonfly ROI", str(exc))
            self._native_log("Failed to display DragonflyROI: %s" % exc)

    def refresh_native_tool_status(self) -> None:
        if not self._native_enabled():
            return
        try:
            result = native_backend.tool_status()
            tools = result.get("tools") or {}
            if not tools:
                self.native_status_label.setText(
                    "The current session has not yet requested original tools; first select the tool from above and open it.")
                self._native_log("Native Tool State: No Request")
                return
            lines = []
            for key, state in tools.items():
                lines.append("%s: scheduled=%s opened=%s roi_selected=%s input_prepared=%s error=%s" % (
                    key, state.get("scheduled"), state.get("opened"),
                    state.get("roi_selected"), state.get("input_prepared"),
                    state.get("error")))
            self._native_log("Native Tool State:" + "；".join(lines))
            self.native_status_label.setText(
                "Native Tool State:" + "；".join(lines) +
                ". opened = true only means that the window has been opened, not that the partition has been completed.")
        except Exception as exc:  # noqa: BLE001
            self._native_log("Failed to read raw tool state: %s" % exc)

    def open_native_tool(self) -> None:
        if not self._native_enabled():
            return
        tool_item = self.native_tool_combo.currentData() or {}
        tool = tool_item.get("key")
        if not tool or not tool_item.get("available"):
            QMessageBox.information(self, "Native tool",
                                    "This Dragonfly raw tool is not loaded or is not started with a starter method.")
            return
        try:
            target_roi = self._find_native_display_roi()
            roi_guid = None
            if target_roi is not None:
                roi_guid = self._ensure_dragonfly_roi(target_roi)
            result = native_backend.open_tool(
                tool, self._native_channel_guid(), roi_guid=roi_guid)
            self.native_status_label.setText(
                "Dragonfly has been requested to open %s (%s); enter Channel = %s, ROI = %s."
                "Yes, please. Dragonfly Original window markup, then return FRLBM Points ”Read” Dragonfly Current ROI / MultiROI ”。"
                % (tool_item.get("title"), result.get("plugin_class"),
                   result.get("channel_guid"), result.get("roi_guid")))
            self._native_log("Original tool schedule: %s" % result)
        except Exception as exc:  # noqa: BLE001
            QMessageBox.warning(self, "Open raw tool", str(exc))
            self._native_log("Could not query the Dragonfly bridge: %s" % exc)

    def apply_native_result_as_phase(self) -> None:
        if self.project is None or not self._native_last_roi_id:
            QMessageBox.information(self, "Primary category", "Read back a Dragonfly ROI.")
            return
        roi = next((r for r in self.project.rois
                    if r.roi_id == self._native_last_roi_id), None)
        if roi is None:
            QMessageBox.warning(self, "Primary category", "The current native ROI no longer exists.")
            return
        name, ok = QInputDialog.getText(
            self, "Application of primary category",
            "Name of candidate category (not automatically identified as mineral/pore):",
            text="native_%s" % roi.name)
        if not ok or not name.strip():
            return
        try:
            phase = self.project.model.add_phase(
                name.strip(), 0.0, 1.0, algorithm="imported",
                confidence="low", spatial_roi_ids=[roi.roi_id],
                spatial_only=True)
            phase.voxel_count = int(roi.voxel_count(self.volume.shape))
            self.project.model.phase_to_flow[phase.phase_id] = 50
            try:
                total = int(roi_class_counts(
                    self.volume, self.project.rois, [])["total"])
                phase.volume_fraction = (phase.voxel_count / total
                                         if total else 0.0)
            except Exception:  # noqa: BLE001
                phase.volume_fraction = 0.0
            self.project.model.validate()
            self.project.save()
            self._native_last_phase_id = phase.phase_id
            self.refresh_phase_table()
            self.refresh_views()
            self._reload_view3d_bounds()
            self._native_log("%s  ⁇  phase_id = %s has been applied;"
                             "Only ROI %s is overwrited without changing the source greyscale."
                             % (phase.candidate_name, phase.phase_id, roi.roi_id))
            self._update_native_buttons()
        except Exception as exc:  # noqa: BLE001
            QMessageBox.warning(self, "Application of primary category", str(exc))

    def undo_native_phase(self) -> None:
        if self.project is None or self._native_last_phase_id is None:
            return
        try:
            phase = next((p for p in self.project.model.phases
                          if p.phase_id == self._native_last_phase_id), None)
            if phase is None:
                raise RuntimeError("Current parent category no longer exists")
            self._native_phase_undo = phase.to_dict()
            self.project.model.remove_phase(self._native_last_phase_id)
            self._native_last_phase_id = None
            self.project.save()
            self.refresh_phase_table()
            self.refresh_views()
            self._reload_view3d_bounds()
            self._native_log("The current primary space category has been withdrawn.")
            self._update_native_buttons()
        except Exception as exc:  # noqa: BLE001
            QMessageBox.warning(self, "Withdrawal of original category", str(exc))

    def redo_native_phase(self) -> None:
        if self.project is None or not self._native_phase_undo:
            return
        try:
            phase = RockPhase.from_dict(self._native_phase_undo)
            if any(p.phase_id == phase.phase_id for p in self.project.model.phases):
                raise RuntimeError("Restored phase_id already exists")
            self.project.model.phases.append(phase)
            self.project.model.validate()
            self._native_last_phase_id = phase.phase_id
            self._native_phase_undo = None
            self.project.save()
            self.refresh_phase_table()
            self.refresh_views()
            self._reload_view3d_bounds()
            self._native_log("Restored primary space category: %s" % phase.candidate_name)
            self._update_native_buttons()
        except Exception as exc:  # noqa: BLE001
            QMessageBox.warning(self, "Reinstatement of primary category", str(exc))

    def _hydraulic_region(self) -> Dict:
        if self.project is None or self.volume is None:
            raise SelectionError("Please open the item first.")
        if not self.project.model.phases:
            raise SelectionError("Please complete the rock phase classification and then map the hydraulic domain area.")
        signature = (
            id(self.volume),
            tuple((roi.roi_id, roi.plane, int(roi.z_start), int(roi.z_end),
                   int(roi.normal_start), int(roi.normal_end), bool(roi.visible),
                   repr(roi.params)) for roi in self.project.rois),
            tuple((int(phase.phase_id), float(phase.gray_min),
                   float(phase.gray_max)) for phase in self.project.model.sorted_phases()),
        )
        cached = getattr(self, "_hydraulic_region_cache_entry", None)
        if cached is not None and cached[0] == signature:
            return cached[1]
        region = compute_structure_region(self.volume, self.project.rois,
                                         self.project.model)
        self._hydraulic_region_cache = region
        self._hydraulic_region_cache_entry = (signature, region)
        return region

    def refresh_hydraulic_phase_combo(self) -> None:
        if not hasattr(self, "hyd_phase_combo") or self.project is None:
            return
        current = self.hyd_phase_combo.currentData()
        self.hyd_phase_combo.blockSignals(True)
        self.hyd_phase_combo.clear()
        for phase in self.project.model.sorted_phases():
            self.hyd_phase_combo.addItem("%d  %s" % (phase.phase_id, phase.candidate_name),
                                         phase.phase_id)
        if current is not None:
            idx = self.hyd_phase_combo.findData(current)
            if idx >= 0:
                self.hyd_phase_combo.setCurrentIndex(idx)
        self.hyd_phase_combo.blockSignals(False)

    def _phase_name(self, phase_id: int) -> str:
        for phase in self.project.model.phases if self.project else []:
            if int(phase.phase_id) == int(phase_id):
                return phase.candidate_name
        return "phase_%d" % int(phase_id)

    def _hydraulic_context(self) -> Dict:
        payload = {
            "rois": [(roi.roi_id, roi.plane, roi.z_start, roi.z_end,
                      roi.normal_start, roi.normal_end, repr(roi.params))
                     for roi in (self.project.rois.rois if self.project else [])],
            "phases": [(p.phase_id, float(p.gray_min), float(p.gray_max))
                       for p in (self.project.model.sorted_phases()
                                 if self.project else [])],
        }
        digest = hashlib.sha256(json.dumps(
            payload, sort_keys=True, separators=(",", ":"),
            default=str).encode("utf-8")).hexdigest()
        return {"signature": digest, "roi_count": len(payload["rois"]),
                "phase_count": len(payload["phases"])}

    def refresh_hydraulic_table(self) -> None:
        if not hasattr(self, "hyd_mapping_table"):
            return
        self.hyd_mapping_table.setRowCount(0)
        if self.project is None or self.volume is None or not self.project.model.phases:
            return
        try:
            region = self._hydraulic_region()
            bbox = region["bbox_zyx_half_open"]
            payload = self.project.hydraulic_map().mapping_payload(
                bbox, np.asarray(region["roi_mask"], dtype=bool),
                np.asarray(region["rock_labels"], dtype=np.uint8), self.project.model)
        except Exception as exc:  # noqa: BLE001
            self.hyd_selection_label.setText("Hydraulic map statistics failed: %s" % exc)
            return
        hm = self.project.hydraulic_map()
        stored_context = dict(getattr(hm, "mapping_context", {}) or {})
        current_context = self._hydraulic_context()
        if stored_context.get("signature") and stored_context.get("signature") != \
                current_context["signature"]:
            self.hyd_selection_label.setText(
                "Upstream ROI or rock phase has changed: current hydromaps are pending review;"
                "Saved labels do not automatically change, please confirm or reapply/clean before export.")
        rows = payload.get("domains", [])
        self.hyd_mapping_table.setRowCount(len(rows))
        for row, rec in enumerate(rows):
            detail = "%s | %s | %s" % (rec["label_provenance"],
                                       rec["evidence_type"], rec["spatial_scale"])
            values = [str(rec["hydraulic_domain_id"]), rec["domain_name"],
                      str(rec["voxel_count"]), "%.3f" % (rec["volume_fraction"] * 100.0),
                      detail, rec["mapping_status"]]
            for col, value in enumerate(values):
                item = QTableWidgetItem(value)
                item.setFlags(item.flags() & ~Qt.ItemIsEditable)
                item.setToolTip("%s\n%s\nnotes: %s" % (detail, rec["mapping_status"],
                                                         rec.get("notes", "")))
                self.hyd_mapping_table.setItem(row, col, item)

    def begin_hydraulic_component_pick(self) -> None:
        if self.project is None or self.volume is None:
            QMessageBox.information(self, "Hydraulic Domains", "Please open the item first.")
            return
        if not self.project.model.phases:
            QMessageBox.information(self, "Hydraulic Domains", "Please complete the rock phase classification first.")
            return
        self._hydraulic_edit_mode = None
        self.current_tool = "component_select"
        for view in self.views.values():
            view.set_tool("component_select")
        self.statusBar().showMessage(
            "Hydrostructure domain selection: Clicking on target rock connectivity area in XY/XZ/YZ slice left key;"
            "Select to return to the hydraulic domaind domain page sign application.", 10000)

    def toggle_hydraulic_local_correction(self) -> None:
        if self.project is None or self.volume is None:
            QMessageBox.information(self, "Partially modified", "Please open the item first.")
            return
        if getattr(self, "_hydraulic_edit_mode", None):
            self._hydraulic_edit_mode = None
            self.btn_hyd_brush.setText("Refine Selection with Brush")
            self.set_tool("navigate")
            self.statusBar().showMessage("We’ve withdrawn some partial amendments to the hydro-constituent.", 4000)
            return
        if self.hyd_selection is None:
            QMessageBox.information(self, "Partially modified", "Please select the entire greyscale category or a 3D connectivity field first.")
            return
        self.set_tool("annotation")
        self._hydraulic_edit_mode = str(self.hyd_edit_mode.currentData() or "add")
        self.btn_hyd_brush.setText("Quit Partial fixes")
        self.statusBar().showMessage(
            "Partial amendments to the hydraulic constituency: %s; left-click brush to unload and update the constituency."
            % ("Increase" if self._hydraulic_edit_mode == "add" else "Erase"), 10000)

    def _apply_hydraulic_brush_voxels(self, voxels) -> None:
        if self.hyd_selection is None or self.hyd_selection_bbox is None:
            return
        region = self._hydraulic_region()
        bbox = [int(v) for v in self.hyd_selection_bbox]
        z0, y0, x0 = bbox[0], bbox[2], bbox[4]
        local_shape = self.hyd_selection.shape
        roi = np.asarray(region["roi_mask"], dtype=bool)
        added = erased = 0
        mode = self._hydraulic_edit_mode or "add"
        for x, y, z in voxels:
            lz, ly, lx = int(z) - z0, int(y) - y0, int(x) - x0
            if not (0 <= lz < local_shape[0] and 0 <= ly < local_shape[1]
                    and 0 <= lx < local_shape[2]):
                continue
            if not roi[lz, ly, lx]:
                continue
            if mode == "add":
                if not self.hyd_selection[lz, ly, lx]:
                    added += 1
                self.hyd_selection[lz, ly, lx] = True
            else:
                if self.hyd_selection[lz, ly, lx]:
                    erased += 1
                self.hyd_selection[lz, ly, lx] = False
        stats = selection_stats(self.hyd_selection, roi, bbox,
                                self.volume.manifest.spacing_m_xyz)
        selected_rock = np.asarray(region["rock_labels"])[self.hyd_selection & roi]
        phase_names = ", ".join(self._phase_name(int(v))
                               for v in np.unique(selected_rock) if int(v) > 0)
        self.hyd_selection_label.setText(
            "Partial amendments: + %d / - %d Current Selection %s Hemophage ROI Percentage %.3f %% ｜"
            "Current category = %s ｜ bbox = %s"
            % (added, erased, format(stats["voxel_count"], ","),
               stats["volume_fraction"] * 100.0, phase_names or "unassigned",
               stats["bbox_zyx_half_open_global"]))
        self.refresh_views()

    def on_slice_clicked(self, axis: str, payload: Dict) -> None:
        if self.project is None or self.volume is None:
            return
        if getattr(self, "current_tool", "") != "component_select":
            return
        try:
            region = self._hydraulic_region()
            phase_id = self.hyd_phase_combo.currentData()
            if phase_id is None:
                raise SelectionError("Please select attenuation class")
            index = self.sliders[axis].value()
            gx, gy, gz = self._annotation_global_coord(axis, index, payload)
            bbox = flatten_bbox_zyx(region["bbox_zyx_half_open"])
            z0, y0, x0 = int(bbox[0]), int(bbox[2]), int(bbox[4])
            local = (gz - z0, gy - y0, gx - x0)
            phase_mask = select_attenuation_class(
                region["rock_labels"], region["roi_mask"], int(phase_id))
            component = component_at(
                phase_mask, local, connectivity=int(self.hyd_connectivity_combo.currentData()))
            if not component.any():
                raise SelectionError("Click location not in attenuationclass area of selected ROI")
            self._set_hydraulic_selection(component, region, int(phase_id),
                                          "click_component")
        except Exception as exc:  # noqa: BLE001
            QMessageBox.warning(self, "Hydrogen constituencies", "%s: %s" % (type(exc).__name__, exc))

    def select_entire_hydraulic_class(self) -> None:
        try:
            region = self._hydraulic_region()
            phase_id = self.hyd_phase_combo.currentData()
            if phase_id is None:
                raise SelectionError("Please select attenuation class")
            mask = select_attenuation_class(
                region["rock_labels"], region["roi_mask"], int(phase_id))
            if not mask.any():
                raise SelectionError("Current ROI It’s a good idea. attenuation class No body.")
            self._set_hydraulic_selection(mask, region, int(phase_id), "entire_class")
        except Exception as exc:  # noqa: BLE001
            QMessageBox.warning(self, "Hydrogen constituencies", "%s: %s" % (type(exc).__name__, exc))

    def _set_hydraulic_selection(self, mask: np.ndarray, region: Dict,
                                 phase_id: int, source: str) -> None:
        self.hyd_selection = np.asarray(mask, dtype=bool)
        self.hyd_selection_bbox = list(flatten_bbox_zyx(region["bbox_zyx_half_open"]))
        self.hyd_selection_phase = int(phase_id)
        self.hyd_selection_source = str(source)
        stats = selection_stats(mask, np.asarray(region["roi_mask"], dtype=bool),
                                self.hyd_selection_bbox,
                                self.volume.manifest.spacing_m_xyz)
        bbox = stats["bbox_zyx_half_open_global"]
        self.hyd_selection_label.setText(
            "Selection: %s, %s voxels (%.3f %% of ROI). 3D bounds: %s. Source: %s"
            % (self._phase_name(phase_id), format(stats["voxel_count"], ","),
               stats["volume_fraction"] * 100.0, bbox, source))
        if hasattr(self, "show_hydraulic") and not self.show_hydraulic.isChecked():
            # A new hydraulic selection is an explicit user action: show the
            # yellow preview.  Unchecking still hides it together with domains.
            self.show_hydraulic.setChecked(True)
        self.refresh_views()
        self.statusBar().showMessage("Hydrological constituency updated; hydromapping not yet written", 5000)

    def clear_hydraulic_selection(self) -> None:
        self.hyd_selection = None
        self.hyd_selection_bbox = None
        self.hyd_selection_phase = None
        self.hyd_selection_source = None
        if hasattr(self, "hyd_selection_label"):
            self.hyd_selection_label.setText("The electoral districts have been cleared.")
        self.refresh_views()

    def _hydraulic_clear_context(self, scope: str,
                                 domain_id: Optional[int]) -> Dict:
        region = self._hydraulic_region()
        bbox = flatten_bbox_zyx(region["bbox_zyx_half_open"])
        roi = np.asarray(region["roi_mask"], dtype=bool)
        hm = self.project.hydraulic_map()
        if scope == "selection":
            if self.hyd_selection is None:
                raise SelectionError("Currently there are no electoral constituencies to apply; ROI will not be automatically extended.")
            target = np.asarray(self.hyd_selection, dtype=bool).copy()
            if target.shape != roi.shape:
                raise SelectionError("The current selection is not consistent with the hydro shape of ROI. Please re-select.")
        elif scope == "domain":
            if domain_id is None:
                raise SelectionError("No hydropower field specified to be removed.")
            labels = hm.labels_for_bbox(bbox)
            target = roi & (labels == int(domain_id))
        elif scope == "roi":
            target = roi.copy()
        else:
            raise SelectionError("Unknown clearance range: %s" % scope)
        stats = hm.preview_clear(target, bbox)
        stats["roi_voxels"] = int(roi.sum())
        roi_union = region.get("roi_union") or {}
        source_roi_ids = sorted(
            rid for rid, source_mask in roi_union.items()
            if np.any(np.asarray(source_mask, dtype=bool) & target))
        return {"target": target, "bbox": bbox, "roi": roi, "stats": stats,
                "hm": hm, "source_roi_ids": source_roi_ids}

    def open_hydraulic_clear_dialog(self) -> None:
        """Explicit destructive clear; never expands a missing selection."""
        if self.project is None:
            QMessageBox.information(self, "Clear Hydraulic Assignment", "Please open the item first.")
            return
        if not self.project.model.phases:
            QMessageBox.information(self, "Clear Hydraulic Assignment", "Please complete the rock phase classification first.")
            return
        try:
            region = self._hydraulic_region()
            bbox = flatten_bbox_zyx(region["bbox_zyx_half_open"])
            roi = np.asarray(region["roi_mask"], dtype=bool)
        except Exception as exc:  # noqa: BLE001
            QMessageBox.warning(self, "Clear Hydraulic Assignment", str(exc))
            return
        roi_label = "ROI %s / %d physion" % (
            ",".join(r.roi_id for r in self.project.rois.rois) or "None",
            int(roi.sum()))
        dialog = HydraulicClearDialog(
            self.project.name, roi_label, int(roi.sum()),
            self.hyd_selection is not None,
            lambda scope, domain_id: self._hydraulic_clear_context(
                scope, domain_id)["stats"], self)
        if dialog.exec() != HydraulicClearDialog.Accepted:
            return
        scope = dialog.scope()
        domain_id = dialog.domain_id()
        try:
            context = self._hydraulic_clear_context(scope, domain_id)
        except Exception as exc:  # noqa: BLE001
            QMessageBox.warning(self, "Clear Hydraulic Assignment", "%s: %s"
                                % (type(exc).__name__, exc))
            return
        stats = context["stats"]
        target_count = int(stats["target_voxel_count"])
        assigned = int(stats["cleared_assigned_voxels"])
        if target_count <= 0 or assigned <= 0:
            QMessageBox.information(
                self, "Clear Hydraulic Assignment",
                "There are no saved hydro-enrichment values within the target range; no documents have been modified.")
            return
        domain_text = ("Specify Field %s" % HYDRAULIC_DOMAINS[int(domain_id)]
                       if scope == "domain" else
                       ("Current Selection" if scope == "selection" else "ROI total hydro-enrichment value"))
        large = assigned >= 100_000 or (stats["roi_voxels"] and
                                        assigned / stats["roi_voxels"] >= 0.05)
        answer = QMessageBox.question(
            self, "Confirm the clean-up.",
            "Projects: %s \n ROI： %s \n Scope: %s \n Target physical condition: %s \n Already assigned value will be removed: %s \n"
            "After clearance returns 0=UNASSIGNED, provenance=unentitled value. \n"
            "Original greyscale, ROI, graphs and training labels remain unchanged. \n\n%s"
            % (self.project.name, roi_label, domain_text,
               format(target_count, ","), format(assigned, ","),
               "This is a wide range operation, please confirm and continue." if large else "Confirm implementation?"),
            QMessageBox.Yes | QMessageBox.No, QMessageBox.No)
        if answer != QMessageBox.Yes:
            return
        try:
            if scope == "selection":
                edit = context["hm"].clear_mask(
                    context["target"], context["bbox"], scope="selection",
                    reason="GUI explicit clear of current selection",
                    source_roi_ids=context.get("source_roi_ids"))
            elif scope == "domain":
                edit = context["hm"].clear_domain_in_roi(
                    context["bbox"], context["roi"], int(domain_id),
                    reason="GUI explicit clear of ROI domain",
                    source_roi_ids=context.get("source_roi_ids"))
            else:
                edit = context["hm"].clear_roi(
                    context["bbox"], context["roi"],
                    reason="GUI explicit clear of all ROI hydraulic assignments",
                    source_roi_ids=context.get("source_roi_ids"))
        except Exception as exc:  # noqa: BLE001
            QMessageBox.critical(self, "Failed to remove hydro-enrichment value", "%s: %s"
                                 % (type(exc).__name__, exc))
            return
        self._after_hydraulic_clear(
            "Erased hydro-enrichment value: %s ， %s In Individual %s A given body returns 0 = UNASSIGNED ；"
            "edit=%s" % (domain_text, format(target_count, ","),
                         format(assigned, ","), edit["edit_id"]))

    def _after_hydraulic_clear(self, message: str) -> None:
        self._hydraulic_labels_cache = None
        self.hyd_selection = None
        self.hyd_selection_bbox = None
        self.hyd_selection_phase = None
        if hasattr(self, "hyd_selection_label"):
            self.hyd_selection_label.setText("Selection cleared and hydraulic assignment saved.")
        try:
            self.project.hydraulic_map().set_mapping_context(self._hydraulic_context())
            self.project.save()
        except Exception as exc:  # noqa: BLE001
            QMessageBox.warning(self, "Save Failed", str(exc))
        self.refresh_hydraulic_table()
        self.refresh_views()
        self._update_hydraulic_history_buttons()
        self.statusBar().showMessage(message, 12000)

    def undo_hydraulic_clear(self) -> None:
        if self.project is None:
            return
        try:
            record = self.project.hydraulic_map().undo_last_clear()
        except Exception as exc:  # noqa: BLE001
            QMessageBox.critical(self, "Uncleaning failed", str(exc))
            return
        if record is None:
            QMessageBox.information(self, "Undo Clear", "There is no record of the removal of the water that can be revoked.")
            return
        self._after_hydraulic_clear(
            "Water removal has been withdrawn: edit = %s; restoration of field and provenance." % record["edit_id"])

    def redo_hydraulic_clear(self) -> None:
        if self.project is None:
            return
        try:
            record = self.project.hydraulic_map().redo_last_clear()
        except Exception as exc:  # noqa: BLE001
            QMessageBox.critical(self, "Redo Cleaning Failed", str(exc))
            return
        if record is None:
            QMessageBox.information(self, "Redo Clear", "There are no records of water removal that can be duplicated.")
            return
        self._after_hydraulic_clear(
            "Reworked for hydraulic clean-up: edit = %s; target vivo returns to 0 = UNASSIGNED."
            % record["edit_id"])

    def _update_hydraulic_history_buttons(self) -> None:
        if not all(hasattr(self, name) for name in
                   ("btn_hyd_undo", "btn_hyd_redo", "project")):
            return
        try:
            hm = self.project.hydraulic_map() if self.project is not None else None
            undo_depth = hm.undo_depth() if hm is not None else 0
            redo_depth = hm.redo_depth() if hm is not None else 0
        except Exception:  # noqa: BLE001
            undo_depth = redo_depth = 0
        self.btn_hyd_undo.setEnabled(undo_depth > 0)
        self.btn_hyd_redo.setEnabled(redo_depth > 0)
        self.btn_hyd_undo.setText("Undo Clear (%d)" % undo_depth)
        self.btn_hyd_redo.setText("Redo Clear (%d)" % redo_depth)

    def _hydraulic_selection_phase_ids(self) -> List[int]:
        if self.hyd_selection is None:
            return []
        region = self._hydraulic_region()
        roi = np.asarray(region["roi_mask"], dtype=bool)
        rock = np.asarray(region["rock_labels"])
        selected = np.asarray(self.hyd_selection, dtype=bool) & roi
        values = rock[selected]
        return sorted(int(v) for v in np.unique(values) if int(v) > 0)

    def _roi_ids_for_mask(self, mask: np.ndarray, region: Optional[Dict] = None
                         ) -> List[str]:
        region = region or self._hydraulic_region()
        target = np.asarray(mask, dtype=bool)
        return sorted(
            rid for rid, source_mask in (region.get("roi_union") or {}).items()
            if np.any(np.asarray(source_mask, dtype=bool) & target))

    def apply_hydraulic_selection(self) -> None:
        if self.project is None or self.hyd_selection is None:
            QMessageBox.information(self, "Hydraulic Domains", "Please select the greyscale category or 3D connectivity field first.")
            return
        domain_id = int(self.hyd_domain_combo.currentData())
        provenance = PROVENANCE_NAMES[int(self.hyd_provenance_combo.currentData())]
        try:
            phase_ids = self._hydraulic_selection_phase_ids()
            source_roi_ids = self._roi_ids_for_mask(self.hyd_selection)
            record = self.project.hydraulic_map().set_mask(
                self.hyd_selection, self.hyd_selection_bbox, domain_id,
                provenance=provenance,
                evidence_type=self.hyd_evidence_type.text().strip() or "unknown",
                evidence_source=self.hyd_evidence_source.text().strip() or "unspecified",
                spatial_scale=self.hyd_spatial_scale.text().strip() or "unresolved",
                notes=self.hyd_notes.text().strip(),
                confirm_resolved_void=self.hyd_confirm_void.isChecked(),
                source_attenuation_classes=phase_ids,
                source_description=", ".join(self._phase_name(v) for v in phase_ids),
                source_roi_ids=source_roi_ids,
                selection_kind=getattr(self, "hyd_selection_source", ""))
        except Exception as exc:  # noqa: BLE001
            QMessageBox.warning(self, "Hydraulic mapping failed.", "%s: %s" % (type(exc).__name__, exc))
            return
        self.project.hydraulic_map().set_mapping_context(self._hydraulic_context())
        self.project.save()
        self._hydraulic_labels_cache = None
        self.refresh_hydraulic_table()
        self.refresh_views()
        self._update_hydraulic_history_buttons()
        self.statusBar().showMessage(
            "Written: %s: %s; Bodyin = %s; provenance = %s"
            % (HYDRAULIC_DOMAINS[domain_id], record["assignment_id"],
               record["voxel_count"], provenance), 10000)

    def add_hydraulic_selection_to_rf(self) -> None:
        if self.project is None or self.hyd_selection is None:
            QMessageBox.information(self, "Add Training Sample", "Please select the greyscale category or 3D connectivity field first.")
            return
        try:
            from ..ase.annotations import AnnotationRegion
            bbox = self.hyd_selection_bbox
            z0, z1, y0, y1, x0, x1 = (int(v) for v in bbox)
            runs = mask_to_runs(self.hyd_selection)
            provenance = PROVENANCE_NAMES[int(self.hyd_provenance_combo.currentData())]
            source_roi_ids = self._roi_ids_for_mask(self.hyd_selection)
            region = AnnotationRegion(
                region_id="region_" + uuid.uuid4().hex[:12],
                label=self._phase_name(self.hyd_selection_phase),
                class_id=int(self.hyd_selection_phase),
                plane=self.roi_plane(),
                bbox_zyx=[z0, z1, y0, y1, x0, x1],
                runs=runs,
                provenance=provenance,
                training_weight=float(self.hyd_training_weight.value()),
                source="hydraulic_selected_mask",
                source_roi_ids=source_roi_ids,
                note="RF labeled samples added by the hydraulic domaind domain; not mineral real; source ROI recorded.")
            self.project.annotation_store().add_region(region)
            self.refresh_annotation_overlays()
            self.statusBar().showMessage(
                "Sample RF: %s physion, provenance = %s, weight = %.2f, runs = %d"
                % (sum(r[3] for r in runs), provenance,
                   region.training_weight, len(runs)), 10000)
        except Exception as exc:  # noqa: BLE001
            QMessageBox.warning(self, "Failed to add RF sample",
                                "%s: %s" % (type(exc).__name__, exc))

    def _build_actions(self) -> None:
        toolbar = QToolBar("Main Toolbar")
        self.addToolBar(toolbar)
        act_new = QAction("New Project", self)
        act_new.setShortcut(QKeySequence.New)
        act_new.triggered.connect(self.new_project)
        act_open = QAction("Open Project", self)
        act_open.setShortcut(QKeySequence.Open)
        act_open.triggered.connect(self.open_project)
        act_save = QAction("Save Project", self)
        act_save.setShortcut(QKeySequence.Save)
        act_save.triggered.connect(self.save_project)
        act_export_b = QAction("Export Structure Package…", self)
        act_export_b.triggered.connect(self.open_export_for_b_dialog)
        act_recent = QAction("View Recent Delivery...", self)
        act_recent.triggered.connect(self.view_recent_delivery)
        act_structure_stream = QAction("Stream Structure Package (Large ROI or Full Channel)", self)
        act_structure_stream.triggered.connect(self.export_structure_stream_gui)
        act_export = QAction("Export Legacy OpenLB Package", self)
        act_export.triggered.connect(self.export_model)
        for act in (act_new, act_open, act_save, act_export_b, act_recent):
            toolbar.addAction(act)
        toolbar.addSeparator()
        act_preview = QAction("3D Preview", self)
        act_preview.triggered.connect(self.show_3d_preview)
        toolbar.addAction(act_preview)

        menu_file = self.menuBar().addMenu("File")
        for act in (act_new, act_open, act_save):
            menu_file.addAction(act)
        menu_file.addSeparator()
        menu_file.addAction(act_export_b)
        menu_file.addAction(act_recent)
        menu_file.addSeparator()
        act_project_dir = QAction("Open Project Folder", self)
        act_project_dir.triggered.connect(self.open_project_folder)
        act_annotations = QAction("Open Annotations", self)
        act_annotations.triggered.connect(self.open_annotations_file)
        act_rock_labels = QAction("Open Rock Phase Labels", self)
        act_rock_labels.triggered.connect(self.open_rock_label_file)
        act_hydraulic = QAction("Open Hydraulic Mapping", self)
        act_hydraulic.triggered.connect(self.open_hydraulic_mapping_file)
        act_final_package = QAction("View final structure package", self)
        act_final_package.triggered.connect(self.open_final_structure_package)
        for act in (act_project_dir, act_annotations, act_rock_labels,
                    act_hydraulic, act_final_package):
            menu_file.addAction(act)
        menu_file.addSeparator()
        quit_act = QAction("Exit", self)
        quit_act.triggered.connect(self.close)
        menu_file.addAction(quit_act)
        menu_view = self.menuBar().addMenu("View")
        menu_view.addAction(act_preview)
        menu_view.addSeparator()
        act_backend = QAction("Retest Backend", self)
        act_backend.triggered.connect(self.refresh_backend)
        menu_view.addAction(act_backend)
        menu_analysis = self.menuBar().addMenu("Analysis")
        act_recommend = QAction("Recommend Thresholds", self)
        act_recommend.triggered.connect(self.run_recommendation)
        menu_analysis.addAction(act_recommend)
        menu_ase = self.menuBar().addMenu("3D-ASE")
        act_ase_train = QAction("Train or Update Active Model", self)
        act_ase_train.triggered.connect(self.train_ase)
        menu_ase.addAction(act_ase_train)
        act_ase_predict = QAction("Predict Classes and Uncertainty", self)
        act_ase_predict.triggered.connect(self.predict_ase)
        menu_ase.addAction(act_ase_predict)
        act_ase_query = QAction("Export Active Learning Query Points", self)
        act_ase_query.triggered.connect(self.query_ase)
        menu_ase.addAction(act_ase_query)
        menu_ase.addSeparator()
        act_ase_status = QAction("3D-ASE Status / CUDA", self)
        act_ase_status.triggered.connect(self.show_ase_status)
        menu_ase.addAction(act_ase_status)
        menu_advanced = self.menuBar().addMenu("Advanced")
        legacy_menu = menu_advanced.addMenu("Legacy Formats")
        legacy_menu.addAction(act_structure_stream)
        legacy_menu.addAction(act_export)
        help_menu = self.menuBar().addMenu("Help")
        act_manual = QAction("Open User Guide", self)
        act_manual.setShortcut(QKeySequence("F1"))
        act_manual.triggered.connect(self.open_manual)
        help_menu.addAction(act_manual)
        help_menu.addSeparator()
        about = QAction("About and Known Limitations", self)
        about.triggered.connect(self.show_about)
        help_menu.addAction(about)

    # ------------------------------------------------------------ project
    def new_project(self) -> None:
        dialog = NewProjectDialog(self)
        if dialog.exec() != NewProjectDialog.Accepted:
            return
        try:
            name, manifest, parent_dir, target_dir = dialog.build()
            project = create_project(target_dir, name, manifest)
            project.save()
        except Exception as exc:  # noqa: BLE001
            QMessageBox.critical(self, "New item failed", str(exc))
            return
        self.set_project(project)
        self.statusBar().showMessage(
            "Already in Parent Directory %s Create items below %s" % (parent_dir, target_dir), 12000)

    def import_from_dragonfly(self) -> None:
        """Create a project from a real Channel subset; no whole-volume copy."""
        dialog = DragonflyImportDialog(self)
        if dialog.exec() != DragonflyImportDialog.Accepted:
            return
        try:
            spec = dialog.build()
        except Exception as exc:  # noqa: BLE001
            QMessageBox.critical(self, "Import from Dragonfly failed", str(exc))
            return
        self.import_dragonfly_spec(spec)

    def import_dragonfly_spec(self, spec: Dict) -> bool:
        """Execute STREAMED_IMPORT or LINKED_CHANNEL; verify before reporting."""
        created_target = False
        try:
            from ..core.dragonfly_import import validate_bbox
            validate_bbox(spec["bbox"], spec["channel"].get("shape_zyx") or [0, 0, 0])
            access = spec.get("access_mode", "STREAMED_IMPORT")
            if os.path.exists(spec["target"]):
                raise RuntimeError("Destination directory already exists: %s" % spec["target"])
            if access == "LINKED_CHANNEL":
                from ..core.linked import create_linked_descriptor
                os.makedirs(spec["target"], exist_ok=False)
                created_target = True
                descriptor_path, manifest = create_linked_descriptor(
                    spec["target"], spec["channel"], spec["bbox"],
                    chunk_voxels=spec.get("chunk_voxels", 16_000_000),
                    time_index=spec.get("time_index", 0))
                project = create_project(spec["target"], spec["name"], manifest)
                project.notes = ("LINKED_CHANNEL; source GUID = %s; bbox = %s;"
                                 "Cache block only when read, not copied complete Channel."
                                 % (spec["channel"].get("guid"), spec["bbox"]))
                raw_sha = None
                meta = {"source_guid": spec["channel"].get("guid"),
                        "source_title": spec["channel"].get("title"),
                        "dtype": spec["channel"].get("dtype_name"),
                        "source_bbox_zyx_half_open": spec["bbox"]}
                write_json = {"schema": "ctpro.import.linked/1",
                              "descriptor": os.path.relpath(descriptor_path,
                                                            spec["target"]),
                              "selected_roi": spec.get("roi"),
                              "import_bbox_zyx_half_open": spec["bbox"],
                              "raw_sha256": None}
                with open(os.path.join(spec["target"], "dataset", "source_import.json"),
                          "x", encoding="utf-8") as handle:
                    json.dump(write_json, handle, ensure_ascii=False, indent=2)
                    handle.write("\n")
            else:
                from ..core.import_stream import import_streamed_channel
                client = backend_probe.active_bridge_client()
                created_target = True
                cancel_event = threading.Event()
                progress = QProgressDialog(
                    "Reading Dragonfly Channel...", "Cancel Import", 0, 1, self)
                progress.setWindowTitle("Dragonfly Current Import")
                progress.setWindowModality(Qt.WindowModal)
                progress.setMinimumDuration(0)
                progress.setAutoClose(False)
                progress.setAutoReset(False)
                started = time.perf_counter()
                try:
                    def _progress(info):
                        if progress.wasCanceled():
                            cancel_event.set()
                        total = max(1, int(info.get("total") or 1))
                        completed = int(info.get("completed") or 0)
                        written = int(info.get("bytes_written") or 0)
                        elapsed = max(1e-6, time.perf_counter() - started)
                        rate = (written / 2**20) / elapsed
                        remaining = max(0, total - completed)
                        eta = (remaining * elapsed / completed
                               if completed else 0.0)
                        progress.setMaximum(total)
                        progress.setValue(completed)
                        progress.setLabelText(
                            "%d / %d block (%.3f / %.3f GiB) \n"
                            "Average %.2f MiB/s; projected remaining %.0f s; current block %s"
                            % (completed, total, written / 2**30,
                               int(info.get("total_bytes") or 0) / 2**30,
                               rate, eta, info.get("chunk_index")))
                        QApplication.processEvents()
                    result = import_streamed_channel(
                        spec["target"], spec["name"], spec["channel"], spec["bbox"],
                        client, chunk_voxels=spec.get("chunk_voxels", 16_000_000),
                        time_index=spec.get("time_index", 0),
                        progress_callback=_progress, cancel_event=cancel_event)
                finally:
                    progress.close()
                manifest = result["manifest"]
                raw_sha = result["raw_sha256"]
                meta = {"source_guid": spec["channel"].get("guid"),
                        "source_title": spec["channel"].get("title"),
                        "dtype": manifest.dtype,
                        "source_bbox_zyx_half_open": spec["bbox"],
                        "chunk_plan": result["plan"]}
                project = create_project(spec["target"], spec["name"], manifest)
                project.notes = ("STREAMED_IMPORT ;sources GUID = %s ;sources bbox = %s ； raw_sha256 = %s"
                                 % (spec["channel"].get("guid"), spec["bbox"], raw_sha))
            roi_info = spec.get("roi")
            if roi_info:
                source_bbox = manifest.source_bbox_zyx_half_open
                rb = roi_info.get("bbox_zyx_half_open") or []
                if len(rb) == 3 and source_bbox:
                    rel_z0 = int(rb[0][0]) - int(source_bbox[0])
                    rel_z1 = int(rb[0][1]) - int(source_bbox[0])
                    rel_y0 = int(rb[1][0]) - int(source_bbox[2])
                    rel_y1 = int(rb[1][1]) - int(source_bbox[2])
                    rel_x0 = int(rb[2][0]) - int(source_bbox[4])
                    rel_x1 = int(rb[2][1]) - int(source_bbox[4])
                    if (0 <= rel_z0 < rel_z1 <= manifest.shape_zyx[0]
                            and 0 <= rel_y0 < rel_y1 <= manifest.shape_zyx[1]
                            and 0 <= rel_x0 < rel_x1 <= manifest.shape_zyx[2]):
                        from ..core.roi import ROI
                        runs2d = roi_info.get("mask_rle") or []
                        runs3d = roi_info.get("mask_rle_3d")
                        if spec.get("custom_roi") or runs3d:
                            if not runs3d:
                                # The bridge exported an XY-extruded Dragonfly
                                # ROI.  Encode it explicitly as a 3D custom ROI,
                                # not as a cube/cuboid parameterisation.
                                runs3d = []
                                for zz in range(rel_z1 - rel_z0):
                                    runs3d.extend([[zz, y, x, length]
                                                   for y, x, length in runs2d])
                            roi = ROI(roi_id="", name=str(roi_info.get("title")
                                                         or "Dragonfly_CUSTOM_ROI"),
                                      shape_kind="custom",
                                      params={"x0": rel_x0, "y0": rel_y0,
                                              "x1": rel_x1, "y1": rel_y1,
                                              "runs": runs3d},
                                      z_start=rel_z0, z_end=rel_z1,
                                      notes=("CUSTOM_ROI: Import from DragonflyZXROIZ%s;"
                                             "Source 3D RLE reserved, without morphological expansion."
                                             % roi_info.get("guid")))
                        else:
                            roi = ROI(roi_id="", name=str(roi_info.get("title")
                                                         or "Dragonfly_ROI"),
                                      shape_kind="mask",
                                      params={"x0": rel_x0, "y0": rel_y0,
                                              "x1": rel_x1, "y1": rel_y1,
                                              "runs": runs2d},
                                      z_start=rel_z0, z_end=rel_z1,
                                      dragonfly_roi_guid=str(roi_info.get("guid") or ""),
                                      notes="Import from Dragonfly ROI%s; source bbox and RLE reserved."
                                            % roi_info.get("guid"))
                        roi.dragonfly_roi_guid = str(roi_info.get("guid") or "")
                        project.rois.add(roi)
            project.save()
        except Exception as exc:  # noqa: BLE001
            if created_target:
                shutil.rmtree(spec["target"], ignore_errors=True)
            QMessageBox.critical(self, "Import from Dragonfly failed",
                                 "%s: %s" % (type(exc).__name__, exc))
            return False
        self.set_project(project)
        self.statusBar().showMessage(
            "Imported from Dragonfly (%s): %s (source %s, bbox = %s, %s body)"
            % (access, project.name, meta.get("source_guid"), spec["bbox"],
               format(spec.get("voxels", 0), ",")), 15000)
        return True

    def open_project(self) -> None:
        path = QFileDialog.getExistingDirectory(self, "Select Item Directory")
        if path:
            self.open_project_path(path)

    def open_project_path(self, path: str) -> bool:
        try:
            project = Project.load(path)
            project.volume()
        except Exception as exc:  # noqa: BLE001
            QMessageBox.critical(self, "Failed to open item", str(exc))
            return False
        self.set_project(project)
        return True

    def set_project(self, project: Project) -> None:
        self.project = project
        self.volume = project.volume()
        if hasattr(self, "native_multiroi_label_combo"):
            self.native_multiroi_label_combo.clear()
            self._native_last_multiroi = None
            self._native_last_result = None
            self._native_last_roi_id = None
            self._native_last_phase_id = None
            self._native_phase_undo = None
            self._update_native_buttons()
        self.hist = None
        self.last_recommendation = None
        self.hyd_selection = None
        self.hyd_selection_bbox = None
        self.hyd_selection_phase = None
        self.hyd_selection_source = None
        self._hydraulic_region_cache = None
        self._hydraulic_region_cache_entry = None
        self._annotation_display_cache = None
        self._hydraulic_labels_cache = None
        nz, ny, nx = self.volume.shape
        # Choose the plane that exposes the two long edges, but never lock the
        # other planes.  ZYX=(2300,2200,500) -> YZ with normal X.
        recommended = self._recommended_plane_for_shape(self.volume.shape)
        self.roi_plane_combo.blockSignals(True)
        self.roi_plane_combo.setCurrentText(recommended)
        self.roi_plane_combo.blockSignals(False)
        self.on_roi_plane_changed(recommended)
        self.sliders["z"].setRange(0, nz - 1)
        self.sliders["y"].setRange(0, ny - 1)
        self.sliders["x"].setRange(0, nx - 1)
        self.sliders["z"].setValue(nz // 2)
        self.sliders["y"].setValue(ny // 2)
        self.sliders["x"].setValue(nx // 2)
        self.fixed_index_spin.setValue(self.sliders[self.roi_view_axis()].value())
        self._pending_thresholds = []
        self._active_thresholds = self._active_thresholds_from_model()
        self._update_threshold_state_label()
        if hasattr(self, "show_hydraulic"):
            # A display toggle must not leak from the previous project; the
            # hydraulic overlay starts hidden for every project.
            self.show_hydraulic.setChecked(False)
        lo, hi = self.volume.value_range()
        self.window_min.setValue(lo)
        self.window_max.setValue(hi)
        self.dataset_label.setText(
            "%s \n %s \n shape ZYX = %s dtype = %s \n spacing= %s m ( %s ) \n File %.1f MB %s"
            % (project.name, os.path.basename(project.dataset_manifest.path),
               list(self.volume.shape), self.volume.dtype,
               ["%.4g" % v for v in project.dataset_manifest.spacing_m_xyz],
               project.dataset_manifest.spacing_evidence,
               os.path.getsize(project.dataset_manifest.path) / 1e6,
               ("\n Dragonfly: %s \n GUID: %s \n Source shape ZYX = %s ;sources bbox = %s"
                % (project.dataset_manifest.source_title or "",
                   project.dataset_manifest.source_guid or "",
                   list(project.dataset_manifest.source_shape_zyx or []),
                   list(project.dataset_manifest.source_bbox_zyx_half_open or []))
                if project.dataset_manifest.source_kind == "dragonfly_channel" else "")))
        self.refresh_roi_list()
        self.refresh_phase_table(include_hydraulic=False)
        # Only read the slice that is visible.  An X slice of a C-order
        # 500 x 1800 x 2300 volume is strided across the complete file; loading
        # all three orthogonal views here would touch ~4 GB before the window
        # appears.  The other views refresh when their tabs are activated.
        current_index = self.tabs.currentIndex()
        current_axis = {0: "z", 1: "y", 2: "x"}.get(current_index)
        if current_axis is not None:
            self.refresh_view(current_axis)
        if hasattr(self, "hyd_mapping_table"):
            self.hyd_mapping_table.setRowCount(0)
            self.hyd_selection_label.setText(
                "When you open the Hydrostructural Field page, you press the current ROI / rock phase; you will not block the main window when the item is loaded.")
        if self.right_tabs.currentIndex() == getattr(self, "hydraulic_tab_index", -1):
            QTimer.singleShot(0, self.refresh_hydraulic_table)
        self._update_hydraulic_history_buttons()
        self._populate_native_project_objects()
        # Backend probing starts a helper process and may wait for a bridge
        # timeout.  Never hold the main window hostage for that; update the
        # indicator shortly after the window is visible.
        QTimer.singleShot(250, self.refresh_backend)
        if hasattr(self, "native_status_label"):
            self.native_status_label.setText(
                "The item is loaded; click ”Detecting Native Capability” to read the Dragonfly actual plugin/ API.")
        self.view3d_model = None
        self._init_view3d_model()
        self._view3d_camera_ready = False
        self._view3d_pending_camera = bool((project.view3d or {}).get("camera"))
        if self.view3d_model is not None and self.project.view3d:
            mode = self.project.view3d.get("mode")
            if mode == "Mobile Tabs":
                mode = "Hydraulic Domains"  # migrate the removed duplicate mode
            if mode in MODES:
                self.preview_mode_combo.setCurrentText(mode)
            if "stride" in self.project.view3d:
                self.preview_stride_spin.setValue(int(self.project.view3d["stride"]))
        # Do not build the 3-D scene while opening a project.  On a full 500 x
        # 1800 x 2300 CT this construction can consume several GB and block the
        # main window before it is even shown.  The 3-D tab refreshes itself on
        # first activation; only refresh here when that tab is already active
        # (for example when switching projects from the preview page).
        if self.tabs.currentIndex() == getattr(self, "preview_tab_index", -1):
            QTimer.singleShot(0, lambda: self.refresh_3d(force=True))
        else:
            self.preview_status.setText(
                "The 3D scene has not yet been constructed; the current ROI is constructed after opening the 3D Preview tab.")
        self.hist_view.set_histogram(None)
        self.statusBar().showMessage("Item loaded: %s" % project.root_dir)
        self.setWindowTitle("%s — %s" % (APP_TITLE, project.name))

    def save_project(self) -> None:
        if self.project is None:
            return
        try:
            if getattr(self, "view3d_model", None) is not None:
                state = self.view3d_model.state()
                if self.viewer3d.available:
                    cam = self.viewer3d.current_camera()
                    if cam:
                        state["camera"] = cam
                self.project.view3d = state
            self.project.save()
            if self.project.model.phases and len(self.project.rois):
                region = compute_region(self.volume, self.project.rois,
                                        self.project.model, self.project.flow)
                self.project.save_rock_model_arrays({
                    "rock_phase_labels": region["rock_labels"],
                    "flow_model_labels": region["flow_labels"],
                    "porosity_map": region["porosity"],
                    "permeability_map": np.stack([region["kxx"], region["kyy"],
                                                  region["kzz"]], axis=-1),
                })
            self.statusBar().showMessage("Saved items to %s" % self.project.root_dir)
        except Exception as exc:  # noqa: BLE001
            QMessageBox.critical(self, "Save Failed", str(exc))

    def open_manual(self) -> None:
        """Open the local user guide."""
        docs = os.path.abspath(os.path.join(os.path.dirname(__file__), os.pardir,
                                           os.pardir, "docs"))
        candidates = [os.path.join(docs, name) for name in
                      ("user-guide.pdf", "user-guide.md")]
        for path in candidates:
            if os.path.isfile(path):
                QDesktopServices.openUrl(QUrl.fromLocalFile(path))
                self.statusBar().showMessage("Opened Operations Manual: %s" % path, 8000)
                return
        QMessageBox.information(
            self, "Operational Manual", "No local manual found. Please check the directory: \n %s" % docs)

    def _open_existing(self, path: str, title: str) -> None:
        if not path or not os.path.exists(path):
            QMessageBox.information(self, title, "No file or directory exists: \n %s" % path)
            return
        QDesktopServices.openUrl(QUrl.fromLocalFile(path))
        self.statusBar().showMessage("Open: %s" % path, 8000)

    def open_project_folder(self) -> None:
        if self.project is None:
            QMessageBox.information(self, "Project Folders", "Please open the item first.")
            return
        self._open_existing(self.project.root_dir, "Project Folders")

    def open_annotations_file(self) -> None:
        if self.project is None:
            QMessageBox.information(self, "Manual Notation", "Please open the item first.")
            return
        path = self.project.annotations_file
        if not os.path.isfile(path):
            path = os.path.dirname(path)
        self._open_existing(path, "Manually label files")

    def open_rock_label_file(self) -> None:
        if self.project is None:
            QMessageBox.information(self, "Rock Phase Tags", "Please open the item first.")
            return
        candidates = [
            os.path.join(self.project.rock_model_dir, "rock_phase_labels.raw"),
            os.path.join(self.project.rock_model_dir, "segmentation.json"),
            self.project.rock_model_dir,
        ]
        for path in candidates:
            if os.path.exists(path):
                self._open_existing(path, "Rock Phase Tag File")
                return
        QMessageBox.information(self, "Rock Phase Tags", "There is no logiform tag file available.")

    def open_hydraulic_mapping_file(self) -> None:
        if self.project is None:
            QMessageBox.information(self, "Hydrography", "Please open the item first.")
            return
        candidates = [self.project.hydraulic_mapping_file,
                      self.project.hydraulic_codes_file,
                      self.project.rock_model_dir]
        for path in candidates:
            if os.path.exists(path):
                self._open_existing(path, "Hydraulic mapping files")
                return
        QMessageBox.information(self, "Hydrography", "No hydromagnography files are available.")

    def open_final_structure_package(self) -> None:
        if self.project is None:
            QMessageBox.information(self, "Structure package", "Please open the item first.")
            return
        candidates = []
        for record in reversed(self.project.export_records):
            if record.get("dir"):
                candidates.append(str(record["dir"]))
        candidates.extend([
            os.path.join(self.project.root_dir, "structure_export"),
            os.path.join(self.project.root_dir, "export"),
        ])
        for path in candidates:
            if os.path.exists(path):
                self._open_existing(path, "Final Structure Package")
                return
        QMessageBox.information(self, "Structure package", "The structure package has not yet been exported.")

    def show_about(self) -> None:
        QMessageBox.information(
            self, "About %s" % APP_TITLE,
            "FRLBM Workbench prepares micro-CT volumes for downstream modeling. "
            "It supports orthogonal ROI editing, sparse brush annotation, "
            "intensity segmentation, hydraulic domain mapping, and verified structure export.\n\n"
            "When a Dragonfly session supports them, the workbench can run native thresholds, "
            "Local Otsu, ROI Boolean operations, 3D connected components, and MultiROI read-back. "
            "Native interactive tools keep their own operator steps.\n\n"
            "Use independent evidence such as SEM/EDS to assign mineral identities. "
            "Permeability and solver settings require downstream modeling or measurements.")

    def show_roi_help(self) -> None:
        QMessageBox.information(
            self, "ROI Help",
            "<b>Draw and save a 3D region</b><br>"
            "Choose XY, XZ, or YZ and draw in the matching view. The current slice "
            "is a preview. Set a start and exclusive end on the perpendicular axis "
            "to control the depth.<br><br>"
            "Draw Cube uses the same voxel count on each axis. "
            "Draw Cuboid allows independent lengths. Physical dimensions depend "
            "on the measured or assumed spacing.<br><br>"
            "The preview shows bounds, voxel count, and physical size. Save the project "
            "to keep the ROI and its geometry. The source volume is read-only.")

    def show_brush_help(self) -> None:
        QMessageBox.information(
            self, "Annotation Brush Help",
            "<b>Record samples for segmentation</b><br>"
            "Choose a class, label source, training weight, and diameter in voxels. "
            "Use 2D mode for the current slice or set a depth in 3D mode to include "
            "nearby slices on the perpendicular axis.<br><br>"
            "Drag to paint. Right-drag erases, or enable left-button erase mode. "
            "Use Undo Stroke and Redo Stroke to review changes. "
            "Manual labels take priority over weak labels.<br><br>"
            "Brush strokes supply training samples. Use the hydraulic-domain controls "
            "to edit hydraulic assignments and the ROI tools to edit analysis regions.")

    # -------------------------------------------------------------- ROI
    def recommended_plane(self) -> str:
        """Recommend extruding along the thinnest array axis.

        ZYX=(2300,2200,500) therefore recommends YZ (normal X), which exposes
        the two long edges.  This is only a default; every plane remains
        selectable.
        """
        if self.volume is None:
            return "XY"
        nz, ny, nx = self.volume.shape
        normal_axis = min((("Z", nz), ("Y", ny), ("X", nx)), key=lambda item: item[1])[0]
        return {"Z": "XY", "Y": "XZ", "X": "YZ"}[normal_axis]

    def roi_plane(self) -> str:
        combo = getattr(self, "roi_plane_combo", None)
        return combo.currentText() if combo is not None else "XY"

    def roi_view_axis(self) -> str:
        return PLANE_VIEW_AXIS[self.roi_plane()]

    def normal_range(self) -> Tuple[int, int]:
        return int(self.z_start_spin.value()), int(self.z_end_spin.value())

    def on_roi_plane_changed(self, plane: str) -> None:
        if self.volume is None:
            return
        if plane not in PLANE_AXES:
            plane = "XY"
        nz, ny, nx = self.volume.shape
        normal_dim = {"XY": nz, "XZ": ny, "YZ": nx}[plane]
        fixed_dim = normal_dim
        axis = PLANE_VIEW_AXIS[plane]
        u_axis, v_axis, n_axis = PLANE_AXES[plane]
        self.fixed_axis_label.setText(n_axis)
        self.normal_start_label.setText("%s_start" % n_axis)
        self.normal_end_label.setText("%s _end (excluding)" % n_axis)
        self.roi_plane_hint.setText(
            "Horizontal %s, vertical %s. Fixed axis %s, depth along %s. Image size %s."
            % (u_axis, v_axis, n_axis, n_axis,
               "%d×%d" % ({"XY": (ny, nx), "XZ": (nz, nx),
                            "YZ": (nz, ny)}[plane])))
        self.fixed_index_spin.blockSignals(True)
        self.fixed_index_spin.setRange(0, max(0, fixed_dim - 1))
        self.fixed_index_spin.setValue(int(self.sliders[axis].value())
                                       if axis in getattr(self, "sliders", {})
                                       else fixed_dim // 2)
        self.fixed_index_spin.blockSignals(False)
        self.z_start_spin.blockSignals(True)
        self.z_end_spin.blockSignals(True)
        self.z_start_spin.setRange(0, max(0, normal_dim - 1))
        self.z_end_spin.setRange(1, max(1, normal_dim))
        self.z_start_spin.setValue(0)
        self.z_end_spin.setValue(normal_dim)
        self.z_start_spin.blockSignals(False)
        self.z_end_spin.blockSignals(False)
        if axis in getattr(self, "sliders", {}):
            self.sliders[axis].setValue(self.fixed_index_spin.value())
        if getattr(self, "tabs", None) is not None:
            self.tabs.setCurrentIndex({"z": 0, "y": 1, "x": 2}[axis])
        if self.current_tool in ("rectangle", "rectangle_cuboid"):
            self.set_tool(self.current_tool)
        self._update_roi_preview_label()

    def on_fixed_index_changed(self, value: int) -> None:
        axis = self.roi_view_axis()
        if axis in getattr(self, "sliders", {}):
            self.sliders[axis].blockSignals(True)
            self.sliders[axis].setValue(int(value))
            self.sliders[axis].blockSignals(False)
            self.refresh_view(axis)

    def _recommended_plane_for_shape(self, shape) -> str:
        nz, ny, nx = (int(v) for v in shape)
        normal_axis = min((("Z", nz), ("Y", ny), ("X", nx)), key=lambda item: item[1])[0]
        return {"Z": "XY", "Y": "XZ", "X": "YZ"}[normal_axis]

    def set_tool(self, tool: str) -> None:
        allowed = ("navigate", "rectangle", "rectangle_cuboid", "annotation")
        if tool not in allowed:
            tool = "navigate"
        if getattr(self, "_hydraulic_edit_mode", None):
            self._hydraulic_edit_mode = None
            self._pending_hydraulic_voxels = None
            if hasattr(self, "btn_hyd_brush"):
                self.btn_hyd_brush.setText("Refine Selection with Brush")
        self.current_tool = tool
        self._pending_annotation = None
        for name, btn in (("navigate", self.btn_navigate),
                          ("rectangle", self.btn_rect),
                          ("rectangle_cuboid", self.btn_rect_cuboid),
                          ("annotation", self.btn_annotate)):
            btn.setChecked(name == tool)
        active_axis = self.roi_view_axis() if self.volume is not None else "z"
        for axis, view in self.views.items():
            if tool == "annotation":
                view.set_tool("annotation")
                view.set_brush_radius(max(1, int(self.brush_spin.value()) // 2))
            elif axis != active_axis:
                view.set_tool("navigate")
            elif tool == "rectangle_cuboid":
                view.set_tool("rectangle")
            else:
                view.set_tool(tool)
        labels = {"rectangle": "Draw Cube", "rectangle_cuboid": "Draw Cuboid",
                  "annotation": "Annotation Brush"}
        self.statusBar().showMessage(
            "Current tools: %s; ROI plane = %s (specifiable only for view; indicated three views available)"
            % (labels.get(tool, tool), self.roi_plane()))

    def _apply_brush_radius(self) -> None:
        diameter = max(1, int(self.brush_spin.value()))
        radius = max(0, diameter // 2)
        depth = max(1, int(self.brush_depth_spin.value()))
        if hasattr(self, "brush_size_label"):
            try:
                spacing = self.volume.manifest.spacing_m_xyz if self.volume else (1, 1, 1)
                plane = self.roi_plane()
                if plane == "XY":
                    in_plane = (spacing[1], spacing[2])
                elif plane == "XZ":
                    in_plane = (spacing[0], spacing[2])
                else:
                    in_plane = (spacing[0], spacing[1])
                normal = {"XY": spacing[0], "XZ": spacing[1], "YZ": spacing[2]}[plane]
                self.brush_size_label.setText(
                    "About %.2f – %.2f μm diameter; this viewer body %.2f – %.2f μm;"
                    "3D Depth %d Layer %.2f μm"
                    % (diameter * min(in_plane) * 1e6,
                       diameter * max(in_plane) * 1e6,
                       min(in_plane) * 1e6, max(in_plane) * 1e6,
                       depth, depth * normal * 1e6))
            except Exception:  # noqa: BLE001
                self.brush_size_label.setText("")
        self._annotation_color_button()
        for view in getattr(self, "views", {}).values():
            try:
                view.set_brush_radius(max(1, radius))
                view.set_brush_color(QColor(self._annotation_color()))
            except AttributeError:
                pass

    def _current_annotation_label(self) -> str:
        return str(self.annotation_label.currentText()).strip()

    def _annotation_color(self) -> str:
        label = self._current_annotation_label()
        return self._annotation_colors.get(label, "#a6acaf")

    def _annotation_color_button(self) -> None:
        btn = getattr(self, "btn_annotation_color", None)
        if btn is None:
            return
        color = QColor(self._annotation_color())
        btn.setStyleSheet(
            "QPushButton { background-color: %s; color: %s; }"
            % (color.name(), "#111111" if color.lightness() > 140 else "#ffffff"))

    def choose_annotation_color(self) -> None:
        color = QColorDialog.getColor(QColor(self._annotation_color()), self,
                                      "Select a category colour for the label")
        if not color.isValid():
            return
        label = self._current_annotation_label()
        if not label:
            QMessageBox.warning(self, "Category is empty", "Please enter the name of the category first.")
            return
        self._annotation_colors[label] = color.name()
        self._annotation_color_button()
        self.refresh_annotation_overlays()

    def _plane_for_view_axis(self, axis: str) -> str:
        return {"z": "XY", "y": "XZ", "x": "YZ"}[axis]

    def _brush_voxels(self, axis: str, index: int, payload: Dict) -> List[List[int]]:
        """Generate one brush dab in original (x,y,z), honouring 2D/3D depth."""
        x, y, z = self._annotation_global_coord(axis, index, payload)
        diameter = max(1, int(self.brush_spin.value()))
        radius = max(0, diameter // 2)
        mode = "3D" if "3D" in self.brush_mode_combo.currentText() else "2D"
        depth = max(1, int(self.brush_depth_spin.value())) if mode == "3D" else 1
        normal = {"z": "Z", "y": "Y", "x": "X"}[axis]
        dn_lo, dn_hi = (0, 0)
        if depth > 1:
            dn_lo = -(depth // 2)
            dn_hi = dn_lo + depth - 1
        in_plane = {"z": ("X", "Y"), "y": ("X", "Z"), "x": ("Y", "Z")}[axis]
        dims = {"X": self.volume.shape[2], "Y": self.volume.shape[1],
                "Z": self.volume.shape[0]}
        anchor = {"X": x, "Y": y, "Z": z}
        out = []
        for da in range(-radius, radius + 1):
            for db in range(-radius, radius + 1):
                if da * da + db * db > radius * radius:
                    continue
                for dn in range(dn_lo, dn_hi + 1):
                    coord = dict(anchor)
                    coord[in_plane[0]] = anchor[in_plane[0]] + da
                    coord[in_plane[1]] = anchor[in_plane[1]] + db
                    coord[normal] = anchor[normal] + dn
                    if not (0 <= coord["X"] < dims["X"] and
                            0 <= coord["Y"] < dims["Y"] and
                            0 <= coord["Z"] < dims["Z"]):
                        continue
                    out.append([coord["X"], coord["Y"], coord["Z"]])
        return out

    def _annotation_global_coord(self, axis: str, index: int,
                                 payload: Dict) -> Tuple[int, int, int]:
        """Map a displayed slice point to original (x,y,z), including flip."""
        if self.volume is None:
            raise ValueError("Not yet loaded")
        nz, ny, nx = self.volume.shape
        col = int(payload["x"])
        row = int(payload["y"])
        if getattr(self, "axis_up", None) is not None and self.axis_up.isChecked():
            if axis == "z":
                row = ny - 1 - row
            elif axis == "y":
                row = nz - 1 - row
            else:
                row = nz - 1 - row
        if axis == "z":
            x, y, z = col, row, int(index)
        elif axis == "y":
            x, z, y = col, row, int(index)
        else:
            y, z, x = col, row, int(index)
        if not (0 <= x < nx and 0 <= y < ny and 0 <= z < nz):
            raise ValueError("Pointing coordinates crossed: %s" % ((x, y, z),))
        return x, y, z

    def on_annotation_painted(self, axis: str, payload: Dict) -> None:
        if self.project is None or self.volume is None:
            return
        try:
            label = self._current_annotation_label()
            if not label:
                raise ValueError("Mark categories as empty")
            voxels = self._brush_voxels(axis, self.sliders[axis].value(), payload)
            if not voxels:
                return
            if getattr(self, "_hydraulic_edit_mode", None):
                pending = self._pending_hydraulic_voxels
                if pending is None:
                    pending = {"voxels": set(), "axis": axis}
                    self._pending_hydraulic_voxels = pending
                pending["voxels"].update(tuple(v) for v in voxels)
                self.statusBar().showMessage(
                    "The hydro-constituency revision is under way: cumulative %d brushes (effective after release of mouse)"
                    % len(pending["voxels"]), 3000)
                return
            erase = (bool(payload.get("erase")) or
                     bool(getattr(self, "annotation_erase_toggle", None) and
                          self.annotation_erase_toggle.isChecked()))
            pending = getattr(self, "_pending_annotation", None)
            key = (axis, label, erase, self._plane_for_view_axis(axis))
            if pending is not None and pending["key"] != key:
                self.finish_annotation_stroke(axis, {})
                pending = None
            if pending is None:
                pending = {"key": key, "voxels": set(),
                           "label": label, "axis": axis,
                           "plane": self._plane_for_view_axis(axis),
                           "erase": erase,
                           "slice_index": int(self.sliders[axis].value())}
                self._pending_annotation = pending
            pending["voxels"].update(tuple(v) for v in voxels)
            self.statusBar().showMessage(
                "Writing in progress: %s %s, cumulative %d individual (to leave the mouse as a thin record)"
                % ("Erase " if erase else "", label, len(pending["voxels"])), 3000)
        except Exception as exc:  # noqa: BLE001
            QMessageBox.warning(self, "Description failed", "%s: %s" % (type(exc).__name__, exc))

    def finish_annotation_stroke(self, axis: str, payload: Dict) -> None:
        hydraulic_pending = getattr(self, "_pending_hydraulic_voxels", None)
        if hydraulic_pending and getattr(self, "_hydraulic_edit_mode", None):
            self._pending_hydraulic_voxels = None
            try:
                self._apply_hydraulic_brush_voxels(hydraulic_pending["voxels"])
                self.statusBar().showMessage(
                    "Watered constituencies are already local %s: %d brushes"
                    % ("Increase" if self._hydraulic_edit_mode == "add" else "Erase",
                       len(hydraulic_pending["voxels"])), 6000)
            except Exception as exc:  # noqa: BLE001
                QMessageBox.warning(self, "Partial fixes failed",
                                    "%s: %s" % (type(exc).__name__, exc))
            return
        pending = getattr(self, "_pending_annotation", None)
        self._pending_annotation = None
        if not pending or not pending.get("voxels"):
            return
        if self.project is None:
            return
        try:
            from ..ase.annotations import AnnotationStroke
            stroke = AnnotationStroke(
                stroke_id="stroke_" + uuid.uuid4().hex[:12],
                label=pending["label"],
                class_id=int(ANNOTATION_CLASS_IDS.get(pending["label"], 0)),
                plane=pending["plane"],
                slice_index=int(pending["slice_index"]),
                voxels=[list(v) for v in sorted(pending["voxels"])],
                brush_radius=max(0, int(self.brush_spin.value()) // 2),
                brush_diameter=max(1, int(self.brush_spin.value())),
                brush_depth=max(1, int(self.brush_depth_spin.value())),
                brush_mode="3D" if "3D" in self.brush_mode_combo.currentText() else "2D",
                color=self._annotation_colors.get(pending["label"], "#a6acaf"),
                erase=bool(pending["erase"]),
                provenance=PROVENANCE_NAMES[int(
                    self.annotation_provenance_combo.currentData())],
                training_weight=float(self.annotation_weight_spin.value()),
                source="gui_brush")
            self.project.annotation_store().add_stroke(stroke)
            self.refresh_annotation_overlays()
            self.statusBar().showMessage(
                "Saved brushes %s ： %s %s ， %d Individual, plane = %s ♪ Slice ♪ %d"
                % (stroke.stroke_id, "Erase " if stroke.erase else "",
                   stroke.label, len(stroke.voxels), stroke.plane,
                   stroke.slice_index), 8000)
        except Exception as exc:  # noqa: BLE001
            QMessageBox.warning(self, "Failed to save tab",
                                "%s: %s" % (type(exc).__name__, exc))

    def undo_annotation_stroke(self) -> None:
        if self.project is None:
            return
        stroke = self.project.annotation_store().undo_stroke()
        if stroke is None:
            self.statusBar().showMessage("There are no decorative drawings.", 4000)
            return
        self.refresh_annotation_overlays()
        self.statusBar().showMessage("Brush %s (source record retention, redoable)"
                                     % stroke.stroke_id, 5000)

    def redo_annotation_stroke(self) -> None:
        if self.project is None:
            return
        stroke = self.project.annotation_store().redo_stroke()
        if stroke is None:
            self.statusBar().showMessage("There is no reworkable pen.", 4000)
            return
        self.refresh_annotation_overlays()
        self.statusBar().showMessage("Reworked pen %s" % stroke.stroke_id, 5000)

    def refresh_annotation_overlays(self) -> None:
        for axis in self.views:
            self.refresh_view(axis)

    def _plane_payload_uv(self, payload: Dict) -> Tuple[float, float]:
        plane = self.roi_plane()
        expected_axis = PLANE_VIEW_AXIS[plane]
        view_axis = str(payload.get("view_axis") or expected_axis)
        if view_axis != expected_axis:
            raise ROIError(
                "The current ROI plane is %s, drawing at %s view (received %s view)"
                % (plane, expected_axis.upper(), view_axis.upper()))
        if self.volume is None:
            raise ROIError("Not yet loaded")
        return self._uv_from_payload_point(float(payload["x"]), float(payload["y"]))

    def _uv_from_payload_point(self, px: float, py: float) -> Tuple[float, float]:
        """Map canvas (column,row) to plane coordinates (u,v) with optional flip."""
        plane = self.roi_plane()
        if self.volume is None:
            raise ROIError("Not yet loaded")
        if plane == "XY":
            height, width = self.volume.shape[1], self.volume.shape[2]
        elif plane == "XZ":
            height, width = self.volume.shape[0], self.volume.shape[2]
        else:
            height, width = self.volume.shape[0], self.volume.shape[1]
        v = float(py)
        if getattr(self, "axis_up", None) is not None and self.axis_up.isChecked():
            v = float(height - 1) - v
        return min(max(float(px), 0.0), width), min(max(v, 0.0), height)

    def _roi_from_payload(self, payload: Dict) -> Tuple[ROI, Dict]:
        plane = self.roi_plane()
        kind = payload.get("shape_kind") or "rectangle"
        tool = getattr(self, "current_tool", "rectangle_cuboid")
        anchor = dict(payload)
        if "x" not in anchor or "y" not in anchor:
            p = payload.get("params") or {}
            if kind == "rectangle":
                ax = 0.5 * (float(p["x0"]) + float(p["x1"]))
                ay = 0.5 * (float(p["y0"]) + float(p["y1"]))
            elif kind == "ellipse":
                ax, ay = float(p["cx"]), float(p["cy"])
            else:
                pts = p.get("points") or []
                ax = sum(float(q[0]) for q in pts) / max(1, len(pts))
                ay = sum(float(q[1]) for q in pts) / max(1, len(pts))
            anchor.update({"x": ax, "y": ay})
        u, v = self._plane_payload_uv(anchor)
        nz, ny, nx = self.volume.shape
        normal_axis = PLANE_AXES[plane][2]
        n0, n1 = self.normal_range()
        normal_dim = {"XY": nz, "XZ": ny, "YZ": nx}[plane]
        if not (0 <= n0 < n1 <= normal_dim):
            raise ROIError("%s Method must meet 0 < = start < end < = %d"
                           % (normal_axis, normal_dim))
        params: Dict[str, object]
        if kind == "rectangle":
            p = payload.get("params") or {}
            u0, v0 = self._uv_from_payload_point(float(p["x0"]), float(p["y0"]))
            u1, v1 = self._uv_from_payload_point(float(p["x1"]), float(p["y1"]))
            if tool == "rectangle":
                # Cube: the normal interval length is the side length in all
                # three array axes.  This is a voxel cube, not necessarily a
                # physical cube when spacing is anisotropic.
                side = int(n1 - n0)
                u_dim, v_dim = ({"XY": (nx, ny), "XZ": (nx, nz),
                                 "YZ": (ny, nz)}[plane])
                if side <= 0:
                    raise ROIError("Cubes must be larger than 0")
                if side > u_dim or side > v_dim:
                    raise ROIError(
                        "%d length %s plane availability %d x %d; shorten method to range"
                        % (side, plane, u_dim, v_dim))
                cu, cv = 0.5 * (u0 + u1), 0.5 * (v0 + v1)
                iu0 = int(round(cu - side / 2.0))
                iv0 = int(round(cv - side / 2.0))
                iu0 = max(0, min(u_dim - side, iu0))
                iv0 = max(0, min(v_dim - side, iv0))
                u0, u1 = float(iu0), float(iu0 + side)
                v0, v1 = float(iv0), float(iv0 + side)
                params = {"u0": u0, "v0": v0, "u1": u1, "v1": v1,
                          "cube_side": float(side)}
            else:
                u0, u1 = sorted((u0, u1))
                v0, v1 = sorted((v0, v1))
                params = {"u0": u0, "v0": v0, "u1": u1, "v1": v1}
            if plane == "XY":
                params.update({"x0": u0, "y0": v0, "x1": u1, "y1": v1})
        elif kind == "ellipse":
            p = payload.get("params") or {}
            cu, cv = self._uv_from_payload_point(float(p["cx"]), float(p["cy"]))
            params = {"cu": cu, "cv": cv,
                      "ru": float(p["rx"]), "rv": float(p["ry"])}
            if plane == "XY":
                params.update({"cx": cu, "cy": cv, "rx": float(p["rx"]),
                               "ry": float(p["ry"])})
        elif kind in ("polygon", "quadrilateral", "freehand"):
            pts = payload.get("params", {}).get("points") or []
            if len(pts) < 3:
                raise ROIError("Polygon requires at least 3 vertexes")
            converted = []
            for px, py in pts:
                uu, vv = self._uv_from_payload_point(float(px), float(py))
                converted.append([uu, vv])
            params = {"points": converted,
                      "freehand": kind == "freehand",
                      "vertices": len(converted)}
        else:
            raise ROIError("Unsupported ROI shape: %s" % kind)
        # For XY keep the real Z range in z_start/z_end for backward
        # compatibility.  For XZ/YZ z_start/z_end are placeholders only.
        z0, z1 = (n0, n1) if plane == "XY" else (0, nz)
        ns, ne = (0, 0) if plane == "XY" else (n0, n1)
        roi_kind = (kind if kind in ("rectangle", "ellipse", "polygon",
                                     "quadrilateral", "freehand") else "polygon")
        roi = ROI(roi_id="", name="", shape_kind=roi_kind,
                  params=params, z_start=z0, z_end=z1, plane=plane,
                  normal_start=ns, normal_end=ne,
                  color=PHASE_COLORS[len(self.project.rois) % len(PHASE_COLORS)]
                  if self.project is not None else "#48c9b0")
        manifest = self.volume.manifest
        roi.spacing_m_xyz = [float(v) for v in manifest.spacing_m_xyz]
        roi.origin_m_xyz = [float(v) for v in manifest.origin_m_xyz]
        roi.direction = [[float(v) for v in row] for row in manifest.direction]
        roi.direction_evidence = manifest.direction_evidence
        roi.spacing_evidence = manifest.spacing_evidence
        roi.origin_evidence = manifest.origin_evidence
        roi.validate(self.volume.shape)
        info = {"u": u, "v": v, "kind": kind, "plane": plane,
                "normal_range": [n0, n1], "normal_axis": normal_axis}
        return roi, info

    def _roi_stats_text(self, roi: ROI) -> str:
        if self.volume is None:
            return ""
        z0, z1, y0, y1, x0, x1 = roi.bbox_zyx(self.volume.shape)
        extent = roi.physical_extent_m(self.volume.manifest.spacing_m_xyz,
                                       self.volume.shape)
        return ("Plane = %s Fixed Axis %s Method =[%d, %d] Body = %s  "
                "3D Range Z=[%d, %d] Y=[%d, %d] X=[%d, %d] Physical =%.4g x %.4g x %.4g μm"
                % (roi.plane, roi.plane_axes()[2],
                   roi.normal_bounds(self.volume.shape)[0],
                   roi.normal_bounds(self.volume.shape)[1],
                   format(roi.voxel_count(self.volume.shape), ","),
                   z0, z1, y0, y1, x0, x1,
                   extent["x_m"] * 1e6, extent["y_m"] * 1e6,
                   extent["z_m"] * 1e6))

    def _update_roi_preview_label(self, roi: Optional[ROI] = None) -> None:
        if not hasattr(self, "roi_name_edit"):
            return
        target = roi or self._preview_roi
        if target is None:
            self.roi_name_edit.setText("Draw a shape, then set its depth to create a 3D ROI.")
            return
        try:
            self.roi_name_edit.setText(self._roi_stats_text(target))
        except Exception as exc:  # noqa: BLE001
            self.roi_name_edit.setText("ROI preview invalid: %s" % exc)

    def _cube_roi_params(self, payload: Dict) -> Dict[str, float]:
        """Convert a drawn XY rectangle into a cube using the Z interval as side.

        The display can be vertically flipped (Y↑); mouse coordinates are first
        converted back to array indices.  The returned rectangle has equal X/Y
        side lengths and exactly the Z length, so the ROI is a true cube.
        """
        if self.volume is None:
            raise ROIError("Data not yet loaded")
        if payload.get("shape_kind") != "rectangle":
            raise ROIError("Only rectangular cubes ROI are currently supported; ellipse/free polygon is disabled")
        p = payload.get("params") or {}
        x0 = float(p["x0"])
        y0 = float(p["y0"])
        x1 = float(p["x1"])
        y1 = float(p["y1"])
        ny, nx = self.volume.shape[1], self.volume.shape[2]
        if getattr(self, "axis_up", None) is not None and self.axis_up.isChecked():
            # displayed row increases upward: array y = ny - display y
            y0, y1 = ny - y1, ny - y0
        z0 = int(self.z_start_spin.value())
        z1 = int(self.z_end_spin.value())
        if z1 <= z0:
            raise ROIError("Z must satisfy z_start < z_end")
        side = z1 - z0
        if side > nx or side > ny:
            raise ROIError("Z Length %d Greater than X/Y Scope nx = %d , ny = %d ) Unable to form cubes"
                           % (side, nx, ny))
        cx = 0.5 * (x0 + x1)
        cy = 0.5 * (y0 + y1)
        ix0 = int(round(cx - side / 2.0))
        iy0 = int(round(cy - side / 2.0))
        ix0 = max(0, min(nx - side, ix0))
        iy0 = max(0, min(ny - side, iy0))
        return {"x0": float(ix0), "y0": float(iy0),
                "x1": float(ix0 + side), "y1": float(iy0 + side),
                "cube_side": float(side), "z_start": float(z0), "z_end": float(z1)}

    def _cuboid_roi_params(self, payload: Dict) -> Dict[str, float]:
        """Free XY rectangle plus independent Z interval (no cube constraint)."""
        if self.volume is None:
            raise ROIError("Data not yet loaded")
        if payload.get("shape_kind") != "rectangle":
            raise ROIError("The rectangular ROI can only be created by a rectangular tool")
        p = payload.get("params") or {}
        x0 = float(p["x0"])
        y0 = float(p["y0"])
        x1 = float(p["x1"])
        y1 = float(p["y1"])
        ny = self.volume.shape[1]
        if getattr(self, "axis_up", None) is not None and self.axis_up.isChecked():
            y0, y1 = ny - y1, ny - y0
        z0 = int(self.z_start_spin.value())
        z1 = int(self.z_end_spin.value())
        if z1 <= z0:
            raise ROIError("Z must satisfy z_start < z_end")
        return {"x0": x0, "y0": y0, "x1": x1, "y1": y1,
                "z_start": float(z0), "z_end": float(z1)}

    def on_roi_drawn(self, payload: Dict) -> None:
        if self.project is None or self.volume is None:
            return
        try:
            roi, info = self._roi_from_payload(payload)
        except (ROIError, KeyError, ValueError) as exc:
            QMessageBox.warning(self, "ROI invalid", str(exc))
            return
        index = len(self.project.rois) + 1
        roi.name = "ROI_%02d_%s_%s" % (index, roi.plane, info["kind"])
        try:
            self.project.rois.add(roi)
        except ROIError as exc:
            QMessageBox.warning(self, "ROI invalid", str(exc))
            return
        self._preview_roi = None
        n0, n1 = roi.normal_bounds(self.volume.shape)
        axis = roi.plane_view_axis()
        if axis in self.sliders and not (n0 <= self.sliders[axis].value() < n1):
            self.sliders[axis].setValue((n0 + n1 - 1) // 2)
        self._update_roi_preview_label(roi)
        self.refresh_roi_list()
        self.refresh_views()
        self.hist = None
        self._reload_view3d_bounds()
        self.statusBar().showMessage(
            "Added %s: %s" % (roi.name, self._roi_stats_text(roi)))

    def on_roi_preview(self, payload: Dict) -> None:
        if self.project is None or self.volume is None:
            return
        try:
            roi, _ = self._roi_from_payload(payload)
            self._preview_roi = roi
            self._update_roi_preview_label(roi)
        except (ROIError, KeyError, ValueError) as exc:
            self._preview_roi = None
            if hasattr(self, "roi_name_edit"):
                self.roi_name_edit.setText("ROI preview to be perfected: %s" % exc)

    def send_roi_to_dragonfly(self) -> None:
        if self.project is None or self.volume is None:
            QMessageBox.information(self, "Needs project", "Please open or import items first from Dragonfly.")
            return
        roi = self.current_roi()
        if roi is None:
            QMessageBox.information(self, "ROI required", "Please select a ROI first in the list.")
            return
        if roi.plane != "XY" or roi.shape_kind == "custom":
            QMessageBox.information(
                self, "Current ROI is not XY",
                "Dragonfly Pumpkin. ROI The bridge only supports the bridge. XY +Z mask; %s Plane ROI "
                "Dragonfly was saved and counted correctly, but not sent." % roi.plane)
            return
        manifest = self.project.dataset_manifest
        if manifest.source_kind != "dragonfly_channel" or not manifest.source_guid:
            QMessageBox.information(self, "Source is not Dragonfly",
                                    "Only items imported from Dragonfly Channel can create derivative ROI.")
            return
        if not manifest.source_bbox_zyx_half_open:
            QMessageBox.information(self, "Missing source bbox", "Project manifest has no source surrounding the box.")
            return
        try:
            ny, nx = self.volume.shape[1], self.volume.shape[2]
            px0, py0, px1, py1 = roi.bbox_xy(self.volume.shape)
            mask = roi.mask_bbox(ny, nx)
            from ..core.dragonfly_import import roi_runs_relative
            sb = manifest.source_bbox_zyx_half_open
            sx0, sy0, sz0 = sb[4], sb[2], sb[0]
            source_bbox = [[sz0 + roi.z_start, sz0 + roi.z_end],
                           [sy0 + py0, sy0 + py1], [sx0 + px0, sx0 + px1]]
            runs = [[int(y), int(start), int(length)]
                    for y, start, length in roi_runs_relative(mask)]
            client = backend_probe.active_bridge_client()
            result = client.request("create_roi_from_mask", {
                "guid": manifest.source_guid, "bbox_zyx_half_open": source_bbox,
                "mask_rle": runs, "name": "FRLBM_%s" % roi.name})["result"]
            roi_guid = (result.get("roi") or {}).get("guid")
            shown = None
            if roi_guid:
                roi.dragonfly_roi_guid = str(roi_guid)
                self.project.save()
                try:
                    selected = client.request("select_object", {"guid": roi_guid})["result"]
                except Exception as exc:  # noqa: BLE001
                    selected = {"error": str(exc)}
                try:
                    shown = client.request("show_roi", {"guid": roi_guid})["result"]
                except Exception as exc:  # noqa: BLE001
                    shown = {"error": str(exc)}
            QMessageBox.information(
                self, "ROI created in Dragonfly",
                "Source GUID : %s \n Source bbox : %s \n New ROI : %s \n Organisation %s \n Show: %s \n Source Channel No change."
                % (manifest.source_guid, source_bbox, roi_guid, selected, shown))
        except Exception as exc:  # noqa: BLE001
            QMessageBox.critical(self, "Create Dragonfly ROI Failed",
                                 "%s: %s" % (type(exc).__name__, exc))

    def refresh_roi_list(self) -> None:
        self.roi_list.clear()
        if self.project is None:
            return
        for roi in self.project.rois:
            n0, n1 = roi.normal_bounds(self.volume.shape)
            item = QListWidgetItem("%s  %s %s=[%d,%d)  %s"
                                   % (roi.name, roi.plane, roi.plane_axes()[2],
                                      n0, n1, roi.shape_kind))
            item.setData(Qt.UserRole, roi.roi_id)
            self.roi_list.addItem(item)
        if hasattr(self, "native_roi_combo"):
            self._populate_native_project_objects()

    def current_roi(self) -> Optional[ROI]:
        item = self.roi_list.currentItem()
        if item is None or self.project is None:
            return None
        roi_id = item.data(Qt.UserRole)
        for roi in self.project.rois:
            if roi.roi_id == roi_id:
                return roi
        return None

    def undo_roi(self) -> None:
        if self.project and self.project.rois.undo():
            self.refresh_roi_list()
            self.refresh_views()
            self._reload_view3d_bounds()
            self.statusBar().showMessage("Undo previous ROI operation")

    def duplicate_roi(self) -> None:
        roi = self.current_roi()
        if roi is None or self.project is None:
            return
        self.project.rois.duplicate(roi.roi_id)
        self.refresh_roi_list()
        self.refresh_views()
        self._reload_view3d_bounds()

    def selected_roi_ids(self) -> List[str]:
        if self.project is None:
            return []
        order = {roi.roi_id: i for i, roi in enumerate(self.project.rois)}
        ids = [str(item.data(Qt.UserRole)) for item in self.roi_list.selectedItems()
               if item.data(Qt.UserRole)]
        return sorted(dict.fromkeys(ids), key=lambda rid: order.get(rid, 1 << 30))

    def _roi_list_context_menu(self, pos) -> None:
        item = self.roi_list.itemAt(pos)
        if item is not None and not item.isSelected():
            self.roi_list.clearSelection()
            item.setSelected(True)
            self.roi_list.setCurrentItem(item)
        menu = QMenu(self.roi_list)
        delete_action = menu.addAction("Delete the selected ROI...")
        delete_action.triggered.connect(self.delete_selected_rois)
        menu.addSeparator()
        duplicate_action = menu.addAction("Copy the current ROI")
        duplicate_action.triggered.connect(self.duplicate_roi)
        menu.exec(self.roi_list.viewport().mapToGlobal(pos))

    def delete_selected_rois(self) -> None:
        ids = self.selected_roi_ids()
        if not ids:
            return
        names = [roi.name for roi in self.project.rois if roi.roi_id in set(ids)] \
            if self.project is not None else []
        answer = QMessageBox.question(
            self, "Delete ROI",
            "Delete %d individual ROI And its hydro/marked derivative state: \n %s \n \n"
            "Operation not recoverable via ROI, continue?"
            % (len(ids), "\n".join(names[:12]) + ("\n…" if len(names) > 12 else "")),
            QMessageBox.Yes | QMessageBox.No, QMessageBox.No)
        if answer == QMessageBox.Yes:
            self._delete_rois(ids, confirm=False)

    def _delete_dragonfly_roi_objects(self, guids: Dict[str, str],
                                      result: Dict) -> None:
        """Best-effort external cleanup; never claim success without a reply."""
        if not guids:
            return
        attempts = []
        try:
            client = backend_probe.active_bridge_client()
        except Exception as exc:  # noqa: BLE001
            client = None
            attempts.append({"error": str(exc)})
        if client is None:
            result["dragonfly_deletion"] = {
                "status": "NOT_VERIFIED",
                "reason": "Dragonfly bridge is not connected; only FRLBM objects have been cleared,"
                          "External ROI may still exist.",
                "guids": guids,
            }
            result.setdefault("warnings", []).append(
                "Dragonfly is not connected, and it is not possible to verify whether external ROI is deleted; please try again after connection or manually delete: %s"
                % ", ".join(guids.values()))
            return
        for roi_id, guid in guids.items():
            try:
                response = client.request("delete_object", {
                    "guid": guid, "confirm": True, "expected_kind": "roi"})
                attempts.append({"roi_id": roi_id, "guid": guid,
                                 "ok": True, "response": response.get("result")})
            except Exception as exc:  # noqa: BLE001
                attempts.append({"roi_id": roi_id, "guid": guid,
                                 "ok": False, "error": str(exc)})
        ok = all(item.get("ok") for item in attempts if "roi_id" in item)
        result["dragonfly_deletion"] = {
            "status": "verified" if ok else "partial_or_failed",
            "attempts": attempts, "guids": guids,
        }
        if not ok:
            result.setdefault("warnings", []).append(
                "Dragonfly external ROI deleted the incomplete check; ROI was deleted from the project"
                "Check the status bar/response and review it in Dragonfly.")

    def _delete_rois(self, roi_ids: Sequence[str], *, confirm: bool = False) -> Dict:
        """Single UI entry for ordinary, batch and repeated ROI deletion."""
        if self.project is None:
            return {}
        ids = list(dict.fromkeys(str(v) for v in roi_ids))
        if not ids:
            return {}
        if confirm:
            answer = QMessageBox.question(
                self, "Delete ROI", "Determines to delete the selected %d individual ROI ？" % len(ids),
                QMessageBox.Yes | QMessageBox.No, QMessageBox.No)
            if answer != QMessageBox.Yes:
                return {}
        dragonfly_guids = {
            roi.roi_id: str(roi.dragonfly_roi_guid)
            for roi in self.project.rois
            if roi.roi_id in set(ids) and str(getattr(roi, "dragonfly_roi_guid", "") or "")
        }
        try:
            result = delete_rois(self.project, ids, volume=self.volume, save=True)
        except Exception as exc:  # noqa: BLE001
            QMessageBox.critical(self, "Failed to delete ROI",
                                 "%s: %s" % (type(exc).__name__, exc))
            return {}
        if not result.get("deleted_roi_ids"):
            self.refresh_roi_list()
            return result
        self._delete_dragonfly_roi_objects(dragonfly_guids, result)
        # Invalidate every cached selection, derived view, export reuse and
        # analysis result that could still reference the removed ROI.
        self.hyd_selection = None
        self.hyd_selection_bbox = None
        self.hyd_selection_phase = None
        self.hyd_selection_source = None
        self._preview_roi = None
        self._pending_hydraulic_voxels = None
        self._hydraulic_edit_mode = None
        self._hydraulic_region_cache = None
        self._hydraulic_region_cache_entry = None
        self._hydraulic_labels_cache = None
        self._annotation_display_cache = None
        self.hist = None
        self.last_recommendation = None
        self.last_handoff = None
        self.last_structure_export = None
        self.hist_view.set_histogram(None)
        try:
            self.save_project()
        except Exception as exc:  # noqa: BLE001
            result.setdefault("warnings", []).append("Failed to save derivative array: %s" % exc)
        self.refresh_roi_list()
        self.refresh_views()
        self.refresh_hydraulic_table()
        self.refresh_phase_table()
        self._reload_view3d_bounds()
        self.refresh_3d(force=True)
        mode = result.get("hydraulic_mode")
        self.statusBar().showMessage(
            "ROI: %s; hydraulic mode = %s; remaining ROI = %d"
            % (", ".join(result.get("deleted_roi_ids", [])), mode,
               len(self.project.rois)), 12000)
        warnings = result.get("warnings") or []
        if warnings:
            QMessageBox.warning(self, "ROI deleted completed (historic remnant to review)",
                                "\n\n".join(warnings))
        return result

    def delete_roi(self) -> None:
        ids = self.selected_roi_ids()
        if not ids:
            roi = self.current_roi()
            ids = [roi.roi_id] if roi is not None else []
        if ids:
            self._delete_rois(ids, confirm=True)

    # ------------------------------------------------------------ slices
    def on_slice_changed(self, axis: str, value: int) -> None:
        if axis == self.roi_view_axis() and hasattr(self, "fixed_index_spin"):
            self.fixed_index_spin.blockSignals(True)
            self.fixed_index_spin.setValue(int(value))
            self.fixed_index_spin.blockSignals(False)
        self.refresh_view(axis)

    def _slice_arrays(self, axis: str, index: int):
        volume = self.volume
        project = self.project
        nz, ny, nx = volume.shape
        if axis == "z":
            gray = volume.slice_xy(index)
            slice_shape = (ny, nx)
            z_index = index
            roi_mask = np.zeros(slice_shape, dtype=bool)
            for roi in project.rois:
                if roi.visible:
                    roi_mask |= roi.mask_view("z", z_index, volume.shape)
        elif axis == "y":
            gray = volume.slice_xz(index)
            slice_shape = (nz, nx)
            roi_mask = np.zeros(slice_shape, dtype=bool)
            for roi in project.rois:
                if roi.visible:
                    roi_mask |= roi.mask_view("y", index, volume.shape)
        else:
            gray = volume.slice_yz(index)
            slice_shape = (nz, ny)
            roi_mask = np.zeros(slice_shape, dtype=bool)
            for roi in project.rois:
                if roi.visible:
                    roi_mask |= roi.mask_view("x", index, volume.shape)
        # Array row 0 is the first physical voxel.  For the conventional display
        # used by Dragonfly and the 3-D viewer, put the higher Y/Z coordinate at
        # the top (Y↑ / Z↑).  Flip the gray slice and its overlays together so
        # they stay pixel-aligned.  ROI mouse coordinates are converted back in
        # _cube_roi_params().
        if getattr(self, "axis_up", None) is not None and self.axis_up.isChecked():
            gray = np.flipud(gray)
            roi_mask = np.flipud(roi_mask)
        return gray, roi_mask

    def refresh_view(self, axis: str) -> None:
        if self.volume is None or self.project is None:
            return
        index = self.sliders[axis].value()
        gray, roi_mask = self._slice_arrays(axis, index)
        window = (self.window_min.value(), self.window_max.value())
        count = self.sliders[axis].maximum() + 1
        view = self.views[axis]
        view.set_vertical_arrow("↑" if self.axis_up.isChecked() else "↓")
        view.set_vertical_flip(self.axis_up.isChecked())
        view.set_slice(gray, index, count, window)
        overlays = []
        if roi_mask.any():
            overlays.append((roi_mask, QColor(255, 255, 255), 40))
        if self.show_rock.isChecked() and self.project.model.phases:
            rock = build_rock_labels(gray, roi_mask, self.project.model)
            for phase in self.project.model.phases:
                if getattr(phase, "spatial_only", False) or getattr(
                        phase, "spatial_roi_ids", None):
                    continue
                m = rock == phase.phase_id
                if m.any():
                    overlays.append((m, _phase_color(phase), 110))
            for phase in self.project.model.phases:
                if not (getattr(phase, "spatial_only", False)
                        or getattr(phase, "spatial_roi_ids", None)):
                    continue
                m = np.zeros(gray.shape, dtype=bool)
                for roi in self.project.rois:
                    if roi.roi_id not in set(phase.spatial_roi_ids):
                        continue
                    try:
                        m |= roi.mask_view(axis, index, self.volume.shape)
                    except Exception:  # noqa: BLE001
                        continue
                if self.axis_up.isChecked():
                    m = np.flipud(m)
                if m.any():
                    overlays.append((m, _phase_color(phase), 140))
        for label, color, ann_mask in self._annotation_slice_masks(axis, index):
            overlays.append((ann_mask, QColor(color), 170))
        if self.show_hydraulic.isChecked():
            for domain_id, mask in self._hydraulic_slice_masks(axis, index):
                overlays.append((mask, QColor(HYDRAULIC_COLORS.get(domain_id,
                                                                  "#a6acaf")), 105))
            selection = self._selection_slice_mask(axis, index)
            if selection is not None and selection.any():
                overlays.append((selection, QColor("#f7dc6f"), 170))
        view.set_overlays(overlays)

    def _hydraulic_labels(self, bbox: Sequence[int]) -> Optional[np.ndarray]:
        """Return the hydraulic labels for one bbox, cached by file stamp.

        Re-decoding the full uint8 code volume on every slice was the main
        cause of the slice-switch lag.
        """
        path = self.project.hydraulic_codes_file
        try:
            stat = os.stat(path)
            stamp = (id(self.project), tuple(int(v) for v in bbox),
                     stat.st_mtime_ns, stat.st_size)
        except OSError:
            stamp = (id(self.project), tuple(int(v) for v in bbox), None, None)
        cache = getattr(self, "_hydraulic_labels_cache", None)
        if cache is not None and cache[0] == stamp:
            return cache[1]
        try:
            labels = self.project.hydraulic_map().labels_for_bbox(bbox)
        except Exception:  # noqa: BLE001
            return None
        self._hydraulic_labels_cache = (stamp, labels)
        return labels

    def _hydraulic_slice_masks(self, axis: str, index: int):
        if self.project is None or self.volume is None:
            return []
        if self.project.hydraulic is None and not os.path.isfile(
                self.project.hydraulic_codes_file):
            return []
        try:
            region = self._hydraulic_region()
            bbox = flatten_bbox_zyx(region["bbox_zyx_half_open"])
        except Exception:  # noqa: BLE001
            return []
        labels = self._hydraulic_labels(bbox)
        if labels is None:
            return []
        z0, z1, y0, y1, x0, x1 = (int(v) for v in bbox)
        nz, ny, nx = self.volume.shape
        if axis == "z":
            zz = int(index) - z0
            if not (0 <= zz < z1 - z0):
                return []
            plane = labels[zz, :, :]
            mask_shape = (ny, nx)
            dest = (slice(y0, y1), slice(x0, x1))
        elif axis == "y":
            yy = int(index) - y0
            if not (0 <= yy < y1 - y0):
                return []
            plane = labels[:, yy, :]
            mask_shape = (nz, nx)
            dest = (slice(z0, z1), slice(x0, x1))
        else:
            xx = int(index) - x0
            if not (0 <= xx < x1 - x0):
                return []
            plane = labels[:, :, xx]
            mask_shape = (nz, ny)
            dest = (slice(z0, z1), slice(y0, y1))
        out = []
        for domain_id in range(1, 6):
            local = plane == domain_id
            if not local.any():
                continue
            mask = np.zeros(mask_shape, dtype=bool)
            mask[dest] = local
            if self.axis_up.isChecked():
                mask = np.flipud(mask)
            out.append((domain_id, mask))
        return out

    def _selection_slice_mask(self, axis: str, index: int):
        if self.hyd_selection is None or self.hyd_selection_bbox is None:
            return None
        bbox = self.hyd_selection_bbox
        z0, y0, x0 = int(bbox[0]), int(bbox[2]), int(bbox[4])
        local = self.hyd_selection
        nz, ny, nx = self.volume.shape
        if axis == "z":
            zz = int(index) - z0
            if not (0 <= zz < local.shape[0]):
                return None
            mask = np.zeros((ny, nx), dtype=bool)
            mask[y0:y0 + local.shape[1], x0:x0 + local.shape[2]] = local[zz, :, :]
        elif axis == "y":
            yy = int(index) - y0
            if not (0 <= yy < local.shape[1]):
                return None
            mask = np.zeros((nz, nx), dtype=bool)
            mask[z0:z0 + local.shape[0], x0:x0 + local.shape[2]] = local[:, yy, :]
        else:
            xx = int(index) - x0
            if not (0 <= xx < local.shape[2]):
                return None
            mask = np.zeros((nz, ny), dtype=bool)
            mask[z0:z0 + local.shape[0], y0:y0 + local.shape[1]] = local[:, :, xx]
        return np.flipud(mask) if self.axis_up.isChecked() else mask

    def _annotation_slice_masks(self, axis: str, index: int):
        if self.project is None or self.volume is None:
            return []
        path = self.project.annotations_file
        try:
            stat = os.stat(path)
            stamp = (id(self.project), path, stat.st_mtime_ns, stat.st_size)
        except OSError:
            stamp = (id(self.project), path, None, None)
        cache = getattr(self, "_annotation_display_cache", None)
        if cache is not None and cache[0] == stamp:
            materialized = cache[1]
        else:
            try:
                # RF regions can contain millions of voxels; they are training
                # samples, not per-slice display masks.  Only sparse strokes
                # are materialized for the viewer.
                materialized = self.project.annotation_store().materialized(
                    include_regions=False)
            except Exception:  # noqa: BLE001
                return []
            self._annotation_display_cache = (stamp, materialized)
        nz, ny, nx = self.volume.shape
        if axis == "z":
            shape, pos = (ny, nx), lambda c: (nz, ny, nx)
        elif axis == "y":
            shape, pos = (nz, nx), lambda c: (nz, ny, nx)
        else:
            shape, pos = (nz, ny), lambda c: (nz, ny, nx)
        by_label: Dict[str, np.ndarray] = {}
        for (z, y, x), val in materialized.items():
            if axis == "z" and z == index:
                row, col = y, x
            elif axis == "y" and y == index:
                row, col = z, x
            elif axis == "x" and x == index:
                row, col = z, y
            else:
                continue
            mask = by_label.setdefault(
                val["label"], np.zeros(shape, dtype=bool))
            mask[row, col] = True
        if getattr(self, "axis_up", None) is not None and self.axis_up.isChecked():
            for mask in by_label.values():
                mask[:] = np.flipud(mask)
        out = []
        for label, mask in by_label.items():
            color = self._annotation_colors.get(label, "#a6acaf")
            out.append((label, color, mask))
        return out

    def refresh_views(self) -> None:
        for axis in ("z", "y", "x"):
            self.refresh_view(axis)

    # -------------------------------------------------------- histogram
    def _active_thresholds_from_model(self) -> List[float]:
        if self.project is None or not self.project.model.phases:
            return []
        phases = self.project.model.sorted_phases()
        return [float(p.gray_max) for p in phases[:-1]]

    def _class_stats_for(self, thresholds: Sequence[int]) -> List[Dict]:
        if self.project is None or self.volume is None:
            return []
        counts = roi_class_counts(self.volume, self.project.rois, thresholds)
        phases = self.project.model.sorted_phases()
        same_count = len(phases) == len(counts["counts"])
        stats = []
        for i, (count, fraction) in enumerate(zip(counts["counts"], counts["fractions"])):
            name = (phases[i].candidate_name if same_count and i < len(phases)
                    else "attenuation_class_%02d" % (i + 1))
            stats.append({"name": name, "count": count, "fraction": fraction,
                          "color": PHASE_COLORS[i % len(PHASE_COLORS)]})
        counts["stats"] = stats
        return stats

    def run_recommendation(self) -> None:
        if self.project is None or len(self.project.rois) == 0:
            QMessageBox.information(self, "ROI required", "Please draw at least one ROI first.")
            return
        classes = int(self.classes_spin.value())
        try:
            if self.hist is None:
                self.hist = roi_histogram(self.volume, self.project.rois, bins=4096)
            rec = recommend(self.hist, classes=classes, gmm_components=classes)
        except Exception as exc:  # noqa: BLE001
            QMessageBox.critical(self, "Recommended failed", str(exc))
            return
        self.last_recommendation = rec
        method = self.algorithm_combo.currentText()
        payload = rec.get(method, {})
        cuts = list(payload.get("integer_thresholds") or [])
        active = self._active_thresholds_from_model()
        if not cuts:
            detail = payload.get("integer_threshold_error") or payload.get("error") or \
                rec.get("recommendation_error", "Algorithm does not return legal threshold")
            self._pending_thresholds = []
            self.hist_view.set_data(self.hist, active, [], [], [], [], self.log_check.isChecked())
            self._update_threshold_state_label()
            self.rec_label.setText(
                "Algorithms = %s  ⁇  Class Number %d  ⁇  Requesting %d Threshold but not getting a valid collection. \n %s \n"
                "The active rock phase remains unchanged; no silent reduction of categories."
                % (method, classes, classes - 1, detail))
            return
        self._pending_thresholds = [float(t) for t in cuts]
        bands = rec.get("uncertain_bands", [])
        peaks = [p["gray"] for p in rec.get("peaks", [])]
        self._last_bands = list(bands)
        self._last_peaks = list(peaks)
        try:
            stats = self._class_stats_for(cuts)
        except Exception as exc:  # noqa: BLE001
            stats = []
            self.rec_label.setText("Recommend Thresholds generated, but accurate body matter statistics failed: %s" % exc)
        self.hist_view.set_data(self.hist, active, cuts, bands, peaks, stats,
                                self.log_check.isChecked())
        counts = payload.get("class_bin_counts") or []
        self._update_threshold_state_label()
        self.rec_label.setText(
            "Algorithms = %s Classes = %d  ⁇  threshold to be confirmed = %s (integer, half-open) \n"
            "Accurate prime = %s ;activity threshold= %s \n"
            "Peak = %d ， GMM sigma ≈ %.1f , only a grey-scale candidate, not a mineral identity;"
            "The label before ” Application ” remains unchanged."
            % (method, classes, cuts, counts or "Not yet counted", active,
               len(peaks), rec.get("gmm_sigma_mean", 0.0)))
        self.statusBar().showMessage("A threshold (%s) has been generated for confirmation and has not been applied." % method)

    def _update_threshold_state_label(self) -> None:
        active = self._active_thresholds_from_model()
        pending = self._pending_thresholds
        self.threshold_state_label.setText(
            "Activity threshold: %s; threshold to be confirmed: %s (recalculated after application, no automatic addition of items)"
            % ([int(round(t)) for t in active] or "None",
               [int(round(t)) for t in pending] or "None"))

    def apply_manual_thresholds(self) -> None:
        text = self.manual_thresholds_edit.text().strip()
        if not text:
            QMessageBox.warning(self, "Manual threshold", "Please enter a comma-separated integer threshold.")
            return
        try:
            values = []
            for part in text.replace("，", ",").split(","):
                part = part.strip()
                if not part:
                    continue
                number = float(part)
                if not number.is_integer():
                    raise ValueError("Threshold %s not integer" % part)
                values.append(int(number))
        except ValueError as exc:
            QMessageBox.warning(self, "Manual threshold", "The threshold must be integer: %s" % exc)
            return
        self._apply_threshold_set(values, algorithm="manual")

    def _apply_threshold_set(self, values: Sequence[float], algorithm: str) -> None:
        if self.project is None or self.hist is None:
            QMessageBox.information(self, "Histogram required", "Please start with the ROI Histogram.")
            return
        classes = int(self.classes_spin.value())
        try:
            cuts = normalize_integer_thresholds(values, classes, self.hist.lo, self.hist.hi)
            counts = roi_class_counts(self.volume, self.project.rois, cuts)
            if len(cuts) != classes - 1:
                raise PipelineError("Thresholds must correspond to the number of categories-1")
            if counts["empty_classes"]:
                raise PipelineError("Category cannot be empty; empty category = %s, counts = %s"
                                    % (counts["empty_classes"], counts["counts"]))
            phases = phases_from_thresholds(cuts, self.hist.lo, self.hist.hi, algorithm)
            for phase, count, fraction in zip(phases, counts["counts"], counts["fractions"]):
                phase.voxel_count = int(count)
                phase.volume_fraction = float(fraction)
            model = RockModel(phases=phases, boundary_algorithm=algorithm,
                              source_histogram={"counts": self.hist.counts.tolist(),
                                                "edges": self.hist.edges.tolist()})
            model.phase_to_flow = {p.phase_id: 50 for p in model.phases}
            model.validate()
        except Exception as exc:  # noqa: BLE001
            QMessageBox.warning(self, "Threshold invalid", "%s: %s" % (type(exc).__name__, exc))
            return
        self.project.model = model
        self.project.flow = default_regions(model)
        self._pending_thresholds = [float(t) for t in cuts]
        self._active_thresholds = [float(t) for t in cuts]
        stats = [{"name": p.candidate_name, "count": p.voxel_count,
                  "fraction": p.volume_fraction, "color": p.color} for p in phases]
        self.hist_view.set_data(self.hist, cuts, cuts, [], [], stats,
                                self.log_check.isChecked())
        self._update_threshold_state_label()
        self.refresh_phase_table()
        self.refresh_views()
        self._preview_if_active()
        self.statusBar().showMessage(
            "%d class / %d thresholds applied; ROI bodyforms total = %d" %
            (len(cuts) + 1, len(cuts), counts["total"]), 8000)

    def train_ase(self) -> None:
        if self.project is None:
            QMessageBox.information(self, "3D-ASE", "Please open the item first.")
            return
        try:
            store = self.project.annotation_store()
            if store.active_voxel_count() < 2 or len(store.labels()) < 2:
                QMessageBox.information(
                    self, "3D-ASE", "Not enough. First, mark at least two categories with a ”screw brush”.")
                return
            dialog = ASEDialog("train", self)
            if dialog.exec() != ASEDialog.Accepted:
                return
            cfg = dialog.build()
            from ..ase.pipeline import train_from_annotations
            QApplication.setOverrideCursor(Qt.WaitCursor)
            try:
                result = train_from_annotations(self.project.volume(), store, cfg)
                published = self.project.model_library().publish(
                    result["model"], config=cfg.to_dict(), metrics=result["metrics"])
                self.project.save()
            finally:
                QApplication.restoreOverrideCursor()
        except Exception as exc:  # noqa: BLE001
            QMessageBox.critical(self, "3D-ASE training failed", "%s: %s"
                                 % (type(exc).__name__, exc))
            return
        QMessageBox.information(
            self, "3D-ASE training completed",
            "active Models: %s \n Specimulation: %d \n Spatial division: %s \n Validation indicators: %s \n \n"
            "The category is still an algorithm candidate; the model only retains active + the previous version of checkpoint."
            % (published["active_model_id"], result["samples"],
               result["split_counts"], result["metrics"].get("val", {})))

    def predict_ase(self) -> None:
        if self.project is None:
            QMessageBox.information(self, "3D-ASE", "Please open the item first.")
            return
        try:
            model = self.project.model_library().load_active()
        except Exception as exc:  # noqa: BLE001
            QMessageBox.information(self, "3D-ASE", "No active model available: %s" % exc)
            return
        dialog = ASEDialog("predict", self)
        if dialog.exec() != ASEDialog.Accepted:
            return
        cfg = dialog.build()
        out = os.path.join(self.project.ase_runs_dir,
                           "predict_" + datetime.now().strftime("%Y%m%d_%H%M%S_%f"))
        try:
            from ..ase.pipeline import predict_volume
            QApplication.setOverrideCursor(Qt.WaitCursor)
            try:
                summary = predict_volume(
                    self.project.volume(), model, cfg, out,
                    rois=self.project.rois if len(self.project.rois) else None,
                    resume=False)
            finally:
                QApplication.restoreOverrideCursor()
        except Exception as exc:  # noqa: BLE001
            QMessageBox.critical(self, "3D-ASE prediction failed", "%s: %s"
                                 % (type(exc).__name__, exc))
            return
        self.last_ase_prediction = summary
        self.project.save()
        QMessageBox.information(
            self, "3D-ASE forecast complete",
            "Output: %s \n Category file: %s \n Uncertainty file: %s \n Division: %d \n \n"
            "0 in the category file indicates that it is outside the analytical mask; uncertainty is not material error."
            % (out, summary["manifest"]["class_file"],
               summary["manifest"]["uncertainty_file"],
               summary["plan"]["chunk_count"]))

    def query_ase(self) -> None:
        if self.project is None:
            QMessageBox.information(self, "3D-ASE", "Please open the item first.")
            return
        default = getattr(self, "last_ase_prediction", {}).get("out_dir")
        path = QFileDialog.getExistingDirectory(
            self, "Select a 3D-ASE prediction directory at a time", default or self.project.ase_runs_dir)
        if not path:
            return
        try:
            from ..ase.pipeline import active_learning_query
            query = active_learning_query(path, max_queries=64, min_distance_zyx=8)
            out = os.path.join(self.project.ase_runs_dir,
                               "query_%s.json" % datetime.now().strftime("%Y%m%d_%H%M%S"))
            with open(out, "x", encoding="utf-8") as handle:
                json.dump(query, handle, ensure_ascii=False, indent=2)
                handle.write("\n")
        except Exception as exc:  # noqa: BLE001
            QMessageBox.critical(self, "Active learning query failed", "%s: %s"
                                 % (type(exc).__name__, exc))
            return
        QMessageBox.information(
            self, "Active learning queries",
            "Generated %d high uncertainty candidate point: \n %s \n \n"
            "These points have not yet been indicated; please confirm manually before joining the training."
            % (query["query_count"], out))

    def show_ase_status(self) -> None:
        from ..ase.gpu import cupy_status
        gpu = cupy_status()
        if self.project is None:
            QMessageBox.information(self, "3D-ASE Status", json.dumps(gpu, ensure_ascii=False,
                                                                     indent=2))
            return
        try:
            store = self.project.annotation_store()
            lib = self.project.model_library()
            active = lib.active()
        except Exception as exc:  # noqa: BLE001
            active = {"error": str(exc)}
            store = None
        QMessageBox.information(
            self, "3D-ASE Status",
            "CUDA ： %s \n GPU： %s （ device = %s ， policy = %s ） \n Visibility: %.2f / %.2f GiB\n"
            "Number of institutions: %s \n brushes: %s \n Class count: %s \n action model: %s"
            % (gpu.get("available"),
               gpu.get("name") or gpu.get("error"),
               gpu.get("device", "?"),
               gpu.get("selection", "unknown"),
               float(gpu.get("free_bytes", 0)) / 2**30,
               float(gpu.get("total_bytes", 0)) / 2**30,
               store.active_voxel_count() if store else "?",
               len(store.strokes) if store else "?",
               store.counts() if store else "?", active))

    def on_boundary_dragged(self, index: int, gray: float) -> None:
        # Dragging edits only the pending preview; active phases are unchanged
        # until the user presses Apply.
        if self.hist is None:
            return
        self._pending_thresholds = list(self.hist_view.boundaries)
        self.hist_view.set_data(self.hist, self._active_thresholds_from_model(),
                                self._pending_thresholds, self._last_bands,
                                self._last_peaks, [], self.log_check.isChecked())
        self._update_threshold_state_label()
        self.statusBar().showMessage(
            "Boundary to be confirmed P %d = %.1f; not yet applied to rock phase" % (index + 1, gray))

    def apply_boundaries(self) -> None:
        if self.project is None or self.hist is None:
            QMessageBox.information(self, "Histogram required", "Please click on the Recommended Threshold.")
            return
        boundaries = self.hist_view.boundaries or self._pending_thresholds
        if not boundaries:
            QMessageBox.information(self, "No threshold", "There are currently no available borders.")
            return
        self._apply_threshold_set(boundaries, algorithm=self.algorithm_combo.currentText())

    def refresh_phase_table(self, include_hydraulic: bool = True) -> None:
        self._updating_table = True
        try:
            phases = self.project.model.sorted_phases() if self.project else []
            self.phase_table.setRowCount(len(phases))
            for row, phase in enumerate(phases):
                spatial = bool(getattr(phase, "spatial_only", False)
                               or getattr(phase, "spatial_roi_ids", None))
                values = [phase.candidate_name,
                          "spatial ROI" if spatial else str(int(phase.gray_min)),
                          "" if spatial else str(int(phase.gray_max)),
                          str(int(phase.voxel_count)), "%.2f" % (phase.volume_fraction * 100.0),
                          phase.algorithm, phase.confidence,
                          "%s / %s" % (phase.validation_status, phase.color)]
                for col, value in enumerate(values):
                    item = QTableWidgetItem(value)
                    if col in (0, 1, 2, 6) and not spatial:
                        item.setFlags(item.flags() | Qt.ItemIsEditable)
                    else:
                        item.setFlags(item.flags() & ~Qt.ItemIsEditable)
                    if spatial and col == 5:
                        item.setToolTip("Native Space Category;citing ROI: %s"
                                        % ", ".join(phase.spatial_roi_ids))
                    if col == 7:
                        try:
                            item.setBackground(QColor(phase.color))
                        except Exception:  # noqa: BLE001
                            pass
                    self.phase_table.setItem(row, col, item)
        finally:
            self._updating_table = False
        gray_phases = [p for p in phases if not (getattr(p, "spatial_only", False)
                                                or getattr(p, "spatial_roi_ids", None))]
        if (gray_phases and self.volume is not None
                and np.dtype(self.volume.dtype) == np.dtype("uint16")
                and max(float(p.gray_max) for p in gray_phases) < 65536.0):
            self.threshold_state_label.setText(
                self.threshold_state_label.text()
                + "\n greyscale overlay tip: uppermost category < 65536, uint16 maximum 65535 "
                  "May not be classified; please re-apply the threshold or edit upper level and confirm it.")
        if hasattr(self, "hyd_phase_combo") and self.project is not None:
            self.refresh_hydraulic_phase_combo()
            if include_hydraulic:
                self.refresh_hydraulic_table()

    def on_phase_item_changed(self, item: QTableWidgetItem) -> None:
        if self._updating_table or self.project is None:
            return
        phases = self.project.model.sorted_phases()
        if item.row() >= len(phases):
            return
        phase = phases[item.row()]
        if (getattr(phase, "spatial_only", False)
                or getattr(phase, "spatial_roi_ids", None)) and item.column() in (1, 2):
            QMessageBox.information(
                self, "Space category",
                "The primary space category is defined by ROI and cannot be edited as a global greyscale range. \n"
                "Please remove/ replace ROI or create a new greyscale category.")
            self.refresh_phase_table()
            return
        try:
            if item.column() == 0:
                phase.candidate_name = item.text().strip()
            elif item.column() == 1:
                phase.gray_min = float(item.text())
            elif item.column() == 2:
                phase.gray_max = float(item.text())
            elif item.column() == 6:
                phase.confidence = item.text().strip()
            self.project.model.validate()
        except Exception as exc:  # noqa: BLE001
            QMessageBox.warning(self, "Iwabuya verification failed", str(exc))
            self.refresh_phase_table()
            return
        self._recount_phases()
        self.refresh_views()
        self.statusBar().showMessage("Updated rock view %s" % phase.candidate_name)

    def _recount_phases(self) -> None:
        if self.project is None or self.volume is None or not self.project.model.phases:
            return
        phases = self.project.model.sorted_phases()
        gray_phases = [p for p in phases if not (getattr(p, "spatial_only", False)
                                                or getattr(p, "spatial_roi_ids", None))]
        if not gray_phases:
            self.refresh_phase_table()
            return
        cuts = [int(p.gray_max) for p in gray_phases[:-1]]
        try:
            counts = roi_class_counts(self.volume, self.project.rois, cuts)
        except Exception:  # noqa: BLE001
            return
        if len(counts["counts"]) != len(gray_phases):
            return
        for phase, count, fraction in zip(gray_phases, counts["counts"],
                                          counts["fractions"]):
            phase.voxel_count = int(count)
            phase.volume_fraction = float(fraction)
        # Spatial class counts are the referenced ROI voxel counts, not a
        # global gray histogram bin.  Use the same exact union denominator as
        # the grayscale classes so the phase table and exports agree.
        total = int(counts.get("total") or 0)
        for phase in phases:
            if phase.spatial_roi_ids:
                phase.voxel_count = 0
                for roi in self.project.rois:
                    if roi.roi_id in set(phase.spatial_roi_ids):
                        phase.voxel_count += int(roi.voxel_count(self.volume.shape))
                phase.volume_fraction = (phase.voxel_count / total
                                         if total else 0.0)
        self.refresh_phase_table()

    def add_phase(self) -> None:
        if self.project is None:
            return
        lo = float(self.window_min.value()); hi = float(self.window_max.value())
        name, ok = QInputDialog.getText(self, "Add a new rock phase", "Name (attentuation class name)", text="attenuation_class_new")
        if not ok or not name.strip():
            return
        gmin, ok1 = QInputDialog.getDouble(self, "Low Greyscale", "gray_min", lo, lo, hi, 0)
        if not ok1:
            return
        gmax, ok2 = QInputDialog.getDouble(self, "Grey Ceiling", "gray_max", hi, lo, hi, 0)
        if not ok2:
            return
        try:
            self.project.model.add_phase(name.strip(), gmin, gmax, algorithm="manual")
            self.project.model.validate()
        except Exception as exc:  # noqa: BLE001
            QMessageBox.warning(self, "Cannot Add", str(exc))
            return
        self.project.flow = default_regions(self.project.model)
        self.refresh_phase_table()
        self.refresh_views()

    def remove_phase(self) -> None:
        if self.project is None:
            return
        row = self.phase_table.currentRow()
        phases = self.project.model.sorted_phases()
        if row < 0 or row >= len(phases):
            return
        self.project.model.remove_phase(phases[row].phase_id)
        self.project.flow = default_regions(self.project.model)
        self.refresh_phase_table()
        self.refresh_views()

    def merge_phases(self) -> None:
        if self.project is None:
            return
        rows = sorted({idx.row() for idx in self.phase_table.selectedIndexes()})
        if len(rows) < 2:
            QMessageBox.information(self, "Combination of rock", "Please select at least two rock lines.")
            return
        phases = self.project.model.sorted_phases()
        try:
            self.project.model.merge_phases(phases[rows[0]].phase_id, phases[rows[1]].phase_id)
            self.project.model.validate()
        except Exception as exc:  # noqa: BLE001
            QMessageBox.warning(self, "Merge failed", str(exc))
            return
        self.project.flow = default_regions(self.project.model)
        self.refresh_phase_table()
        self.refresh_views()

    def split_phase(self) -> None:
        if self.project is None:
            return
        row = self.phase_table.currentRow()
        phases = self.project.model.sorted_phases()
        if row < 0 or row >= len(phases):
            return
        phase = phases[row]
        at, ok = QInputDialog.getDouble(self, "Split the rock.", "Split Greyscale Value",
                                        (phase.gray_min + phase.gray_max) / 2.0,
                                        phase.gray_min, phase.gray_max, 0)
        if not ok:
            return
        try:
            self.project.model.split_phase(phase.phase_id, at)
            self.project.model.validate()
        except Exception as exc:  # noqa: BLE001
            QMessageBox.warning(self, "Split Failed", str(exc))
            return
        self.project.flow = default_regions(self.project.model)
        self.refresh_phase_table()
        self.refresh_views()

    def show_3d_preview(self) -> None:
        self.tabs.setCurrentIndex(self.preview_tab_index)
        self.refresh_3d(force=True)
        if self.project is not None and self.project.model.phases:
            self.statusBar().showMessage("Switched to 3D preview tab", 6000)

    # ----------------------------------------------------------- export
    def _export_histogram(self) -> Optional[Dict]:
        if self.hist is None:
            return None
        return {"bins": int(self.hist.counts.size),
                "range": [float(self.hist.lo), float(self.hist.hi)],
                "counts": self.hist.counts.tolist()}

    @staticmethod
    def _safe_label(text: str) -> str:
        return "".join(ch if (ch.isalnum() or ch in "-_") else "_"
                       for ch in str(text)).strip("_") or "project"

    def _build_or_reuse_delivery(self, roi_ids: List[str], *, keep_directory: bool,
                                 mode: str, include_geometry: bool = False) -> Dict:
        from ..core import delivery as delivery_core

        project = self.project
        if project is None:
            raise RuntimeError("Please open the item first.")
        rois = delivery_core.make_roi_subset(project, roi_ids)
        options = {
            "mode": mode,
            "keep_directory": bool(keep_directory),
            "geometry_vti": bool(include_geometry),
            "format": "ctpro.structure_delivery/1",
            "roi_ids": list(roi_ids),
        }
        signature = delivery_core.content_signature(
            project, rois, options=options)["sha256"]
        existing = delivery_core.find_reusable(HANDOFF_OUT_ROOT, signature, options)
        if existing is not None:
            existing = dict(existing)
            existing["reused"] = True
            self.last_handoff = existing
            self.statusBar().showMessage("Reused delivery package with the same content: %s"
                                         % existing["zip_path"], 10000)
            return existing

        os.makedirs(HANDOFF_OUT_ROOT, exist_ok=True)
        build_root = os.path.join(
            HANDOFF_OUT_ROOT, "_build_%s_%s" % (signature[:16],
                                                uuid.uuid4().hex[:8]))
        os.makedirs(build_root, exist_ok=False)
        package_dir = os.path.join(build_root, "package")
        kept_package = None
        try:
            summary = export_structure_package(
                package_dir, project, histogram=self._export_histogram(), rois=rois,
                include_geometry=include_geometry)
            verification = summary.get("verification") or {}
            if not verification.get("all_ok"):
                raise RuntimeError("Structure package correction failed: %s"
                                   % verification.get("errors"))
            builder = _handoff_builder()
            label = "%s_%s" % (self._safe_label(project.name),
                               self._safe_label("_".join(roi_ids)))
            handoff = builder.build_handoff(
                package_dir, HANDOFF_OUT_ROOT, label,
                approved_root=HANDOFF_OUT_ROOT)
            if keep_directory:
                kept_package = os.path.join(handoff["run_dir"], "package")
                if os.path.exists(kept_package):
                    raise RuntimeError("Retain directory already exists: %s" % kept_package)
                shutil.move(package_dir, kept_package)
            shutil.rmtree(build_root, ignore_errors=True)
            record = delivery_core.new_record(
                signature=signature, label=label, roi_ids=roi_ids,
                options=options, run_dir=handoff["run_dir"],
                zip_path=handoff["zip_path"], sidecar_path=handoff["sidecar_path"],
                zip_sha256=handoff["zip_sha256"], zip_bytes=handoff["zip_bytes"],
                package_dir=kept_package)
            items = delivery_core.load_index(HANDOFF_OUT_ROOT)
            items.append(record)
            delivery_core.save_index(HANDOFF_OUT_ROOT, items)
            summary = dict(summary)
            summary["out_dir"] = handoff["run_dir"]
            summary["package_dir"] = kept_package
            summary["zip_path"] = handoff["zip_path"]
            project.add_export_record(summary)
            project.save()
            self.last_structure_export = summary
            result = dict(handoff)
            result.update({
                "reused": False,
                "signature": signature,
                "roi_ids": list(roi_ids),
                "package_dir": kept_package,
                "options": options,
                "structure_export": summary,
            })
            self.last_handoff = result
            return result
        except Exception:
            shutil.rmtree(build_root, ignore_errors=True)
            raise

    def open_export_for_b_dialog(self) -> None:
        if self.project is None:
            QMessageBox.information(self, "Export Structure Package", "Please open the item first.")
            return
        if not self.project.model.phases:
            QMessageBox.information(self, "Export Structure Package",
                                    "Please first recommend the threshold and “apply to the rock phase” to form a structural partition.")
            return
        if len(self.project.rois) == 0:
            QMessageBox.information(self, "Export Structure Package", "Please draw at least one ROI first.")
            return
        items = [(roi.roi_id, "%s  [%s]  Z=[%s,%s)" % (
            roi.name, roi.roi_id, roi.z_start, roi.z_end))
            for roi in self.project.rois.rois]
        dialog = StructureExportDialog(items, self)
        if dialog.exec() != StructureExportDialog.Accepted:
            return
        mode = dialog.mode()
        ids = dialog.selected_roi_ids()
        keep = dialog.keep_uncompressed()
        geometry = dialog.include_geometry_vti()
        QApplication.setOverrideCursor(Qt.WaitCursor)
        try:
            if mode == "separate":
                results = [self._build_or_reuse_delivery([roi_id],
                                                          keep_directory=keep,
                                                          mode="single",
                                                          include_geometry=geometry)
                           for roi_id in ids]
            else:
                results = [self._build_or_reuse_delivery(
                    ids, keep_directory=keep, mode=mode,
                    include_geometry=geometry)]
        except Exception as exc:  # noqa: BLE001
            QApplication.restoreOverrideCursor()
            QMessageBox.critical(self, "Export to B failed", "%s: %s"
                                 % (type(exc).__name__, exc))
            return
        QApplication.restoreOverrideCursor()
        self._show_delivery_result(results)

    def _show_delivery_result(self, results: List[Dict]) -> None:
        lines = []
        for rec in results:
            lines.append(
                "ZIP: %s \n Size: %s Bytes \n SHA256: %s \n Data Version (Signature): %sZ\n"
                "ROI：%s\n%s"
                % (rec["zip_path"], format(int(rec["zip_bytes"]), ","),
                   rec["zip_sha256"], rec.get("signature", "Unrecorded"),
                   ", ".join(rec.get("roi_ids", [])),
                   "Reuse Existing Packages" if rec.get("reused") else "New Delivery"))
        text = "\n\n".join(lines)
        box = QMessageBox(self)
        box.setWindowTitle("Delivery completed (local, not transmitted)")
        box.setText("%d delivery packages generated/reused" % len(results))
        box.setInformativeText(text)
        open_btn = box.addButton("Open Folder", QMessageBox.ActionRole)
        copy_btn = box.addButton("Copy Path", QMessageBox.ActionRole)
        box.addButton(QMessageBox.Close)

        def open_folder() -> None:
            if results:
                QDesktopServices.openUrl(QUrl.fromLocalFile(
                    os.path.dirname(results[-1]["zip_path"])))

        def copy_paths() -> None:
            if results:
                QApplication.clipboard().setText(
                    "\n".join(rec["zip_path"] for rec in results))

        open_btn.clicked.connect(open_folder)
        copy_btn.clicked.connect(copy_paths)
        box.setAttribute(Qt.WA_DeleteOnClose)
        box.show()
        self._delivery_box = box
        self.statusBar().showMessage(
            "Recent Delivery: %s" % results[-1]["zip_path"] if results else
            "No delivery records", 12000)

    def view_recent_delivery(self) -> None:
        from ..core import delivery as delivery_core

        records = delivery_core.load_index(HANDOFF_OUT_ROOT)
        valid = [rec for rec in reversed(records)
                 if delivery_core.validate_record(rec)]
        if not valid:
            QMessageBox.information(self, "Recent delivery", "There is currently no verifiable record of delivery.")
            return
        self._show_delivery_result([valid[0]])

    def export_structure_stream_gui(self) -> None:
        """Chunked structure export for large ROI / whole Channel."""
        if self.project is None:
            QMessageBox.information(self, "Branch Export Structure Package", "Please create or open items first.")
            return
        if not self.project.model.phases:
            QMessageBox.information(self, "Branch Export Structure Package",
                                    "Please form at least one structural division.")
            return
        stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        default_dir = os.path.join(self.project.root_dir, "structure_stream_%s" % stamp)
        path = QFileDialog.getExistingDirectory(
            self, "Select Output Parent Directory (new subdirectories will be created)", os.path.dirname(default_dir))
        if not path:
            return
        out_dir = os.path.join(path, os.path.basename(default_dir))
        if os.path.exists(out_dir):
            QMessageBox.warning(self, "Branch Export Structure Package", "Target already exists: %s" % out_dir)
            return
        try:
            from ..core.structure_stream import export_structure_stream
            QApplication.setOverrideCursor(Qt.WaitCursor)
            try:
                summary = export_structure_stream(out_dir, self.project)
            finally:
                QApplication.restoreOverrideCursor()
        except Exception as exc:  # noqa: BLE001
            QMessageBox.critical(self, "Part Export Failed", "%s: %s"
                                 % (type(exc).__name__, exc))
            return
        self.project.add_export_record(summary)
        self.project.save()
        QMessageBox.information(
            self, "Part Export Complete",
            "Contents: %s \n Number of documents: %s \n ROI body: %s \n PHYSICAL CLASS: %s \n Verify: %s \n \n"
            "Large package does not write ASCIIVTI; please use arrays + geometry_contract.json."
            % (out_dir, summary["files"], summary["counts"]["roi_voxels"],
               summary["counts"]["pore_candidate_voxels"],
               "It’s through." if summary["verification"]["all_ok"] else
               summary["verification"]["errors"]))

    def export_structure(self) -> None:
        """Primary A-side deliverable: structure data package (no phi/K required)."""
        if self.project is None:
            QMessageBox.information(self, "Export Structure Package", "Please create or open items first.")
            return
        if not self.project.model.phases:
            QMessageBox.information(self, "Export Structure Package",
                                    "Please first recommend the threshold and “apply to the rock phase” to form a structural partition.")
            return
        default_dir = os.path.join(self.project.root_dir, "structure_export_%s"
                                   % datetime.now().strftime("%Y%m%d_%H%M%S"))
        path = QFileDialog.getExistingDirectory(self, "Select the structure package output position (new subdirectories will be created)",
                                                os.path.dirname(default_dir))
        if not path:
            return
        out_dir = os.path.join(path, os.path.basename(default_dir))
        if os.path.exists(out_dir):
            QMessageBox.warning(self, "Export Structure Package", "Target already exists: %s" % out_dir)
            return
        histogram = None
        if self.hist is not None:
            histogram = {"bins": int(self.hist.counts.size),
                         "range": [float(self.hist.lo), float(self.hist.hi)],
                         "counts": self.hist.counts.tolist()}
        try:
            summary = export_structure_package(out_dir, self.project, histogram=histogram)
        except Exception as exc:  # noqa: BLE001
            QMessageBox.critical(self, "Failed to export structural package", str(exc))
            return
        self.last_structure_export = summary
        verification = summary.get("verification", {})
        self.project.add_export_record(summary)
        self.project.save()
        QMessageBox.information(
            self, "Structure package export complete",
            "Contents: %s \n Number of documents: %s \n ROI body: %s \n PHYSICAL CLASS: %s (Uncertified candidate) \n Read back check: %s"
            % (out_dir, summary.get("files"),
               summary.get("counts", {}).get("roi_voxels"),
               summary.get("counts", {}).get("pore_candidate_voxels"),
               "It’s all through." if verification.get("all_ok") else verification.get("errors")))
        self.statusBar().showMessage("Structure package exported: %s" % out_dir)

    def export_structure_and_package(self) -> None:
        """Backward-compatible wrapper for the unified delivery service."""
        if self.project is None:
            QMessageBox.information(self, "Export Structure Package", "Please create or open items first.")
            return
        if not self.project.model.phases:
            QMessageBox.information(self, "Export Structure Package",
                                    "Please first recommend the threshold and “apply to the rock phase” to form a structural partition.")
            return
        ids = [roi.roi_id for roi in self.project.rois.rois]
        if not ids:
            QMessageBox.information(self, "Export Structure Package", "Please draw at least one ROI first.")
            return
        QApplication.setOverrideCursor(Qt.WaitCursor)
        try:
            result = self._build_or_reuse_delivery(
                ids, keep_directory=False, mode="union")
        except Exception as exc:  # noqa: BLE001
            QApplication.restoreOverrideCursor()
            QMessageBox.critical(self, "Export to B failed", "%s: %s"
                                 % (type(exc).__name__, exc))
            return
        QApplication.restoreOverrideCursor()
        self._show_delivery_result([result])

    def export_model(self) -> None:
        if self.project is None:
            QMessageBox.information(self, "Export", "Please load the item first.")
            return
        if not self.project.model.phases:
            QMessageBox.information(self, "Export", "Please, Mr. Rock Phase Category.")
            return
        z0, z1, y0, y1, x0, x1 = self.project.rois.bbox_volume()
        bbox_voxels = (z1 - z0) * (y1 - y0) * (x1 - x0)
        budget = measure_budget(self.project.root_dir)
        projected = int(bbox_voxels * 24)
        if budget.free_disk_bytes and projected > budget.free_disk_bytes:
            QMessageBox.warning(
                self, "Export sizes above disk space",
                "ROI Surround the box. %d × %d × %d = %.1f M body, expected at least %.2f GiB ，"
                "The target disk can be %.2f GiB. Please replace the disk or export it using the flow/depart structure."
                % (z1 - z0, y1 - y0, x1 - x0, bbox_voxels / 1e6,
                   projected / 2**30, budget.free_disk_bytes / 2**30))
        default_dir = os.path.join(self.project.root_dir, "export_%s"
                                   % datetime.now().strftime("%Y%m%d_%H%M%S"))
        path = QFileDialog.getExistingDirectory(self, "Select Export Directory (must be empty)",
                                                os.path.dirname(default_dir))
        if not path:
            return
        out_dir = os.path.join(path, os.path.basename(default_dir))
        if os.path.exists(out_dir):
            QMessageBox.warning(self, "Export", "Target already exists: %s" % out_dir)
            return
        try:
            summary = export_project(self.project, out_dir)
        except Exception as exc:  # noqa: BLE001
            QMessageBox.critical(self, "Export failed", str(exc))
            return
        self.project.add_export_record(summary)
        self.project.save()
        verification = summary.get("verification", {})
        if summary.get("pore_voxels", 0) == 0:
            QMessageBox.warning(
                self, "Export tip: porein is 0",
                "This export of pore_u8.raw is all 0. Check that you have signed on the Hydrostructural Field page"
                "Map the corresponding electoral area to RESOLVED_VOID, otherwise there is a lack of desolable pore geometry.")
        QMessageBox.information(
            self, "Export complete",
            "Catalogue: %s \n File Number: %s \n poreformin: %s \n Readback: %s"
            % (out_dir, summary.get("files"), summary.get("pore_voxels"),
               "It’s all through." if verification.get("all_ok") else verification.get("errors")))
        self.statusBar().showMessage("Export complete: %s" % out_dir)
        self.last_export = summary
