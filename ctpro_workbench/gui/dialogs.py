"""Dialogs: new project, flow assignment, 3-D preview."""
from __future__ import annotations

import json
import os
from typing import Callable, Dict, List, Optional

import numpy as np
from PySide6.QtCore import Qt, QTimer
from PySide6.QtGui import QColor
from PySide6.QtWidgets import (QCheckBox, QComboBox, QDialog, QDialogButtonBox,
                               QDoubleSpinBox, QFileDialog, QFormLayout, QGroupBox,
                               QHBoxLayout, QHeaderView, QLabel, QLineEdit,
                               QListWidget, QListWidgetItem, QMessageBox, QPushButton,
                               QSlider, QSpinBox, QTableWidget, QTableWidgetItem,
                               QAbstractItemView, QVBoxLayout, QWidget)

from ..core.dataset import DatasetManifest, EVIDENCE_LEVELS
from ..core.flow import (CONFIDENCE_LEVELS, EVIDENCE_LEVELS as K_EVIDENCE,
                         FLOW_MODELS, FlowAssignment, FlowRegion, Permeability)
from ..core.hydraulic import HYDRAULIC_DOMAINS
from ..core.labels import FLOW_LABELS, FLOW_NAME_TO_ID, RockModel
from .preview3d import Preview3DWidget


class NewProjectDialog(QDialog):
    """Parent directory + project name; the application creates the subfolder."""

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setWindowTitle("New Project (CT RAW)")
        self.resize(680, 580)
        form = QFormLayout()
        self.name_edit = QLineEdit("new_project")
        self.raw_edit = QLineEdit()
        browse = QPushButton("Browse...")
        browse.clicked.connect(self._browse)
        raw_row = QWidget()
        raw_lay = QHBoxLayout(raw_row)
        raw_lay.setContentsMargins(0, 0, 0, 0)
        raw_lay.addWidget(self.raw_edit)
        raw_lay.addWidget(browse)
        self.shape_edit = QLineEdit()
        self.shape_edit.setPlaceholderText("Must enter from the current data set, e. g. 500 2300 2300 (ZYX)")
        self.dtype_combo = QComboBox()
        self.dtype_combo.addItems(["uint16", "uint8", "int16", "uint32", "float32"])
        self.endian_combo = QComboBox()
        self.endian_combo.addItems(["little", "big"])
        self.header_spin = QSpinBox()
        self.header_spin.setRange(0, 1 << 20)
        self.spacing_spin = QDoubleSpinBox()
        self.spacing_spin.setDecimals(8)
        self.spacing_spin.setRange(1e-6, 1000.0)
        self.spacing_spin.setValue(1.0)
        self.spacing_unit = QComboBox()
        self.spacing_unit.addItems(["mm", "m"])
        self.spacing_unit.setCurrentText("mm")
        self.evidence_combo = QComboBox()
        self.evidence_combo.addItems(list(EVIDENCE_LEVELS))
        self.evidence_combo.setCurrentText("inferred")
        self.parent_edit = QLineEdit(os.path.abspath(os.getcwd()))
        browse_dir = QPushButton("Browse...")
        browse_dir.clicked.connect(self._browse_dir)
        parent_row = QWidget()
        parent_lay = QHBoxLayout(parent_row)
        parent_lay.setContentsMargins(0, 0, 0, 0)
        parent_lay.addWidget(self.parent_edit)
        parent_lay.addWidget(browse_dir)
        self.target_label = QLabel("")
        self.target_label.setWordWrap(True)
        form.addRow("Project name", self.name_edit)
        form.addRow("RAW File", raw_row)
        form.addRow("shape ZYX (space separated)", self.shape_edit)
        form.addRow("dtype", self.dtype_combo)
        form.addRow("Byte Order", self.endian_combo)
        form.addRow("Document header bytes", self.header_spin)
        form.addRow("Pixmap Space", self.spacing_spin)
        form.addRow("Spacing Unit", self.spacing_unit)
        form.addRow("Spacing Evidence Level", self.evidence_combo)
        form.addRow("Parent Directory", parent_row)
        form.addRow("Directory of items to be created", self.target_label)
        note = QLabel("If you select a parent directory and enter the item name, the program will automatically create a subfolder with the same name;"
                      "No requirement to pre-create the final directory. shape/dtype/header/spacing must come from "
                      "dataset manifest or visible input is not allowed as the default value for all data sets.")
        note.setWordWrap(True)
        buttons = QDialogButtonBox(QDialogButtonBox.Ok | QDialogButtonBox.Cancel)
        buttons.accepted.connect(self.accept)
        buttons.rejected.connect(self.reject)
        layout = QVBoxLayout(self)
        layout.addLayout(form)
        layout.addWidget(note)
        layout.addWidget(buttons)
        self.name_edit.textChanged.connect(self._update_target)
        self.parent_edit.textChanged.connect(self._update_target)
        self._update_target()

    def _browse(self) -> None:
        path, _ = QFileDialog.getOpenFileName(self, "Select RAW File", "", "RAW (*. raw);; all files (*)")
        if path:
            self.raw_edit.setText(path)

    def _browse_dir(self) -> None:
        path = QFileDialog.getExistingDirectory(self, "Select Parent Directory")
        if path:
            self.parent_edit.setText(path)

    @staticmethod
    def sanitize_name(name: str) -> str:
        cleaned = "".join(ch for ch in name.strip() if ch not in '<>:"/\\|?*')
        return cleaned.strip().strip(".")

    def _update_target(self) -> None:
        parent = self.parent_edit.text().strip()
        name = self.sanitize_name(self.name_edit.text())
        if parent and name:
            target = os.path.join(os.path.abspath(parent), name)
            exists = os.path.exists(target)
            self.target_label.setText(
                "%s%s" % (target, "   ⁇  Exists, change name or parent directory" if exists else "   (New)"))
            self.target_label.setStyleSheet("color: #c0392b;" if exists else "color: #1e8449;")
        else:
            self.target_label.setText("Please fill in the parent directory and the project name")

    def build(self):
        shape = tuple(int(v) for v in self.shape_edit.text().split())
        if len(shape) != 3:
            raise ValueError("shape takes three integers")
        name = self.sanitize_name(self.name_edit.text())
        if not name:
            raise ValueError("Item name cannot be empty")
        parent = self.parent_edit.text().strip()
        if not parent:
            raise ValueError("Please select parent directory")
        parent = os.path.abspath(parent)
        if not os.path.isdir(parent):
            raise ValueError("Parent directory does not exist: %s" % parent)
        target = os.path.join(parent, name)
        if os.path.exists(target):
            raise ValueError("Destination directory already exists: %s" % target)
        unit = self.spacing_unit.currentText()
        spacing = self.spacing_spin.value() * (0.001 if unit == "mm" else 1.0)
        manifest = DatasetManifest(
            dataset_id=name,
            path=os.path.abspath(self.raw_edit.text().strip()),
            format="raw",
            dtype=self.dtype_combo.currentText(),
            endianness="<" if self.endian_combo.currentText() == "little" else ">",
            header_bytes=int(self.header_spin.value()),
            shape_zyx=shape,
            order="C",
            spacing_m_xyz=(spacing, spacing, spacing),
            spacing_evidence=self.evidence_combo.currentText(),
            origin_evidence="unknown",
            direction_evidence="unknown",
            notes="New item entered by GUI; spacing needs to be subsequently marked.")
        return name, manifest, parent, target


class DragonflyImportDialog(QDialog):
    """Choose a real Dragonfly Channel and a bounded source window.

    Project creation happens only after this dialog is accepted and the bridge
    subset has been exported, copied and hash-verified.
    """

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setWindowTitle("From Dragonfly Import Channel (Flow / Link)")
        self.resize(1040, 720)
        self.channels: List[Dict] = []
        self.roi_info: Optional[Dict] = None
        self._client = None
        self._bbox = None
        layout = QVBoxLayout(self)
        top = QHBoxLayout()
        self.btn_refresh = QPushButton("Refresh Channel list")
        self.btn_roi = QPushButton("Read Dragonfly Selected ROI")
        self.status = QLabel("Not yet read. Start the FRLBMNativeZBridge plugin and select Channel.")
        self.status.setWordWrap(True)
        top.addWidget(self.btn_refresh)
        top.addWidget(self.btn_roi)
        layout.addLayout(top)
        layout.addWidget(self.status)

        self.table = QTableWidget(0, 7)
        self.table.setHorizontalHeaderLabels(
            ["Name", "GUID", "XYZ Dimensions", "dtype", "spacing(m)", "Units", "t"])
        self.table.horizontalHeader().setSectionResizeMode(QHeaderView.ResizeToContents)
        self.table.setSelectionBehavior(QAbstractItemView.SelectRows)
        self.table.setSelectionMode(QAbstractItemView.SingleSelection)
        self.table.itemSelectionChanged.connect(self._on_select)
        layout.addWidget(self.table, 1)

        self.detail = QLabel("")
        self.detail.setWordWrap(True)
        layout.addWidget(self.detail)

        form = QFormLayout()
        self.mode = QComboBox()
        self.mode.addItems(["Centre Cube", "Whole Channel",
                            "Dragonfly Select ROI around box",
                            "Dragonfly Selected ROI (CUSTOM_ROI)"])
        self.mode.currentIndexChanged.connect(self._update_bbox)
        self.access_mode = QComboBox()
        self.access_mode.addItems([
            "STREAMED_IMPORT (write a local RAW copy in chunks)",
            "LINKED_CHANNEL (read on demand, not copy full RAW)",
        ])
        self.access_mode.currentIndexChanged.connect(self._update_bbox)
        self.size_spin = QSpinBox()
        # This is a center-cube selection size, not a dataset import cap.
        self.size_spin.setRange(8, 100000)
        self.size_spin.setValue(256)
        self.size_spin.setSingleStep(32)
        self.size_spin.valueChanged.connect(self._update_bbox)
        self.time_spin = QSpinBox()
        self.time_spin.setRange(0, 0)
        self.time_spin.setValue(0)
        self.time_spin.setPrefix("t = ")
        self.time_spin.setToolTip(
            "4D Channel is a single time point; only the time point is imported and the full 4D data is not read.")
        self.time_spin.valueChanged.connect(self._update_bbox)
        self.chunk_combo = QComboBox()
        for label, value in (("AUTO (by available memory)", 0),
                             ("1 M voxels/chunk", 1_000_000),
                             ("4 M voxels/chunk", 4_000_000),
                             ("8 M voxels/chunk", 8_000_000),
                             ("16 M voxels/chunk", 16_000_000),
                             ("32 M voxels/chunk", 32_000_000),
                             ("64 M voxels/chunk", 64_000_000)):
            self.chunk_combo.addItem(label, value)
        self.chunk_combo.setCurrentIndex(4)
        self.chunk_combo.setToolTip(
            "Limit only a single bridge transfer block and not the entire Channel size; AUTO is determined by the memory budget.")
        self.chunk_combo.currentIndexChanged.connect(self._update_bbox)
        self.name_edit = QLineEdit("dragonfly_import")
        self.parent_edit = QLineEdit(os.path.abspath(os.getcwd()))
        browse_dir = QPushButton("Browse...")
        browse_dir.clicked.connect(self._browse_dir)
        parent_row = QWidget()
        parent_lay = QHBoxLayout(parent_row)
        parent_lay.setContentsMargins(0, 0, 0, 0)
        parent_lay.addWidget(self.parent_edit)
        parent_lay.addWidget(browse_dir)
        self.target_label = QLabel("")
        self.target_label.setWordWrap(True)
        form.addRow("Import Range", self.mode)
        form.addRow("Data access", self.access_mode)
        form.addRow("Time", self.time_spin)
        form.addRow("Centre Cube Size", self.size_spin)
        form.addRow("Single block transfer limit", self.chunk_combo)
        form.addRow("Project name", self.name_edit)
        form.addRow("Parent Directory", parent_row)
        form.addRow("Directory of items to be created", self.target_label)
        layout.addLayout(form)
        self.preflight = QLabel("")
        self.preflight.setWordWrap(True)
        self.preflight.setTextInteractionFlags(Qt.TextSelectableByMouse)
        layout.addWidget(self.preflight)
        note = QLabel(
            "Source Channel read-only. STREAMED_IMPORT writes local RAW by block by consultation block"
            "LINKED_CHANNEL only creates references and caches when read, and does not copy the full Channel."
            "No longer sets the total import limit; the actual size available is determined by the size of the block, memory, disk and source reading speed."
            "The source bbox, GUID, shape, spacing/origin evidence is written in manifest.")
        note.setWordWrap(True)
        layout.addWidget(note)
        buttons = QDialogButtonBox(QDialogButtonBox.Ok | QDialogButtonBox.Cancel)
        buttons.accepted.connect(self.accept)
        buttons.rejected.connect(self.reject)
        layout.addWidget(buttons)
        self.buttons = buttons
        self.btn_refresh.clicked.connect(self.refresh_channels)
        self.btn_roi.clicked.connect(self.load_selected_roi)
        self.name_edit.textChanged.connect(self._update_bbox)
        self.parent_edit.textChanged.connect(self._update_bbox)
        self._update_bbox()
        QTimer.singleShot(0, self.refresh_channels)

    def _client_or_raise(self):
        if self._client is None:
            from ..core import backend
            self._client = backend.active_bridge_client()
        return self._client

    def _browse_dir(self):
        path = QFileDialog.getExistingDirectory(self, "Select Parent Directory")
        if path:
            self.parent_edit.setText(path)

    def refresh_channels(self):
        self.status.setText("Reading Dragonfly Channel list...")
        try:
            result = self._client_or_raise().request("list_channels", {})["result"]
            self.channels = result.get("items", [])
        except Exception as exc:  # noqa: BLE001
            self.channels = []
            self.status.setText("Reading failed: %s: %s" % (type(exc).__name__, exc))
        self.table.setRowCount(0)
        for info in self.channels:
            row = self.table.rowCount()
            self.table.insertRow(row)
            shape = info.get("shape_xyz") or {}
            shape_text = "×".join(str(shape.get(k)) for k in ("x", "y", "z"))
            spacing = info.get("spacing_xyz_m") or {}
            spacing_text = ",".join("%.6g" % float(spacing.get(k) or 0)
                                    for k in ("x", "y", "z"))
            values = [str(info.get("title")), str(info.get("guid")), shape_text,
                      str(info.get("dtype_name")), spacing_text,
                      str(info.get("data_unit")), str(info.get("t_size"))]
            for col, value in enumerate(values):
                item = QTableWidgetItem(value)
                if col == 1:
                    item.setData(Qt.UserRole, info)
                self.table.setItem(row, col, item)
        self.status.setText("%d; Channel; please select a line and confirm the target window."
                            % len(self.channels))
        if self.channels:
            self.table.selectRow(0)
        self._update_bbox()

    def _selected_info(self) -> Optional[Dict]:
        row = self.table.currentRow()
        if row < 0:
            return None
        item = self.table.item(row, 1)
        return item.data(Qt.UserRole) if item is not None else None

    def _on_select(self):
        info = self._selected_info()
        if not info:
            self.detail.setText("")
            return
        self.detail.setText(
            "GUID: %s\nshape XYZ=%s / ZYX=%s；dtype=%s (enum %s)，%s B/sample；"
            "t_size = %s ； spacing = %s m； origin = %s m； unit = %s ;visible= %s ;interim= %s \n"
            "Evidence for spacing: %s; Evidence for origin: %s; direction: %s"
            % (info.get("guid"), info.get("shape_xyz"), info.get("shape_zyx"),
               info.get("dtype_name"), info.get("data_type_enum"),
               info.get("bytes_per_sample"), info.get("t_size"),
               info.get("spacing_xyz_m"), info.get("origin_xyz_m"),
               info.get("data_unit"), info.get("visible"), info.get("temporary"),
               info.get("spacing_evidence"), info.get("origin_evidence"),
               info.get("direction_evidence")))
        t_size = int(info.get("t_size") or 1)
        self.time_spin.blockSignals(True)
        self.time_spin.setMaximum(max(0, t_size - 1))
        self.time_spin.setEnabled(t_size > 1)
        if self.time_spin.value() >= t_size:
            self.time_spin.setValue(0)
        self.time_spin.blockSignals(False)
        self._update_bbox()

    def load_selected_roi(self):
        try:
            self.roi_info = self._client_or_raise().request(
                "export_selected_roi", {"max_roi_voxels": 64_000_000})["result"]
            if self.roi_info.get("mask_rle") or self.roi_info.get("mask_rle_3d"):
                self.mode.setCurrentText("Dragonfly Selected ROI (CUSTOM_ROI)")
            else:
                self.mode.setCurrentText("Dragonfly Select ROI around box")
            self.status.setText(
                "ROI %s: bbox = %s, body %s (only surrounding boxes if custom mask cannot be compressed)"
                % (self.roi_info.get("title"), self.roi_info.get("bbox_zyx_half_open"),
                   self.roi_info.get("voxel_count")))
        except Exception as exc:  # noqa: BLE001
            self.roi_info = None
            self.status.setText("Failed to read selected ROI: %s: %s"
                                % (type(exc).__name__, exc))
        self._update_bbox()

    def _update_bbox(self):
        info = self._selected_info()
        self._bbox = None
        if info:
            shape = info.get("shape_zyx") or [0, 0, 0]
            mode = self.mode.currentText()
            if mode == "Centre Cube":
                from ..core.dragonfly_import import center_bbox
                self._bbox = center_bbox(shape, self.size_spin.value())
            elif mode == "Whole Channel":
                from ..core.dragonfly_import import full_bbox
                self._bbox = full_bbox(shape)
            elif self.roi_info:
                self._bbox = self.roi_info.get("bbox_zyx_half_open")
        name = NewProjectDialog.sanitize_name(self.name_edit.text())
        parent = self.parent_edit.text().strip()
        target = os.path.join(os.path.abspath(parent), name) if parent and name else ""
        exists = bool(target) and os.path.exists(target)
        voxels = 0
        if self._bbox:
            from ..core.dragonfly_import import bbox_voxels
            voxels = bbox_voxels(self._bbox)
        valid = bool(info) and bool(target) and not exists and voxels > 0
        reasons = []
        if info is None:
            reasons.append("No Channel selected")
        if not target:
            reasons.append("Item name/father directory is empty")
        if exists:
            reasons.append("Target directory already exists")
        if info is not None:
            t_size = int(info.get("t_size") or 1)
            if t_size < 1:
                valid = False
                reasons.append("Invalid Channel t_size (%s)" % info.get("t_size"))
            if self.time_spin.value() < 0 or self.time_spin.value() >= t_size:
                valid = False
                reasons.append("Time point t= %d exceeding 0.0.%d" % (self.time_spin.value(), t_size - 1))
            if info.get("dtype_name") not in ("uint8", "uint16", "uint32", "float32"):
                valid = False
                reasons.append("Unsupported dtype: %s" % info.get("dtype_name"))
            if voxels <= 0:
                reasons.append("Import range is empty")
        if "CUSTOM_ROI" in self.mode.currentText() and not self.roi_info:
            valid = False
            reasons.append("CUSTOM_ROI Needs to read Dragonfly Select ROI")
        if info is None or not target:
            self.target_label.setText("Please select Channel and fill in the project name/father directory")
            self.preflight.setText("Pre-check: Waiting for Channel with the destination directory.")
            self.preflight.setStyleSheet("color: #c0392b;")
        else:
            itemsize = {"uint8": 1, "uint16": 2, "uint32": 4,
                        "float32": 4}.get(str(info.get("dtype_name")), 1)
            projected = voxels * itemsize
            access = ("Link (no complete RAW)" if self.access_mode.currentIndex() == 1
                      else "Fluid Writing Local RAW")
            chunk_value = int(self.chunk_combo.currentData() or 0)
            chunk_text = ("AUTO" if chunk_value == 0
                          else "%d M" % (chunk_value // 1_000_000))
            chunks = ((voxels + chunk_value - 1) // chunk_value
                      if chunk_value else "Based on the memory budget")
            from ..core.resources import disk_free_bytes
            free = disk_free_bytes(parent) if os.path.isdir(parent) else 0
            need = projected if self.access_mode.currentIndex() == 0 else 0
            disk_ok = (not need) or free == 0 or free >= int(need * 1.10)
            if not disk_ok:
                valid = False
                reasons.append("Target disk space is inadequate")
            self.target_label.setText(
                "%s %s ；t= %d / %s ;scope %s Body (approximately) %.3f GiB Source data; %s ；"
                "single %s;projected %s"
                % (target, " ⁇  Exists" if exists else "", self.time_spin.value(),
                   info.get("t_size"), format(voxels, ","),
                   projected / 2**30, access, chunk_text, chunks))
            self.target_label.setStyleSheet("color: #c0392b;" if not valid else "color: #1e8449;")
            self.preflight.setText(
                "Pre-screen: %s  ⁇  dtype = %s  ⁇ t %d / %s  ⁇  %s  ⁇  is expected to write to %.3f GiB  ⁇"
                "Available disk %.3fGiB%s"
                % ("It’s through." if valid else "Failed:" + "；".join(reasons),
                   info.get("dtype_name"), self.time_spin.value(), info.get("t_size"),
                   chunk_text, need / 2**30, free / 2**30,
                   "" if disk_ok else "(Low space is inadequate)"))
            self.preflight.setStyleSheet(
                "color: #1e8449;" if valid else "color: #c0392b;")
        self.buttons.button(QDialogButtonBox.Ok).setEnabled(valid)

    def build(self):
        info = self._selected_info()
        if info is None:
            raise ValueError("Please select a Dragonfly Channel")
        t_size = int(info.get("t_size") or 1)
        if t_size < 1:
            raise ValueError("Channel t_size Invalid: %s" % info.get("t_size"))
        time_index = int(self.time_spin.value())
        if not (0 <= time_index < t_size):
            raise ValueError("Time point t= %d exceeding 0.0.%d" % (time_index, t_size - 1))
        if info.get("dtype_name") not in ("uint8", "uint16", "uint32", "float32"):
            raise ValueError("Unsupported dtype: %s" % info.get("dtype_name"))
        name = NewProjectDialog.sanitize_name(self.name_edit.text())
        parent = os.path.abspath(self.parent_edit.text().strip())
        if not name or not os.path.isdir(parent):
            raise ValueError("Invalid project name or parent directory")
        target = os.path.join(parent, name)
        if os.path.exists(target):
            raise ValueError("Destination directory already exists: %s" % target)
        if self._bbox is None:
            raise ValueError("Import range not determined")
        from ..core.dragonfly_import import bbox_voxels, validate_bbox
        validate_bbox(self._bbox, info.get("shape_zyx") or [0, 0, 0])
        voxels = bbox_voxels(self._bbox)
        access_mode = ("LINKED_CHANNEL" if self.access_mode.currentIndex() == 1
                       else "STREAMED_IMPORT")
        if "CUSTOM_ROI" in self.mode.currentText() and not self.roi_info:
            raise ValueError("CUSTOM_ROI mode requires first reading Dragonfly selected ROI")
        chunk_voxels = int(self.chunk_combo.currentData() or 0)
        return {"channel": info, "bbox": self._bbox, "roi": self.roi_info,
                "name": name, "parent": parent, "target": target,
                "voxels": voxels, "access_mode": access_mode,
                "range_mode": self.mode.currentText(),
                "custom_roi": "CUSTOM_ROI" in self.mode.currentText(),
                "time_index": time_index, "t_size": t_size,
                "chunk_voxels": chunk_voxels}


class ASEDialog(QDialog):
    """Small configuration dialog for the 3D-ASE training/prediction actions."""

    def __init__(self, mode: str = "train", parent=None):
        super().__init__(parent)
        self.mode = mode
        self.setWindowTitle("3D-ASE training settings" if mode == "train" else "3D-ASE projection settings")
        self.resize(560, 320)
        form = QFormLayout()
        self.backend = QComboBox()
        self.backend.addItems(["auto", "cpu", "gpu"])
        self.sigmas = QLineEdit("1,2,4")
        self.sigmas.setToolTip("Body scale; not a physical scale. Use CLI/API to configure sigma_m if you want a physical scale.")
        self.trees = QSpinBox()
        self.trees.setRange(10, 2000)
        self.trees.setValue(100)
        self.workers = QSpinBox()
        self.workers.setRange(1, 64)
        self.workers.setValue(1)
        self.workers.setToolTip("CPU parallel worker; GPU backend stationary single device flow.")
        self.chunk = QLineEdit("")
        self.chunk.setPlaceholderText("Leave = Auto by memory budget; fill NZ, NY, NX")
        self.hessian = QCheckBox("Include Hessian feature (largely cost of GPU in visible storage)")
        form.addRow("Calculating Backend", self.backend)
        form.addRow("Multiscale (physical)", self.sigmas)
        form.addRow("Number of random forest trees", self.trees)
        form.addRow("CPU worker Number", self.workers)
        form.addRow("Block Size", self.chunk)
        form.addRow("", self.hessian)
        note = QLabel(
            "The 3D-ASE category is an algorithm candidate and is not a mineral-specific designation; uncertainty is shown in the RF entropy."
            "The training/predictment will only be used for the models subdirectories and ase_runs subdirectories and will not create new projects per round.")
        note.setWordWrap(True)
        buttons = QDialogButtonBox(QDialogButtonBox.Ok | QDialogButtonBox.Cancel)
        buttons.accepted.connect(self.accept)
        buttons.rejected.connect(self.reject)
        layout = QVBoxLayout(self)
        layout.addLayout(form)
        layout.addWidget(note)
        layout.addWidget(buttons)

    def build(self):
        from ..ase.features import FeatureConfig
        from ..ase.pipeline import ASEConfig
        try:
            sigmas = tuple(float(v.strip()) for v in self.sigmas.text().split(",")
                           if v.strip())
        except ValueError as exc:
            raise ValueError("It has to be a comma-separated positive number.") from exc
        chunk = None
        if self.chunk.text().strip():
            try:
                chunk = tuple(int(v.strip()) for v in self.chunk.text().split(","))
            except ValueError as exc:
                raise ValueError("The fraction size must be NZ, NY, NX") from exc
            if len(chunk) != 3:
                raise ValueError("It has to be three sizes.")
        return ASEConfig(feature=FeatureConfig(sigma_voxels=sigmas,
                                               include_hessian=self.hessian.isChecked()),
                         n_estimators=int(self.trees.value()),
                         backend=self.backend.currentText(), chunk_zyx=chunk,
                         workers=int(self.workers.value()))


class FlowRegionDialog(QDialog):
    """Create one flow-assignment region with an advanced selector."""

    def __init__(self, model: RockModel, roi_names: List[tuple], parent=None):
        super().__init__(parent)
        self.setWindowTitle("New Flow-Authorized Area")
        self.resize(620, 640)
        self.model = model
        self._roi_names = roi_names
        layout = QVBoxLayout(self)

        sel_box = QGroupBox("Select Object (at least one)")
        sel_layout = QVBoxLayout(sel_box)
        self.roi_list = QListWidget()
        self.roi_list.setSelectionMode(QListWidget.MultiSelection)
        self.roi_list.setMaximumHeight(90)
        for rid, name in roi_names:
            item = QListWidgetItem("%s  (%s)" % (name, rid))
            item.setData(Qt.UserRole, rid)
            self.roi_list.addItem(item)
        self.phase_list = QListWidget()
        self.phase_list.setSelectionMode(QListWidget.MultiSelection)
        self.phase_list.setMaximumHeight(90)
        for phase in model.sorted_phases():
            item = QListWidgetItem("%s  [%d,%d)" % (phase.candidate_name,
                                                    int(phase.gray_min), int(phase.gray_max)))
            item.setData(Qt.UserRole, phase.phase_id)
            self.phase_list.addItem(item)
        self.use_gray = QCheckBox("By Greyscale")
        gray_row = QWidget()
        gray_lay = QHBoxLayout(gray_row)
        gray_lay.setContentsMargins(0, 0, 0, 0)
        self.gray_min = QDoubleSpinBox(); self.gray_min.setRange(0, 65535); self.gray_min.setDecimals(0)
        self.gray_max = QDoubleSpinBox(); self.gray_max.setRange(0, 65535); self.gray_max.setDecimals(0)
        self.gray_max.setValue(65535)
        gray_lay.addWidget(self.gray_min); gray_lay.addWidget(self.gray_max)
        self.use_porosity = QCheckBox("Press current pore range")
        por_row = QWidget()
        por_lay = QHBoxLayout(por_row)
        por_lay.setContentsMargins(0, 0, 0, 0)
        self.por_min = QDoubleSpinBox(); self.por_min.setRange(0, 1); self.por_min.setDecimals(4)
        self.por_max = QDoubleSpinBox(); self.por_max.setRange(0, 1); self.por_max.setDecimals(4)
        self.por_max.setValue(1.0)
        por_lay.addWidget(self.por_min); por_lay.addWidget(self.por_max)
        self.use_conn = QCheckBox("By connectivity (maximum connectivity domain)")
        self.use_throat = QCheckBox("EDT range by local aperture diameter")
        thr_row = QWidget()
        thr_lay = QHBoxLayout(thr_row)
        thr_lay.setContentsMargins(0, 0, 0, 0)
        self.throat_min_um = QDoubleSpinBox(); self.throat_min_um.setRange(0, 1e6); self.throat_min_um.setDecimals(3)
        self.throat_max_um = QDoubleSpinBox(); self.throat_max_um.setRange(0, 1e6); self.throat_max_um.setDecimals(3)
        self.throat_max_um.setValue(1e6)
        thr_lay.addWidget(self.throat_min_um); thr_lay.addWidget(self.throat_max_um)
        self.spatial_mask_edit = QLineEdit()
        mask_row = QWidget()
        mask_lay = QHBoxLayout(mask_row)
        mask_lay.setContentsMargins(0, 0, 0, 0)
        browse = QPushButton("Browse...")
        browse.clicked.connect(self._browse_mask)
        mask_lay.addWidget(self.spatial_mask_edit); mask_lay.addWidget(browse)

        sel_layout.addWidget(QLabel("ROI (multi-optional)")); sel_layout.addWidget(self.roi_list)
        sel_layout.addWidget(QLabel("Iwa (multi-optional)")); sel_layout.addWidget(self.phase_list)
        sel_layout.addWidget(self.use_gray); sel_layout.addWidget(gray_row)
        sel_layout.addWidget(self.use_porosity); sel_layout.addWidget(por_row)
        sel_layout.addWidget(self.use_conn)
        sel_layout.addWidget(self.use_throat); sel_layout.addWidget(thr_row)
        sel_layout.addWidget(QLabel("Space mask (. npy, optional)")); sel_layout.addWidget(mask_row)
        layout.addWidget(sel_box)

        model_box = QGroupBox("Mobile Models and Properties")
        mform = QFormLayout(model_box)
        self.model_combo = QComboBox()
        self.model_combo.addItems(list(FLOW_MODELS))
        self.model_combo.setCurrentText("UNCERTAIN")
        self.phi_spin = QDoubleSpinBox(); self.phi_spin.setRange(0, 1); self.phi_spin.setDecimals(4)
        self.phi_spin.setValue(0.0)
        self.kxx = QDoubleSpinBox(); self.kyy = QDoubleSpinBox(); self.kzz = QDoubleSpinBox()
        for w in (self.kxx, self.kyy, self.kzz):
            w.setRange(0, 1e-8); w.setDecimals(20); w.setSingleStep(1e-16)
            w.setValue(0.0)
        self.k_evidence = QComboBox(); self.k_evidence.addItems(list(K_EVIDENCE))
        self.k_evidence.setCurrentText("assumed")
        self.k_min = QDoubleSpinBox(); self.k_min.setRange(0, 1e-8); self.k_min.setDecimals(20)
        self.k_max = QDoubleSpinBox(); self.k_max.setRange(0, 1e-8); self.k_max.setDecimals(20)
        self.confidence = QComboBox(); self.confidence.addItems(list(CONFIDENCE_LEVELS))
        self.scenario = QLineEdit()
        self.notes = QLineEdit()
        mform.addRow("flow model", self.model_combo)
        mform.addRow("Valid porosity phi", self.phi_spin)
        mform.addRow("Kxx (m²)", self.kxx)
        mform.addRow("Kyy (m²)", self.kyy)
        mform.addRow("Kzz (m²)", self.kzz)
        mform.addRow("K Level of evidence", self.k_evidence)
        mform.addRow("K Lower limit (m2)", self.k_min)
        mform.addRow("K Upper limit (m2)", self.k_max)
        mform.addRow("Confidence", self.confidence)
        mform.addRow("Scenario scenario", self.scenario)
        mform.addRow("Remarks", self.notes)
        layout.addWidget(model_box)

        hint = QLabel("RESOLVED_VOID is geometrical solvency and manual K is not allowed; IMPERMEABLE_SOLID is impermeable;"
                      "HIGH_K_POROUS / LOW_K_POROUS must give phi and K; the unlabeled K is automatically assumed.")
        hint.setWordWrap(True)
        layout.addWidget(hint)

        buttons = QDialogButtonBox(QDialogButtonBox.Ok | QDialogButtonBox.Cancel)
        buttons.accepted.connect(self._on_ok)
        buttons.rejected.connect(self.reject)
        layout.addWidget(buttons)

    def _browse_mask(self) -> None:
        path, _ = QFileDialog.getOpenFileName(self, "Select mask", "", "NumPy (*.npy)")
        if path:
            self.spatial_mask_edit.setText(path)

    def _on_ok(self) -> None:
        try:
            self.region = self.build_region()
        except Exception as exc:  # noqa: BLE001 - surfaced to the user
            QMessageBox.warning(self, "Validation failed", str(exc))
            return
        self.accept()

    def build_region(self) -> FlowRegion:
        selector: Dict = {}
        roi_ids = [item.data(Qt.UserRole) for item in self.roi_list.selectedItems()]
        if roi_ids:
            selector["roi_ids"] = roi_ids
        phase_ids = [int(item.data(Qt.UserRole)) for item in self.phase_list.selectedItems()]
        if phase_ids:
            selector["rock_phase_ids"] = phase_ids
        if self.use_gray.isChecked():
            selector["gray_range"] = [self.gray_min.value(), self.gray_max.value()]
        if self.use_porosity.isChecked():
            selector["porosity_range"] = {"min": self.por_min.value(), "max": self.por_max.value()}
        if self.use_conn.isChecked():
            selector["connectivity"] = {"largest_only": True}
        if self.use_throat.isChecked():
            selector["throat_range"] = {"min_m": self.throat_min_um.value() * 1e-6,
                                        "max_m": self.throat_max_um.value() * 1e-6}
        if self.spatial_mask_edit.text().strip():
            selector["spatial_mask"] = self.spatial_mask_edit.text().strip()
        flow_model = self.model_combo.currentText()
        permeability = None
        if flow_model in ("HIGH_K_POROUS", "LOW_K_POROUS"):
            tensor = [[self.kxx.value(), 0.0, 0.0],
                      [0.0, self.kyy.value(), 0.0],
                      [0.0, 0.0, self.kzz.value()]]
            if any(v <= 0 for v in (self.kxx.value(), self.kyy.value(), self.kzz.value())):
                raise ValueError("Multi-pore media model requires Kxx/Kyy/Kzz all > 0 (m2)")
            permeability = Permeability(
                tensor_m2=tensor, evidence=self.k_evidence.currentText(),
                range_min_m2=self.k_min.value() or None,
                range_max_m2=self.k_max.value() or None)
        phi = self.phi_spin.value()
        return FlowRegion(
            region_id="",
            name="%s Area" % flow_model,
            selector=selector,
            flow_model=flow_model,
            effective_porosity=phi if flow_model in ("HIGH_K_POROUS", "LOW_K_POROUS") else
            (0.0 if flow_model == "IMPERMEABLE_SOLID" else (1.0 if flow_model == "RESOLVED_VOID" else None)),
            permeability=permeability,
            confidence=self.confidence.currentText(),
            scenario=self.scenario.text().strip() or
            ("unassigned_default" if flow_model == "UNCERTAIN" else None),
            notes=self.notes.text().strip())


class FlowAssignmentDialog(QDialog):
    def __init__(self, assignment: FlowAssignment, model: RockModel,
                 roi_names: List[tuple], parent=None):
        super().__init__(parent)
        self.setWindowTitle("Mobility attribute (advanced)")
        self.resize(880, 560)
        self.assignment = assignment
        self.model = model
        self.roi_names = roi_names
        layout = QVBoxLayout(self)
        self.table = QTableWidget(0, 7)
        self.table.setHorizontalHeaderLabels(["region_id", "flow_model", "selector",
                                              "phi", "Kxx/Kyy/Kzz (m²)", "evidence", "confidence"])
        self.table.horizontalHeader().setSectionResizeMode(QHeaderView.Stretch)
        layout.addWidget(self.table)
        row = QHBoxLayout()
        add_btn = QPushButton("New Area...")
        add_btn.clicked.connect(self._add)
        del_btn = QPushButton("Delete Selection")
        del_btn.clicked.connect(self._delete)
        row.addWidget(add_btn)
        row.addWidget(del_btn)
        row.addStretch(1)
        layout.addLayout(row)
        self.summary = QLabel("")
        self.summary.setWordWrap(True)
        layout.addWidget(self.summary)
        buttons = QDialogButtonBox(QDialogButtonBox.Ok | QDialogButtonBox.Cancel)
        buttons.accepted.connect(self._on_ok)
        buttons.rejected.connect(self.reject)
        layout.addWidget(buttons)
        self.refresh()

    def refresh(self) -> None:
        rows = self.assignment.regions
        self.table.setRowCount(len(rows))
        for i, region in enumerate(rows):
            values = [region.region_id, region.flow_model, json.dumps(region.selector, ensure_ascii=False),
                      "" if region.effective_porosity is None else "%.4f" % region.effective_porosity,
                      ("geometry-solved" if region.flow_model == "RESOLVED_VOID" else
                       ("0" if region.flow_model == "IMPERMEABLE_SOLID" else
                        ("" if region.permeability is None else
                         "%.3g / %.3g / %.3g" % (region.permeability.tensor_m2[0][0],
                                                 region.permeability.tensor_m2[1][1],
                                                 region.permeability.tensor_m2[2][2])))),
                      region.permeability.evidence if region.permeability else "-",
                      region.confidence]
            for j, value in enumerate(values):
                item = QTableWidgetItem(str(value))
                item.setFlags(item.flags() & ~Qt.ItemIsEditable)
                self.table.setItem(i, j, item)
        self.summary.setText("%d areas; unspecified body matter UNCERTAIN, classified in silence." % len(rows))

    def _add(self) -> None:
        dialog = FlowRegionDialog(self.model, self.roi_names, self)
        if dialog.exec() == QDialog.Accepted:
            try:
                region = dialog.build_region()
                self.assignment.add_region(region)
            except Exception as exc:  # noqa: BLE001
                QMessageBox.warning(self, "Could not add area", str(exc))
                return
            self.refresh()

    def _delete(self) -> None:
        row = self.table.currentRow()
        if row < 0 or row >= len(self.assignment.regions):
            return
        region = self.assignment.regions[row]
        self.assignment.remove_region(region.region_id)
        self.refresh()

    def _on_ok(self) -> None:
        try:
            self.assignment.validate()
        except Exception as exc:  # noqa: BLE001
            QMessageBox.warning(self, "Validation failed", str(exc))
            return
        self.accept()


class Preview3DDialog(QDialog):
    def __init__(self, labels: np.ndarray, colors: Dict[int, QColor],
                 title: str = "3D Partition Preview", parent=None):
        super().__init__(parent)
        self.setWindowTitle(title)
        self.resize(760, 640)
        self.widget = Preview3DWidget(self)
        self.widget.set_labels(labels, colors)
        layout = QVBoxLayout(self)
        layout.addWidget(self.widget)
        az = QSlider(Qt.Horizontal); az.setRange(0, 360); az.setValue(35)
        el = QSlider(Qt.Horizontal); el.setRange(-85, 85); el.setValue(25)
        st = QSlider(Qt.Horizontal); st.setRange(1, 16); st.setValue(2)
        form = QFormLayout()
        form.addRow("azimuth", az)
        form.addRow("♪ Over the angles ♪", el)
        form.addRow("Sampling Step", st)
        layout.addLayout(form)

        def update():
            self.widget.set_view(az.value(), el.value(), st.value())

        az.valueChanged.connect(update)
        el.valueChanged.connect(update)
        st.valueChanged.connect(update)
        buttons = QDialogButtonBox(QDialogButtonBox.Close)
        buttons.rejected.connect(self.reject)
        buttons.accepted.connect(self.accept)
        layout.addWidget(buttons)


class StructureExportDialog(QDialog):
    """Choose explicit ROI scope and whether to keep the uncompressed directory."""

    def __init__(self, roi_items, parent=None):
        super().__init__(parent)
        self.setWindowTitle("Export Structure Package")
        self.resize(620, 440)
        layout = QVBoxLayout(self)
        form = QFormLayout()
        self.mode_combo = QComboBox()
        self.mode_combo.addItem("Single ROI", "single")
        self.mode_combo.addItem("Multiple sumsets of ROI", "union")
        self.mode_combo.addItem("Export ROI separately", "separate")
        form.addRow("Export range", self.mode_combo)
        self.keep_directory = QCheckBox("Keep uncompressed structure directory")
        self.keep_directory.setToolTip(
            "Default to deliver only ZIP + the same name SHA256; save additional structure directories after ticking for local science scripts.")
        form.addRow("", self.keep_directory)
        self.include_geometry = QCheckBox("Attach geometry. vti (slower, default close)")
        self.include_geometry.setToolTip(
            "B Read RAW arrays are sufficient; visualization or OpenLB Generate binary when compatible VTI 。")
        form.addRow("", self.include_geometry)
        layout.addLayout(form)
        layout.addWidget(QLabel("Select ROI (not dependent on display/hidden status on interface):"))
        self.roi_list = QListWidget()
        for roi_id, label in roi_items:
            item = QListWidgetItem(label)
            item.setData(Qt.UserRole, roi_id)
            item.setFlags(item.flags() | Qt.ItemIsUserCheckable)
            item.setCheckState(Qt.Unchecked)
            self.roi_list.addItem(item)
        layout.addWidget(self.roi_list, 1)
        self.info = QLabel("")
        self.info.setWordWrap(True)
        layout.addWidget(self.info)
        self.buttons = QDialogButtonBox(QDialogButtonBox.Ok | QDialogButtonBox.Cancel)
        self.buttons.button(QDialogButtonBox.Ok).setText("Start Export")
        self.buttons.button(QDialogButtonBox.Cancel).setText("Cancel")
        self.buttons.accepted.connect(self._accept_if_valid)
        self.buttons.rejected.connect(self.reject)
        layout.addWidget(self.buttons)
        self.mode_combo.currentIndexChanged.connect(
            lambda _i: self.info.setText(self._mode_note()))
        if self.roi_list.count():
            self.roi_list.item(0).setCheckState(Qt.Checked)
        self.info.setText(self._mode_note())

    def _mode_note(self) -> str:
        if self.mode() == "single":
            return "Single ROI: Only the selected ROI is exported."
        if self.mode() == "union":
            return "Multiple combinations of ROI: Selected ROI is exported as a structure package."
        return "Export separately: Each ROI selected generates its own structural package/ ZIP."

    def mode(self) -> str:
        return str(self.mode_combo.currentData())

    def selected_roi_ids(self) -> List[str]:
        return [str(item.data(Qt.UserRole)) for item in
                (self.roi_list.item(i) for i in range(self.roi_list.count()))
                if item.checkState() == Qt.Checked]

    def keep_uncompressed(self) -> bool:
        return self.keep_directory.isChecked()

    def include_geometry_vti(self) -> bool:
        return self.include_geometry.isChecked()

    def _accept_if_valid(self) -> None:
        selected = self.selected_roi_ids()
        if not selected:
            QMessageBox.warning(self, "Export range", "Please select at least one ROI.")
            return
        if self.mode() == "single" and len(selected) != 1:
            QMessageBox.warning(self, "Export range", "Single ROI mode can only select one ROI.")
            return
        self.accept()


class HydraulicClearDialog(QDialog):
    """Choose an explicit hydraulic-clear scope; never guesses a selection."""

    def __init__(self, project_label: str, roi_label: str, roi_voxels: int,
                 selection_available: bool,
                 stats_cb: Callable[[str, Optional[int]], Dict], parent=None):
        super().__init__(parent)
        self.setWindowTitle("Clear Hydraulic Assignment")
        self.resize(560, 300)
        self._stats_cb = stats_cb
        self._roi_voxels = max(0, int(roi_voxels))
        layout = QVBoxLayout(self)
        form = QFormLayout()
        form.addRow("Item", QLabel(project_label))
        form.addRow("Analyse ROI", QLabel(roi_label))
        self.scope_combo = QComboBox()
        if selection_available:
            self.scope_combo.addItem("Current Selection to Apply", "selection")
        self.scope_combo.addItem("The currently specified hydro domain in ROI", "domain")
        self.scope_combo.addItem("Current ROI total hydro-enrichment value", "roi")
        form.addRow("Clear Range", self.scope_combo)
        self.domain_combo = QComboBox()
        for domain_id in range(1, 6):
            self.domain_combo.addItem("%d  %s" % (domain_id, HYDRAULIC_DOMAINS[domain_id]),
                                      domain_id)
        form.addRow("Hydrometric Area", self.domain_combo)
        layout.addLayout(form)
        if not selection_available:
            note = QLabel("Currently there are no constituencies to apply; the current constituency is not available and the program will not automatically be extended to the entire ROI.")
            note.setWordWrap(True)
            layout.addWidget(note)
        self.info = QLabel("")
        self.info.setWordWrap(True)
        layout.addWidget(self.info)
        self.buttons = QDialogButtonBox(QDialogButtonBox.Ok | QDialogButtonBox.Cancel)
        self.buttons.button(QDialogButtonBox.Ok).setText("Clear...")
        self.buttons.button(QDialogButtonBox.Cancel).setText("Cancel")
        self.buttons.accepted.connect(self.accept)
        self.buttons.rejected.connect(self.reject)
        layout.addWidget(self.buttons)
        self.scope_combo.currentIndexChanged.connect(self._refresh)
        self.domain_combo.currentIndexChanged.connect(self._refresh)
        self._refresh()

    def scope(self) -> str:
        return str(self.scope_combo.currentData())

    def domain_id(self) -> Optional[int]:
        if self.scope() != "domain":
            return None
        value = self.domain_combo.currentData()
        return int(value) if value is not None else None

    def _refresh(self) -> None:
        self.domain_combo.setEnabled(self.scope() == "domain")
        try:
            stats = self._stats_cb(self.scope(), self.domain_id())
        except Exception as exc:  # noqa: BLE001
            self.info.setText("Unable to calculate clearance range: %s: %s" % (type(exc).__name__, exc))
            self.buttons.button(QDialogButtonBox.Ok).setEnabled(False)
            return
        target = int(stats.get("target_voxel_count", 0))
        assigned = int(stats.get("cleared_assigned_voxels", 0))
        unassigned = int(stats.get("cleared_unassigned_voxels", 0))
        domains = stats.get("affected_domain_counts") or {}
        domain_text = ", ".join("%s:%s" % (k, format(v, ","))
                                for k, v in sorted(domains.items())) or "None"
        roi_fraction = (assigned / self._roi_voxels * 100.0
                        if self._roi_voxels else 0.0)
        self.info.setText(
            "Target physical condition: %s \n There are hydro-enrichment values: %s (Percentage) ROI %.3f %% ） \n"
            "Unlicensed body material: %s \n Affected Field: %s \n \n"
            "After clearance, these organisms return to 0 = UNASSIGNED, provenance = unentitled value;"
            "Do not change the original greyscale, ROI, rock phase label or training labels."
            % (format(target, ","), format(assigned, ","), roi_fraction,
               format(unassigned, ","), domain_text))
        self.buttons.button(QDialogButtonBox.Ok).setEnabled(target > 0)
