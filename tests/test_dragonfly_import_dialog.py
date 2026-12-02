"""GUI preflight must not reject a 4D Channel solely because t_size > 1."""
from __future__ import annotations

import os

from PySide6.QtWidgets import QDialogButtonBox

from frreact_workbench.gui.dialogs import DragonflyImportDialog


class _FakeClient:
    def request(self, action, args=None, timeout=None):
        assert action == "list_channels"
        return {"result": {"items": [{
            "title": "FdkRecon-ushort-500x1800x2300",
            "guid": "guid-target", "class": "CxvChannel",
            "shape_xyz": {"x": 500, "y": 1800, "z": 2300},
            "shape_zyx": [2300, 1800, 500],
            "dtype_name": "uint16", "data_type_enum": 2,
            "bytes_per_sample": 2, "total_bytes": 8_280_000_000,
            "t_size": 2, "data_unit": "Density",
            "spacing_xyz_m": {"x": 9.31149e-6, "y": 9.31149e-6,
                              "z": 9.31149e-6},
            "origin_xyz_m": [-4.655745e-6, -4.655745e-6, -4.655745e-6],
            "spacing_evidence": "measured", "origin_evidence": "measured",
            "direction_evidence": "unknown_api_unavailable",
        }]}}


def test_t2_channel_enables_ok_and_records_timepoint(app, tmp_path, monkeypatch):
    dialog = DragonflyImportDialog()
    monkeypatch.setattr(dialog, "_client_or_raise", lambda: _FakeClient())
    dialog.parent_edit.setText(str(tmp_path))
    dialog.name_edit.setText("t2_gui_project")
    dialog.mode.setCurrentText("Whole Channel")
    dialog.refresh_channels()
    assert dialog.channels
    dialog.table.selectRow(0)
    dialog._on_select()
    assert dialog.time_spin.maximum() == 1
    dialog._update_bbox()
    assert dialog.buttons.button(QDialogButtonBox.Ok).isEnabled()
    spec = dialog.build()
    assert spec["t_size"] == 2
    assert spec["time_index"] == 0
    assert spec["channel"]["dtype_name"] == "uint16"
    assert spec["chunk_voxels"] == 16_000_000
    dialog.close()
