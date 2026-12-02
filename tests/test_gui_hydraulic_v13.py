"""v1.3 A-side GUI acceptance: class/component selection, correction and persistence."""
import json
import os

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import numpy as np
import pytest
from PySide6.QtGui import QColor
from PySide6.QtWidgets import QApplication

from frreact_workbench.core.dataset import Volume
from frreact_workbench.core.flow import default_regions
from frreact_workbench.core.hydraulic import flatten_bbox_zyx
from frreact_workbench.core.labels import RockModel, RockPhase
from frreact_workbench.core.pipeline import build_model_from_histogram, roi_histogram
from frreact_workbench.core.project import Project


@pytest.fixture(scope="module")
def app():
    application = QApplication.instance() or QApplication([])
    yield application


def _prepare(project, synthetic_volume):
    volume = Volume(synthetic_volume["manifest"])
    hist = roi_histogram(volume, project.rois, bins=256)
    model, _ = build_model_from_histogram(hist, classes=3)
    model.set_flow(model.sorted_phases()[0].phase_id, 10)
    project.model = model
    project.flow = default_regions(model, source="manual")
    project.save()
    return model


def test_hydraulic_tab_and_entire_class_flow(app, demo_project, synthetic_volume,
                                              tmp_path, monkeypatch):
    from frreact_workbench.gui import main_window as mw
    for name in ("information", "warning", "critical"):
        monkeypatch.setattr(mw.QMessageBox, name, staticmethod(lambda *a, **k: None))
    _prepare(demo_project, synthetic_volume)
    window = mw.WorkbenchWindow(demo_project)
    window.show()
    app.processEvents()
    try:
        labels = [window.right_tabs.tabText(i) for i in range(window.right_tabs.count())]
        assert "Hydraulic Domains" in labels
        assert window.hyd_phase_combo.count() == 3
        assert hasattr(window, "show_hydraulic")
        assert window.show_hydraulic.isChecked() is False
        assert not hasattr(window, "show_flow")
        assert not hasattr(window, "btn_phase_flow")
        texts = [b.text() for b in window.findChildren(mw.QPushButton)]
        assert not any("Set Mobile Model" in text or "Flow Value" in text for text in texts)
        assert "Hydraulic Domains" in [window.preview_mode_combo.itemText(i)
                             for i in range(window.preview_mode_combo.count())]
        assert "Mobile Tabs" not in [window.preview_mode_combo.itemText(i)
                              for i in range(window.preview_mode_combo.count())]
        assert hasattr(window, "btn_hyd_clear_mapping")
        assert hasattr(window, "btn_hyd_undo")
        assert hasattr(window, "btn_hyd_redo")
        assert "Undo" in window.btn_hyd_undo.text()
        assert "Redo" in window.btn_hyd_redo.text()
        window.select_entire_hydraulic_class()
        app.processEvents()
        assert window.hyd_selection is not None
        assert window.hyd_selection.sum() > 0
        assert window.show_hydraulic.isChecked() is True, "Automatically display supersample after new selection"
        assert "Selection" in window.hyd_selection_label.text()
        assert window.hyd_selection_bbox == list(flatten_bbox_zyx(
            window._hydraulic_region()["bbox_zyx_half_open"]))

        idx = window.hyd_domain_combo.findData(4)
        window.hyd_domain_combo.setCurrentIndex(idx)
        window.apply_hydraulic_selection()
        app.processEvents()
        assert os.path.isfile(demo_project.hydraulic_mapping_file)
        assert os.path.isfile(demo_project.hydraulic_codes_file)
        mapping = json.loads(open(demo_project.hydraulic_mapping_file,
                                  encoding="utf-8").read())
        assert mapping["assignments"]
        assert mapping["domains"]["4"]["evidence_type"] == "unknown"
        assert window.hyd_mapping_table.rowCount() == 6
        selection = window.hyd_selection
        z0 = int(window.hyd_selection_bbox[0])
        z_local = int(np.argmax(selection.reshape(selection.shape[0], -1).sum(axis=1)))
        window.sliders["z"].setValue(z0 + z_local)
        window.refresh_view("z")
        window.show_hydraulic.setChecked(False)
        app.processEvents()
        hidden_overlays = window.views["z"]._overlays
        hidden = len(hidden_overlays)
        hidden_colors = [color.name() for _mask, color, _alpha in hidden_overlays]
        assert QColor("#f7dc6f").name() not in hidden_colors
        window.show_hydraulic.setChecked(True)
        app.processEvents()
        assert window.show_hydraulic.isChecked() is True
        shown_overlays = window.views["z"]._overlays
        shown = len(shown_overlays)
        shown_colors = [color.name() for _mask, color, _alpha in shown_overlays]
        assert shown > hidden, "When the hydraulic structure is superimposed, the layer should be superimposed."
        assert QColor("#f7dc6f").name() in shown_colors
        window.show_hydraulic.setChecked(False)
        app.processEvents()
        hidden_again = len(window.views["z"]._overlays)
        assert hidden_again == hidden, "Disable hydraulic domain field superimpose and hide the hydro-area and constituency preview"
    finally:
        window.close()


def test_gui_clear_hydraulic_domain_and_undo(app, demo_project, synthetic_volume,
                                             monkeypatch):
    from frreact_workbench.gui import main_window as mw

    class FakeClearDialog:
        Accepted = 1

        def __init__(self, *args, **kwargs):
            pass

        def exec(self):
            return 1

        def scope(self):
            return "domain"

        def domain_id(self):
            return 4

    for name in ("information", "warning", "critical"):
        monkeypatch.setattr(mw.QMessageBox, name, staticmethod(lambda *a, **k: None))
    monkeypatch.setattr(mw.QMessageBox, "question",
                        staticmethod(lambda *a, **k: mw.QMessageBox.Yes))
    monkeypatch.setattr(mw, "HydraulicClearDialog", FakeClearDialog)
    _prepare(demo_project, synthetic_volume)
    window = mw.WorkbenchWindow(demo_project)
    window.show()
    app.processEvents()
    try:
        window.select_entire_hydraulic_class()
        app.processEvents()
        window.hyd_domain_combo.setCurrentIndex(
            window.hyd_domain_combo.findData(4))
        window.apply_hydraulic_selection()
        app.processEvents()
        hm = demo_project.hydraulic_map()
        before = hm.labels_for_bbox(
            flatten_bbox_zyx(window._hydraulic_region()["bbox_zyx_half_open"]))
        assert int(before.max()) >= 4
        window.open_hydraulic_clear_dialog()
        app.processEvents()
        after = hm.labels_for_bbox(
            flatten_bbox_zyx(window._hydraulic_region()["bbox_zyx_half_open"]))
        assert not np.any(after == 4)
        assert window.btn_hyd_undo.isEnabled()
        window.undo_hydraulic_clear()
        app.processEvents()
        restored = hm.labels_for_bbox(
            flatten_bbox_zyx(window._hydraulic_region()["bbox_zyx_half_open"]))
        assert np.any(restored == 4)
    finally:
        window.close()
        app.processEvents()


def test_click_component_local_correction_and_rf_sample(app, demo_project,
                                                         synthetic_volume, monkeypatch):
    from frreact_workbench.gui import main_window as mw
    warnings = []
    for name in ("information", "critical"):
        monkeypatch.setattr(mw.QMessageBox, name, staticmethod(lambda *a, **k: None))
    monkeypatch.setattr(mw.QMessageBox, "warning",
                        staticmethod(lambda *a, **k: warnings.append(a)))
    _prepare(demo_project, synthetic_volume)
    window = mw.WorkbenchWindow(demo_project)
    window.show()
    app.processEvents()
    try:
        region = window._hydraulic_region()
        phase_id = window.hyd_phase_combo.currentData()
        coords = np.argwhere(np.asarray(region["rock_labels"]) == int(phase_id))
        assert len(coords)
        lz, ly, lx = (int(v) for v in coords[0])
        bbox = flatten_bbox_zyx(region["bbox_zyx_half_open"])
        z_global = bbox[0] + lz
        x = bbox[4] + lx
        y = bbox[2] + ly
        display_y = (window.volume.shape[1] - 1 - y
                     if window.axis_up.isChecked() else y)
        window.sliders["z"].setValue(z_global)
        window.begin_hydraulic_component_pick()
        window.on_slice_clicked("z", {"x": x, "y": display_y})
        app.processEvents()
        assert window.hyd_selection is not None, warnings
        assert window.hyd_selection.sum() > 0
        before = int(window.hyd_selection.sum())
        # Erase one selected voxel through the local-correction path.
        window._hydraulic_edit_mode = "erase"
        window._apply_hydraulic_brush_voxels([(x, y, z_global)])
        after = int(window.hyd_selection.sum())
        assert after <= before

        window.hyd_training_weight.setValue(0.25)
        provenance_index = window.hyd_provenance_combo.findData(3)
        window.hyd_provenance_combo.setCurrentIndex(provenance_index)
        window.add_hydraulic_selection_to_rf()
        store = demo_project.annotation_store()
        assert store.regions
        record = store.regions[-1]
        assert record.provenance == "rf_predicted"
        assert record.training_weight == 0.25
        assert record.source == "hydraulic_selected_mask"

        # Save/reopen must preserve the project hydraulic map and annotation record.
        demo_project.save()
        reopened = Project.load(demo_project.root_dir)
        assert reopened.hydraulic is not None
        reopened_store = reopened.annotation_store()
        assert reopened_store.regions[-1].provenance == "rf_predicted"
    finally:
        window.close()


def test_file_management_actions_are_present(app, demo_project, synthetic_volume):
    from frreact_workbench.gui import main_window as mw
    _prepare(demo_project, synthetic_volume)
    window = mw.WorkbenchWindow(demo_project)
    try:
        texts = []
        for menu in window.menuBar().findChildren(type(window.menuBar().addMenu("x"))):
            for action in menu.actions():
                texts.append(action.text())
        for required in ("Open Project Folder", "Open Annotations",
                         "Open Rock Phase Labels", "Open Hydraulic Mapping", "View final structure package"):
            assert required in texts, required
        for method in ("open_project_folder", "open_annotations_file",
                       "open_rock_label_file", "open_hydraulic_mapping_file",
                       "open_final_structure_package"):
            assert hasattr(window, method)
    finally:
        window.close()
