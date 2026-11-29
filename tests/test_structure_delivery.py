"""v1.1.2 acceptance fixes: project creation, persistent 3-D view, structure package,
backend honesty and the A/B delivery split."""
import json
import os
import sys
import zipfile

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import numpy as np
import pytest
from PySide6.QtWidgets import QApplication, QFileDialog

from ctpro_workbench.core import backend as backend_probe
from ctpro_workbench.core.flow import default_regions
from ctpro_workbench.core.labels import RockModel, RockPhase
from ctpro_workbench.core.pipeline import build_model_from_histogram, roi_histogram
from ctpro_workbench.core.project import Project, create_project
from ctpro_workbench.core.structure_export import (SCHEMA_VERSION,
                                                   export_structure_package)


@pytest.fixture(scope="module")
def app():
    application = QApplication.instance() or QApplication([])
    yield application


def prepare(demo_project, synthetic_volume, source="manual"):
    from ctpro_workbench.core.dataset import Volume
    volume = Volume(synthetic_volume["manifest"])
    hist = roi_histogram(volume, demo_project.rois, bins=256)
    model, _ = build_model_from_histogram(hist, classes=3)
    model.set_flow(model.sorted_phases()[0].phase_id, 10)
    demo_project.model = model
    demo_project.flow = default_regions(model, source=source)
    demo_project.save()
    return hist


# --------------------------------------------------------------- project creation
def test_new_project_dialog_creates_subfolder(app, tmp_path, synthetic_volume):
    from ctpro_workbench.gui.dialogs import NewProjectDialog
    dialog = NewProjectDialog()
    dialog.name_edit.setText("my_pilot")
    dialog.parent_edit.setText(str(tmp_path))
    dialog.raw_edit.setText(synthetic_volume["path"])
    dialog.shape_edit.setText("12 20 16")
    dialog.dtype_combo.setCurrentText("uint16")
    name, manifest, parent, target = dialog.build()
    assert name == "my_pilot"
    assert parent == str(tmp_path)
    assert target == os.path.join(str(tmp_path), "my_pilot")
    assert not os.path.exists(target), "build() should not precreate directories"

    project = create_project(target, name, manifest)
    project.save()
    assert os.path.isfile(os.path.join(target, "project.json"))
    assert os.path.isdir(os.path.join(target, "dataset"))
    # the same name now collides and must be refused
    with pytest.raises(ValueError):
        dialog.build()
    dialog.close()


def test_new_project_name_is_sanitised(app):
    from ctpro_workbench.gui.dialogs import NewProjectDialog
    assert NewProjectDialog.sanitize_name('a/b:c*?"') == "abc"
    assert NewProjectDialog.sanitize_name("  ..  ") == ""


def test_project_records_deliverables(demo_project):
    doc = json.loads(open(demo_project.project_file, encoding="utf-8").read())
    deliverables = doc["deliverables"]
    assert deliverables["primary"] == "structure_data_package"
    assert deliverables["flow_assignment_status"] == "migration_draft_not_required_for_A"
    assert deliverables["flow_assignment_owner"] == "machine_B"


# --------------------------------------------------------------- structure package
def test_structure_package_without_flow_parameters(tmp_path, demo_project, synthetic_volume):
    prepare(demo_project, synthetic_volume)
    out = tmp_path / "structure_export"
    summary = export_structure_package(str(out), demo_project,
                                       include_geometry=True)
    assert summary["package_kind"] == "structure_data_package"
    assert summary["verification"]["all_ok"], summary["verification"]["errors"]
    for rel in ("arrays/roi_gray.uint16.raw", "arrays/envelope.uint8.raw",
                "arrays/roi_mask.uint8.raw", "arrays/rock_phase_labels.uint8.raw",
                "arrays/pore_candidate.uint8.raw", "geometry.vti", "metadata.json",
                "segmentation.json", "evidence.json", "roi.json",
                "connectivity_report.json", "manifest.json", "checksums.sha256",
                "migration/flow_assignment.draft.json"):
        assert (out / rel).is_file(), rel
    assert 'format="binary"' in (out / "geometry.vti").read_text(encoding="ascii")
    for forbidden in ("porosity_map.raw", "permeability_map.raw", "flow_model_labels.raw"):
        assert not (out / "arrays" / forbidden).exists()

    meta = json.loads((out / "metadata.json").read_text(encoding="utf-8"))
    assert meta["schema_version"] == SCHEMA_VERSION
    assert meta["flow_parameters_included"] is False
    assert meta["requires_porosity_or_permeability"] is False
    assert meta["status"]["PORE_VALIDATED"] == "candidate_only"
    assert meta["array_contract"]["arrays/roi_gray.uint16.raw"]["dtype"] == "uint16"
    assert meta["array_contract"]["arrays/roi_gray.uint16.raw"]["endianness"] == "little"
    assert meta["physical_coordinates"]["spacing_evidence"] == "assumed"

    geom = meta["array_contract"]["geometry.vti"]["arrays"]
    assert geom["roi_gray"] == "UInt16"
    assert geom["pore_candidate"] == "UInt8"


def test_structure_package_default_omits_geometry_vti(tmp_path, demo_project,
                                                       synthetic_volume):
    prepare(demo_project, synthetic_volume)
    out = tmp_path / "structure_export_no_vti"
    summary = export_structure_package(str(out), demo_project)
    assert summary["verification"]["all_ok"], summary["verification"]["errors"]
    assert not (out / "geometry.vti").exists()
    meta = json.loads((out / "metadata.json").read_text(encoding="utf-8"))
    assert "geometry.vti" not in meta["array_contract"]
    manifest = json.loads((out / "manifest.json").read_text(encoding="utf-8"))
    assert all(rec["path"] != "geometry.vti" for rec in manifest["files"])


def test_handoff_reuses_verification_and_stores_raw(tmp_path, demo_project,
                                                    synthetic_volume, monkeypatch):
    prepare(demo_project, synthetic_volume)
    out = tmp_path / "structure_export_handoff"
    export_structure_package(str(out), demo_project)
    sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(
        os.path.abspath(__file__))), "scripts"))
    import handoff_structure_package as hs

    def _must_not_reverify(_package):
        raise AssertionError("handoff should not call verify_package again")

    monkeypatch.setattr(hs, "verify_package", _must_not_reverify)
    handoff_root = tmp_path / "handoff"
    summary = hs.build_handoff(str(out), str(handoff_root), "test",
                               approved_root=str(handoff_root))
    with zipfile.ZipFile(summary["zip_path"], "r") as zf:
        infos = {info.filename: info for info in zf.infolist()}
        raw_members = [i for n, i in infos.items() if n.endswith(".raw")]
        json_members = [i for n, i in infos.items() if n.endswith("metadata.json")]
        assert raw_members and all(i.compress_type == zipfile.ZIP_STORED
                                   for i in raw_members)
        assert json_members and all(i.compress_type == zipfile.ZIP_DEFLATED
                                    for i in json_members)
        assert not any(n.endswith("geometry.vti") for n in infos)
    with open(summary["field_manifest_json"], encoding="utf-8") as handle:
        field = json.load(handle)
    geometry = next(f for f in field["array_fields"] if f["path"] == "geometry.vti")
    assert geometry["required"] is False and geometry["present"] is False

    draft = json.loads((out / "migration" / "flow_assignment.draft.json")
                       .read_text(encoding="utf-8"))
    assert draft["status"] == "migration_draft_not_required_for_A"
    assert "draft" in draft


def test_structure_package_hashes_and_counts(tmp_path, demo_project, synthetic_volume):
    prepare(demo_project, synthetic_volume)
    out = tmp_path / "structure_export"
    summary = export_structure_package(str(out), demo_project)
    manifest = json.loads((out / "manifest.json").read_text(encoding="utf-8"))
    assert manifest["flow_assignment_status"] == "migration_draft_only"
    assert manifest["pore_status"] == "candidate_unvalidated"
    lines = (out / "checksums.sha256").read_text(encoding="ascii").strip().splitlines()
    assert len(lines) == len(manifest["files"])
    from ctpro_workbench.core.export import sha256_file
    for rec in manifest["files"]:
        assert sha256_file(str(out / rec["path"])) == rec["sha256"]
    assert summary["counts"]["pore_candidate_voxels"] > 0
    assert summary["counts"]["pore_candidate_voxels"] <= summary["counts"]["roi_voxels"]


def test_structure_export_rejects_missing_phases(tmp_path, demo_project):
    from ctpro_workbench.core.pipeline import PipelineError
    demo_project.model = RockModel(phases=[])
    demo_project.save()
    with pytest.raises(PipelineError):
        export_structure_package(str(tmp_path / "structure_export"), demo_project)


# --------------------------------------------------------------- backend honesty
def test_backend_status_is_honest(tmp_path, monkeypatch):
    from ctpro_workbench.core import dragonfly_bridge
    monkeypatch.setattr(dragonfly_bridge, "default_root",
                        lambda: str(tmp_path / "empty_bridge"))
    status = backend_probe.probe(timeout=60)
    doc = status.to_dict()
    assert doc["session_established"] is False, "You can’t claim to be connected without a handshake."
    assert doc["kind"] in ("dragonfly_connected", "dragonfly_running_no_bridge",
                           "api_import_ok_no_session", "api_import_failed",
                           "install_missing")
    if doc["kind"] == "dragonfly_connected":
        pytest.fail("This test should not have been on this plane. Dragonfly Got during session connected")
    assert "Connected" not in doc["label"] or "Not available" in doc["label"]
    assert ("No Session Created" in doc["label"] or "Running" in doc["label"]
            or "Offline" in doc["label"] or "Incomplete" in doc["label"])


# --------------------------------------------------------------- persistent 3-D view
def test_three_d_tab_is_always_present(app, demo_project, synthetic_volume, monkeypatch):
    from ctpro_workbench.gui import main_window as mw
    monkeypatch.setattr(mw.QMessageBox, "information", staticmethod(lambda *a, **k: None))
    prepare(demo_project, synthetic_volume)
    window = mw.WorkbenchWindow(demo_project)
    window.resize(1400, 900)
    window.show()
    app.processEvents()
    labels = [window.tabs.tabText(i) for i in range(window.tabs.count())]
    assert labels[:3] == ["XY View", "XZ View", "YZ View"]
    assert "3D Preview" in labels
    assert window.preview_tab_index == labels.index("3D Preview")
    window.show_3d_preview()
    app.processEvents()
    assert window.tabs.currentIndex() == window.preview_tab_index
    assert window.viewer3d is not None
    assert window.view3d_model is not None
    # ROI_A spans z[1,10) y[3,15) x[2,12) -> bbox shape (9, 12, 10)
    assert window.view3d_model.shape == (9, 12, 10)
    status = window.preview_status.text()
    assert "3D rendering not available" in status or "Physical scope" in status
    window.close()


def test_three_d_tab_without_project(app):
    from ctpro_workbench.gui import main_window as mw
    window = mw.WorkbenchWindow()
    window.show()
    app.processEvents()
    assert window.tabs.count() == 4
    assert "3D Preview" in [window.tabs.tabText(i) for i in range(4)]
    window.show_3d_preview()
    app.processEvents()
    assert "No project loaded" in window.preview_status.text()
    window.close()


def test_export_roi_subset_ignores_display_visibility(tmp_path, demo_project,
                                                      synthetic_volume):
    from ctpro_workbench.core import delivery as delivery_core

    prepare(demo_project, synthetic_volume)
    assert demo_project.rois.rois
    roi_id = demo_project.rois.rois[0].roi_id
    demo_project.rois.rois[0].visible = False
    subset = delivery_core.make_roi_subset(demo_project, [roi_id])
    assert len(subset.rois) == 1
    assert subset.rois[0].visible is True
    out = tmp_path / "subset_export"
    summary = export_structure_package(str(out), demo_project, rois=subset)
    assert summary["verification"]["all_ok"], summary["verification"]["errors"]
    roi_doc = json.loads((out / "roi.json").read_text(encoding="utf-8"))
    assert [r["roi_id"] for r in roi_doc["rois"]] == [roi_id]
    meta = json.loads((out / "metadata.json").read_text(encoding="utf-8"))
    assert meta["identity"]["roi_ids"] == [roi_id]
    rock = np.fromfile(out / "arrays" / "rock_phase_labels.uint8.raw",
                       dtype=np.uint8).reshape(meta["shape_zyx"])
    roi_mask = np.fromfile(out / "arrays" / "roi_mask.uint8.raw",
                           dtype=np.uint8).reshape(meta["shape_zyx"])
    assert int(np.count_nonzero(rock)) == int(roi_mask.sum())
    assert sum(int(v) for k, v in meta["counts"]["rock_label_counts"].items()
               if int(k) > 0) == int(roi_mask.sum())


def test_main_window_has_one_primary_export_and_advanced_legacy(app,
                                                               demo_project,
                                                               synthetic_volume):
    from ctpro_workbench.gui import main_window as mw

    prepare(demo_project, synthetic_volume)
    window = mw.WorkbenchWindow(demo_project)
    window.show()
    app.processEvents()
    try:
        assert hasattr(window, "btn_export_b")
        assert hasattr(window, "btn_view_recent")
        assert not hasattr(window, "btn_export_structure")
        assert not hasattr(window, "btn_export_package")
        buttons = [b.text() for b in window.findChildren(mw.QPushButton)]
        assert "Export Structure Package…" in buttons
        menus = [a.text() for a in window.menuBar().actions()]
        assert "Advanced" in menus
        advanced_action = next(a for a in window.menuBar().actions()
                               if a.text() == "Advanced")
        advanced = advanced_action.menu()
        assert advanced is not None
        legacy = [a.text() for a in advanced.actions()]
        assert "Legacy Formats" in legacy
    finally:
        window.close()
        app.processEvents()


# --------------------------------------------------------------- GUI structure export
def test_gui_structure_export(app, demo_project, synthetic_volume, tmp_path, monkeypatch):
    from ctpro_workbench.gui import main_window as mw
    for name in ("information", "warning", "critical"):
        monkeypatch.setattr(mw.QMessageBox, name, staticmethod(lambda *a, **k: None))
    prepare(demo_project, synthetic_volume)
    window = mw.WorkbenchWindow(demo_project)
    window.show()
    app.processEvents()
    monkeypatch.setattr(QFileDialog, "getExistingDirectory",
                        staticmethod(lambda *a, **k: str(tmp_path)))
    window.export_structure()
    app.processEvents()
    exports = [p for p in tmp_path.iterdir()
               if p.is_dir() and p.name.startswith("structure_export_")]
    assert exports, "The structure package directory should be generated"
    out = exports[0]
    assert (out / "manifest.json").is_file()
    verification = json.loads((out / "verification.json").read_text(encoding="utf-8"))
    assert verification["all_ok"], verification["errors"]
    record = window.project.export_records[-1]
    assert record["package_kind"] == "structure_data_package"
    assert record["verified"] is True
    window.close()
