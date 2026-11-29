"""Identity fields in new exports, GUI export+package button, legacy supplement."""
import json
import os
import sys

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import pytest
from PySide6.QtWidgets import QApplication, QFileDialog

from ctpro_workbench.core.dataset import Volume
from ctpro_workbench.core.flow import default_regions
from ctpro_workbench.core.pipeline import build_model_from_histogram, roi_histogram
from ctpro_workbench.core.structure_export import export_structure_package

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "scripts"))

import write_identity_supplement as ident  # noqa: E402

EXAMPLE = os.path.join(ROOT, "examples", "27C18R_pilot_128_v112")


@pytest.fixture(scope="module")
def app():
    application = QApplication.instance() or QApplication([])
    yield application


def _prepare(project, synthetic_volume):
    volume = Volume(synthetic_volume["manifest"])
    hist = roi_histogram(volume, project.rois, bins=64)
    model, _ = build_model_from_histogram(hist, classes=3)
    project.model = model
    project.flow = default_regions(model, source="manual")
    project.save()
    return hist


def test_new_export_carries_identity(tmp_path, demo_project, synthetic_volume):
    _prepare(demo_project, synthetic_volume)
    out = tmp_path / "structure_export"
    export_structure_package(str(out), demo_project)
    meta = json.load(open(out / "metadata.json", encoding="utf-8"))
    manifest = json.load(open(out / "manifest.json", encoding="utf-8"))
    identity = meta["identity"]
    assert identity["sample_id"] == "synthetic"
    assert identity["sample_id_source"] == "dataset_id_fallback"
    assert identity["dataset_id"] == "synthetic"
    assert identity["dataset_id_is_generic_default"] is False
    assert identity["project_id"] == demo_project.project_id
    assert identity["roi_ids"] == [r.roi_id for r in demo_project.rois.rois]
    assert identity["roi_id"] == demo_project.rois.rois[0].roi_id
    assert identity["source_index"]["bbox_zyx_half_open"] == [[1, 10], [3, 15], [2, 12]]
    assert identity["source_index"]["z_convention"].startswith("half_open")
    assert "Co-source" not in identity["sample_id_source"]
    assert manifest["identity"] == identity


def test_gui_export_reuses_unchanged_delivery(app, tmp_path, demo_project,
                                              synthetic_volume, monkeypatch):
    from ctpro_workbench.gui import main_window as mw
    from ctpro_workbench.core import delivery as delivery_core

    for name in ("information", "warning", "critical"):
        monkeypatch.setattr(mw.QMessageBox, name, staticmethod(lambda *a, **k: None))
    monkeypatch.setattr(mw, "HANDOFF_OUT_ROOT", str(tmp_path / "handoff"))
    _prepare(demo_project, synthetic_volume)
    window = mw.WorkbenchWindow(demo_project)
    window.show()
    app.processEvents()
    window.export_structure_and_package()
    app.processEvents()
    first = dict(window.last_handoff)
    window.export_structure_and_package()
    app.processEvents()
    second = dict(window.last_handoff)
    records = delivery_core.load_index(str(tmp_path / "handoff"))
    assert first["reused"] is False
    assert second["reused"] is True
    assert second["zip_path"] == first["zip_path"]
    assert second["zip_sha256"] == first["zip_sha256"]
    records = delivery_core.load_index(str(tmp_path / "handoff"))
    assert len(records) == 1
    assert delivery_core.validate_record(records[0])
    window.close()


def test_gui_export_and_package(app, tmp_path, demo_project, synthetic_volume, monkeypatch):
    from ctpro_workbench.gui import main_window as mw

    for name in ("information", "warning", "critical"):
        monkeypatch.setattr(mw.QMessageBox, name, staticmethod(lambda *a, **k: None))
    monkeypatch.setattr(mw, "HANDOFF_OUT_ROOT", str(tmp_path / "handoff"))
    monkeypatch.setattr(QFileDialog, "getExistingDirectory",
                        staticmethod(lambda *a, **k: str(tmp_path / "exports")))
    _prepare(demo_project, synthetic_volume)
    window = mw.WorkbenchWindow(demo_project)
    window.show()
    app.processEvents()
    window.export_structure_and_package()
    app.processEvents()
    handoff = window.last_handoff
    assert os.path.isfile(handoff["zip_path"])
    assert os.path.isfile(handoff["sidecar_path"])
    assert handoff["transfer_performed"] is False
    assert handoff["zip_bytes"] > 0 and len(handoff["zip_sha256"]) == 64
    summary = json.load(open(os.path.join(handoff["run_dir"], "handoff_summary.json"),
                             encoding="utf-8"))
    assert summary["transfer_performed"] is False
    assert summary["pore_status"] == "candidate_unvalidated"
    assert window.project.export_records[-1]["package_kind"] == "structure_data_package"
    window.close()


@pytest.mark.skipif(not os.path.isfile(os.path.join(EXAMPLE, "project.json")),
                    reason="Example item does not exist")
def test_legacy_supplement_links_frozen_package(tmp_path):
    doc = ident.build_supplement(EXAMPLE, os.path.join(EXAMPLE, "structure_export"))
    assert doc["identity"]["sample_id"] == "27C18R"
    assert doc["identity"]["sample_id_source"] == "inferred_from_raw_folder_name"
    assert doc["identity"]["dataset_id"] == "dataset"
    assert doc["identity"]["dataset_id_is_generic_default"] is True
    assert doc["identity"]["project_id"].startswith("proj_")
    assert len(doc["identity"]["roi_ids"]) == 1
    assert doc["identity"]["source_index"]["bbox_zyx_half_open"] == [[936, 1064],
                                                                     [1015, 1143],
                                                                     [428, 556]]
    assert len(doc["package"]["checksums_sha256"]) == 64
    assert doc["package"]["identity_embedded_in_package"] is None
    assert "same window in the original volume" in doc["association_note"]
    sys.argv = ["x", "--project", EXAMPLE, "--package",
                os.path.join(EXAMPLE, "structure_export"),
                "--out-dir", str(tmp_path)]
    assert ident.main(sys.argv[1:]) == 0
    out = json.load(open(tmp_path / "IDENTITY_SUPPLEMENT.json", encoding="utf-8"))
    assert out["package"]["checksums_sha256"] == doc["package"]["checksums_sha256"]
    assert (tmp_path / "IDENTITY_SUPPLEMENT.md").is_file()
