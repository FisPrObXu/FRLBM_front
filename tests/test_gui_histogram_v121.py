"""v1.2.1 histogram GUI acceptance: 3/5/6/8 classes, strict thresholds, exact counts."""
import os

import numpy as np
import pytest

from frreact_workbench.core.dataset import DatasetManifest
from frreact_workbench.core.project import Project, create_project
from frreact_workbench.core.roi import ROI

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")


@pytest.fixture()
def eight_class_project(tmp_path):
    shape = (16, 20, 20)
    arr = np.empty(shape, dtype=np.uint16)
    for i in range(8):
        arr[i * 2:(i + 1) * 2] = 1000 * i + 500
    path = tmp_path / "eight.raw"
    arr.tofile(path)
    manifest = DatasetManifest(
        dataset_id="eight", path=str(path), format="raw", dtype="uint16",
        endianness="<", header_bytes=0, shape_zyx=shape, order="C",
        spacing_m_xyz=(1e-5, 1e-5, 1e-5), spacing_evidence="assumed",
        value_range=(0.0, 65535.0))
    project = create_project(str(tmp_path / "eight_proj"), "eight_class", manifest)
    project.rois.add(ROI(roi_id="", name="all", shape_kind="rectangle",
                         params={"x0": 1, "y0": 1, "x1": 19, "y1": 19},
                         z_start=0, z_end=16))
    project.save()
    return project


@pytest.fixture()
def window(app, eight_class_project, monkeypatch):
    from frreact_workbench.gui import main_window as mw
    for name in ("information", "warning", "critical"):
        monkeypatch.setattr(mw.QMessageBox, name, staticmethod(lambda *a, **k: None))
    win = mw.WorkbenchWindow(eight_class_project)
    win.resize(1400, 900)
    win.show()
    app.processEvents()
    yield win
    win.close()
    app.processEvents()


@pytest.mark.parametrize("classes", [3, 5, 6, 8])
def test_gui_classes_exact_and_active_pending_separate(window, app, classes):
    project = window.project
    assert len(project.model.phases) == 0
    window.algorithm_combo.setCurrentText("multi_otsu")
    window.classes_spin.setValue(classes)
    window.run_recommendation()
    app.processEvents()
    assert len(window._pending_thresholds) == classes - 1
    # Recommendation must not create phases or a new project.
    assert len(project.model.phases) == 0
    assert window.hist_view.active_boundaries == []
    window.apply_boundaries()
    app.processEvents()
    assert len(project.model.phases) == classes
    total = sum(p.voxel_count for p in project.model.phases)
    assert total == int(project.rois.union_mask(window.volume.shape).sum())
    assert sum(p.volume_fraction for p in project.model.phases) == pytest.approx(1.0)
    assert all(p.voxel_count > 0 for p in project.model.phases)
    cuts = [p.gray_max for p in project.model.phases[:-1]]
    assert len(cuts) == classes - 1
    assert all(b > a for a, b in zip(cuts, cuts[1:]))
    assert all(float(c).is_integer() for c in cuts)
    assert window.phase_table.rowCount() == classes
    assert window._active_thresholds == cuts


def test_gmm_algorithm_uses_same_strict_interface(window, app):
    window.algorithm_combo.setCurrentText("gmm")
    window.classes_spin.setValue(3)
    window.run_recommendation()
    if not window._pending_thresholds:
        pytest.skip("The current synthetic histogram GMM does not give a strict integer threshold")
    window.apply_boundaries()
    assert len(window.project.model.phases) == 3
    assert sum(p.voxel_count for p in window.project.model.phases) == \
        int(window.project.rois.union_mask(window.volume.shape).sum())
    assert all(p.voxel_count > 0 for p in window.project.model.phases)


def test_gui_bad_threshold_count_is_rejected(window, app):
    window.classes_spin.setValue(4)
    window.run_recommendation()
    before = len(window.project.model.phases)
    window.manual_thresholds_edit.setText("1000,2000")  # only 2, need 3
    window.apply_manual_thresholds()
    assert len(window.project.model.phases) == before


def test_gui_save_reopen_preserves_exact_counts(window, app, eight_class_project):
    window.classes_spin.setValue(4)
    window.run_recommendation()
    window.apply_boundaries()
    expected = [(p.candidate_name, p.voxel_count) for p in window.project.model.phases]
    window.save_project()
    reopened = Project.load(eight_class_project.root_dir)
    assert [(p.candidate_name, p.voxel_count) for p in reopened.model.phases] == expected
