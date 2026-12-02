"""v1.2.1 annotation brush: sparse strokes, 2D/3D, plane mapping, undo/redo."""
import json
import os

import pytest

from frreact_workbench.ase.annotations import (AnnotationRegion, AnnotationStore,
                                             AnnotationStroke)

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")


def test_stroke_store_roundtrip_and_undo_redo(tmp_path):
    path = str(tmp_path / "annotations.jsonl")
    store = AnnotationStore(path, (12, 20, 16))
    s = AnnotationStroke(stroke_id="s1", label="Pore candidate", class_id=1,
                         plane="XY", slice_index=4,
                         voxels=[[1, 2, 3], [2, 2, 3]],
                         brush_radius=1, brush_diameter=3, brush_depth=1,
                         color="#5dade2")
    store.add_stroke(s)
    assert store.active_voxel_count() == 2
    assert store.counts() == {"Pore candidate": 2}
    assert store.undo_stroke() is not None
    assert store.active_voxel_count() == 0
    assert store.redo_stroke() is not None
    assert store.active_voxel_count() == 2
    # One JSONL record for the stroke plus undo/redo markers, not per voxel.
    with open(path, encoding="utf-8") as handle:
        records = [json.loads(line) for line in handle if line.strip()]
    assert [r.get("record_type") for r in records] == ["stroke", "undo", "redo"]
    assert records[0]["voxels"] == [[1, 2, 3], [2, 2, 3]]


def test_erase_stroke_removes_previously_painted_voxels(tmp_path):
    store = AnnotationStore(str(tmp_path / "annotations.jsonl"), (12, 20, 16))
    store.add_stroke(AnnotationStroke(stroke_id="p", label="Pore candidate",
                                      plane="XY", slice_index=0,
                                      voxels=[[1, 1, 1], [2, 1, 1]]))
    store.add_stroke(AnnotationStroke(stroke_id="e", label="erase",
                                      plane="XY", slice_index=0,
                                      voxels=[[1, 1, 1]], erase=True))
    assert store.active_voxel_count() == 1
    assert store.counts() == {"Pore candidate": 1}


def test_selected_mask_region_roundtrip_and_weight(tmp_path):
    path = str(tmp_path / "annotations.jsonl")
    store = AnnotationStore(path, (12, 20, 16))
    region = AnnotationRegion(
        region_id="r1", label="Attenuation A", plane="XY",
        bbox_zyx=[1, 3, 2, 4, 3, 6],
        runs=[[0, 0, 0, 2], [1, 1, 1, 1]],
        class_id=1, provenance="rf_predicted", training_weight=0.4,
        source="smart_selection")
    store.add_region(region)
    coords, labels, weights = store.training_arrays()
    assert coords.tolist() == [[1, 2, 3], [1, 2, 4], [2, 3, 4]]
    assert labels.tolist() == ["Attenuation A"] * 3
    assert pytest.approx(weights.tolist()) == [0.4, 0.4, 0.4]
    reopened = AnnotationStore(path, (12, 20, 16))
    assert len(reopened.regions) == 1
    assert reopened.regions[0].source == "smart_selection"
    assert float(reopened.regions[0].training_weight) == 0.4


def test_erase_removes_manual_label_even_with_weak_eraser(tmp_path):
    store = AnnotationStore(str(tmp_path / "annotations.jsonl"), (12, 20, 16))
    store.add_stroke(AnnotationStroke(
        stroke_id="manual", label="Pore candidate", plane="XY", slice_index=0,
        voxels=[[1, 1, 1]], provenance="manual_confirmed"))
    store.add_stroke(AnnotationStroke(
        stroke_id="erase", label="erase", plane="XY", slice_index=0,
        voxels=[[1, 1, 1]], erase=True,
        provenance="threshold_pseudolabel"))
    assert store.active_voxel_count() == 0


def test_materialized_can_exclude_bulk_regions_for_slice_display(tmp_path):
    store = AnnotationStore(str(tmp_path / "annotations.jsonl"), (12, 20, 16))
    store.add_region(AnnotationRegion(
        region_id="bulk", label="Attenuation B", plane="XY",
        bbox_zyx=[0, 12, 0, 20, 0, 16],
        runs=[[z, y, 0, 16] for z in range(12) for y in range(20)],
        provenance="manual_confirmed"))
    store.add_stroke(AnnotationStroke(
        stroke_id="s", label="Pore candidate", plane="XY", slice_index=0,
        voxels=[[1, 1, 1]], provenance="manual_confirmed"))
    assert len(store.materialized()) == 12 * 20 * 16
    sparse = store.materialized(include_regions=False)
    assert len(sparse) == 1
    assert sparse[(1, 1, 1)]["label"] == "Pore candidate"


def test_persisted_older_stroke_can_be_erased_after_reload(tmp_path):
    path = str(tmp_path / "annotations.jsonl")
    first = AnnotationStore(path, (12, 20, 16))
    first.add_stroke(AnnotationStroke(
        stroke_id="old", label="Pore candidate", plane="XY", slice_index=0,
        voxels=[[1, 1, 1], [2, 2, 2]], provenance="manual_confirmed"))
    reloaded = AnnotationStore(path, (12, 20, 16))
    reloaded.add_stroke(AnnotationStroke(
        stroke_id="erase", label="erase", plane="XY", slice_index=0,
        voxels=[[1, 1, 1], [2, 2, 2]], erase=True))
    final = AnnotationStore(path, (12, 20, 16))
    assert final.active_voxel_count() == 0


def test_erase_after_region_removes_region_voxel(tmp_path):
    store = AnnotationStore(str(tmp_path / "annotations.jsonl"), (12, 20, 16))
    store.add_region(AnnotationRegion(
        region_id="region", label="Attenuation A", plane="XY",
        bbox_zyx=[1, 2, 1, 2, 1, 3], runs=[[0, 0, 0, 2]],
        provenance="manual_confirmed"))
    store.add_stroke(AnnotationStroke(
        stroke_id="erase", label="erase", plane="XY", slice_index=1,
        voxels=[[1, 1, 1]], erase=True))
    assert store.active_voxel_count() == 1
    assert (1, 1, 1) not in store.materialized()


def test_weak_label_weight_and_manual_precedence(tmp_path):
    path = str(tmp_path / "annotations.jsonl")
    store = AnnotationStore(path, (12, 20, 16))
    store.add_stroke(AnnotationStroke(
        stroke_id="weak", label="Attenuation A", plane="XY", slice_index=0,
        voxels=[[1, 1, 1]], provenance="threshold_pseudolabel",
        training_weight=0.25))
    coords, labels, weights = store.training_arrays()
    assert coords.tolist() == [[1, 1, 1]]
    assert float(weights[0]) == 0.25
    # Manual confirmation overrides a weak label at the same voxel.
    store.add_stroke(AnnotationStroke(
        stroke_id="manual", label="Attenuation B", plane="XY", slice_index=0,
        voxels=[[1, 1, 1]], provenance="manual_confirmed",
        training_weight=1.0))
    coords, labels, weights = store.training_arrays()
    assert labels.tolist() == ["Attenuation B"]
    assert float(weights[0]) == 1.0
    # A later weak label cannot overwrite the manual voxel.
    store.add_stroke(AnnotationStroke(
        stroke_id="weak2", label="Attenuation C", plane="XY", slice_index=0,
        voxels=[[1, 1, 1]], provenance="rf_predicted",
        training_weight=0.5))
    coords, labels, weights = store.training_arrays()
    assert labels.tolist() == ["Attenuation B"]


@pytest.fixture()
def window(app, demo_project, monkeypatch):
    from frreact_workbench.gui import main_window as mw
    monkeypatch.setattr(mw.QMessageBox, "warning", staticmethod(lambda *a, **k: None))
    monkeypatch.setattr(mw.QMessageBox, "information", staticmethod(lambda *a, **k: None))
    monkeypatch.setattr(mw.QMessageBox, "critical", staticmethod(lambda *a, **k: None))
    win = mw.WorkbenchWindow(demo_project)
    win.resize(1200, 800)
    win.show()
    app.processEvents()
    yield win
    win.close()
    app.processEvents()


def test_brush_2d_does_not_expand_normal_axis(window, app, demo_project):
    window.roi_plane_combo.setCurrentText("XY")
    window.axis_up.setChecked(False)
    window.sliders["z"].setValue(4)
    window.brush_spin.setValue(3)
    window.brush_depth_spin.setValue(5)
    window.brush_mode_combo.setCurrentText("2D Current Slice")
    window.set_tool("annotation")
    window.on_annotation_painted("z", {"x": 5, "y": 6, "erase": False,
                                       "view_axis": "z", "slice_index": 4})
    window.finish_annotation_stroke("z", {})
    store = demo_project.annotation_store()
    assert len(store.strokes) == 1
    stroke = store.strokes[0]
    assert stroke.plane == "XY"
    assert stroke.slice_index == 4
    assert stroke.brush_mode == "2D"
    assert all(v[2] == 4 for v in stroke.voxels)
    assert len(stroke.voxels) == 5  # radius-1 circle, one slice


def test_left_erase_toggle_removes_existing_stroke(window, app, demo_project):
    window.roi_plane_combo.setCurrentText("XY")
    window.axis_up.setChecked(False)
    window.sliders["z"].setValue(4)
    window.brush_spin.setValue(3)
    window.brush_mode_combo.setCurrentText("2D Current Slice")
    window.set_tool("annotation")
    payload = {"x": 5, "y": 6, "erase": False, "view_axis": "z", "slice_index": 4}
    window.on_annotation_painted("z", payload)
    window.finish_annotation_stroke("z", {})
    store = demo_project.annotation_store()
    assert store.active_voxel_count() > 0
    window.annotation_erase_toggle.setChecked(True)
    window.on_annotation_painted("z", dict(payload))
    window.finish_annotation_stroke("z", {})
    store = demo_project.annotation_store()
    assert store.strokes[-1].erase is True
    assert store.active_voxel_count() == 0


def test_brush_3d_depth_and_yz_mapping(window, app, demo_project):
    window.roi_plane_combo.setCurrentText("YZ")
    window.axis_up.setChecked(False)
    window.sliders["x"].setValue(7)
    window.brush_spin.setValue(3)
    window.brush_depth_spin.setValue(5)
    window.brush_mode_combo.setCurrentText("3D volume")
    window.brush_spin.setValue(1)
    window.set_tool("annotation")
    # YZ view: column=Y, row=Z, fixed X=7.
    window.on_annotation_painted("x", {"x": 4, "y": 3, "erase": False,
                                       "view_axis": "x", "slice_index": 7})
    window.finish_annotation_stroke("x", {})
    stroke = demo_project.annotation_store().strokes[-1]
    assert stroke.plane == "YZ"
    # 3D mode extends along the plane normal X; Y/Z position is untouched.
    assert {v[0] for v in stroke.voxels} == {5, 6, 7, 8, 9}
    assert {v[1] for v in stroke.voxels} == {4}
    assert {v[2] for v in stroke.voxels} == {3}
    assert len(stroke.voxels) == 5
