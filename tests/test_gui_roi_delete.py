"""GUI ROI deletion entry points use the same cascade service."""
import numpy as np

from frreact_workbench.core.dataset import Volume
from frreact_workbench.core.flow import default_regions
from frreact_workbench.core.hydraulic import flatten_bbox_zyx
from frreact_workbench.core.labels import RockModel, RockPhase
from frreact_workbench.core.pipeline import compute_structure_region
from frreact_workbench.core.roi import ROI


def _prepare(project):
    project.model = RockModel(phases=[
        RockPhase(phase_id=1, candidate_name="A", gray_min=0, gray_max=30000,
                  algorithm="manual"),
        RockPhase(phase_id=2, candidate_name="B", gray_min=30000, gray_max=65536,
                  algorithm="manual"),
    ])
    project.model.validate()
    project.flow = default_regions(project.model, source="manual")
    project.rois.rois[0].roi_id = "r1"
    project.rois.add(ROI(roi_id="r2", name="ROI_B", shape_kind="rectangle",
                         params={"x0": 5, "y0": 5, "x1": 15, "y1": 17},
                         z_start=3, z_end=12))
    region = compute_structure_region(Volume(project.dataset_manifest),
                                      project.rois, project.model)
    bbox = flatten_bbox_zyx(region["bbox_zyx_half_open"])
    mask = np.asarray(region["roi_union"]["r1"], dtype=bool)
    project.hydraulic_map().set_mask(
        mask, bbox, 2, provenance="manual_confirmed",
        evidence_type="test", evidence_source="gui_test", spatial_scale="voxel",
        source_roi_ids=["r1"], selection_kind="test")
    project.save()
    return bbox


def test_gui_delete_selected_batch_clears_hydraulic_and_cache(app, demo_project):
    import frreact_workbench.gui.main_window as mw
    bbox = _prepare(demo_project)
    window = mw.WorkbenchWindow(demo_project)
    window.refresh_roi_list()
    assert len(window.roi_list.selectedItems()) == 0
    window._hydraulic_region_cache = {"stale": True}
    window.hyd_selection = {"stale": True}
    window.last_handoff = {"stale": True}
    result = window._delete_rois(["r1"], confirm=False)
    assert result["deleted_roi_ids"] == ["r1"]
    assert [r.roi_id for r in window.project.rois] == ["r2"]
    # The cache may be repopulated by the post-delete refresh, but its signature
    # must contain only surviving ROIs.
    signature = window._hydraulic_region_cache_entry[0]
    assert "r1" not in repr(signature)
    assert "r2" in repr(signature)
    assert window.hyd_selection is None
    assert window.last_handoff is None
    assert window.project.rois.undo() is False
    assert [r.roi_id for r in window.project.rois] == ["r2"]
    labels = window.project.hydraulic_map().labels_for_bbox(bbox)
    assert not np.any(labels == 5)
    window.close()


def test_gui_confirmed_selected_entry_deletes_selected_roi(app, demo_project,
                                                           monkeypatch):
    import frreact_workbench.gui.main_window as mw
    _prepare(demo_project)
    window = mw.WorkbenchWindow(demo_project)
    window.refresh_roi_list()
    window.roi_list.item(0).setSelected(True)
    window.roi_list.setCurrentItem(window.roi_list.item(0))
    monkeypatch.setattr(mw.QMessageBox, "question",
                        lambda *args, **kwargs: mw.QMessageBox.Yes)
    window.delete_selected_rois()
    assert [r.roi_id for r in window.project.rois] == ["r2"]
    window.close()
