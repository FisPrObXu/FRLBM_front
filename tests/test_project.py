import json
import os

import numpy as np

from frreact_workbench.core.project import Project
from frreact_workbench.core.roi import ROI


def test_project_layout_and_roundtrip(demo_project, synthetic_volume):
    project = demo_project
    assert os.path.isfile(project.project_file)
    assert os.path.isfile(project.dataset_file)
    assert os.path.isdir(project.roi_dir)
    assert os.path.isfile(os.path.join(project.rock_model_dir, "segmentation.json"))
    assert os.path.isfile(os.path.join(project.rock_model_dir, "flow_assignment.json"))

    loaded = Project.load(project.root_dir)
    assert len(loaded.rois) == 1
    assert loaded.rois[0].name == "ROI_A"
    assert loaded.dataset_manifest.shape_zyx == synthetic_volume["shape"]
    assert loaded.dataset_manifest.spacing_evidence == "assumed"


def test_project_json_matches_schema_structure(demo_project, tmp_path):
    schema = json.loads((tmp_path.parent / "nothing.json").read_text()
                        if False else
                        open(os.path.join(os.path.dirname(os.path.dirname(__file__)),
                                          "frreact_workbench", "schemas",
                                          "project.schema.json"), encoding="utf-8").read())
    doc = json.loads(open(demo_project.project_file, encoding="utf-8").read())
    for key in schema["required"]:
        assert key in doc
    assert doc["schema_version"] == "1.1"
    for rel in doc["rois"]["files"]:
        assert (os.path.join(demo_project.root_dir, rel)).endswith(".json")


def test_roi_files_are_individual_and_reloadable(demo_project):
    project = demo_project
    project.rois.add(ROI(roi_id="", name="ROI_B", shape_kind="ellipse",
                         params={"cx": 6, "cy": 8, "rx": 3, "ry": 2}, z_start=2, z_end=6))
    project.save()
    files = sorted(f for f in os.listdir(project.roi_dir) if f.endswith(".json"))
    assert len(files) == 2
    loaded = Project.load(project.root_dir)
    assert {r.name for r in loaded.rois.rois} == {"ROI_A", "ROI_B"}
    assert all(r.z_end > r.z_start for r in loaded.rois.rois)


def test_saved_arrays_have_metadata(demo_project, synthetic_volume):
    from frreact_workbench.core.dataset import Volume
    from frreact_workbench.core.flow import default_regions
    from frreact_workbench.core.histogram import Histogram
    from frreact_workbench.core.pipeline import build_model_from_histogram, compute_region, roi_histogram

    volume = Volume(synthetic_volume["manifest"])
    hist = roi_histogram(volume, demo_project.rois, bins=128)
    model, _ = build_model_from_histogram(hist, classes=3)
    demo_project.model = model
    demo_project.flow = default_regions(model)
    region = compute_region(volume, demo_project.rois, model, demo_project.flow)
    paths = demo_project.save_rock_model_arrays({
        "rock_phase_labels": region["rock_labels"],
        "flow_model_labels": region["flow_labels"],
        "porosity_map": region["porosity"],
        "permeability_map": np.stack([region["kxx"], region["kyy"], region["kzz"]], axis=-1),
    })
    assert len(paths) == 4
    for path in paths:
        assert os.path.isfile(path)
        meta = json.loads(open(path.replace(".raw", ".meta.json"), encoding="utf-8").read())
        assert meta["axis_order"] == "ZYX"
        assert meta["order"] == "C"
    demo_project.save()
    loaded = Project.load(demo_project.root_dir)
    assert len(loaded.model.phases) == 3
    assert loaded.model.phase_to_flow


def test_export_records_persist(demo_project):
    demo_project.add_export_record({"out_dir": "x", "files": 10, "pore_voxels": 5,
                                    "verification": {"all_ok": True}})
    demo_project.save()
    loaded = Project.load(demo_project.root_dir)
    assert loaded.export_records and loaded.export_records[0]["verified"] is True


def test_load_rejects_missing_project(tmp_path):
    import pytest
    from frreact_workbench.core.project import ProjectError
    with pytest.raises(ProjectError):
        Project.load(str(tmp_path / "not_a_project"))

def test_legacy_imports_share_the_current_modules():
    from ctpro_workbench.core import frlbm_reader, project
    from ctpro_workbench.dragonfly import ctpro_dragonfly_bridge
    from frreact_workbench.core import frreact_reader, project as current_project
    from frreact_workbench.dragonfly import frreact_dragonfly_bridge

    assert project is current_project
    assert frlbm_reader is frreact_reader
    assert ctpro_dragonfly_bridge is frreact_dragonfly_bridge
    assert current_project.__spec__.name == "frreact_workbench.core.project"
