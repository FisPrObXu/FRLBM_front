import json
import os

import numpy as np
import pytest

from ctpro_workbench.core import export as exporter
from ctpro_workbench.core.histogram import Histogram
from ctpro_workbench.core.pipeline import (build_model_from_histogram, compute_region,
                                            export_project, roi_histogram)
from ctpro_workbench.core.flow import default_regions


def prepare(demo_project, synthetic_volume):
    from ctpro_workbench.core.dataset import Volume
    volume = Volume(synthetic_volume["manifest"])
    hist = roi_histogram(volume, demo_project.rois, bins=256)
    model, rec = build_model_from_histogram(hist, classes=3)
    model.set_flow(model.sorted_phases()[0].phase_id, 10)
    demo_project.model = model
    demo_project.flow = default_regions(model)
    demo_project.save()
    return volume, hist, model


def test_export_package_and_verify(tmp_path, demo_project, synthetic_volume):
    volume, hist, model = prepare(demo_project, synthetic_volume)
    out = tmp_path / "export"
    summary = export_project(demo_project, str(out))
    assert summary["verification"]["all_ok"], summary["verification"]["errors"]
    for name in ("geometry.vti", "pore_u8.raw", "rock_phase_labels.raw",
                 "flow_model_labels.raw", "porosity_map.raw", "permeability_map.raw",
                 "segmentation.json", "flow_assignment.json", "uncertainty.json",
                 "roi.json", "metadata.json", "mesh_manifest.json", "checksums.sha256"):
        assert (out / name).is_file(), name
    assert (out / "openlb" / "geometry.vti").is_file()
    assert (out / "connectivity_report.json").is_file()
    assert (out / "verification.json").is_file()
    assert 'format="binary"' in (out / "geometry.vti").read_text(encoding="ascii")


def test_vti_matches_raw_and_arrays(tmp_path, demo_project, synthetic_volume):
    volume, hist, model = prepare(demo_project, synthetic_volume)
    out = tmp_path / "export"
    export_project(demo_project, str(out))
    geom = exporter.read_vti_arrays(str(out / "geometry.vti"))
    assert set(geom) == {"ctpro_pore", "rock_phase_label", "flow_model_label",
                         "porosity", "kxx", "kyy", "kzz", "pore_evidence"}
    raw_pore = np.fromfile(out / "pore_u8.raw", dtype=np.uint8).reshape(geom["ctpro_pore"].shape)
    assert np.array_equal(geom["ctpro_pore"].astype(np.uint8), raw_pore)
    openlb = exporter.read_vti_arrays(str(out / "openlb" / "geometry.vti"))
    assert list(openlb) == ["ctpro_pore"]
    assert np.array_equal(openlb["ctpro_pore"].astype(np.uint8), raw_pore)


def test_checksums_and_manifest_are_consistent(tmp_path, demo_project, synthetic_volume):
    volume, hist, model = prepare(demo_project, synthetic_volume)
    out = tmp_path / "export"
    export_project(demo_project, str(out))
    man = json.loads((out / "mesh_manifest.json").read_text(encoding="utf-8"))
    assert man["schema_version"] == "1.1"
    assert man["openlb_import_status"] == "not_tested_on_A"
    for rec in man["files"]:
        assert not rec["path"].startswith("/")
        assert ".." not in rec["path"].split("/")
        assert (out / rec["path"]).is_file()
    lines = (out / "checksums.sha256").read_text(encoding="ascii").strip().splitlines()
    assert len(lines) == len(man["files"])
    for line, rec in zip(lines, man["files"]):
        digest, path = line.split("  ", 1)
        assert digest == rec["sha256"]
        assert path == rec["path"]


def test_labels_raw_match_vti(tmp_path, demo_project, synthetic_volume):
    volume, hist, model = prepare(demo_project, synthetic_volume)
    out = tmp_path / "export"
    export_project(demo_project, str(out))
    geom = exporter.read_vti_arrays(str(out / "geometry.vti"))
    shape = geom["ctpro_pore"].shape
    rock = np.fromfile(out / "rock_phase_labels.raw", dtype=np.uint8).reshape(shape)
    flow = np.fromfile(out / "flow_model_labels.raw", dtype=np.uint8).reshape(shape)
    assert np.array_equal(rock, geom["rock_phase_label"])
    assert np.array_equal(flow, geom["flow_model_label"])
    assert set(np.unique(flow).tolist()) <= {0, 10, 20, 30, 40, 50}


def test_metadata_records_scale_and_evidence(tmp_path, demo_project, synthetic_volume):
    volume, hist, model = prepare(demo_project, synthetic_volume)
    out = tmp_path / "export"
    export_project(demo_project, str(out))
    meta = json.loads((out / "metadata.json").read_text(encoding="utf-8"))
    assert meta["spacing_evidence"] == "assumed"
    assert meta["resampled"] is False
    assert len(meta["node_span_m_xyz"]) == 3
    assert all(a < b for a, b in zip(meta["node_span_m_xyz"], meta["voxel_support_size_m_xyz"]))
    assert meta["array_layout"]["axis_order"] == "ZYX"


def test_export_refuses_existing_directory(tmp_path, demo_project, synthetic_volume):
    volume, hist, model = prepare(demo_project, synthetic_volume)
    out = tmp_path / "export"
    export_project(demo_project, str(out))
    with pytest.raises(exporter.ExportError):
        export_project(demo_project, str(out))


def test_compute_region_reports_bbox(demo_project, synthetic_volume):
    volume, hist, model = prepare(demo_project, synthetic_volume)
    region = compute_region(volume, demo_project.rois, model, demo_project.flow)
    z0, z1, y0, y1, x0, x1 = demo_project.rois.bbox_volume()
    assert region["bbox_zyx_half_open"] == [[z0, z1], [y0, y1], [x0, x1]]
    assert region["shape_zyx"] == [z1 - z0, y1 - y0, x1 - x0]
