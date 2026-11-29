"""Content signatures and reusable delivery index."""
import json
import os
import zipfile

from ctpro_workbench.core import delivery as delivery_core


def _prepare(project, synthetic_volume):
    from ctpro_workbench.core.pipeline import build_model_from_histogram, roi_histogram
    from ctpro_workbench.core.flow import default_regions

    manifest = project.dataset_manifest
    volume = project.volume()
    if not project.rois.rois:
        from ctpro_workbench.core.roi import ROI
        project.rois.add(ROI(
            roi_id="", name="ROI_test", shape_kind="rectangle",
            params={"x0": 0, "y0": 0, "x1": 12, "y1": 15},
            z_start=0, z_end=12, plane="XY"))
    hist = roi_histogram(volume, project.rois, bins=64)
    project.model, _ = build_model_from_histogram(hist, classes=2, method="multi_otsu")
    project.flow = default_regions(project.model, source="manual")
    project.save()
    return project


def test_signature_ignores_roi_visibility_but_changes_with_options(demo_project,
                                                                   synthetic_volume):
    _prepare(demo_project, synthetic_volume)
    roi_id = demo_project.rois.rois[0].roi_id
    rois = delivery_core.make_roi_subset(demo_project, [roi_id])
    sig_a = delivery_core.content_signature(demo_project, rois,
                                            options={"keep_directory": False,
                                                     "mode": "single"})
    demo_project.rois.rois[0].visible = False
    sig_b = delivery_core.content_signature(
        demo_project, delivery_core.make_roi_subset(demo_project, [roi_id]),
        options={"keep_directory": False, "mode": "single"})
    assert sig_a["sha256"] == sig_b["sha256"]
    # Derived GUI recounts and creation timestamps are not scientific edits.
    demo_project.model.created_at = "2000-01-01T00:00:00+00:00"
    for phase in demo_project.model.phases:
        phase.voxel_count += 123
        phase.volume_fraction += 0.25
    sig_derived = delivery_core.content_signature(
        demo_project, rois, options={"keep_directory": True, "mode": "single"})
    assert sig_derived["sha256"] == sig_a["sha256"]
    # Export mode changes what the package delivers, so it changes the key.
    sig_c = delivery_core.content_signature(demo_project, rois,
                                            options={"mode": "union"})
    assert sig_c["sha256"] != sig_a["sha256"]


def test_delivery_index_detects_tampered_zip(tmp_path):
    zip_path = tmp_path / "delivery.zip"
    with zipfile.ZipFile(zip_path, "w") as zf:
        zf.writestr("manifest.json", json.dumps({"package_kind": "test"}))
        zf.writestr("checksums.sha256", "")
        zf.writestr("verification.json", json.dumps({"all_ok": True}))
    sidecar = str(zip_path) + ".sha256"
    sha = delivery_core._sha256_file(str(zip_path))
    with open(sidecar, "w", encoding="ascii") as handle:
        handle.write("%s  %s\n" % (sha, zip_path.name))
    root = tmp_path / "handoff"
    record = delivery_core.new_record(
        signature="sig", label="test", roi_ids=["roi"], options={},
        run_dir=str(tmp_path), zip_path=str(zip_path), sidecar_path=sidecar,
        zip_sha256=sha, zip_bytes=os.path.getsize(zip_path), package_dir=None)
    delivery_core.save_index(str(root), [record])
    assert delivery_core.find_reusable(str(root), "sig", {})["zip_path"] == str(zip_path)
    with open(zip_path, "ab") as handle:
        handle.write(b"tamper")
    assert delivery_core.find_reusable(str(root), "sig", {}) is None
