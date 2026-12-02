import json
import os

import numpy as np
import pytest

from frreact_workbench.ase.annotations import Annotation, AnnotationStore, spatial_split
from frreact_workbench.ase.features import FeatureConfig, extract_features, feature_names
from frreact_workbench.ase.gpu import cupy_status
from frreact_workbench.ase.pipeline import (ASEConfig, active_learning_query,
                                           collect_training_samples, plan_ase,
                                           predict_volume, train_from_annotations)
from frreact_workbench.core.dataset import DatasetManifest, Volume
from frreact_workbench.core.roi import ROI, ROISet


def _volume(tmp_path):
    rng = np.random.default_rng(3)
    shape = (20, 28, 24)
    zz, yy, xx = np.indices(shape)
    base = np.where(zz < 7, 800, np.where(zz < 14, 2600, 4800)).astype(np.float32)
    # Add texture that is independent of the class so feature learning is not
    # a single-threshold lookup.
    base += rng.normal(0, 80, size=shape)
    arr = np.clip(base, 0, 65535).astype(np.uint16)
    path = tmp_path / "ase.raw"
    arr.tofile(path)
    manifest = DatasetManifest(
        dataset_id="ase", path=str(path), format="raw", dtype="uint16",
        endianness="<", header_bytes=0, shape_zyx=shape, order="C",
        spacing_m_xyz=(2.0e-5, 2.0e-5, 2.0e-5), spacing_evidence="measured")
    return arr, Volume(manifest)


def _annotations(tmp_path, arr):
    store = AnnotationStore(str(tmp_path / "annotations.jsonl"), arr.shape)
    for z in (2, 4, 9, 11, 16, 18):
        for y in (6, 15, 23):
            for x in (5, 13, 21):
                label = "low" if z < 7 else ("mid" if z < 14 else "high")
                store.add(Annotation(x=x, y=y, z=z, label=label, source="test"))
    return store


def test_features_have_names_and_cpu_gpu_consistency_if_available():
    arr = np.random.default_rng(0).normal(size=(20, 22, 21)).astype(np.float32)
    cfg = FeatureConfig(sigma_voxels=(1, 2), include_hessian=False)
    cpu, names, info = extract_features(arr, (1, 1, 1), cfg, backend="cpu")
    assert cpu.shape[0] == len(names) == 8
    assert info["backend"] == "cpu"
    gpu = cupy_status()
    if gpu.get("available"):
        g, gnames, ginfo = extract_features(arr, (1, 1, 1), cfg, backend="gpu")
        assert ginfo["backend"] == "cupy"
        assert np.max(np.abs(g - cpu)) < 1e-4


def test_physical_sigma_and_halo():
    cfg = FeatureConfig(sigma_m=(2e-5, 4e-5), sigma_voxels=(1,))
    scales = cfg.scales_voxels_zyx((2e-5, 2e-5, 2e-5))
    assert scales[0] == pytest.approx((1.0, 1.0, 1.0))
    assert scales[1] == pytest.approx((2.0, 2.0, 2.0))
    assert min(cfg.halo_zyx((2e-5, 2e-5, 2e-5))) >= 8


def test_train_predict_and_active_query(tmp_path):
    arr, volume = _volume(tmp_path)
    store = _annotations(tmp_path, arr)
    cfg = ASEConfig(
        feature=FeatureConfig(sigma_voxels=(1, 2), window_voxels=4),
        n_estimators=25, backend="cpu", seed=1,
        spatial_block_zyx=(8, 8, 8), chunk_zyx=(10, 14, 12),
        uncertainty_threshold=0.5)
    plan, info = plan_ase(volume, cfg, str(tmp_path))
    assert plan.count > 1
    samples = collect_training_samples(volume, *store.arrays(), cfg, plan=plan)
    assert samples["X"].shape[0] == store.arrays()[0].shape[0]
    result = train_from_annotations(volume, store, cfg)
    assert result["model"].feature_names == samples["feature_names"]
    assert "train" in result["metrics"]
    out = tmp_path / "pred"
    summary = predict_volume(volume, result["model"], cfg, str(out), resume=False)
    assert summary["manifest"]["class_map"]["0"] == "outside_analysis_mask"
    pred = np.fromfile(out / "ase_class.uint8.raw", dtype=np.uint8).reshape(arr.shape)
    assert pred.min() == 0 or pred.min() >= 1
    assert set(np.unique(pred)).issubset({0, 1, 2, 3})
    unc = np.fromfile(out / "ase_uncertainty.uint8.raw", dtype=np.uint8).reshape(arr.shape)
    assert unc.max() > 0
    q = active_learning_query(str(out), max_queries=5, min_distance_zyx=4)
    assert q["query_count"] <= 5
    assert all(item["label"] == "UNLABELLED_QUERY" for item in q["queries"])


def test_parallel_cpu_prediction_is_deterministic(tmp_path):
    arr, volume = _volume(tmp_path)
    store = _annotations(tmp_path, arr)
    cfg = ASEConfig(feature=FeatureConfig(sigma_voxels=(1,)), n_estimators=12,
                    backend="cpu", chunk_zyx=(10, 14, 12), workers=2)
    result = train_from_annotations(volume, store, cfg)
    a = tmp_path / "seq"
    b = tmp_path / "par"
    s1 = predict_volume(volume, result["model"], replace_cfg(cfg, workers=1), str(a),
                        resume=False)
    s2 = predict_volume(volume, result["model"], cfg, str(b), resume=False)
    assert s1["manifest"]["class_sha256"] == s2["manifest"]["class_sha256"]
    assert s1["manifest"]["uncertainty_sha256"] == s2["manifest"]["uncertainty_sha256"]


def replace_cfg(cfg, **kwargs):
    from dataclasses import replace
    return replace(cfg, **kwargs)


def test_model_library_publish_load_and_checkpoint_cleanup(tmp_path):
    from frreact_workbench.ase.model_store import ModelLibrary
    arr, volume = _volume(tmp_path)
    store = _annotations(tmp_path, arr)
    cfg = ASEConfig(feature=FeatureConfig(sigma_voxels=(1,)), n_estimators=8,
                    backend="cpu", chunk_zyx=(10, 14, 12))
    result = train_from_annotations(volume, store, cfg)
    lib = ModelLibrary(str(tmp_path / "project"))
    first = lib.publish(result["model"], config=cfg.to_dict(),
                        metrics=result["metrics"], keep_previous=False)
    loaded = lib.load_active()
    assert loaded.classes == result["model"].classes
    assert loaded.feature_names == result["model"].feature_names
    second = lib.publish(result["model"], config=cfg.to_dict(),
                         metrics=result["metrics"], keep_previous=True)
    assert second["active_model_id"] != first["active_model_id"]
    versions = lib.list_versions()
    assert sum(1 for item in versions if item["active"]) == 1
    assert len(versions) <= 2
    assert not any(os.path.isdir(os.path.join(lib.tmp_dir, name))
                   for name in os.listdir(lib.tmp_dir))


def test_predict_resume_does_not_duplicate(tmp_path):
    arr, volume = _volume(tmp_path)
    store = _annotations(tmp_path, arr)
    cfg = ASEConfig(feature=FeatureConfig(sigma_voxels=(1,)), n_estimators=10,
                    backend="cpu", chunk_zyx=(10, 14, 12))
    result = train_from_annotations(volume, store, cfg)
    out = tmp_path / "pred"
    first = predict_volume(volume, result["model"], cfg, str(out), resume=False)
    before = (first["manifest"]["class_sha256"], first["manifest"]["uncertainty_sha256"])
    # A second run with resume=True must skip completed chunks and preserve the
    # canonical arrays bit-for-bit.
    second = predict_volume(volume, result["model"], cfg, str(out), resume=True)
    after = (second["manifest"]["class_sha256"], second["manifest"]["uncertainty_sha256"])
    assert after == before
