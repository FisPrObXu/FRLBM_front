"""Chunked 3D-ASE training, prediction and active-learning queries."""
from __future__ import annotations

import json
import os
import time
from dataclasses import dataclass, field, replace
from datetime import datetime, timezone
from typing import Callable, Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np

from ..core.dataset import Volume
from ..core.resources import (ChunkPlan, ResourceBudget, ResourceError,
                              choose_chunk_shape, measure_budget, output_capacity_check)
from ..core.roi import ROISet
from ..core.streaming import (RawArrayWriter, TaskJournal, read_json, read_raw_block,
                              sha256_file, write_json_atomic)
from .annotations import AnnotationStore, sample_features, spatial_split
from .features import FeatureConfig, extract_features, feature_names
from .gpu import cupy_status, release_gpu_cache
from .rf import RFModel, train_random_forest

ASECONFIG_SCHEMA = "ctpro.ase.config/1"


def _now() -> str:
    return datetime.now(timezone.utc).isoformat()


@dataclass
class ASEConfig:
    feature: FeatureConfig = field(default_factory=FeatureConfig)
    n_estimators: int = 100
    max_depth: Optional[int] = None
    min_samples_leaf: int = 1
    class_weight: Optional[str] = "balanced_subsample"
    backend: str = "auto"
    seed: int = 0
    spatial_block_zyx: Tuple[int, int, int] = (32, 32, 32)
    chunk_zyx: Optional[Tuple[int, int, int]] = None
    uncertainty_threshold: float = 0.60
    workers: int = 1

    def to_dict(self) -> Dict:
        return {
            "schema": ASECONFIG_SCHEMA,
            "feature": {
                "sigma_voxels": list(self.feature.sigma_voxels),
                "sigma_m": list(self.feature.sigma_m) if self.feature.sigma_m else None,
                "window_voxels": self.feature.window_voxels,
                "window_m": self.feature.window_m,
                "include_hessian": self.feature.include_hessian,
                "include_entropy": self.feature.include_entropy,
                "standardize": self.feature.standardize,
            },
            "n_estimators": int(self.n_estimators),
            "max_depth": self.max_depth,
            "min_samples_leaf": int(self.min_samples_leaf),
            "class_weight": self.class_weight,
            "backend": self.backend,
            "seed": int(self.seed),
            "spatial_block_zyx": list(self.spatial_block_zyx),
            "chunk_zyx": list(self.chunk_zyx) if self.chunk_zyx else None,
            "uncertainty_threshold": float(self.uncertainty_threshold),
            "workers": int(self.workers),
        }

    @classmethod
    def from_dict(cls, d: Dict) -> "ASEConfig":
        f = d.get("feature", {})
        return cls(
            feature=FeatureConfig(
                sigma_voxels=tuple(f.get("sigma_voxels") or (1.0, 2.0, 4.0)),
                sigma_m=tuple(f["sigma_m"]) if f.get("sigma_m") else None,
                window_voxels=float(f.get("window_voxels", 4.0)),
                window_m=f.get("window_m"),
                include_hessian=bool(f.get("include_hessian", False)),
                include_entropy=bool(f.get("include_entropy", False)),
                standardize=bool(f.get("standardize", False))),
            n_estimators=int(d.get("n_estimators", 100)),
            max_depth=d.get("max_depth"),
            min_samples_leaf=int(d.get("min_samples_leaf", 1)),
            class_weight=d.get("class_weight", "balanced_subsample"),
            backend=d.get("backend", "auto"),
            seed=int(d.get("seed", 0)),
            spatial_block_zyx=tuple(d.get("spatial_block_zyx") or (32, 32, 32)),
            chunk_zyx=tuple(d["chunk_zyx"]) if d.get("chunk_zyx") else None,
            uncertainty_threshold=float(d.get("uncertainty_threshold", 0.60)),
            workers=int(d.get("workers", 1)))


def _feature_budget(output_dir: str, config: ASEConfig,
                    backend: str) -> Tuple[ResourceBudget, ChunkPlan, List[str]]:
    names = feature_names(config.feature, (1.0, 1.0, 1.0))
    # Feature count is independent of spacing; resolve it without a volume.
    n_features = len(names)
    halo = (0, 0, 0)  # replaced below after spacing is known
    budget = measure_budget(output_dir)
    gpu = cupy_status()
    use_gpu = backend in ("gpu", "cuda") or (backend == "auto" and gpu.get("available"))
    if use_gpu and gpu.get("available"):
        # Keep both host and device working sets bounded.  The actual feature
        # stack is allocated on the device and transferred to host once.
        gpu_cap = int(max(0, gpu.get("free_bytes", 0)) * 0.45)
        host_cap = min(budget.available_ram_bytes, gpu_cap)
        budget = replace(budget, available_ram_bytes=max(1, host_cap),
                         total_ram_bytes=max(1, min(budget.total_ram_bytes,
                                                    host_cap * 2)))
    return budget, n_features, names


def plan_ase(volume: Volume, config: ASEConfig, output_dir: str) -> Tuple[ChunkPlan, Dict]:
    budget, n_features, names = _feature_budget(output_dir, config, config.backend)
    gpu = cupy_status()
    use_gpu = (str(config.backend).lower() in ("gpu", "cuda")
               or (str(config.backend).lower() == "auto" and gpu.get("available")))
    workers = max(1, int(config.workers))
    if use_gpu:
        # One CUDA device is streamed sequentially; extra CPU workers cannot
        # safely share the same device memory budget.
        workers = 1
    else:
        workers = min(workers, max(1, int(budget.physical_cpus)))
    if workers > 1:
        per_worker = max(1, int(budget.ram_working_bytes // workers))
        budget = replace(budget, available_ram_bytes=per_worker,
                         total_ram_bytes=per_worker, ram_fraction=0.90)
    spacing = volume.manifest.spacing_m_xyz
    halo = config.feature.halo_zyx(spacing)
    # input + per-feature stack + filter temporaries + probabilities/uncertainty
    bytes_per_voxel = max(24, 4 * (n_features * 3 + 12))
    chunk = choose_chunk_shape(volume.shape, budget, bytes_per_voxel,
                               halo_zyx=halo, requested=config.chunk_zyx)
    plan = ChunkPlan(volume.shape, chunk, halo, bytes_per_voxel)
    return plan, {"budget": budget.to_dict(), "feature_names": names,
                  "halo_zyx": list(halo), "backend": config.backend,
                  "gpu": gpu, "workers": workers, "chunk_plan": plan.to_dict()}


def _annotations_in_core(coords: np.ndarray, labels: np.ndarray, core_bounds):
    (z0, z1), (y0, y1), (x0, x1) = core_bounds
    keep = ((coords[:, 0] >= z0) & (coords[:, 0] < z1)
            & (coords[:, 1] >= y0) & (coords[:, 1] < y1)
            & (coords[:, 2] >= x0) & (coords[:, 2] < x1))
    return coords[keep], labels[keep]


def collect_training_samples(volume: Volume, coords_zyx: np.ndarray,
                             labels: Sequence[str], config: ASEConfig,
                             plan: Optional[ChunkPlan] = None,
                             weights: Optional[Sequence[float]] = None) -> Dict:
    """Extract feature vectors at sparse annotations using halo chunks."""
    coords = np.asarray(coords_zyx, dtype=np.int64)
    labels_arr = np.asarray(labels, dtype=object)
    weights_arr = (np.asarray(weights, dtype=np.float32) if weights is not None
                   else np.ones(coords.shape[0], dtype=np.float32))
    if weights_arr.shape[0] != coords.shape[0]:
        raise ValueError("weights does not match the coordinates number")
    if coords.ndim != 2 or coords.shape[1] != 3:
        raise ValueError("coords_zyx must be (N, 3)")
    if coords.shape[0] != labels_arr.shape[0]:
        raise ValueError("Coordinates do not match the number of labels")
    if coords.size:
        nz, ny, nx = volume.shape
        if ((coords[:, 0] < 0) | (coords[:, 0] >= nz)
                | (coords[:, 1] < 0) | (coords[:, 1] >= ny)
                | (coords[:, 2] < 0) | (coords[:, 2] >= nx)).any():
            raise ValueError("Mark Coordinates Beyond Volume")
    plan = plan or plan_ase(volume, config, os.getcwd())[0]
    xs, ys, used, used_weights = [], [], [], []
    backend_used = None
    for idx in plan.chunks():
        bounds = plan.core_bounds(idx)
        keep = ((coords[:, 0] >= bounds[0][0]) & (coords[:, 0] < bounds[0][1])
                & (coords[:, 1] >= bounds[1][0]) & (coords[:, 1] < bounds[1][1])
                & (coords[:, 2] >= bounds[2][0]) & (coords[:, 2] < bounds[2][1]))
        c, l = coords[keep], labels_arr[keep]
        if c.size == 0:
            continue
        chunk = read_halo_chunk_local(volume, plan, idx)
        stack, names, info = extract_features(
            chunk.array, volume.manifest.spacing_m_xyz, config.feature,
            backend=config.backend)
        if stack.shape[0] != len(names):
            raise RuntimeError("The number of feature blocks does not match the name")
        local = c - np.asarray([chunk.halo_bounds[0][0], chunk.halo_bounds[1][0],
                                chunk.halo_bounds[2][0]], dtype=np.int64)
        xs.append(sample_features(stack, local))
        ys.append(l)
        used.append(c)
        used_weights.append(weights_arr[keep])
        backend_used = info
        release_gpu_cache()
    if not xs:
        raise ValueError("Not indicated in current segment volume")
    return {"X": np.concatenate(xs, axis=0).astype(np.float32),
            "y": np.concatenate(ys, axis=0).astype(object),
            "sample_weight": np.concatenate(used_weights, axis=0).astype(np.float32),
            "coords_zyx": np.concatenate(used, axis=0),
            "feature_names": names, "backend_info": backend_used,
            "chunk_plan": plan.to_dict()}


def read_halo_chunk_local(volume: Volume, plan: ChunkPlan, index_zyx):
    from ..core.streaming import read_halo_chunk
    return read_halo_chunk(volume, plan, index_zyx)


def train_from_annotations(volume: Volume, store: AnnotationStore,
                           config: ASEConfig,
                           model_dir: Optional[str] = None,
                           plan: Optional[ChunkPlan] = None) -> Dict:
    coords, labels, weights = store.training_arrays()
    if coords.shape[0] < 2:
        raise ValueError("We need at least two labels.")
    samples = collect_training_samples(volume, coords, labels, config, plan=plan,
                                       weights=weights)
    split = spatial_split(samples["coords_zyx"], samples["y"],
                          block_zyx=config.spatial_block_zyx, seed=config.seed)
    x, y = samples["X"], samples["y"]
    if not split["train"].any():
        raise ValueError("There is no training set for spatial division")
    sw = samples.get("sample_weight")
    train_weight = sw[split["train"]] if sw is not None else None
    model = train_random_forest(
        x[split["train"]], y[split["train"]], samples["feature_names"],
        n_estimators=config.n_estimators, max_depth=config.max_depth,
        min_samples_leaf=config.min_samples_leaf,
        class_weight=config.class_weight, random_state=config.seed,
        sample_weight=train_weight,
        metadata={"config": config.to_dict(), "backend": samples["backend_info"],
                  "weighted_training": bool(train_weight is not None)})
    metrics = {"train": model.evaluate(x[split["train"]], y[split["train"]])}
    if split["val"].any():
        metrics["val"] = model.evaluate(x[split["val"]], y[split["val"]])
    if split["test"].any():
        metrics["test"] = model.evaluate(x[split["test"]], y[split["test"]])
    result = {"model": model, "metrics": metrics, "samples": len(y),
              "split_counts": {k: int(v.sum()) for k, v in split.items()},
              "feature_names": samples["feature_names"],
              "backend_info": samples["backend_info"],
              "chunk_plan": samples["chunk_plan"]}
    if model_dir:
        result["saved"] = model.save(model_dir, extra={"metrics": metrics})
    return result


def _predict_chunk_arrays(volume: Volume, model: RFModel, config: ASEConfig,
                          plan: ChunkPlan, idx, rois: Optional[ROISet]):
    chunk = read_halo_chunk_local(volume, plan, idx)
    stack, names, info = extract_features(
        chunk.array, volume.manifest.spacing_m_xyz, config.feature,
        backend=config.backend)
    if names != model.feature_names:
        raise RuntimeError("Prediction characteristics are not consistent with model characteristics: %s vs %s"
                           % (names, model.feature_names))
    local_core = np.ascontiguousarray(stack[:, chunk.core_slice_local[0],
                                           chunk.core_slice_local[1],
                                           chunk.core_slice_local[2]])
    flat = local_core.reshape(local_core.shape[0], -1).T
    proba = model.predict_proba(flat)
    pred = np.argmax(proba, axis=1).astype(np.uint8) + 1
    eps = 1e-12
    ent = -np.sum(proba * np.log(np.maximum(proba, eps)), axis=1)
    ent = np.clip(ent / max(np.log(max(2, proba.shape[1])), eps), 0, 1)
    out_class = pred.reshape(chunk.core_shape)
    out_unc = np.rint(ent * 255.0).astype(np.uint8).reshape(chunk.core_shape)
    if rois is not None:
        mask = _roi_mask_for_core(rois, plan.core_bounds(idx))
        out_class = np.where(mask, out_class, 0).astype(np.uint8)
        out_unc = np.where(mask, out_unc, 0).astype(np.uint8)
    return idx, out_class, out_unc, info


def predict_volume(volume: Volume, model: RFModel, config: ASEConfig,
                   out_dir: str, rois: Optional[ROISet] = None,
                   resume: bool = True,
                   progress: Optional[Callable[[Dict], None]] = None) -> Dict:
    """Predict classes and entropy in chunks; 0 means outside the analysis mask."""
    os.makedirs(out_dir, exist_ok=False if not resume else True)
    plan, plan_info = plan_ase(volume, config, out_dir)
    class_names = list(model.classes)
    class_to_id = {name: i + 1 for i, name in enumerate(class_names)}
    shape = volume.shape
    class_path = os.path.join(out_dir, "ase_class.uint8.raw")
    unc_path = os.path.join(out_dir, "ase_uncertainty.uint8.raw")
    journal_path = os.path.join(out_dir, "task_journal.json")
    journal = TaskJournal(journal_path, total_chunks=plan.count,
                          parameters={"kind": "ase_predict", "plan": plan.to_dict(),
                                      "classes": class_names})
    existing_class = os.path.isfile(class_path)
    existing_unc = os.path.isfile(unc_path)
    if existing_class != existing_unc:
        raise RuntimeError("Forecast output incomplete: only one of class/uncertainty exists")
    writer_class = RawArrayWriter(class_path, shape, "uint8", create=not existing_class,
                                  journal=journal)
    writer_unc = RawArrayWriter(unc_path, shape, "uint8", create=not existing_unc,
                                journal=None)
    total = plan.count
    started = time.time()
    processed = 0
    workers = int(plan_info.get("workers", 1))
    try:
        pending = [idx for idx in plan.chunks() if not journal.is_complete(idx)]
        if workers > 1:
            from concurrent.futures import ThreadPoolExecutor, as_completed
            with ThreadPoolExecutor(max_workers=workers) as pool:
                futures = {
                    pool.submit(_predict_chunk_arrays, volume, model, config,
                                plan, idx, rois): idx
                    for idx in pending
                }
                for future in as_completed(futures):
                    idx, out_class, out_unc, info = future.result()
                    writer_class.write_core(idx, out_class, plan)
                    writer_unc.write_core(idx, out_unc, plan)
                    processed += 1
                    if progress:
                        progress({"chunk": list(idx), "processed": processed,
                                  "total": total, "backend": info.get("backend"),
                                  "workers": workers})
                    if processed % 8 == 0:
                        journal.flush()
        else:
            for idx in pending:
                idx, out_class, out_unc, info = _predict_chunk_arrays(
                    volume, model, config, plan, idx, rois)
                writer_class.write_core(idx, out_class, plan)
                writer_unc.write_core(idx, out_unc, plan)
                processed += 1
                if progress:
                    progress({"chunk": list(idx), "processed": processed,
                              "total": total, "backend": info.get("backend"),
                              "workers": workers})
                if processed % 8 == 0:
                    journal.flush()
                release_gpu_cache()
    except Exception:
        journal.finish(status="failed")
        raise
    finally:
        writer_class.close()
        writer_unc.close()
    journal.finish(status="complete", processed=processed)
    manifest = {
        "schema": "ctpro.ase.prediction/1",
        "created_at": _now(),
        "shape_zyx": list(shape),
        "dtype": "uint8",
        "class_file": "ase_class.uint8.raw",
        "uncertainty_file": "ase_uncertainty.uint8.raw",
        "class_map": {"0": "outside_analysis_mask",
                      **{str(v): k for k, v in class_to_id.items()}},
        "classes": class_names,
        "feature_names": model.feature_names,
        "config": config.to_dict(),
        "plan": plan.to_dict(),
        "elapsed_s": round(time.time() - started, 3),
        "processed_chunks": processed,
        "journal": journal_path,
        "class_sha256": sha256_file(class_path),
        "uncertainty_sha256": sha256_file(unc_path),
        "class_bytes": os.path.getsize(class_path),
        "uncertainty_bytes": os.path.getsize(unc_path),
        "backend": plan_info.get("backend"),
        "gpu": plan_info.get("gpu"),
        "scientific_status": {
            "class_labels": "algorithm_candidates_not_minerals",
            "uncertainty": "rf_entropy_normalised_0_255",
            "permeability": "not_computed",
        },
    }
    write_json_atomic(os.path.join(out_dir, "prediction_manifest.json"), manifest)
    return {"out_dir": os.path.abspath(out_dir), "manifest": manifest,
            "plan": plan.to_dict(), "journal": journal.to_dict() if hasattr(journal, "to_dict")
            else read_json(journal_path)}


def _roi_mask_for_core(rois: ROISet, core_bounds) -> np.ndarray:
    (z0, z1), (y0, y1), (x0, x1) = core_bounds
    ny, nx = rois.shape_zyx[1], rois.shape_zyx[2]
    out = np.zeros((z1 - z0, y1 - y0, x1 - x0), dtype=bool)
    for roi in rois:
        if not roi.visible:
            continue
        rz0, rz1 = roi.z_bounds(rois.shape_zyx)
        for z in range(max(z0, rz0), min(z1, rz1)):
            out[z - z0] |= roi.mask_at_z(z, ny, nx)[y0:y1, x0:x1]
    return out


def active_learning_query(out_dir: str, coords_zyx: Optional[np.ndarray] = None,
                          max_queries: int = 64, min_distance_zyx: int = 8,
                          entropy_threshold: Optional[int] = None,
                          class_filter: Optional[Sequence[int]] = None) -> Dict:
    """Select high-entropy voxels for human labelling.

    The query is only a proposal.  No label is invented and no annotation file is
    modified.  A stride-based non-maximum suppression reduces clustered queries.
    """
    manifest = read_json(os.path.join(out_dir, "prediction_manifest.json"))
    shape = tuple(int(v) for v in manifest["shape_zyx"])
    unc = np.memmap(os.path.join(out_dir, manifest["uncertainty_file"]),
                    dtype=np.uint8, mode="r", shape=shape, order="C")
    cls = np.memmap(os.path.join(out_dir, manifest["class_file"]),
                    dtype=np.uint8, mode="r", shape=shape, order="C")
    threshold = int(entropy_threshold if entropy_threshold is not None else 0)
    candidates = []
    step = max(1, int(min_distance_zyx))
    for z in range(0, shape[0], step):
        for y in range(0, shape[1], step):
            row = unc[z, y, :]
            xs = np.flatnonzero(row >= threshold)
            if xs.size == 0:
                continue
            if class_filter is not None:
                keep = np.isin(cls[z, y, xs], np.asarray(class_filter, dtype=np.uint8))
                xs = xs[keep]
            for x in xs:
                candidates.append((int(unc[z, y, x]), int(z), int(y), int(x),
                                   int(cls[z, y, x])))
    candidates.sort(key=lambda item: (-item[0], item[1], item[2], item[3]))
    chosen = []
    occupied = []
    min_d = max(1, int(min_distance_zyx))
    for value, z, y, x, c in candidates:
        if any(abs(z - zz) < min_d and abs(y - yy) < min_d and abs(x - xx) < min_d
               for zz, yy, xx in occupied):
            continue
        chosen.append({"x": x, "y": y, "z": z, "entropy_u8": value, "class_id": c,
                       "label": "UNLABELLED_QUERY"})
        occupied.append((z, y, x))
        if len(chosen) >= int(max_queries):
            break
    return {"schema": "ctpro.ase.active_query/1", "prediction_dir": os.path.abspath(out_dir),
            "max_queries": int(max_queries), "min_distance_zyx": int(min_distance_zyx),
            "query_count": len(chosen), "queries": chosen,
            "note": "Candidate query points, not indicated; manual confirmation is required before they can be added to the training set."}
