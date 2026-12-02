"""Measured v1.2 benchmark: feature throughput, RF workers and ROI scaling.

This is an engineering throughput benchmark on a synthetic volume, not a
scientific validation.  It records the actual shapes, chunk plans, backend
fallbacks and wall-clock times.  Do not copy these numbers to another
workstation as if they were universal.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from datetime import datetime

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from frreact_workbench.ase.annotations import Annotation, AnnotationStore
from frreact_workbench.ase.features import FeatureConfig, extract_features
from frreact_workbench.ase.gpu import cupy_status
from frreact_workbench.ase.pipeline import (ASEConfig, predict_volume,
                                           train_from_annotations)
from frreact_workbench.core.dataset import DatasetManifest, Volume
from frreact_workbench.core.resources import ChunkPlan, measure_budget


def build_synthetic(path: str, shape=(512, 512, 512)) -> DatasetManifest:
    if os.path.exists(path):
        raise SystemExit("Synthetic base file already exists and denied: %s" % path)
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    arr = np.memmap(path, dtype="<u2", mode="w+", shape=shape)
    zz = np.arange(shape[0], dtype=np.uint16)[:, None, None]
    # Three broad attenuation classes with deterministic texture.
    base = np.where(zz < shape[0] // 3, 800, np.where(zz < 2 * shape[0] // 3, 2600, 4800))
    for z in range(shape[0]):
        block = np.broadcast_to(base[z], shape[1:]).astype(np.float32)
        block = block + (z % 17) * 2.0
        arr[z] = np.clip(block, 0, 65535).astype(np.uint16)
    arr.flush()
    return DatasetManifest(
        dataset_id="synthetic_benchmark", path=os.path.abspath(path), format="raw",
        dtype="uint16", endianness="<", header_bytes=0, shape_zyx=shape,
        order="C", spacing_m_xyz=(2e-5, 2e-5, 2e-5), spacing_evidence="assumed",
        value_range=(0, 65535), notes="benchmark-only synthetic volume")


def training_store(tmp: str, manifest: DatasetManifest) -> AnnotationStore:
    store = AnnotationStore(os.path.join(tmp, "annotations.jsonl"), manifest.shape)
    nz, ny, nx = manifest.shape
    labels = ["pore_candidate", "attenuation_class_A", "high_attenuation_inclusion"]
    for i, z in enumerate(np.linspace(nz * 0.1, nz * 0.9, 12).astype(int)):
        for y in (ny // 4, ny // 2, 3 * ny // 4):
            for x in (nx // 4, nx // 2, 3 * nx // 4):
                # Truncate the coarse class to three labels for benchmark training.
                cls = 0 if z < nz // 3 else (1 if z < 2 * nz // 3 else 2)
                store.add(Annotation(x=int(x), y=int(y), z=int(z),
                                     label=labels[cls], source="benchmark"))
    return store


def roi_manifest(full: DatasetManifest, size: int, out_root: str) -> DatasetManifest:
    nz, ny, nx = full.shape
    s = min(int(size), nz, ny, nx)
    z0, y0, x0 = (nz - s) // 2, (ny - s) // 2, (nx - s) // 2
    source = np.memmap(full.path, dtype=full.numpy_dtype(), mode="r",
                       offset=full.header_bytes, shape=full.shape, order="C")
    roi_path = os.path.join(out_root, "roi_%d.raw" % s)
    if not os.path.isfile(roi_path):
        block = np.ascontiguousarray(source[z0:z0 + s, y0:y0 + s, x0:x0 + s])
        block.astype(full.numpy_dtype()).tofile(roi_path)
    return DatasetManifest(
        dataset_id="roi_%d" % s, path=roi_path, format="raw", dtype=full.dtype,
        endianness=full.endianness, header_bytes=0, shape_zyx=(s, s, s),
        order="C", spacing_m_xyz=full.spacing_m_xyz,
        spacing_evidence=full.spacing_evidence, value_range=full.value_range)


def feature_bench(volume: Volume, out_dir: str, chunk_zyx=(128, 128, 128)) -> dict:
    plan = ChunkPlan(volume.shape, tuple(min(chunk_zyx[i], volume.shape[i])
                                          for i in range(3)), (0, 0, 0), 4)
    cfg = FeatureConfig(sigma_voxels=(1, 2, 4))
    rows = []
    for backend in ("cpu", "gpu"):
        started = time.perf_counter()
        peak = 0
        fallback = None
        for idx in plan.chunks():
            b = plan.core_bounds(idx)
            block = volume.read(b[0][0], b[0][1], b[1][0], b[1][1], b[2][0], b[2][1])
            stack, names, info = extract_features(block, volume.manifest.spacing_m_xyz,
                                                   cfg, backend=backend)
            peak = max(peak, int(stack.nbytes))
            fallback = info.get("warning")
        elapsed = time.perf_counter() - started
        rows.append({"backend": backend, "seconds": round(elapsed, 4),
                     "voxels": int(volume.manifest.total_voxels),
                     "voxels_per_s": round(volume.manifest.total_voxels / max(elapsed, 1e-9), 1),
                     "peak_feature_bytes_per_chunk": peak,
                     "chunks": plan.count, "warning": fallback})
    return {"shape_zyx": list(volume.shape), "chunk_zyx": list(plan.chunk_zyx),
            "rows": rows, "gpu": cupy_status()}


def worker_bench(store, volume, trees: int, workers) -> dict:
    cfg = ASEConfig(feature=FeatureConfig(sigma_voxels=(1, 2)),
                    n_estimators=int(trees), backend="cpu", workers=1,
                    chunk_zyx=(128, 128, 128))
    trained = train_from_annotations(volume, store, cfg)
    model = trained["model"]
    # Measure the sklearn forest parallel engine on a representative feature
    # matrix; this is not a substitute for an end-to-end ROI run.
    rng = np.random.default_rng(0)
    x = rng.normal(size=(500_000, len(model.feature_names))).astype(np.float32)
    rows = []
    for w in workers:
        model.model.n_jobs = int(w)
        started = time.perf_counter()
        model.predict_proba(x)
        elapsed = time.perf_counter() - started
        rows.append({"workers": int(w), "seconds": round(elapsed, 4),
                     "samples_per_s": round(x.shape[0] / max(elapsed, 1e-9), 1)})
    return {"trees": int(trees), "n_features": len(model.feature_names),
            "n_samples": int(x.shape[0]), "rows": rows,
            "train_metrics": trained["metrics"]}


def e2e_bench(store, full_manifest, sizes, workers, trees, out_root) -> list:
    cfg = ASEConfig(feature=FeatureConfig(sigma_voxels=(1, 2)),
                    n_estimators=int(trees), backend="cpu", workers=1,
                    chunk_zyx=(128, 128, 128))
    trained = train_from_annotations(Volume(full_manifest), store, cfg)
    model = trained["model"]
    rows = []
    for size in sizes:
        # Only sizes that fit the artifact/time policy are run end-to-end;
        # 512 is measured for features above.
        if int(size) > 256:
            rows.append({"roi": int(size), "status": "feature_only_not_run_e2e",
                         "reason": "end-to-end 512^3 RF benchmark would exceed the "
                                   "script time budget; see feature_bench"})
            continue
        vol = Volume(roi_manifest(full_manifest, int(size), out_root))
        for w in workers:
            model.model.n_jobs = int(w)
            cfg_w = ASEConfig(feature=cfg.feature, n_estimators=int(trees),
                              backend="cpu", workers=int(w),
                              chunk_zyx=(128, 128, 128))
            out = os.path.join(out_root, "e2e_%d_w%d" % (size, w))
            if os.path.exists(out):
                raise SystemExit("Base output already exists: %s" % out)
            started = time.perf_counter()
            summary = predict_volume(vol, model, cfg_w, out, resume=False)
            elapsed = time.perf_counter() - started
            rows.append({"roi": int(size), "workers": int(w),
                         "seconds": round(elapsed, 4),
                         "voxels_per_s": round(vol.manifest.total_voxels /
                                               max(elapsed, 1e-9), 1),
                         "class_sha256": summary["manifest"]["class_sha256"],
                         "chunk_count": summary["plan"]["chunk_count"],
                         "workers_planned": summary.get("plan", {}).get("chunk_count")})
    return rows


def main(argv=None) -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", required=True, help="Base Output Roots Directory")
    parser.add_argument("--volume", default=None, help="Re-enact existing RAW; Default Generating 512 ⁇ 3 Synth")
    parser.add_argument("--sizes", nargs="+", type=int, default=[128, 256, 512])
    parser.add_argument("--workers", nargs="+", type=int, default=[8, 12, 16, 20])
    parser.add_argument("--trees", type=int, default=25)
    parser.add_argument("--skip-e2e", action="store_true")
    args = parser.parse_args(argv)
    out_root = os.path.abspath(args.out)
    os.makedirs(out_root, exist_ok=False)
    raw = args.volume or os.path.join(out_root, "synthetic_512.raw")
    manifest_path = os.path.join(out_root, "dataset_manifest.json")
    if args.volume:
        # Require an explicit manifest next to a reused volume; refusing to
        # guess shape/dtype is intentional.
        side = os.path.join(os.path.dirname(os.path.abspath(args.volume)),
                            "dataset_manifest.json")
        if not os.path.isfile(side):
            raise SystemExit("Reuse-- volume Time is missing dataset_manifest.json : %s" % side)
        full = DatasetManifest.load(side)
    else:
        full = build_synthetic(raw, (512, 512, 512))
        full.save(manifest_path)
    volume = Volume(full)
    store = training_store(out_root, full)
    report = {
        "schema": "ctpro.benchmark.v12/1",
        "created_at": datetime.now().isoformat(),
        "machine": measure_budget(out_root).to_dict(),
        "gpu": cupy_status(),
        "volume": {"shape_zyx": list(full.shape), "dtype": full.dtype,
                   "bytes": os.path.getsize(full.path)},
    }
    report["storage"] = {}
    for size in args.sizes:
        if int(size) > min(full.shape):
            continue
        roi = Volume(roi_manifest(full, int(size), out_root))
        report.setdefault("features", []).append(
            feature_bench(roi, os.path.join(out_root, "features_%d" % size),
                          chunk_zyx=(128, 128, 128)))
    report["workers"] = worker_bench(store, volume, args.trees, args.workers)
    if not args.skip_e2e:
        report["e2e"] = e2e_bench(store, full, args.sizes, args.workers,
                                  args.trees, out_root)
    with open(os.path.join(out_root, "benchmark_report.json"), "w",
              encoding="utf-8", newline="\n") as handle:
        json.dump(report, handle, ensure_ascii=False, indent=2)
        handle.write("\n")
    print(json.dumps({"report": os.path.join(out_root, "benchmark_report.json"),
                      "features": len(report.get("features", [])),
                      "e2e": len(report.get("e2e", []))}, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
