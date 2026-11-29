"""LINKED_CHANNEL access: a project references a Dragonfly Channel without
copying the full volume.

A local chunk cache is populated on demand through the existing file bridge.
Every cache file is verified by size and SHA256 before use.  If the bridge is
not connected, reads fail explicitly; the code never fabricates a RAW volume
or silently substitutes zeros.
"""
from __future__ import annotations

import hashlib
import json
import os
import shutil
import uuid
from typing import Callable, Dict, Optional, Sequence, Tuple

import numpy as np

from .dataset import DatasetError, DatasetManifest
from .resources import ChunkPlan, choose_chunk_shape, measure_budget
from .streaming import write_json_atomic, read_json


class LinkedChannelError(RuntimeError):
    pass


def _sha256(path: str) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for block in iter(lambda: handle.read(1 << 22), b""):
            digest.update(block)
    return digest.hexdigest()


class LinkedChannelVolume:
    """Read-only, chunk-cached view over an external Dragonfly Channel."""

    def __init__(self, manifest: DatasetManifest, descriptor: Dict,
                 client_factory: Optional[Callable] = None):
        if manifest.format != "linked":
            raise LinkedChannelError("manifest. format must be linked")
        self.manifest = manifest
        self.descriptor = dict(descriptor)
        self.shape = manifest.shape
        self.dtype = manifest.numpy_dtype()
        self._client_factory = client_factory
        self._client = None
        cache_rel = self.descriptor.get("cache_dir") or "dataset/linked_cache"
        base = os.path.dirname(os.path.abspath(manifest.path))
        self.cache_dir = os.path.abspath(os.path.join(base, cache_rel)) \
            if not os.path.isabs(cache_rel) else os.path.abspath(cache_rel)
        os.makedirs(self.cache_dir, exist_ok=True)
        chunk = self.descriptor.get("chunk_zyx") or [64, 128, 128]
        self.plan = ChunkPlan(self.shape, tuple(int(v) for v in chunk), (0, 0, 0),
                              np.dtype(self.dtype).itemsize)
        self._source_bbox = descriptor.get("source_bbox_zyx_half_open")
        if not (isinstance(self._source_bbox, list) and len(self._source_bbox) == 3):
            raise LinkedChannelError("linked Description Missing source_bbox_zyx_half_open")

    def _get_client(self):
        if self._client is None:
            if self._client_factory is None:
                from . import backend
                self._client_factory = backend.active_bridge_client
            self._client = self._client_factory()
        return self._client

    def _chunk_paths(self, idx) -> Tuple[str, str]:
        stem = "chunk_%04d_%04d_%04d" % tuple(int(v) for v in idx)
        return (os.path.join(self.cache_dir, stem + ".raw"),
                os.path.join(self.cache_dir, stem + ".json"))

    def _fetch_chunk(self, idx) -> Tuple[str, Dict]:
        raw_path, meta_path = self._chunk_paths(idx)
        if os.path.isfile(raw_path) and os.path.isfile(meta_path):
            meta = read_json(meta_path)
            if os.path.getsize(raw_path) == int(meta.get("bytes", -1)) and \
                    _sha256(raw_path) == meta.get("sha256"):
                return raw_path, meta
        core = self.plan.core_bounds(idx)
        source = self.descriptor["source_bbox_zyx_half_open"]
        bbox = [[int(source[0][0]) + core[0][0], int(source[0][0]) + core[0][1]],
                [int(source[1][0]) + core[1][0], int(source[1][0]) + core[1][1]],
                [int(source[2][0]) + core[2][0], int(source[2][0]) + core[2][1]]]
        client = self._get_client()
        result = client.request("export_channel_subset", {
            "guid": self.descriptor["source_guid"], "bbox_zyx_half_open": bbox,
            "t_index": int(self.descriptor.get("source_t_index", 0)),
            "request_id": uuid.uuid4().hex,
            "max_chunk_voxels": int(np.prod([b[1] - b[0] for b in bbox], dtype=np.int64)),
        }, timeout=float(self.descriptor.get("bridge_timeout_s", 300.0)))["result"]
        meta = result["meta"]
        src = os.path.join(result["out_dir"], meta["array_file"])
        if _sha256(src) != meta["sha256"]:
            raise LinkedChannelError("Bridge block SHA256 does not match: %s" % src)
        tmp = raw_path + ".tmp." + uuid.uuid4().hex[:8]
        shutil.copyfile(src, tmp)
        os.replace(tmp, raw_path)
        write_json_atomic(meta_path, meta)
        # Keep the temporary bridge output only until the verified copy exists.
        shutil.rmtree(result["out_dir"], ignore_errors=True)
        return raw_path, meta

    def read(self, z0: int, z1: int, y0: int, y1: int, x0: int, x1: int) -> np.ndarray:
        nz, ny, nx = self.shape
        if not (0 <= z0 < z1 <= nz and 0 <= y0 < y1 <= ny and 0 <= x0 < x1 <= nx):
            raise DatasetError("linked Read range cross-border: z [%d, %d] y[%d, %d] x [%d, %d] shape = %s"
                               % (z0, z1, y0, y1, x0, x1, self.shape))
        out = np.empty((z1 - z0, y1 - y0, x1 - x0), dtype=self.dtype)
        for idx in self.plan.chunks():
            cb = self.plan.core_bounds(idx)
            iz0, iz1 = max(z0, cb[0][0]), min(z1, cb[0][1])
            iy0, iy1 = max(y0, cb[1][0]), min(y1, cb[1][1])
            ix0, ix1 = max(x0, cb[2][0]), min(x1, cb[2][1])
            if iz1 <= iz0 or iy1 <= iy0 or ix1 <= ix0:
                continue
            raw_path, meta = self._fetch_chunk(idx)
            if meta.get("dtype") != self.manifest.dtype:
                raise LinkedChannelError("Cache block dtype does not match")
            arr = np.memmap(raw_path, dtype=self.dtype, mode="r",
                            shape=(cb[0][1] - cb[0][0], cb[1][1] - cb[1][0],
                                   cb[2][1] - cb[2][0]), order="C")
            out[iz0 - z0:iz1 - z0, iy0 - y0:iy1 - y0, ix0 - x0:ix1 - x0] = \
                np.array(arr[iz0 - cb[0][0]:iz1 - cb[0][0],
                             iy0 - cb[1][0]:iy1 - cb[1][0],
                             ix0 - cb[2][0]:ix1 - cb[2][0]], copy=True)
        return out

    def slice_xy(self, z: int) -> np.ndarray:
        return self.read(z, z + 1, 0, self.shape[1], 0, self.shape[2])[0]

    def slice_xz(self, y: int) -> np.ndarray:
        return self.read(0, self.shape[0], y, y + 1, 0, self.shape[2])[:, 0, :]

    def slice_yz(self, x: int) -> np.ndarray:
        return self.read(0, self.shape[0], 0, self.shape[1], x, x + 1)[:, :, 0]

    def all_slices(self, axis: str, index: int) -> np.ndarray:
        axis = axis.lower()
        if axis == "z":
            return self.slice_xy(index)
        if axis == "y":
            return self.slice_xz(index)
        if axis == "x":
            return self.slice_yz(index)
        raise DatasetError("axis must be z/ y/ x")

    def value_range(self, sample_limit: int = 2_000_000) -> Tuple[float, float]:
        if self.manifest.value_range is not None:
            return tuple(float(v) for v in self.manifest.value_range)
        nz, ny, nx = self.shape
        step = max(1, int(np.sqrt(self.manifest.total_voxels / float(sample_limit))))
        lo, hi = np.inf, -np.inf
        for z in range(0, nz, max(1, nz // 64)):
            block = self.read(z, z + 1, 0, ny, 0, nx)[0, ::step, ::step]
            lo, hi = min(lo, float(block.min())), max(hi, float(block.max()))
        return (lo, hi)

    def histogram(self, bins: int = 4096, value_range=None, mask_fn=None,
                  chunk_z: int = 32):
        lo, hi = (tuple(float(v) for v in value_range) if value_range is not None
                  else self.value_range())
        if not hi > lo:
            hi = lo + 1.0
        counts = np.zeros(bins, dtype=np.int64)
        nz = self.shape[0]
        for z0 in range(0, nz, int(chunk_z)):
            z1 = min(nz, z0 + int(chunk_z))
            block = self.read(z0, z1, 0, self.shape[1], 0, self.shape[2])
            if mask_fn is not None:
                keep = np.zeros(block.shape, dtype=bool)
                for i, z in enumerate(range(z0, z1)):
                    m = mask_fn(z)
                    if m is not None:
                        keep[i] = m
                block = block[keep]
            else:
                block = block.reshape(-1)
            if block.size:
                counts += np.histogram(block, bins=bins, range=(lo, hi))[0]
        return counts, np.linspace(lo, hi, bins + 1)

    def describe(self) -> Dict:
        return {"dataset_id": self.manifest.dataset_id,
                "format": "linked", "path": self.manifest.path,
                "shape_zyx": list(self.shape), "dtype": str(self.dtype),
                "spacing_m_xyz": list(self.manifest.spacing_m_xyz),
                "cache_dir": self.cache_dir,
                "source_guid": self.descriptor.get("source_guid"),
                "source_bbox_zyx_half_open": self._source_bbox,
                "total_voxels": int(self.manifest.total_voxels),
                "note": "LINKED_CHANNEL; this machine has only a cache on demand and has no complete copy of RAW."}


def create_linked_descriptor(project_dir: str, channel: Dict, bbox: Sequence,
                             chunk_voxels: int = 16_000_000,
                             time_index: int = 0) -> Tuple[str, Dict]:
    """Create a linked descriptor and DatasetManifest without copying pixels."""
    shape = tuple(int(v) for v in channel.get("shape_zyx") or [])
    if len(shape) != 3:
        raise LinkedChannelError("Channel missing complete shape_zyx")
    t_size = int(channel.get("t_size") or 1)
    time_index = int(time_index)
    if t_size < 1 or not (0 <= time_index < t_size):
        raise LinkedChannelError("Time point t= %d exceeding t_size=%s" % (time_index, t_size))
    (z0, z1), (y0, y1), (x0, x1) = (list(map(int, v)) for v in bbox)
    local_shape = (z1 - z0, y1 - y0, x1 - x0)
    spacing = channel.get("spacing_xyz_m") or {}
    try:
        spacing_xyz = tuple(float(spacing[k]) for k in ("x", "y", "z"))
    except Exception as exc:  # noqa: BLE001
        raise LinkedChannelError("Channel Missing spacing_xyz_m") from exc
    origin = channel.get("origin_xyz_m") or [0.0, 0.0, 0.0]
    if len(origin) != 3:
        raise LinkedChannelError("Channel origin incomplete")
    dt = str(channel.get("dtype_name") or "")
    if dt not in ("uint8", "uint16", "uint32", "float32"):
        raise LinkedChannelError("Unsupported linkeddtype: %r" % dt)
    budget = measure_budget(project_dir)
    chunk = choose_chunk_shape(local_shape, budget, np.dtype(dt).itemsize + 32,
                               requested=None)
    # Keep a requested chunk under the explicit bridge transfer target; the
    # total channel size is not capped.
    target = max(1, int(chunk_voxels))
    if int(np.prod(chunk)) > target:
        # Scale the largest axes until the transfer chunk fits.
        c = list(chunk)
        while int(np.prod(c)) > target and max(c) > 1:
            axis = int(np.argmax(c))
            c[axis] = max(1, c[axis] // 2)
        chunk = tuple(c)
    cache_rel = "linked_cache"
    descriptor = {
        "schema": "ctpro.linked_channel/1",
        "source_guid": str(channel.get("guid") or ""),
        "source_title": str(channel.get("title") or ""),
        "source_shape_zyx": list(shape),
        "source_t_size": t_size, "source_t_index": time_index,
        "source_bbox_zyx_half_open": [[z0, z1], [y0, y1], [x0, x1]],
        "shape_zyx": list(local_shape),
        "dtype": dt, "spacing_xyz_m": dict(zip(("x", "y", "z"), spacing_xyz)),
        "origin_xyz_m": [float(v) for v in origin],
        "cache_dir": cache_rel,
        "chunk_zyx": list(chunk),
        "total_voxels": int(np.prod(local_shape, dtype=np.int64)),
        "note": "LINKED_CHANNEL: Pixels read from Dragonfly on demand; not copying complete Channel.",
    }
    os.makedirs(os.path.join(project_dir, "dataset"), exist_ok=True)
    descriptor_path = os.path.join(project_dir, "dataset", "linked_channel.json")
    write_json_atomic(descriptor_path, descriptor)
    shifted_origin = (float(origin[0]) + x0 * spacing_xyz[0],
                      float(origin[1]) + y0 * spacing_xyz[1],
                      float(origin[2]) + z0 * spacing_xyz[2])
    manifest = DatasetManifest(
        dataset_id=str(channel.get("title") or "linked_channel"),
        path=descriptor_path, format="linked", dtype=dt, endianness="<",
        header_bytes=0, shape_zyx=local_shape, order="C",
        spacing_m_xyz=spacing_xyz, spacing_evidence="measured",
        origin_m_xyz=shifted_origin,
        origin_evidence="measured" if channel.get("origin_xyz_m") else "unknown",
        direction_evidence="unknown", unit=str(channel.get("data_unit") or "intensity"),
        notes="LINKED_CHANNEL; incomplete local RAW; source GUID = %s; bbox = %s"
              % (channel.get("guid"), descriptor["source_bbox_zyx_half_open"]),
        source_kind="dragonfly_linked", source_guid=str(channel.get("guid") or ""),
        source_title=str(channel.get("title") or ""),
        source_bbox_zyx_half_open=(z0, z1, y0, y1, x0, x1),
        source_shape_zyx=shape, source_dtype=dt, source_byte_order="<",
        source_shape_xyz=tuple(int((channel.get("shape_xyz") or {}).get(k) or
                                 shape[{"x": 2, "y": 1, "z": 0}[k]])
                               for k in ("x", "y", "z")),
        source_t_size=t_size, source_t_index=time_index,
        import_scope="full_channel" if (z0, y0, x0) == (0, 0, 0) and
        (z1, y1, x1) == shape else "bbox",
        import_mode="LINKED_CHANNEL", chunk_voxels=chunk_voxels,
        total_bytes=int(np.prod(local_shape, dtype=np.int64) * np.dtype(dt).itemsize),
        metadata_evidence="dragonfly_channel_info_and_linked_descriptor",
        import_status="complete")
    return descriptor_path, manifest
