"""Chunked, resumable volume I/O.

Design rules:
  * core chunks partition the requested volume exactly (half-open, no gaps,
    no overlap); halos are read-only padding for neighborhood features;
  * output arrays are preallocated and written in core coordinates, so chunk
    completion order cannot change the result;
  * a task journal records completed chunk indices and is flushed atomically;
  * raw arrays are binary, little-endian and explicitly ZYX/C ordered.
"""
from __future__ import annotations

import hashlib
import json
import os
import time
import uuid
from dataclasses import dataclass
from datetime import datetime, timezone
from typing import Dict, Iterable, Iterator, List, Optional, Sequence, Tuple

import numpy as np

from .dataset import DatasetManifest, Volume
from .resources import ChunkPlan, ResourceError


class StreamingError(RuntimeError):
    pass


def now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def write_json_atomic(path: str, payload: Dict) -> None:
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    tmp = "%s.tmp.%s" % (path, uuid.uuid4().hex[:8])
    with open(tmp, "x", encoding="utf-8", newline="\n") as handle:
        json.dump(payload, handle, ensure_ascii=False, indent=2)
        handle.write("\n")
        handle.flush()
        os.fsync(handle.fileno())
    os.replace(tmp, path)


def read_json(path: str) -> Dict:
    with open(path, "r", encoding="utf-8-sig") as handle:
        return json.load(handle)


def sha256_file(path: str, chunk: int = 1 << 22) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        while True:
            block = handle.read(chunk)
            if not block:
                break
            digest.update(block)
    return digest.hexdigest()


def _core_shape(plan: ChunkPlan, index_zyx: Sequence[int]) -> Tuple[int, int, int]:
    bounds = plan.core_bounds(index_zyx)
    return tuple(bounds[i][1] - bounds[i][0] for i in range(3))  # type: ignore


@dataclass
class HaloChunk:
    index_zyx: Tuple[int, int, int]
    core_bounds: Tuple[Tuple[int, int], Tuple[int, int], Tuple[int, int]]
    halo_bounds: Tuple[Tuple[int, int], Tuple[int, int], Tuple[int, int]]
    array: np.ndarray
    core_slice_local: Tuple[slice, slice, slice]

    @property
    def core_shape(self) -> Tuple[int, int, int]:
        return tuple(self.core_bounds[i][1] - self.core_bounds[i][0] for i in range(3))

    @property
    def core(self) -> np.ndarray:
        return self.array[self.core_slice_local]


def read_halo_chunk(volume: Volume, plan: ChunkPlan,
                    index_zyx: Sequence[int]) -> HaloChunk:
    core = plan.core_bounds(index_zyx)
    halo = plan.halo_bounds(index_zyx)
    (z0, z1), (y0, y1), (x0, x1) = halo
    array = volume.read(z0, z1, y0, y1, x0, x1)
    local = (slice(core[0][0] - z0, core[0][1] - z0),
             slice(core[1][0] - y0, core[1][1] - y0),
             slice(core[2][0] - x0, core[2][1] - x0))
    return HaloChunk(tuple(int(v) for v in index_zyx), core, halo, array, local)


def iter_halo_chunks(volume: Volume, plan: ChunkPlan) -> Iterator[HaloChunk]:
    for index in plan.chunks():
        yield read_halo_chunk(volume, plan, index)


class TaskJournal:
    """Resumable task metadata. A journal is task-specific, not project-wide."""

    def __init__(self, path: str, run_id: Optional[str] = None,
                 total_chunks: Optional[int] = None, parameters: Optional[Dict] = None):
        self.path = os.path.abspath(path)
        self.run_id = run_id or ("run_" + datetime.now().strftime("%Y%m%d_%H%M%S_")
                                + uuid.uuid4().hex[:6])
        self.total_chunks = total_chunks
        self.parameters = parameters or {}
        self.completed: List[List[int]] = []
        self.started_at = now_iso()
        self.updated_at = self.started_at
        self.status = "running"
        self.extra: Dict = {}
        if os.path.isfile(self.path):
            doc = read_json(self.path)
            self.run_id = doc.get("run_id", self.run_id)
            self.total_chunks = doc.get("total_chunks", self.total_chunks)
            self.parameters = doc.get("parameters", self.parameters)
            self.completed = [list(v) for v in doc.get("completed_chunks", [])]
            self.started_at = doc.get("started_at", self.started_at)
            self.status = doc.get("status", "running")
            self.extra = doc.get("extra", {})
        self._completed_set = {tuple(v) for v in self.completed}
        self.flush()

    @property
    def completed_count(self) -> int:
        return len(self._completed_set)

    def is_complete(self, index_zyx: Sequence[int]) -> bool:
        return tuple(int(v) for v in index_zyx) in self._completed_set

    def mark(self, index_zyx: Sequence[int], flush: bool = False) -> None:
        key = tuple(int(v) for v in index_zyx)
        if key in self._completed_set:
            return
        self._completed_set.add(key)
        self.completed.append(list(key))
        if flush:
            self.flush()

    def finish(self, status: str = "complete", **extra) -> None:
        self.status = status
        self.extra.update(extra)
        self.flush()

    def flush(self) -> None:
        self.updated_at = now_iso()
        write_json_atomic(self.path, {
            "schema": "ctpro.task_journal/1",
            "run_id": self.run_id,
            "status": self.status,
            "started_at": self.started_at,
            "updated_at": self.updated_at,
            "total_chunks": self.total_chunks,
            "completed_count": self.completed_count,
            "completed_chunks": self.completed,
            "parameters": self.parameters,
            "extra": self.extra,
        })


class RawArrayWriter:
    """Preallocated binary ZYX/C writer with exact core writes."""

    def __init__(self, path: str, shape_zyx: Sequence[int], dtype: str,
                 endianness: str = "<", create: bool = True,
                 journal: Optional[TaskJournal] = None):
        self.path = os.path.abspath(path)
        self.shape = tuple(int(v) for v in shape_zyx)
        if len(self.shape) != 3 or any(v <= 0 for v in self.shape):
            raise StreamingError("shape_zyx must have three positive integers")
        self.dtype = np.dtype(dtype)
        self.endianness = endianness
        if self.dtype.itemsize > 1 and endianness not in ("<", ">", "|"):
            raise StreamingError("endianness must be ’or’")
        self.file_dtype = (self.dtype if self.dtype.itemsize == 1 or endianness == "|"
                           else self.dtype.newbyteorder(endianness))
        self.expected_bytes = int(np.prod(self.shape, dtype=np.int64) * self.dtype.itemsize)
        os.makedirs(os.path.dirname(self.path), exist_ok=True)
        exists = os.path.isfile(self.path)
        if exists:
            actual = os.path.getsize(self.path)
            if create:
                raise StreamingError("Output already exists, override denied: %s" % self.path)
            if actual != self.expected_bytes:
                raise StreamingError("Output size does not match: %d! = %d" % (actual, self.expected_bytes))
            self._handle = open(self.path, "r+b")
        else:
            self._handle = open(self.path, "xb")
            self._handle.truncate(self.expected_bytes)
        self.journal = journal

    def write_core(self, index_zyx: Sequence[int], array: np.ndarray,
                   plan: ChunkPlan) -> None:
        bounds = plan.core_bounds(index_zyx)
        expected = tuple(bounds[i][1] - bounds[i][0] for i in range(3))
        if tuple(array.shape) != expected:
            raise StreamingError("Division %s shape does not match: %s! = %s"
                                 % (tuple(index_zyx), array.shape, expected))
        if array.dtype != self.dtype:
            raise StreamingError("Section dtype does not match: %s! = %s" % (array.dtype, self.dtype))
        # Write each row with a seek.  A chunk is a sub-rectangle, so writing
        # one Z plane contiguously would overwrite the neighbouring X columns.
        itemsize = self.dtype.itemsize
        for local_z in range(expected[0]):
            z = bounds[0][0] + local_z
            for local_y in range(expected[1]):
                y = bounds[1][0] + local_y
                offset = (z * self.shape[1] * self.shape[2]
                          + y * self.shape[2] + bounds[2][0]) * itemsize
                self._handle.seek(offset)
                row = np.ascontiguousarray(array[local_z, local_y],
                                           dtype=self.file_dtype)
                self._handle.write(row.tobytes(order="C"))
        if self.journal is not None:
            self.journal.mark(index_zyx)

    def flush(self) -> None:
        self._handle.flush()
        os.fsync(self._handle.fileno())

    def close(self) -> None:
        if not self._handle.closed:
            self.flush()
            self._handle.close()
        if self.journal is not None:
            self.journal.flush()

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc, tb):
        self.close()
        return False


def read_raw_block(path: str, shape_zyx: Sequence[int], dtype: str,
                   core_bounds: Sequence[Sequence[int]],
                   endianness: str = "<") -> np.ndarray:
    shape = tuple(int(v) for v in shape_zyx)
    dt = np.dtype(dtype)
    if dt.itemsize > 1 and endianness != "|":
        dt = dt.newbyteorder(endianness)
    (z0, z1), (y0, y1), (x0, x1) = (tuple(int(v) for v in b) for b in core_bounds)
    if not (0 <= z0 < z1 <= shape[0] and 0 <= y0 < y1 <= shape[1]
            and 0 <= x0 < x1 <= shape[2]):
        raise StreamingError("Read range crossed: %s / %s" % (core_bounds, shape))
    mm = np.memmap(path, dtype=dt, mode="r", shape=shape, order="C")
    return np.array(mm[z0:z1, y0:y1, x0:x1], copy=True)


def verify_raw_array(path: str, shape_zyx: Sequence[int], dtype: str,
                     endianness: str = "<") -> Dict:
    shape = tuple(int(v) for v in shape_zyx)
    dt = np.dtype(dtype)
    expected = int(np.prod(shape, dtype=np.int64) * dt.itemsize)
    actual = os.path.getsize(path) if os.path.isfile(path) else -1
    return {"path": os.path.abspath(path), "shape_zyx": list(shape),
            "dtype": dtype, "endianness": endianness,
            "expected_bytes": expected, "actual_bytes": actual,
            "size_ok": bool(actual == expected),
            "sha256": sha256_file(path) if actual == expected else None}


def write_features_atomic(out_dir: str, name: str,
                          chunks: Iterable[Tuple[Tuple[int, int, int], np.ndarray]],
                          shape_zyx: Sequence[int], feature_names: Sequence[str],
                          dtype: str = "float32") -> Dict:
    """Write a chunked feature stack as separate ZYX arrays + manifest.

    Each chunk is stored independently under ``out_dir/<name>/chunks`` so a
    failed chunk can be retried without rewriting completed chunks.  A later
    training stage reads only the coordinates it needs.
    """
    root = os.path.join(out_dir, name)
    chunk_dir = os.path.join(root, "chunks")
    os.makedirs(chunk_dir, exist_ok=True)
    records = []
    for index, array in chunks:
        arr = np.asarray(array, dtype=np.float32)
        if arr.ndim != 4 or arr.shape[0] != len(feature_names):
            raise StreamingError("The feature blocks must be (features, Z, Y, X). Received %s" % (arr.shape,))
        fname = "chunk_%03d_%03d_%03d.npy" % tuple(int(v) for v in index)
        path = os.path.join(chunk_dir, fname)
        if os.path.exists(path):
            raise StreamingError("Feature block already exists: %s" % path)
        np.save(path, arr, allow_pickle=False)
        records.append({"index_zyx": list(index), "path": os.path.relpath(path, root),
                        "shape_fzyx": list(arr.shape), "bytes": os.path.getsize(path),
                        "sha256": sha256_file(path)})
    write_json_atomic(os.path.join(root, "manifest.json"), {
        "schema": "ctpro.feature_chunks/1",
        "created_at": now_iso(),
        "shape_zyx": list(shape_zyx),
        "dtype": dtype,
        "feature_names": list(feature_names),
        "chunks": records,
    })
    return {"root": root, "chunks": len(records),
            "manifest": os.path.join(root, "manifest.json")}


def cleanup_task_dir(path: str, keep: bool = False) -> Optional[str]:
    """Remove a task-local temp directory; never touches a project or Raw data."""
    import shutil
    path = os.path.abspath(path)
    if not os.path.isdir(path):
        return None
    if keep:
        return path
    shutil.rmtree(path)
    return path
