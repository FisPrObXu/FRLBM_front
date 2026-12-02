import json
import os

import numpy as np
import pytest

from frreact_workbench.core.dataset import DatasetManifest, Volume
from frreact_workbench.core.resources import (ChunkPlan, ResourceBudget, ResourceError,
                                               choose_chunk_shape, plan_worker_count)
from frreact_workbench.core.streaming import (RawArrayWriter, TaskJournal,
                                             read_halo_chunk, read_raw_block,
                                             verify_raw_array)


def _budget(ram=2 * 1024**3):
    return ResourceBudget(total_ram_bytes=ram, available_ram_bytes=ram,
                          free_disk_bytes=10 * 1024**3, logical_cpus=20,
                          physical_cpus=12)


def _volume(tmp_path):
    shape = (11, 17, 13)
    arr = np.arange(np.prod(shape), dtype=np.uint16).reshape(shape)
    path = tmp_path / "vol.raw"
    arr.tofile(path)
    manifest = DatasetManifest(
        dataset_id="stream", path=str(path), format="raw", dtype="uint16",
        endianness="<", header_bytes=0, shape_zyx=shape, order="C",
        spacing_m_xyz=(1.0, 1.0, 1.0), spacing_evidence="assumed")
    return arr, Volume(manifest)


def test_chunk_plan_partitions_without_gaps_or_overlap():
    plan = ChunkPlan((11, 17, 13), (4, 6, 5), (2, 2, 2))
    covered = np.zeros(plan.shape_zyx, dtype=np.int32)
    for idx in plan.chunks():
        bounds = plan.core_bounds(idx)
        covered[bounds[0][0]:bounds[0][1],
                bounds[1][0]:bounds[1][1],
                bounds[2][0]:bounds[2][1]] += 1
    assert covered.min() == 1 and covered.max() == 1
    assert plan.count == 3 * 3 * 3


def test_halo_is_clipped_and_core_is_exact(tmp_path):
    arr, volume = _volume(tmp_path)
    plan = ChunkPlan(arr.shape, (4, 6, 5), (2, 2, 2))
    for idx in plan.chunks():
        chunk = read_halo_chunk(volume, plan, idx)
        b = chunk.core_bounds
        assert np.array_equal(chunk.core, arr[b[0][0]:b[0][1],
                                               b[1][0]:b[1][1],
                                               b[2][0]:b[2][1]])
        h = chunk.halo_bounds
        assert h[0][0] >= 0 and h[1][0] >= 0 and h[2][0] >= 0
        assert h[0][1] <= arr.shape[0] and h[1][1] <= arr.shape[1] and h[2][1] <= arr.shape[2]


def test_requested_chunk_never_silently_shrinks():
    b = _budget(ram=64 * 1024**2)
    with pytest.raises(ResourceError):
        choose_chunk_shape((512, 512, 512), b, 20, requested=(512, 512, 512))
    chunk = choose_chunk_shape((512, 512, 512), b, 20)
    assert all(v <= 512 for v in chunk)
    assert np.prod(chunk) * 20 <= b.ram_working_bytes


def test_worker_count_is_resource_based():
    b = _budget(ram=32 * 1024**3)
    assert plan_worker_count(b, 512 * 1024**2) >= 1
    assert plan_worker_count(b, 512 * 1024**2, requested=4) <= 4
    assert plan_worker_count(b, 512 * 1024**2, hard_max=20) <= 20


def test_raw_writer_writes_noncontiguous_chunks_and_journal(tmp_path):
    arr = np.arange(7 * 9 * 5, dtype=np.uint16).reshape(7, 9, 5)
    plan = ChunkPlan(arr.shape, (3, 4, 2))
    out = tmp_path / "out.raw"
    journal = TaskJournal(str(tmp_path / "task.json"), total_chunks=plan.count)
    with RawArrayWriter(str(out), arr.shape, "uint16", journal=journal) as writer:
        for idx in plan.chunks():
            b = plan.core_bounds(idx)
            writer.write_core(idx, arr[b[0][0]:b[0][1], b[1][0]:b[1][1],
                                     b[2][0]:b[2][1]], plan)
    assert np.array_equal(np.fromfile(out, dtype="<u2").reshape(arr.shape), arr)
    doc = json.loads((tmp_path / "task.json").read_text(encoding="utf-8"))
    assert doc["completed_count"] == plan.count
    assert verify_raw_array(str(out), arr.shape, "uint16")["size_ok"]


def test_raw_writer_refuses_overwrite(tmp_path):
    arr = np.zeros((2, 2, 2), dtype=np.uint8)
    path = tmp_path / "x.raw"
    with RawArrayWriter(str(path), arr.shape, "uint8"):
        pass
    with pytest.raises(Exception):
        RawArrayWriter(str(path), arr.shape, "uint8", create=True)


def test_read_raw_block_roundtrip(tmp_path):
    arr = np.arange(6 * 7 * 8, dtype="<u2").reshape(6, 7, 8)
    path = tmp_path / "x.raw"
    arr.tofile(path)
    block = read_raw_block(str(path), arr.shape, "uint16", ((1, 4), (2, 6), (3, 8)))
    assert np.array_equal(block, arr[1:4, 2:6, 3:8])
