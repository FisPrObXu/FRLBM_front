"""Large-volume import boundaries: t>1, >4 GiB arithmetic, gaps and cancel."""
import hashlib
import json
import os
import threading

import numpy as np
import pytest

from frreact_workbench.core.dataset import DatasetManifest
from frreact_workbench.core.import_stream import StreamImportError, import_streamed_channel
from frreact_workbench.core.resources import ChunkPlan, ResourceError, output_capacity_check
from frreact_workbench.core.streaming import RawArrayWriter, TaskJournal


class T2Bridge:
    def __init__(self, arr, root):
        self.arr = arr
        self.root = root
        self.requests = []

    def request(self, action, args=None, timeout=None):
        assert action == "export_channel_subset"
        self.requests.append(dict(args))
        bbox = args["bbox_zyx_half_open"]
        (z0, z1), (y0, y1), (x0, x1) = bbox
        # Only t=1 has non-zero data; this catches a dropped t_index.
        block = np.ascontiguousarray(self.arr[z0:z1, y0:y1, x0:x1], dtype="<u2")
        out = os.path.join(self.root, "out_" + hashlib.md5(
            json.dumps(args, sort_keys=True).encode()).hexdigest()[:8])
        os.makedirs(out, exist_ok=True)
        raw = os.path.join(out, "subset.raw")
        block.tofile(raw)
        payload = block.tobytes()
        meta = {"source_guid": "guid", "source_title": "t2",
                "source_shape_zyx": list(self.arr.shape),
                "source_spacing_xyz_m": {"x": 1e-5, "y": 1e-5, "z": 1e-5},
                "source_origin_xyz_m": [0, 0, 0],
                "bbox_zyx_half_open": bbox, "shape_zyx": list(block.shape),
                "dtype": "uint16", "endianness": "<", "array_file": "subset.raw",
                "t_index": args.get("t_index", 0), "t_size": 2,
                "bytes": len(payload), "sha256": hashlib.sha256(payload).hexdigest()}
        with open(os.path.join(out, "subset_meta.json"), "x", encoding="utf-8") as h:
            json.dump(meta, h)
        return {"result": {"out_dir": out, "meta": meta}}


def _channel(shape, t_size=2):
    return {"guid": "guid", "title": "t2", "shape_zyx": list(shape),
            "shape_xyz": {"x": shape[2], "y": shape[1], "z": shape[0]},
            "dtype_name": "uint16", "t_size": t_size,
            "spacing_xyz_m": {"x": 1e-5, "y": 1e-5, "z": 1e-5},
            "origin_xyz_m": [0, 0, 0], "data_unit": "intensity",
            "direction_evidence": "unknown_api_unavailable"}


def test_t2_channel_imports_only_selected_timepoint(tmp_path):
    shape = (20, 22, 18)
    arr = np.arange(np.prod(shape), dtype=np.uint16).reshape(shape)
    bridge = T2Bridge(arr, str(tmp_path))
    target = tmp_path / "t2_project"
    result = import_streamed_channel(
        str(target), "t2", _channel(shape), [[0, 20], [0, 22], [0, 18]],
        bridge, chunk_voxels=1000, time_index=1)
    assert bridge.requests
    assert all(int(r["t_index"]) == 1 for r in bridge.requests)
    got = np.fromfile(target / "dataset" / "source_dragonfly.raw", dtype="<u2").reshape(shape)
    assert np.array_equal(got, arr)
    assert result["manifest"].source_t_size == 2
    assert result["manifest"].source_t_index == 1
    assert result["manifest"].source_shape_xyz == (18, 22, 20)
    reopened = DatasetManifest.from_dict(result["manifest"].to_dict())
    assert reopened.source_t_index == 1
    assert reopened.total_bytes == int(np.prod(shape, dtype=np.int64) * 2)


def test_large_arithmetic_exceeds_four_gib():
    shape = (2300, 1800, 500)
    manifest = DatasetManifest(
        dataset_id="large", path="x.raw", format="raw", dtype="uint16",
        endianness="<", header_bytes=0, shape_zyx=shape, order="C",
        spacing_m_xyz=(1e-5, 1e-5, 1e-5))
    assert manifest.total_voxels == 2_070_000_000
    assert manifest.expected_bytes == 4_140_000_000
    # 4.14e9 exceeds signed int32 (2.147e9) but is below 2^32.
    assert manifest.expected_bytes > 2**31
    assert manifest.expected_bytes < 2**32
    assert manifest.expected_bytes > 2 * 1024**3
    # A separate boundary proves >4 GiB (>2^32) arithmetic.
    wide = DatasetManifest(
        dataset_id="wide", path="x.raw", format="raw", dtype="uint32",
        endianness="<", header_bytes=0, shape_zyx=shape, order="C",
        spacing_m_xyz=(1e-5, 1e-5, 1e-5))
    assert wide.expected_bytes == 8_280_000_000
    assert wide.expected_bytes > 4 * 1024**3


def test_writer_last_partial_chunk_has_no_gaps(tmp_path):
    shape = (11, 13, 17)
    chunk = (4, 5, 6)
    plan = ChunkPlan(shape, chunk, (0, 0, 0), 2)
    path = str(tmp_path / "sparse.raw")
    writer = RawArrayWriter(path, shape, "uint16", create=True)
    expected = np.zeros(shape, dtype=np.uint16)
    serial = 1
    for idx in plan.chunks():
        b = plan.core_bounds(idx)
        block = np.full((b[0][1] - b[0][0], b[1][1] - b[1][0],
                         b[2][1] - b[2][0]), serial, dtype=np.uint16)
        serial += 1
        writer.write_core(idx, block, plan)
        expected[b[0][0]:b[0][1], b[1][0]:b[1][1], b[2][0]:b[2][1]] = block
    writer.close()
    assert os.path.getsize(path) == int(np.prod(shape) * 2)
    got = np.fromfile(path, dtype="<u2").reshape(shape)
    assert np.array_equal(got, expected)
    last = plan.core_bounds((plan.grid_zyx[0] - 1, plan.grid_zyx[1] - 1,
                             plan.grid_zyx[2] - 1))
    assert last[0][1] == shape[0] and last[1][1] == shape[1] and last[2][1] == shape[2]


def test_cancel_marks_partial_journal(tmp_path):
    shape = (16, 18, 20)
    arr = np.arange(np.prod(shape), dtype=np.uint16).reshape(shape)
    bridge = T2Bridge(arr, str(tmp_path))
    target = tmp_path / "cancel_project"
    cancel = threading.Event()

    def progress(info):
        if info["completed"] >= 1:
            cancel.set()

    with pytest.raises(StreamImportError, match="Cancel"):
        import_streamed_channel(
            str(target), "cancel", _channel(shape, t_size=1),
            [[0, 16], [0, 18], [0, 20]], bridge, chunk_voxels=1000,
            progress_callback=progress, cancel_event=cancel)
    journal = json.load(open(target / "dataset" / "import_journal.json",
                              encoding="utf-8"))
    assert journal["status"] == "cancelled"
    assert journal["completed_count"] >= 1
    assert not os.path.exists(target / "project.json")


def test_output_capacity_failure_is_explicit(tmp_path, monkeypatch):
    import frreact_workbench.core.import_stream as module

    def fail(*args, **kwargs):
        raise ResourceError("Disk capacity is insufficient for the 4,140,000,000-byte output.")

    monkeypatch.setattr(module, "output_capacity_check", fail)
    bridge = T2Bridge(np.zeros((4, 4, 4), dtype=np.uint16), str(tmp_path))
    with pytest.raises(ResourceError, match="Disk"):
        import_streamed_channel(
            str(tmp_path / "no_space"), "no_space",
            _channel((4, 4, 4), t_size=1), [[0, 4], [0, 4], [0, 4]], bridge,
            chunk_voxels=64)
