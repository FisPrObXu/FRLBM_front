import hashlib
import os
import shutil
import uuid

import numpy as np

from frreact_workbench.core.dataset import DatasetManifest
from frreact_workbench.core.import_stream import import_streamed_channel
from frreact_workbench.core.linked import LinkedChannelVolume, create_linked_descriptor
from frreact_workbench.core.project import create_project, Project


class FakeBridge:
    def __init__(self, arr, spacing=(2e-5, 2e-5, 2e-5), origin=(1e-4, 2e-4, 3e-4)):
        self.arr = arr
        self.spacing = spacing
        self.origin = origin
        self.calls = 0
        self.root = None

    def request(self, action, args=None, timeout=None):
        assert action == "export_channel_subset"
        self.calls += 1
        bbox = args["bbox_zyx_half_open"]
        (z0, z1), (y0, y1), (x0, x1) = bbox
        block = np.ascontiguousarray(self.arr[z0:z1, y0:y1, x0:x1], dtype="<u2")
        out = os.path.join(self.root, "out_" + uuid.uuid4().hex[:8])
        os.makedirs(out)
        raw = os.path.join(out, "subset.raw")
        block.tofile(raw)
        payload = block.tobytes()
        meta = {"request_id": "r", "source_guid": "guid", "source_title": "synthetic",
                "source_shape_zyx": list(self.arr.shape),
                "source_spacing_xyz_m": dict(zip(("x", "y", "z"), self.spacing)),
                "source_origin_xyz_m": list(self.origin),
                "bbox_zyx_half_open": bbox,
                "shape_zyx": list(block.shape), "dtype": "uint16",
                "endianness": "<", "array_file": "subset.raw",
                "bytes": len(payload), "sha256": hashlib.sha256(payload).hexdigest()}
        import json
        with open(os.path.join(out, "subset_meta.json"), "x", encoding="utf-8") as h:
            json.dump(meta, h)
        return {"result": {"out_dir": out, "meta": meta}}


def _channel(shape):
    return {"guid": "guid", "title": "synthetic", "shape_zyx": list(shape),
            "dtype_name": "uint16", "t_size": 1,
            "spacing_xyz_m": {"x": 2e-5, "y": 2e-5, "z": 2e-5},
            "origin_xyz_m": [1e-4, 2e-4, 3e-4],
            "data_unit": "attenuation"}


def test_streamed_import_writes_complete_raw_without_total_cap(tmp_path):
    arr = np.arange(40 * 48 * 44, dtype=np.uint16).reshape(40, 48, 44)
    fake = FakeBridge(arr)
    fake.root = str(tmp_path / "bridge")
    os.makedirs(fake.root)
    target = tmp_path / "stream_project"
    result = import_streamed_channel(str(target), "stream", _channel(arr.shape),
                                     [[2, 38], [3, 45], [4, 41]], fake,
                                     chunk_voxels=4000)
    assert fake.calls > 1
    expected = arr[2:38, 3:45, 4:41]
    got = np.fromfile(target / "dataset" / "source_dragonfly.raw",
                      dtype="<u2").reshape(expected.shape)
    assert np.array_equal(got, expected)
    assert result["raw_sha256"] == hashlib.sha256(
        (target / "dataset" / "source_dragonfly.raw").read_bytes()).hexdigest()
    project = create_project(str(target), "stream", result["manifest"])
    project.save()
    reopened = Project.load(str(target))
    assert reopened.volume().shape == expected.shape


def test_linked_channel_reads_and_caches_only_requested_chunks(tmp_path):
    arr = np.arange(30 * 36 * 32, dtype=np.uint16).reshape(30, 36, 32)
    fake = FakeBridge(arr)
    fake.root = str(tmp_path / "bridge")
    os.makedirs(fake.root)
    target = tmp_path / "linked_project"
    os.makedirs(target)
    descriptor_path, manifest = create_linked_descriptor(
        str(target), _channel(arr.shape), [[1, 28], [2, 33], [3, 30]],
        chunk_voxels=2000)
    volume = LinkedChannelVolume(manifest, __import__("json").loads(
        open(descriptor_path, encoding="utf-8").read()), client_factory=lambda: fake)
    slice0 = volume.slice_xy(5)
    assert np.array_equal(slice0, arr[6, 2:33, 3:30])
    calls = fake.calls
    slice1 = volume.slice_xy(5)
    assert np.array_equal(slice0, slice1)
    assert fake.calls == calls
    assert os.path.isdir(volume.cache_dir)


def test_linked_project_load_uses_descriptor(tmp_path):
    arr = np.zeros((8, 9, 10), dtype=np.uint16)
    fake = FakeBridge(arr)
    fake.root = str(tmp_path / "bridge")
    os.makedirs(fake.root)
    target = tmp_path / "linked_project"
    os.makedirs(target)
    descriptor_path, manifest = create_linked_descriptor(
        str(target), _channel(arr.shape), [[0, 8], [0, 9], [0, 10]],
        chunk_voxels=500)
    project = create_project(str(target), "linked", manifest)
    project.save()
    reopened = Project.load(str(target))
    assert reopened.dataset_manifest.format == "linked"
    assert reopened.volume().shape == (8, 9, 10)
