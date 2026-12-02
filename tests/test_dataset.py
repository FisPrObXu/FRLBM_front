import numpy as np
import pytest

from frreact_workbench.core.dataset import DatasetError, DatasetManifest, Volume


def test_manifest_rejects_bad_values():
    with pytest.raises(DatasetError):
        DatasetManifest(dataset_id="x", path="a", format="raw", dtype="uint16",
                        endianness="<", header_bytes=0, shape_zyx=(0, 1, 1),
                        order="C", spacing_m_xyz=(1, 1, 1)).validate()
    with pytest.raises(DatasetError):
        DatasetManifest(dataset_id="x", path="a", format="raw", dtype="uint16",
                        endianness="<", header_bytes=0, shape_zyx=(2, 2, 2),
                        order="C", spacing_m_xyz=(1, 0, 1)).validate()
    with pytest.raises(DatasetError):
        DatasetManifest(dataset_id="x", path="a", format="raw", dtype="uint16",
                        endianness="<", header_bytes=0, shape_zyx=(2, 2, 2),
                        order="C", spacing_m_xyz=(1, 1, 1),
                        spacing_evidence="guessed").validate()
    with pytest.raises(DatasetError):
        DatasetManifest(dataset_id="x", path="a", format="raw", dtype="uint16",
                        endianness="<", header_bytes=0, shape_zyx=(2, 2, 2),
                        order="F", spacing_m_xyz=(1, 1, 1)).validate()


def test_volume_reads_memmap_without_copying(synthetic_volume):
    volume = Volume(synthetic_volume["manifest"])
    assert volume.shape == synthetic_volume["shape"]
    block = volume.read(0, 2, 0, 3, 0, 4)
    assert block.shape == (2, 3, 4)
    assert np.array_equal(block, synthetic_volume["array"][0:2, 0:3, 0:4])
    assert volume.slice_xy(5).shape == (20, 16)
    assert volume.slice_xz(5).shape == (12, 16)
    assert volume.slice_yz(5).shape == (12, 20)


def test_volume_rejects_out_of_bounds(synthetic_volume):
    volume = Volume(synthetic_volume["manifest"])
    with pytest.raises(DatasetError):
        volume.read(0, 13, 0, 2, 0, 2)


def test_manifest_roundtrip(tmp_path, synthetic_volume):
    man = synthetic_volume["manifest"]
    path = tmp_path / "dataset_manifest.json"
    man.save(str(path))
    loaded = DatasetManifest.load(str(path))
    assert loaded.shape_zyx == man.shape_zyx
    assert loaded.spacing_m_xyz == man.spacing_m_xyz
    assert loaded.spacing_evidence == "assumed"
    assert loaded.expected_bytes == man.expected_bytes


def test_size_mismatch_is_detected(tmp_path, synthetic_volume):
    bad = DatasetManifest.from_dict(synthetic_volume["manifest"].to_dict())
    bad.shape_zyx = (13, 20, 16)
    with pytest.raises(DatasetError):
        Volume(bad)


def test_histogram_sums_to_voxel_count(synthetic_volume):
    volume = Volume(synthetic_volume["manifest"])
    counts, edges = volume.histogram(bins=64)
    assert counts.sum() == int(np.prod(synthetic_volume["shape"]))
    assert edges.size == 65


def test_node_span_differs_from_voxel_support(synthetic_volume):
    man = synthetic_volume["manifest"]
    nz, ny, nx = man.shape
    support = man.voxel_support_m_xyz()
    span = man.node_span_m_xyz()
    assert support[0] > span[0]
    assert abs(support[0] - nx * man.spacing_m_xyz[0]) < 1e-15
    assert abs(span[0] - (nx - 1) * man.spacing_m_xyz[0]) < 1e-15
