"""GPU selection policy: never silently fall back to a non-preferred CUDA GPU."""
import pytest

from frreact_workbench.ase.gpu import select_cuda_device


def test_preferred_name_selects_exact_cuda_device():
    devices = [
        {"index": 0, "name": "NVIDIA GeForce RTX 3050", "total_bytes": 8 << 30},
        {"index": 1, "name": "NVIDIA GeForce RTX 4070 Ti", "total_bytes": 12 << 30},
    ]
    selected = select_cuda_device(devices, "NVIDIA GeForce RTX 4070 Ti")
    assert selected["index"] == 1


def test_missing_preference_raises_instead_of_using_another_gpu():
    devices = [{"index": 0, "name": "NVIDIA GeForce RTX 3050", "total_bytes": 8 << 30}]
    with pytest.raises(RuntimeError):
        select_cuda_device(devices, "NVIDIA GeForce RTX 4070 Ti")


def test_no_preference_uses_largest_memory_then_lowest_index():
    devices = [
        {"index": 0, "name": "GPU A", "total_bytes": 8 << 30},
        {"index": 1, "name": "GPU B", "total_bytes": 12 << 30},
        {"index": 2, "name": "GPU C", "total_bytes": 12 << 30},
    ]
    assert select_cuda_device(devices, "")["index"] == 1
