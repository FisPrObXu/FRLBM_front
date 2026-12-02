"""Resource budgets for large-volume FRReact operations.

This module replaces arbitrary total-voxel import caps with explicit, measured
resource budgets.  A budget is a *planning* result, not a scientific limit: if
the caller supplies more RAM, disk or VRAM, the same volume can be processed
with a different chunk plan and the same geometry.

All sizes are bytes.  The functions are intentionally dependency-light so they
can be used by the GUI, CLI and tests without importing Qt or CuPy.
"""
from __future__ import annotations

import os
import shutil
from dataclasses import dataclass, field
from typing import Dict, Iterable, Optional, Sequence, Tuple

import numpy as np

try:  # psutil is optional at import time for the Dragonfly host environment
    import psutil  # type: ignore
except Exception:  # pragma: no cover - exercised only on stripped environments
    psutil = None


class ResourceError(RuntimeError):
    pass


def _safe_int(value, default=0) -> int:
    try:
        return int(value)
    except (TypeError, ValueError):
        return int(default)


def total_ram_bytes() -> int:
    if psutil is not None:
        try:
            return int(psutil.virtual_memory().total)
        except Exception:  # noqa: BLE001
            pass
    if os.name == "nt":
        try:
            import ctypes

            class MEMORYSTATUSEX(ctypes.Structure):
                _fields_ = [("dwLength", ctypes.c_ulong),
                            ("dwMemoryLoad", ctypes.c_ulong),
                            ("ullTotalPhys", ctypes.c_ulonglong),
                            ("ullAvailPhys", ctypes.c_ulonglong),
                            ("ullTotalPageFile", ctypes.c_ulonglong),
                            ("ullAvailPageFile", ctypes.c_ulonglong),
                            ("ullTotalVirtual", ctypes.c_ulonglong),
                            ("ullAvailVirtual", ctypes.c_ulonglong),
                            ("ullAvailExtendedVirtual", ctypes.c_ulonglong)]

            stat = MEMORYSTATUSEX()
            stat.dwLength = ctypes.sizeof(MEMORYSTATUSEX)
            ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(stat))
            return int(stat.ullTotalPhys)
        except Exception:  # noqa: BLE001
            return 0
    try:
        return int(os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_PHYS_PAGES"))
    except (AttributeError, OSError, ValueError):
        return 0


def available_ram_bytes() -> int:
    if psutil is not None:
        try:
            return int(psutil.virtual_memory().available)
        except Exception:  # noqa: BLE001
            pass
    total = total_ram_bytes()
    return int(total * 0.5) if total else 0


def cpu_count(logical: bool = True) -> int:
    if psutil is not None:
        try:
            return int(psutil.cpu_count(logical=logical) or os.cpu_count() or 1)
        except Exception:  # noqa: BLE001
            pass
    return int(os.cpu_count() or 1)


def disk_free_bytes(path: str) -> int:
    try:
        return int(shutil.disk_usage(os.path.abspath(path)).free)
    except OSError:
        return 0


def gpu_snapshot() -> Dict:
    """Return measured GPU facts without importing CuPy (which is optional)."""
    info = {"available": False, "name": None, "total_bytes": 0,
            "free_bytes": 0, "driver": None, "source": "pynvml"}
    try:
        import pynvml  # type: ignore

        pynvml.nvmlInit()
        handle = pynvml.nvmlDeviceGetHandleByIndex(0)
        mem = pynvml.nvmlDeviceGetMemoryInfo(handle)
        name = pynvml.nvmlDeviceGetName(handle)
        if isinstance(name, bytes):
            name = name.decode("utf-8", "replace")
        info.update({"available": True, "name": str(name),
                     "total_bytes": int(mem.total), "free_bytes": int(mem.free),
                     "driver": str(pynvml.nvmlSystemGetDriverVersion())})
        pynvml.nvmlShutdown()
    except Exception as exc:  # noqa: BLE001
        info["error"] = "%s: %s" % (type(exc).__name__, exc)
    return info


@dataclass(frozen=True)
class ResourceBudget:
    """Measured resources and the fraction reserved for working memory."""
    total_ram_bytes: int
    available_ram_bytes: int
    free_disk_bytes: int
    total_vram_bytes: int = 0
    free_vram_bytes: int = 0
    logical_cpus: int = 1
    physical_cpus: int = 1
    ram_fraction: float = 0.55
    vram_fraction: float = 0.55

    @property
    def ram_working_bytes(self) -> int:
        base = min(int(self.available_ram_bytes * self.ram_fraction),
                   int(self.total_ram_bytes * self.ram_fraction))
        return max(0, base)

    @property
    def vram_working_bytes(self) -> int:
        if self.free_vram_bytes <= 0:
            return 0
        return max(0, int(self.free_vram_bytes * self.vram_fraction))

    def to_dict(self) -> Dict:
        return {
            "total_ram_bytes": int(self.total_ram_bytes),
            "available_ram_bytes": int(self.available_ram_bytes),
            "free_disk_bytes": int(self.free_disk_bytes),
            "total_vram_bytes": int(self.total_vram_bytes),
            "free_vram_bytes": int(self.free_vram_bytes),
            "logical_cpus": int(self.logical_cpus),
            "physical_cpus": int(self.physical_cpus),
            "ram_fraction": float(self.ram_fraction),
            "vram_fraction": float(self.vram_fraction),
            "ram_working_bytes": int(self.ram_working_bytes),
            "vram_working_bytes": int(self.vram_working_bytes),
        }


def measure_budget(output_path: Optional[str] = None,
                   ram_fraction: float = 0.55,
                   vram_fraction: float = 0.55) -> ResourceBudget:
    gpu = gpu_snapshot()
    return ResourceBudget(
        total_ram_bytes=total_ram_bytes(),
        available_ram_bytes=available_ram_bytes(),
        free_disk_bytes=disk_free_bytes(output_path or os.getcwd()),
        total_vram_bytes=_safe_int(gpu.get("total_bytes")),
        free_vram_bytes=_safe_int(gpu.get("free_bytes")),
        logical_cpus=cpu_count(True),
        physical_cpus=cpu_count(False),
        ram_fraction=max(0.05, min(0.9, float(ram_fraction))),
        vram_fraction=max(0.05, min(0.9, float(vram_fraction))),
    )


def estimate_array_bytes(shape_zyx: Sequence[int], itemsize: int) -> int:
    return int(np.prod([int(v) for v in shape_zyx], dtype=np.int64) * int(itemsize))


def plan_worker_count(budget: ResourceBudget, per_worker_bytes: int,
                      requested: Optional[int] = None,
                      hard_max: Optional[int] = None) -> int:
    """Choose workers from RAM/CPU measurements, never from a fixed voxel cap."""
    if per_worker_bytes <= 0:
        raise ResourceError("per_worker_bytes must be positive")
    by_ram = int(budget.ram_working_bytes // per_worker_bytes) if budget.ram_working_bytes else 1
    by_cpu = max(1, int(budget.physical_cpus))
    limit = max(1, min(by_ram, by_cpu))
    if hard_max is not None:
        limit = min(limit, max(1, int(hard_max)))
    if requested is not None:
        limit = min(limit, max(1, int(requested)))
    return max(1, int(limit))


def choose_chunk_shape(shape_zyx: Sequence[int], budget: ResourceBudget,
                       bytes_per_voxel: int,
                       halo_zyx: Sequence[int] = (0, 0, 0),
                       requested: Optional[Sequence[int]] = None,
                       min_chunk: int = 8) -> Tuple[int, int, int]:
    """Choose a chunk shape that fits the measured RAM budget.

    The returned shape never changes the requested volume: callers tile the full
    shape with these chunks and add halos only for neighborhood computations.
    A user-provided shape is respected if it fits; otherwise a clear
    ``ResourceError`` is raised instead of silently shrinking the ROI.
    """
    shape = tuple(max(1, int(v)) for v in shape_zyx)
    halo = tuple(max(0, int(v)) for v in halo_zyx)
    if len(shape) != 3 or len(halo) != 3:
        raise ResourceError("shape_zyx and halo_zyx shall be 3 items each")
    if bytes_per_voxel <= 0:
        raise ResourceError("bytes_per_voxel must be positive")
    working = budget.ram_working_bytes
    if working <= 0:
        working = 512 * 1024 * 1024  # conservative fallback when unknown
    max_core_voxels = max(1, int(working // max(1, bytes_per_voxel)))
    if requested is not None:
        req = tuple(max(1, int(v)) for v in requested)
        if len(req) != 3:
            raise ResourceError("requested chunk has to be ZYX three")
        req = tuple(min(req[i], shape[i]) for i in range(3))
        req_vox = int(np.prod([req[i] + 2 * halo[i] for i in range(3)]))
        if req_vox * bytes_per_voxel > working:
            raise ResourceError(
                "The requested fraction %s (including halo) requires approximately %.2f GiB, exceeding the current working memory budget %.2f GiB;"
                "Please reduce the fraction or release memory. The program will not be silently reduced by ROI."
                % (req, req_vox * bytes_per_voxel / 2**30, working / 2**30))
        return req
    # Prefer near-cubic chunks, then scale down the longest axis until it fits.
    side = max(1, int(round(max_core_voxels ** (1.0 / 3.0))))
    chunk = [min(shape[i], max(min_chunk, side)) for i in range(3)]
    def padded_voxels(c):
        return int(np.prod([c[i] + 2 * halo[i] for i in range(3)]))
    order = sorted(range(3), key=lambda i: shape[i], reverse=True)
    while padded_voxels(chunk) * bytes_per_voxel > working:
        changed = False
        for axis in order:
            if chunk[axis] > 1:
                chunk[axis] = max(1, chunk[axis] // 2)
                changed = True
                if padded_voxels(chunk) * bytes_per_voxel <= working:
                    break
        if not changed:
            raise ResourceError("Even 1 body segment exceeds the memory budget; it cannot be safely handled")
    return tuple(int(v) for v in chunk)


@dataclass
class ChunkPlan:
    shape_zyx: Tuple[int, int, int]
    chunk_zyx: Tuple[int, int, int]
    halo_zyx: Tuple[int, int, int] = (0, 0, 0)
    bytes_per_voxel: int = 4

    def __post_init__(self):
        self.shape_zyx = tuple(int(v) for v in self.shape_zyx)
        self.chunk_zyx = tuple(int(v) for v in self.chunk_zyx)
        self.halo_zyx = tuple(int(v) for v in self.halo_zyx)
        if len(self.shape_zyx) != 3 or len(self.chunk_zyx) != 3 or len(self.halo_zyx) != 3:
            raise ResourceError("shape/chunk/halo must be 3 items each")
        if any(v <= 0 for v in self.shape_zyx) or any(v <= 0 for v in self.chunk_zyx):
            raise ResourceError("shape/chunk must be positive")
        if any(v < 0 for v in self.halo_zyx):
            raise ResourceError("halo cannot be negative")
        if any(self.chunk_zyx[i] > self.shape_zyx[i] for i in range(3)):
            raise ResourceError("chunk cannot be greater than shape: %s > %s"
                                % (self.chunk_zyx, self.shape_zyx))

    @property
    def grid_zyx(self) -> Tuple[int, int, int]:
        return tuple((self.shape_zyx[i] + self.chunk_zyx[i] - 1) // self.chunk_zyx[i]
                     for i in range(3))

    @property
    def count(self) -> int:
        g = self.grid_zyx
        return int(g[0] * g[1] * g[2])

    @property
    def max_padded_voxels(self) -> int:
        return int(np.prod([min(self.chunk_zyx[i] + 2 * self.halo_zyx[i],
                                self.shape_zyx[i] + 2 * self.halo_zyx[i])
                            for i in range(3)]))

    def core_bounds(self, index_zyx: Sequence[int]) -> Tuple[Tuple[int, int], ...]:
        idx = tuple(int(v) for v in index_zyx)
        if len(idx) != 3:
            raise ResourceError("chunk index must be 3 items")
        grid = self.grid_zyx
        if any(idx[i] < 0 or idx[i] >= grid[i] for i in range(3)):
            raise ResourceError("chunk index Crossing Border: %s / grid = %s" % (idx, grid))
        return tuple((idx[i] * self.chunk_zyx[i],
                      min(self.shape_zyx[i], (idx[i] + 1) * self.chunk_zyx[i]))
                     for i in range(3))

    def halo_bounds(self, index_zyx: Sequence[int]) -> Tuple[Tuple[int, int], ...]:
        core = self.core_bounds(index_zyx)
        return tuple((max(0, core[i][0] - self.halo_zyx[i]),
                      min(self.shape_zyx[i], core[i][1] + self.halo_zyx[i]))
                     for i in range(3))

    def chunks(self):
        g = self.grid_zyx
        for z in range(g[0]):
            for y in range(g[1]):
                for x in range(g[2]):
                    yield (z, y, x)

    def to_dict(self) -> Dict:
        return {"schema": "ctpro.chunk_plan/1",
                "shape_zyx": list(self.shape_zyx),
                "chunk_zyx": list(self.chunk_zyx),
                "halo_zyx": list(self.halo_zyx),
                "grid_zyx": list(self.grid_zyx),
                "chunk_count": self.count,
                "bytes_per_voxel": int(self.bytes_per_voxel),
                "max_padded_voxels": self.max_padded_voxels,
                "index_convention": "half-open core; halo clipped to volume",
                "chunk_order": "z-major, then y, then x"}


def output_capacity_check(output_dir: str, planned_bytes: int,
                          reserve_fraction: float = 0.10) -> Dict:
    free = disk_free_bytes(output_dir)
    reserve = int(max(0, planned_bytes) * (1.0 + max(0.0, float(reserve_fraction))))
    if free and reserve > free:
        raise ResourceError(
            "The output is expected to require %d bytes (with %.0f %% residual amount) with only %d bytes left on the target disk: %s"
            % (reserve, reserve_fraction * 100, free, output_dir))
    return {"output_dir": os.path.abspath(output_dir), "planned_bytes": int(planned_bytes),
            "reserve_fraction": float(reserve_fraction), "free_bytes": int(free),
            "ok": True}


def budget_report(budget: ResourceBudget, plan: Optional[ChunkPlan] = None) -> Dict:
    out = budget.to_dict()
    if plan is not None:
        out["chunk_plan"] = plan.to_dict()
        out["estimated_padded_bytes"] = int(plan.max_padded_voxels * plan.bytes_per_voxel)
        out["fits_ram_working_set"] = bool(
            plan.max_padded_voxels * plan.bytes_per_voxel <= max(1, budget.ram_working_bytes))
    return out
