"""Optional CuPy backend with a project-local CUDA runtime bootstrap.

The workstation may have the NVIDIA driver but no system CUDA Toolkit.  CuPy
can still use the CUDA runtime/NVRTC DLLs installed inside the project venv.
CuPy's Windows bootstrap tries to register a guessed CUDA ``bin`` directory and
raises if it is absent; this module registers the actual wheel directories and
temporarily ignores only that missing-path error during import.

Nothing outside the active Python environment is modified.  If CuPy or a real
CUDA device is unavailable, callers must fall back to CPU and record that fact.
"""
from __future__ import annotations

import glob
import os
from typing import Dict, List, Optional

_CUPY = None
_ERROR: Optional[str] = None
_CUDA_DIRS: List[str] = []
_HANDLES: List[object] = []
_BOOTSTRAPPED = False
_SELECTED_DEVICE: Optional[int] = None
_SELECTED_NAME: Optional[str] = None
PREFERRED_GPU_ENV = "FRREACT_GPU_PREFERRED_NAME"


def _local_cuda_dirs() -> List[str]:
    try:
        import site
        roots = []
        for base in [os.path.dirname(os.path.dirname(os.__file__))] + list(site.getsitepackages()):
            candidate = os.path.join(base, "nvidia")
            if os.path.isdir(candidate):
                roots.append(candidate)
        dirs = set()
        for root in roots:
            for path in glob.glob(os.path.join(root, "**", "*.dll"), recursive=True):
                dirs.add(os.path.dirname(path))
        return sorted(dirs)
    except Exception:  # noqa: BLE001
        return []


def _bootstrap_dll_paths() -> None:
    global _BOOTSTRAPPED, _CUDA_DIRS
    if _BOOTSTRAPPED:
        return
    _BOOTSTRAPPED = True
    dirs = _local_cuda_dirs()
    _CUDA_DIRS = dirs
    if not dirs:
        return
    # NVRTC loads its builtins through the legacy DLL search path in some
    # CuPy/Windows combinations, so prepend both PATH and add_dll_directory.
    os.environ["PATH"] = os.pathsep.join(dirs) + os.pathsep + os.environ.get("PATH", "")
    for path in dirs:
        try:
            _HANDLES.append(os.add_dll_directory(path))
        except OSError:
            pass


def _preferred_gpu_name() -> str:
    return (os.environ.get(PREFERRED_GPU_ENV)
            or os.environ.get("FRLBM_GPU_PREFERRED_NAME")
            or os.environ.get("CTPRO_GPU_PREFERRED_NAME")
            or "").strip()


def _cuda_device_names(cp) -> List[Dict]:
    devices = []
    for index in range(int(cp.cuda.runtime.getDeviceCount())):
        props = cp.cuda.runtime.getDeviceProperties(index)
        name = props.get("name", b"")
        if isinstance(name, bytes):
            name = name.decode("utf-8", "replace")
        devices.append({"index": index, "name": str(name),
                        "total_bytes": int(props.get("totalGlobalMem", 0))})
    return devices


def select_cuda_device(devices: List[Dict], preferred_name: str = "") -> Dict:
    """Choose a CUDA device, rejecting a missing explicit preference.

    This function is pure so it can be tested without a GPU.  A non-empty
    preferred name must match exactly one CUDA device; otherwise using another
    GPU silently would violate the workstation policy.  With no preference,
    the device with the largest dedicated memory is selected (tie: lowest
    index), which prefers a discrete NVIDIA GPU over a smaller one.
    """
    if not devices:
        raise RuntimeError("No visible CUDA device")
    preferred = str(preferred_name or "").strip().lower()
    if preferred:
        matches = [d for d in devices if preferred in str(d["name"]).lower()]
        if not matches:
            raise RuntimeError(
                "No preferred CUDA device %r found; visible device = %s. No other GPU will be used silently."
                % (preferred_name, [d["name"] for d in devices]))
        return max(matches, key=lambda d: (d["total_bytes"], -d["index"]))
    return max(devices, key=lambda d: (d["total_bytes"], -d["index"]))


def import_cupy():
    """Import CuPy once, returning ``None`` with a recorded reason on failure."""
    global _CUPY, _ERROR
    if _CUPY is not None:
        return _CUPY
    if _ERROR is not None:
        return None
    _bootstrap_dll_paths()
    real_add = os.add_dll_directory

    def _safe_add(path):
        # CuPy guesses ``<nvcc-root>/bin``; Dragonfly's nvcc lives in libs and
        # that guessed directory may not exist.  Missing guesses are harmless
        # because the actual wheel directories were registered above.
        try:
            return real_add(path)
        except FileNotFoundError:
            return None

    os.add_dll_directory = _safe_add  # type: ignore[assignment]
    try:
        import cupy as cp  # type: ignore

        # Force device initialization and select the configured GPU before any
        # feature kernel runs.  Never rely on CUDA's implicit device 0.
        devices = _cuda_device_names(cp)
        selected = select_cuda_device(devices, _preferred_gpu_name())
        cp.cuda.Device(int(selected["index"])).use()
        global _SELECTED_DEVICE, _SELECTED_NAME
        _SELECTED_DEVICE = int(selected["index"])
        _SELECTED_NAME = str(selected["name"])
        cp.zeros((1,), dtype=cp.float32)
        _CUPY = cp
        _ERROR = None
        return _CUPY
    except Exception as exc:  # noqa: BLE001
        _ERROR = "%s: %s" % (type(exc).__name__, exc)
        _CUPY = None
        return None
    finally:
        os.add_dll_directory = real_add  # type: ignore[assignment]


def cupy_status() -> Dict:
    cp = import_cupy()
    if cp is None:
        return {"available": False, "backend": "cpu", "error": _ERROR,
                "cuda_dirs": list(_CUDA_DIRS)}
    try:
        device = int(cp.cuda.runtime.getDevice())
        props = cp.cuda.runtime.getDeviceProperties(device)
        name = props.get("name", b"")
        if isinstance(name, bytes):
            name = name.decode("utf-8", "replace")
        free, total = cp.cuda.runtime.memGetInfo()
        return {"available": True, "backend": "cupy", "name": str(name),
                "device": device,
                "preferred_name": _preferred_gpu_name() or None,
                "selection": "preferred" if _preferred_gpu_name() else "largest_memory",
                "free_bytes": int(free), "total_bytes": int(total),
                "runtime_version": int(cp.cuda.runtime.runtimeGetVersion()),
                "cupy_version": str(cp.__version__),
                "cuda_dirs": list(_CUDA_DIRS), "error": None}
    except Exception as exc:  # noqa: BLE001
        return {"available": False, "backend": "cpu",
                "error": "%s: %s" % (type(exc).__name__, exc),
                "cuda_dirs": list(_CUDA_DIRS)}


def require_cupy():
    cp = import_cupy()
    if cp is None:
        raise RuntimeError("CUDA/CuPy Not available: %s" % _ERROR)
    return cp


def release_gpu_cache() -> None:
    cp = _CUPY
    if cp is not None:
        try:
            cp.get_default_memory_pool().free_all_blocks()
            cp.get_default_pinned_memory_pool().free_all_blocks()
        except Exception:  # noqa: BLE001
            pass
