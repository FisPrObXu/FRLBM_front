"""Multiscale 3D features for CT attenuation data.

Default scales are expressed in voxels because no universal physical scale can
be inferred from a CT volume.  Callers that know a physical scale can pass
``sigma_m``; it is converted to anisotropic voxel sigmas using the dataset
spacing.  The scale used is always returned in the feature metadata.

Implemented features (NumPy/SciPy and optional CuPy paths produce the same
feature names):
  * raw intensity;
  * Gaussian smoothing at one or more scales;
  * scale-normalised Laplacian of Gaussian (LoG);
  * gradient magnitude (spacing-aware);
  * local mean and local variance at one window scale;
  * optional Hessian eigenvalues (3) and local entropy.

The function is only a feature extractor.  It does not label pores, minerals or
physical phases.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
from scipy import ndimage as ndi

from .gpu import import_cupy

FEATURE_DEFAULT_SIGMAS_M: Tuple[float, ...] = ()


@dataclass
class FeatureConfig:
    sigma_voxels: Tuple[float, ...] = (1.0, 2.0, 4.0)
    sigma_m: Optional[Tuple[float, ...]] = None
    window_voxels: float = 4.0
    window_m: Optional[float] = None
    include_hessian: bool = False
    include_entropy: bool = False
    standardize: bool = False
    dtype: str = "float32"

    def validate(self) -> None:
        sigmas = self.sigma_m if self.sigma_m is not None else self.sigma_voxels
        if not sigmas or any(float(v) <= 0 for v in sigmas):
            raise ValueError("At least a positive scale is required.")
        if self.window_voxels <= 0 and not self.window_m:
            raise ValueError("Local windows must be positive")
        if self.include_entropy and self.dtype != "float32":
            raise ValueError("entropy Current only float32 Support")

    def scales_voxels_zyx(self, spacing_m_xyz: Sequence[float]) -> List[Tuple[float, float, float]]:
        """Return per-scale (sigma_z, sigma_y, sigma_x) in voxels."""
        self.validate()
        dx, dy, dz = (float(v) for v in spacing_m_xyz)
        if min(dx, dy, dz) <= 0:
            raise ValueError("spacing_m_xyz must be positive")
        if self.sigma_m is not None:
            # sigma_m is an isotropic physical scale; anisotropic voxels get
            # different sigma in each axis.
            return [(float(s) / dz, float(s) / dy, float(s) / dx)
                    for s in self.sigma_m]
        return [(float(s), float(s), float(s)) for s in self.sigma_voxels]

    def window_voxels_zyx(self, spacing_m_xyz: Sequence[float]) -> Tuple[float, float, float]:
        if self.window_m is not None:
            dx, dy, dz = (float(v) for v in spacing_m_xyz)
            return (float(self.window_m) / dz, float(self.window_m) / dy,
                    float(self.window_m) / dx)
        return (float(self.window_voxels),) * 3

    def halo_zyx(self, spacing_m_xyz: Sequence[float]) -> Tuple[int, int, int]:
        scales = self.scales_voxels_zyx(spacing_m_xyz)
        max_sigma = max(max(s) for s in scales)
        win = max(self.window_voxels_zyx(spacing_m_xyz))
        radius = int(math.ceil(3.0 * max_sigma + 0.5 * win + 2.0))
        return (radius, radius, radius)


def feature_names(config: FeatureConfig, spacing_m_xyz: Sequence[float]) -> List[str]:
    names = ["intensity"]
    scales = config.scales_voxels_zyx(spacing_m_xyz)
    labels = (config.sigma_m if config.sigma_m is not None else config.sigma_voxels)
    for scale, label in zip(scales, labels):
        tag = _scale_tag(label)
        names += ["gaussian_sigma_%s" % tag, "log_sigma_%s" % tag]
    names += ["gradient_magnitude", "local_mean", "local_variance"]
    if config.include_hessian:
        names += ["hessian_eigenvalue_1", "hessian_eigenvalue_2",
                  "hessian_eigenvalue_3"]
    if config.include_entropy:
        names.append("local_entropy")
    return names


def _scale_tag(value: float) -> str:
    text = ("%.6g" % float(value)).replace(".", "p").replace("-", "m")
    return text


def _backend_array(cp, array: np.ndarray):
    return cp.asarray(array, dtype=cp.float32)


def _as_float32(array: np.ndarray) -> np.ndarray:
    return np.ascontiguousarray(array, dtype=np.float32)


def _cpu_features(gray: np.ndarray, config: FeatureConfig,
                  spacing_m_xyz: Sequence[float]) -> Tuple[np.ndarray, List[str]]:
    arr = _as_float32(gray)
    names: List[str] = ["intensity"]
    features: List[np.ndarray] = [arr]
    scales = config.scales_voxels_zyx(spacing_m_xyz)
    labels = config.sigma_m if config.sigma_m is not None else config.sigma_voxels
    for sigma, label in zip(scales, labels):
        tag = _scale_tag(label)
        smooth = ndi.gaussian_filter(arr, sigma=sigma, mode="nearest")
        log = ndi.gaussian_laplace(arr, sigma=sigma, mode="nearest")
        # Scale-normalised LoG: sigma^2 * Laplacian, using the geometric mean
        # voxel sigma so anisotropic scales remain comparable.
        log = log * float(np.prod(sigma) ** (2.0 / 3.0))
        features += [smooth, log]
        names += ["gaussian_sigma_%s" % tag, "log_sigma_%s" % tag]
    # Spacing-aware central differences on the first Gaussian-smoothed volume.
    if len(features) >= 3:
        base = features[1]
    else:
        base = arr
    dx, dy, dz = (float(v) for v in spacing_m_xyz)
    gy, gx = np.gradient(base, axis=(1, 2))
    gz = np.gradient(base, axis=0)
    grad = np.sqrt((gx / dx) ** 2 + (gy / dy) ** 2 + (gz / dz) ** 2)
    features.append(grad.astype(np.float32))
    names.append("gradient_magnitude")
    win = tuple(max(1, int(round(v))) for v in
                config.window_voxels_zyx(spacing_m_xyz))
    mean = ndi.uniform_filter(arr, size=win, mode="nearest")
    mean2 = ndi.uniform_filter(arr * arr, size=win, mode="nearest")
    var = np.maximum(mean2 - mean * mean, 0.0)
    features += [mean.astype(np.float32), var.astype(np.float32)]
    names += ["local_mean", "local_variance"]
    if config.include_hessian:
        # Hessian at the finest available scale, spacing-normalised.
        sigma = scales[0]
        hzz = ndi.gaussian_filter(arr, sigma=sigma, order=(2, 0, 0), mode="nearest") / (dz * dz)
        hyy = ndi.gaussian_filter(arr, sigma=sigma, order=(0, 2, 0), mode="nearest") / (dy * dy)
        hxx = ndi.gaussian_filter(arr, sigma=sigma, order=(0, 0, 2), mode="nearest") / (dx * dx)
        hzy = ndi.gaussian_filter(arr, sigma=sigma, order=(1, 1, 0), mode="nearest") / (dz * dy)
        hzx = ndi.gaussian_filter(arr, sigma=sigma, order=(1, 0, 1), mode="nearest") / (dz * dx)
        hyx = ndi.gaussian_filter(arr, sigma=sigma, order=(0, 1, 1), mode="nearest") / (dy * dx)
        # Compute eigenvalues in ZYX blocks to avoid a huge 6xN intermediate.
        shape = arr.shape
        eig = np.empty((3,) + shape, dtype=np.float32)
        for z in range(shape[0]):
            m = np.empty(shape[1:3] + (3, 3), dtype=np.float32)
            m[..., 0, 0] = hzz[z]
            m[..., 1, 1] = hyy[z]
            m[..., 2, 2] = hxx[z]
            m[..., 0, 1] = m[..., 1, 0] = hzy[z]
            m[..., 0, 2] = m[..., 2, 0] = hzx[z]
            m[..., 1, 2] = m[..., 2, 1] = hyx[z]
            eig[:, z] = np.linalg.eigvalsh(m).transpose(2, 0, 1)
        features += [eig[0], eig[1], eig[2]]
        names += ["hessian_eigenvalue_1", "hessian_eigenvalue_2",
                  "hessian_eigenvalue_3"]
    if config.include_entropy:
        # Local Shannon entropy from a small intensity histogram in a window.
        features.append(_local_entropy(arr, config.window_voxels_zyx(spacing_m_xyz)))
        names.append("local_entropy")
    stack = np.stack(features, axis=0).astype(np.float32, copy=False)
    if config.standardize:
        stack = _standardize(stack)
    return stack, names


def _gpu_features(cp, gray: np.ndarray, config: FeatureConfig,
                  spacing_m_xyz: Sequence[float]) -> Tuple[np.ndarray, List[str]]:
    from cupyx.scipy import ndimage as cndi

    arr = cp.asarray(gray, dtype=cp.float32)
    names: List[str] = ["intensity"]
    features = [arr]
    scales = config.scales_voxels_zyx(spacing_m_xyz)
    labels = config.sigma_m if config.sigma_m is not None else config.sigma_voxels
    for sigma, label in zip(scales, labels):
        tag = _scale_tag(label)
        smooth = cndi.gaussian_filter(arr, sigma=sigma, mode="nearest")
        log = cndi.gaussian_laplace(arr, sigma=sigma, mode="nearest")
        log = log * float(np.prod(sigma) ** (2.0 / 3.0))
        features += [smooth, log]
        names += ["gaussian_sigma_%s" % tag, "log_sigma_%s" % tag]
    base = features[1] if len(features) >= 3 else arr
    dx, dy, dz = (float(v) for v in spacing_m_xyz)
    gy, gx = cp.gradient(base, axis=(1, 2))
    gz = cp.gradient(base, axis=0)
    grad = cp.sqrt((gx / dx) ** 2 + (gy / dy) ** 2 + (gz / dz) ** 2)
    features.append(grad.astype(cp.float32))
    names.append("gradient_magnitude")
    win = tuple(max(1, int(round(v))) for v in
                config.window_voxels_zyx(spacing_m_xyz))
    mean = cndi.uniform_filter(arr, size=win, mode="nearest")
    mean2 = cndi.uniform_filter(arr * arr, size=win, mode="nearest")
    var = cp.maximum(mean2 - mean * mean, 0)
    features += [mean.astype(cp.float32), var.astype(cp.float32)]
    names += ["local_mean", "local_variance"]
    if config.include_hessian:
        sigma = scales[0]
        hzz = cndi.gaussian_filter(arr, sigma=sigma, order=(2, 0, 0), mode="nearest") / (dz * dz)
        hyy = cndi.gaussian_filter(arr, sigma=sigma, order=(0, 2, 0), mode="nearest") / (dy * dy)
        hxx = cndi.gaussian_filter(arr, sigma=sigma, order=(0, 0, 2), mode="nearest") / (dx * dx)
        hzy = cndi.gaussian_filter(arr, sigma=sigma, order=(1, 1, 0), mode="nearest") / (dz * dy)
        hzx = cndi.gaussian_filter(arr, sigma=sigma, order=(1, 0, 1), mode="nearest") / (dz * dx)
        hyx = cndi.gaussian_filter(arr, sigma=sigma, order=(0, 1, 1), mode="nearest") / (dy * dx)
        # cupy.linalg.eigvalsh accepts a stack of matrices; build it in one copy.
        m = cp.empty(arr.shape + (3, 3), dtype=cp.float32)
        m[..., 0, 0] = hzz
        m[..., 1, 1] = hyy
        m[..., 2, 2] = hxx
        m[..., 0, 1] = m[..., 1, 0] = hzy
        m[..., 0, 2] = m[..., 2, 0] = hzx
        m[..., 1, 2] = m[..., 2, 1] = hyx
        eig = cp.linalg.eigvalsh(m)
        features += [eig[..., 0], eig[..., 1], eig[..., 2]]
        names += ["hessian_eigenvalue_1", "hessian_eigenvalue_2",
                  "hessian_eigenvalue_3"]
    if config.include_entropy:
        # CuPy entropy is deliberately not guessed; use the CPU implementation
        # for this optional feature to keep values comparable.
        features.append(cp.asarray(_local_entropy(
            cp.asnumpy(arr), config.window_voxels_zyx(spacing_m_xyz))))
        names.append("local_entropy")
    stack = cp.stack(features, axis=0).astype(cp.float32)
    if config.standardize:
        mean = stack.mean(axis=(1, 2, 3), keepdims=True)
        std = stack.std(axis=(1, 2, 3), keepdims=True)
        stack = (stack - mean) / cp.maximum(std, 1e-6)
    return cp.asnumpy(stack), names


def _standardize(stack: np.ndarray) -> np.ndarray:
    mean = stack.mean(axis=(1, 2, 3), keepdims=True)
    std = stack.std(axis=(1, 2, 3), keepdims=True)
    return ((stack - mean) / np.maximum(std, 1e-6)).astype(np.float32)


def _local_entropy(arr: np.ndarray, window: Sequence[float], bins: int = 16) -> np.ndarray:
    """Approximate local entropy via intensity quantiles in a window.

    This is an exploratory feature, not a calibrated physical quantity.
    """
    arr = np.asarray(arr, dtype=np.float32)
    lo, hi = np.percentile(arr, [0.5, 99.5])
    if hi <= lo:
        return np.zeros_like(arr, dtype=np.float32)
    q = np.clip((arr - lo) / (hi - lo), 0, 1)
    levels = np.minimum((q * bins).astype(np.int16), bins - 1)
    # Count each level with a box filter, then compute -sum p log p.  This is
    # intentionally a coarse local histogram, not a texture classifier.
    size = tuple(max(1, int(round(float(v)))) for v in window)
    probs = []
    for level in range(bins):
        probs.append(ndi.uniform_filter((levels == level).astype(np.float32),
                                        size=size, mode="nearest"))
    p = np.stack(probs, axis=0)
    p = np.clip(p, 1e-12, 1.0)
    return (-np.sum(p * np.log(p), axis=0)).astype(np.float32)


def extract_features(gray: np.ndarray, spacing_m_xyz: Sequence[float],
                     config: Optional[FeatureConfig] = None,
                     backend: str = "auto",
                     allow_cpu_fallback: bool = True) -> Tuple[np.ndarray, List[str], Dict]:
    """Extract a (features, Z, Y, X) stack from a ZYX grayscale block.

    ``backend='auto'`` tries CUDA first and falls back to CPU.  A fallback is
    reported in the returned metadata; it is never hidden.
    """
    cfg = config or FeatureConfig()
    cfg.validate()
    arr = np.asarray(gray)
    if arr.ndim != 3 or any(v <= 0 for v in arr.shape):
        raise ValueError("gray must be non-empty 3D ZYX array")
    requested = str(backend).lower()
    if requested not in ("auto", "gpu", "cuda", "cpu"):
        raise ValueError("backend must be auto/gpu/cuda/cpu")
    info = {"requested_backend": requested, "backend": "cpu",
            "fallback": False, "warning": None,
            "spacing_m_xyz": [float(v) for v in spacing_m_xyz],
            "scales_voxels_zyx": [list(v) for v in cfg.scales_voxels_zyx(spacing_m_xyz)]}
    if requested in ("auto", "gpu", "cuda"):
        cp = import_cupy()
        if cp is not None:
            try:
                stack, names = _gpu_features(cp, arr, cfg, spacing_m_xyz)
                info["backend"] = "cupy"
                return stack, names, info
            except Exception as exc:  # noqa: BLE001
                if requested != "auto" or not allow_cpu_fallback:
                    raise
                info["fallback"] = True
                info["warning"] = "The CUDA feature failed and has been reversed: CPU: %s:%s" % (
                    type(exc).__name__, exc)
        else:
            if requested in ("gpu", "cuda") or not allow_cpu_fallback:
                raise RuntimeError("CUDA/CuPy not available; no retreat CPU allowed")
            info["fallback"] = True
            info["warning"] = "CUDA/CuPy not available, use CPU"
    stack, names = _cpu_features(arr, cfg, spacing_m_xyz)
    return stack, names, info
