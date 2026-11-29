"""Grayscale histogram analysis: peaks, Multi-Otsu, 1-D GMM, uncertainty bands.

Only recommendations are produced here. Nothing is classified as a mineral.
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
from scipy.ndimage import gaussian_filter1d
from scipy.signal import find_peaks

DEFAULT_THRESHOLD_BINS = 256


@dataclass
class Histogram:
    counts: np.ndarray
    edges: np.ndarray

    def __post_init__(self) -> None:
        self.counts = np.asarray(self.counts, dtype=np.int64)
        self.edges = np.asarray(self.edges, dtype=float)
        if self.counts.size + 1 != self.edges.size:
            raise ValueError("The length of counts shall be equal to the length of edges less 1")

    @property
    def centers(self) -> np.ndarray:
        return 0.5 * (self.edges[:-1] + self.edges[1:])

    @property
    def total(self) -> int:
        return int(self.counts.sum())

    @property
    def lo(self) -> float:
        return float(self.edges[0])

    @property
    def hi(self) -> float:
        return float(self.edges[-1])

    def smoothed(self, sigma_bins: float = 2.0) -> np.ndarray:
        return gaussian_filter1d(self.counts.astype(float), sigma=max(0.0, sigma_bins))

    def to_dict(self) -> Dict:
        return {"counts": self.counts.tolist(), "edges": self.edges.tolist()}

    @classmethod
    def from_dict(cls, d: Dict) -> "Histogram":
        return cls(np.asarray(d["counts"]), np.asarray(d["edges"]))


def _coarsen(hist: Histogram, bins: int) -> Histogram:
    """Rebin an integer histogram down to at most ``bins`` bins for threshold search."""
    if hist.counts.size <= bins:
        return hist
    edges = np.linspace(hist.lo, hist.hi, bins + 1)
    idx = np.clip(np.digitize(hist.centers, edges) - 1, 0, bins - 1)
    counts = np.bincount(idx, weights=hist.counts, minlength=bins).astype(np.int64)
    return Histogram(counts, edges)


def _cumulative(counts: np.ndarray):
    p = counts.astype(float)
    total = p.sum()
    if total <= 0:
        raise ValueError("Histogram is empty")
    p /= total
    idx = np.arange(p.size, dtype=float)
    w = np.cumsum(p)
    s = np.cumsum(p * idx)
    return p, w, s


def _segment_moments(w: np.ndarray, s: np.ndarray, i: int, j: int) -> Tuple[float, float]:
    wi = w[j - 1] - (w[i - 1] if i > 0 else 0.0)
    si = s[j - 1] - (s[i - 1] if i > 0 else 0.0)
    return wi, si


def multi_otsu(hist: Histogram, classes: int = 3,
               bins: int = DEFAULT_THRESHOLD_BINS) -> Dict:
    """Exact Multi-Otsu thresholds (Liao et al. dynamic programming) on the histogram.

    Returns thresholds in gray units plus the between-class variance score.
    """
    if classes < 2:
        raise ValueError("classes must > = 2")
    h = _coarsen(hist, bins)
    p, w, s = _cumulative(h.counts)
    L = p.size
    w = w.tolist()
    s = s.tolist()
    neg = -1e300
    dp = [[neg] * (L + 1) for _ in range(classes + 1)]
    prev = [[0] * (L + 1) for _ in range(classes + 1)]
    dp[0][0] = 0.0
    for k in range(1, classes + 1):
        dpk, dpk1, prevk = dp[k], dp[k - 1], prev[k]
        for i in range(k, L + 1):
            best = neg
            arg = -1
            for j in range(k - 1, i):
                base = dpk1[j]
                if base <= neg:
                    continue
                wi = w[i - 1] - (w[j - 1] if j > 0 else 0.0)
                if wi <= 0.0:
                    continue
                si = s[i - 1] - (s[j - 1] if j > 0 else 0.0)
                score = base + si * si / wi
                if score > best:
                    best = score
                    arg = j
            dpk[i] = best
            prevk[i] = arg
    if dp[classes][L] <= neg:
        raise ValueError("Multi - Otsu solver failed (heavy map degraded)")
    bounds = []
    i = L
    for k in range(classes, 0, -1):
        j = prev[k][i]
        bounds.append(j)
        i = j
    bounds = sorted(bounds[:-1])  # drop the 0 start, keep interior cuts
    if len(bounds) != classes - 1 or len(set(bounds)) != classes - 1:
        raise ValueError(
            "Multi - Otsu received only one threshold for %d, %d; histograms are degraded or not sufficiently greyscale,"
            "There is no silent reduction in the number of categories." % (len(set(bounds)), classes - 1))
    thresholds = [float(h.edges[j]) for j in bounds]
    total_w = w[L - 1]
    mu_t = s[L - 1] / total_w
    # between-class variance for reporting
    var = 0.0
    start = 0
    cuts = bounds + [L]
    for cut in cuts:
        wi = w[cut - 1] - (w[start - 1] if start > 0 else 0.0)
        si = s[cut - 1] - (s[start - 1] if start > 0 else 0.0)
        if wi > 0:
            mu = si / wi
            var += wi * (mu - mu_t) ** 2
        start = cut
    return {
        "method": "multi_otsu",
        "classes": classes,
        "thresholds": thresholds,
        "between_class_variance": float(var),
        "search_bins": int(h.counts.size),
    }


def gmm_1d(hist: Histogram, components: int = 3, max_iter: int = 300,
           tol: float = 1e-10, seed: int = 0) -> Dict:
    """Deterministic 1-D Gaussian mixture fitted to histogram bin weights."""
    if components < 2:
        raise ValueError("components must > = 2")
    x = hist.centers
    weights = hist.counts.astype(float)
    if weights.sum() <= 0:
        raise ValueError("Histogram is empty")
    keep = weights > 0
    x = x[keep]
    weights = weights[keep]
    total = weights.sum()
    order = np.argsort(x)
    x = x[order]
    weights = weights[order]
    cum = np.cumsum(weights) / total
    bin_width = max((hist.hi - hist.lo) / max(1.0, float(hist.counts.size - 1)), 1e-9)
    means_list, sigma_list, mix_list = [], [], []
    prev = 0.0
    for k in range(components):
        upper = (k + 1.0) / components
        lo_idx = int(np.searchsorted(cum, prev, side="left"))
        hi_idx = int(np.searchsorted(cum, upper, side="right"))
        seg_w = weights[lo_idx:hi_idx]
        seg_x = x[lo_idx:hi_idx]
        if seg_w.size == 0 or seg_w.sum() <= 0:
            means_list.append(float(x[min(lo_idx, x.size - 1)]))
            sigma_list.append(max(bin_width, 0.5 * bin_width * components))
            mix_list.append(1.0 / components)
        else:
            mu = float((seg_x * seg_w).sum() / seg_w.sum())
            var = float((seg_w * (seg_x - mu) ** 2).sum() / seg_w.sum())
            means_list.append(mu)
            sigma_list.append(max(math.sqrt(var), bin_width))
            mix_list.append(float(seg_w.sum() / total))
        prev = upper
    means = np.asarray(means_list, dtype=float)
    sigma = np.asarray(sigma_list, dtype=float)
    mix = np.asarray(mix_list, dtype=float)
    mix = mix / mix.sum()
    prev_ll = -np.inf
    ll = -np.inf
    it = 0
    for it in range(1, max_iter + 1):
        # E step
        comp = np.zeros((components, x.size))
        for k in range(components):
            var = max(sigma[k] ** 2, 1e-12)
            comp[k] = mix[k] * np.exp(-0.5 * (x - means[k]) ** 2 / var) / np.sqrt(2 * np.pi * var)
        denom = comp.sum(axis=0)
        denom[denom <= 0] = 1e-300
        resp = comp / denom
        # M step
        nk = (resp * weights).sum(axis=1)
        nk[nk <= 0] = 1e-12
        means = (resp * weights * x).sum(axis=1) / nk
        var = (resp * weights * (x - means[:, None]) ** 2).sum(axis=1) / nk
        sigma = np.sqrt(np.maximum(var, 1e-12))
        mix = nk / nk.sum()
        ll = float(np.log(denom).dot(weights) / total)
        if abs(ll - prev_ll) < tol:
            break
        prev_ll = ll
    order = np.argsort(means)
    means = means[order]
    sigma = sigma[order]
    mix = mix[order]
    boundaries = []
    for k in range(components - 1):
        boundaries.append(float(_gmm_boundary(means[k], sigma[k], mix[k],
                                              means[k + 1], sigma[k + 1], mix[k + 1])))
    if len(boundaries) != components - 1 or any(
            b <= a for a, b in zip(boundaries, boundaries[1:])):
        raise ValueError("GMM Boundary is not a strict incremental %d threshold: %s"
                         % (components - 1, boundaries))
    return {
        "method": "gmm_1d",
        "components": components,
        "means": [float(v) for v in means],
        "sigmas": [float(v) for v in sigma],
        "weights": [float(v) for v in mix],
        "thresholds": boundaries,
        "log_likelihood": ll,
        "iterations": it,
    }


def _gmm_boundary(m1: float, s1: float, w1: float,
                  m2: float, s2: float, w2: float) -> float:
    """Gray value where the two component posteriors are equal (bisection)."""
    def log_ratio(v: float) -> float:
        return (np.log(max(w1, 1e-300)) - 0.5 * ((v - m1) / s1) ** 2 - np.log(s1)
                - (np.log(max(w2, 1e-300)) - 0.5 * ((v - m2) / s2) ** 2 - np.log(s2)))
    lo, hi = min(m1, m2), max(m1, m2)
    if lo == hi:
        return float(lo)
    f_lo, f_hi = log_ratio(lo), log_ratio(hi)
    if f_lo * f_hi > 0:
        return float(0.5 * (m1 + m2))
    for _ in range(80):
        mid = 0.5 * (lo + hi)
        f_mid = log_ratio(mid)
        if abs(f_mid) < 1e-12:
            return float(mid)
        if f_lo * f_mid <= 0:
            hi = mid
        else:
            lo = mid
            f_lo = f_mid
    return float(0.5 * (lo + hi))


def detect_peaks(hist: Histogram, smooth_sigma: float = 2.0,
                 min_prominence_fraction: float = 0.02) -> List[Dict]:
    smoothed = hist.smoothed(smooth_sigma)
    if smoothed.max() <= 0:
        return []
    prom = max(1e-9, min_prominence_fraction * float(smoothed.max()))
    idx, props = find_peaks(smoothed, prominence=prom)
    peaks = []
    for i, p in zip(idx, props["prominences"]):
        peaks.append({
            "gray": float(hist.centers[i]),
            "height": float(smoothed[i]),
            "prominence": float(p),
            "relative_height": float(smoothed[i] / smoothed.max()),
        })
    peaks.sort(key=lambda d: d["gray"])
    return peaks


def uncertain_band(thresholds: Sequence[float], sigma: float) -> List[Dict]:
    band = []
    half = max(1.0, float(sigma))
    for t in thresholds:
        band.append({"threshold": float(t),
                     "gray_min": float(t - half),
                     "gray_max": float(t + half)})
    return band


def normalize_integer_thresholds(thresholds: Sequence[float], classes: int,
                                 lo: float, hi: float) -> List[int]:
    """Return exactly ``classes-1`` strictly increasing integer boundaries.

    A threshold ``t`` means the lower class is ``gray < t`` and the upper class
    starts at ``gray >= t`` (half-open).  Algorithm output that cannot provide
    the requested number of unique integer boundaries is an error, never a
    silent class reduction.
    """
    if classes < 2:
        raise ValueError("classes must > = 2")
    expected = classes - 1
    if len(thresholds) != expected:
        raise ValueError("%d threshold is required, algorithm returns %d: %s"
                         % (expected, len(thresholds), list(thresholds)))
    lo_i = int(math.floor(float(lo)))
    hi_i = int(math.ceil(float(hi)))
    cuts = []
    for value in thresholds:
        t = int(math.ceil(float(value)))
        t = max(lo_i, min(hi_i, t))
        cuts.append(t)
    if any(b <= a for a, b in zip(cuts, cuts[1:])):
        raise ValueError("Threshold is not a rigid integer: %s" % cuts)
    upper = hi_i + 1 if hi_i > 0 and (hi_i & (hi_i + 1)) == 0 else hi_i
    if cuts and (cuts[0] <= lo_i or cuts[-1] >= upper):
        raise ValueError("Thresholds must be in the active greyscale area [%d, %d): %s"
                         % (lo_i, upper, cuts))
    return cuts


def integer_phase_ranges(thresholds: Sequence[int],
                         lo: float, hi: float) -> List[Tuple[float, float]]:
    """Half-open [lo, t1), [t1, t2), ..., [tN-1, hi+1).

    ``hi`` is the maximum observed integer value (for uint16, 65535), so the
    exclusive upper edge is ``hi+1`` (65536).  The threshold may equal ``hi``;
    the highest class then contains only the maximum-value voxels.
    """
    cuts = [int(t) for t in thresholds]
    if any(b <= a for a, b in zip(cuts, cuts[1:])):
        raise ValueError("Integer threshold must be strictly increased: %s" % cuts)
    lo_i = int(math.floor(float(lo)))
    hi_i = int(math.ceil(float(hi)))
    # ``hi`` may be an exclusive histogram edge (e.g. 256 for uint8 bins) or
    # the inclusive dtype maximum from Volume.value_range() (e.g. 65535).
    # Add one only for Mersenne maxima so the last class includes the maximum
    # value without exceeding an already-exclusive bound.
    upper = hi_i + 1 if hi_i > 0 and (hi_i & (hi_i + 1)) == 0 else hi_i
    if cuts and (cuts[0] <= lo_i or cuts[-1] >= upper):
        raise ValueError("Integer threshold in excess of the active greyscale [%d, %d): %s"
                         % (lo_i, upper, cuts))
    edges = [lo_i] + cuts + [upper]
    return [(float(edges[i]), float(edges[i + 1])) for i in range(len(edges) - 1)]


def class_counts_from_histogram(hist: Histogram,
                                thresholds: Sequence[int]) -> List[int]:
    """Exact class bin counts for thresholds aligned to histogram bin edges.

    If the histogram is not integer-aligned this is an approximation; callers
    that need exact voxel counts must use a raw-ROI counter.
    """
    cuts = [int(t) for t in thresholds]
    centers = hist.centers
    edges = [hist.lo] + cuts + [hist.hi + 1.0]
    out = []
    for a, b in zip(edges, edges[1:]):
        out.append(int(hist.counts[(centers >= a) & (centers < b)].sum()))
    return out


def ranges_from_thresholds(thresholds: Sequence[float], lo: float, hi: float) -> List[Tuple[float, float]]:
    cuts = sorted(float(t) for t in thresholds)
    edges = [float(lo)] + cuts + [float(hi) + 1.0]
    return [(edges[i], edges[i + 1]) for i in range(len(edges) - 1)]


def recommend(hist: Histogram, classes: int = 3, gmm_components: Optional[int] = None,
              search_bins: int = DEFAULT_THRESHOLD_BINS) -> Dict:
    """Run both algorithms and return a comparison, without applying anything."""
    gmm_components = int(gmm_components or classes)
    out: Dict = {"histogram_total": hist.total, "gray_range": [hist.lo, hist.hi],
                 "classes": int(classes), "gmm_components": gmm_components}
    try:
        out["multi_otsu"] = multi_otsu(hist, classes=classes, bins=search_bins)
    except ValueError as exc:
        out["multi_otsu"] = {"method": "multi_otsu", "error": str(exc)}
    try:
        out["gmm"] = gmm_1d(hist, components=gmm_components)
    except ValueError as exc:
        out["gmm"] = {"method": "gmm_1d", "error": str(exc)}
    peaks = detect_peaks(hist)
    out["peaks"] = peaks
    sigma = 1.0
    if "sigmas" in out["gmm"]:
        sigma = float(np.mean(out["gmm"]["sigmas"]))
    out["peaks_count"] = len(peaks)
    out["gmm_sigma_mean"] = sigma
    threshold_sets: Dict[str, List[int]] = {}
    for key in ("multi_otsu", "gmm"):
        payload = out.get(key) or {}
        raw = payload.get("thresholds") or []
        if not raw:
            continue
        try:
            cuts = normalize_integer_thresholds(raw, int(classes), hist.lo, hist.hi)
            counts = class_counts_from_histogram(hist, cuts)
            if len(counts) != int(classes) or any(c <= 0 for c in counts):
                raise ValueError("There is an empty class in the class given by the algorithm, counts = %s" % counts)
        except ValueError as exc:
            payload["integer_threshold_error"] = str(exc)
            continue
        payload["integer_thresholds"] = cuts
        payload["class_bin_counts"] = counts
        threshold_sets[key] = cuts
    chosen = threshold_sets.get("multi_otsu") or threshold_sets.get("gmm") or []
    out["threshold_sets"] = threshold_sets
    out["suggested_thresholds"] = list(chosen)
    out["suggested_ranges"] = integer_phase_ranges(chosen, hist.lo, hist.hi) if chosen else []
    out["uncertain_bands"] = uncertain_band(chosen, sigma) if chosen else []
    out["recommendation_ok"] = bool(chosen)
    if not chosen:
        out["recommendation_error"] = (
            "Both algorithms have not been given. %d Category required %d A strict incremental, non-empty category integer threshold;"
            "Please check the distribution of ROI ashscale or the number of categories reduced. There will be no silent reduction of categories."
            % (int(classes), int(classes) - 1))
    out["interpretation_note"] = (
        "Thresholds describe attenuation classes. Mineral identity requires independent evidence, such as SEM/EDS. Permeability requires a separate measurement or model.")
    return out
