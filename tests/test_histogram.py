import numpy as np

from frreact_workbench.core.histogram import (Histogram, detect_peaks, gmm_1d,
                                            multi_otsu, ranges_from_thresholds,
                                            recommend, uncertain_band)


def make_hist(values, bins=1024, lo=0.0, hi=65535.0):
    counts = np.histogram(values, bins=bins, range=(lo, hi))[0]
    edges = np.linspace(lo, hi, bins + 1)
    return Histogram(counts, edges)


def test_histogram_totals():
    rng = np.random.default_rng(1)
    values = rng.normal(2000, 100, 5000)
    hist = make_hist(values)
    assert hist.total == 5000
    assert hist.lo == 0.0
    assert hist.hi == 65535.0


def test_multi_otsu_separates_three_levels(synthetic_volume):
    hist = make_hist(synthetic_volume["array"].ravel())
    result = multi_otsu(hist, classes=3)
    t = result["thresholds"]
    assert len(t) == 2
    assert 1200 < t[0] < 2400
    assert 2400 < t[1] < 3600
    assert result["between_class_variance"] > 0


def test_multi_otsu_is_deterministic(synthetic_volume):
    hist = make_hist(synthetic_volume["array"].ravel())
    a = multi_otsu(hist, classes=3)["thresholds"]
    b = multi_otsu(hist, classes=3)["thresholds"]
    assert a == b


def test_multi_otsu_supports_more_classes(synthetic_volume):
    hist = make_hist(synthetic_volume["array"].ravel())
    result = multi_otsu(hist, classes=4)
    assert len(result["thresholds"]) == 3
    assert result["search_bins"] <= 256


def test_gmm_recovers_levels(synthetic_volume):
    hist = make_hist(synthetic_volume["array"].ravel())
    result = gmm_1d(hist, components=3)
    means = result["means"]
    assert len(means) == 3
    for expected in (1200, 2400, 3600):
        assert min(abs(m - expected) for m in means) < 150
    assert len(result["thresholds"]) == 2
    assert sum(result["weights"]) > 0.99


def test_gmm_deterministic(synthetic_volume):
    hist = make_hist(synthetic_volume["array"].ravel())
    a = gmm_1d(hist, components=3)
    b = gmm_1d(hist, components=3)
    assert a["means"] == b["means"]
    assert a["thresholds"] == b["thresholds"]


def test_peak_detection_finds_three_modes(synthetic_volume):
    hist = make_hist(synthetic_volume["array"].ravel())
    peaks = detect_peaks(hist)
    assert 2 <= len(peaks) <= 4
    gray = [p["gray"] for p in peaks]
    assert any(800 < g < 1600 for g in gray)


def test_ranges_are_contiguous_and_cover_domain():
    ranges = ranges_from_thresholds([1800, 3000], 0, 5000)
    assert ranges[0][0] == 0
    assert ranges[-1][1] >= 5001
    for a, b in zip(ranges, ranges[1:]):
        assert a[1] == b[0]


def test_uncertain_band_width():
    bands = uncertain_band([1000, 2000], sigma=40)
    assert bands[0]["gray_min"] == 960
    assert bands[0]["gray_max"] == 1040


def test_recommend_returns_both_algorithms(synthetic_volume):
    hist = make_hist(synthetic_volume["array"].ravel())
    rec = recommend(hist, classes=3)
    assert rec["multi_otsu"]["thresholds"]
    assert rec["gmm"]["thresholds"]
    assert rec["suggested_thresholds"]
    assert rec["suggested_ranges"]
    assert "Mineral identity requires independent evidence" in rec["interpretation_note"]
