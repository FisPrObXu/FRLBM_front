"""v1.2.1 strict histogram threshold and class-count regressions."""
import numpy as np
import pytest

from frreact_workbench.core.histogram import (Histogram, integer_phase_ranges,
                                            normalize_integer_thresholds, recommend)
from frreact_workbench.core.pipeline import build_model_from_histogram
from frreact_workbench.core.labels import LabelError, RockModel, RockPhase, build_rock_labels


def _peaks_hist(n_peaks: int, counts_per_peak: int = 1000) -> Histogram:
    values = np.arange(256)
    counts = np.zeros(256, dtype=np.int64)
    centers = np.linspace(18, 238, n_peaks)
    for center in centers:
        i = int(round(center))
        counts[max(0, i - 1):min(256, i + 2)] += counts_per_peak
    return Histogram(counts, np.arange(257, dtype=float))


@pytest.mark.parametrize("classes", [3, 5, 6, 8])
def test_exactly_classes_minus_one_strict_thresholds(classes):
    hist = _peaks_hist(classes)
    rec = recommend(hist, classes=classes, gmm_components=classes)
    cuts = rec["multi_otsu"]["integer_thresholds"]
    assert len(cuts) == classes - 1
    assert all(b > a for a, b in zip(cuts, cuts[1:]))
    assert len(rec["multi_otsu"]["class_bin_counts"]) == classes
    assert sum(rec["multi_otsu"]["class_bin_counts"]) == hist.total
    assert all(c > 0 for c in rec["multi_otsu"]["class_bin_counts"])
    assert rec["recommendation_ok"] is True


def test_too_few_peaks_is_reported_not_reduced():
    hist = _peaks_hist(2)
    rec = recommend(hist, classes=8, gmm_components=8)
    # Multi-Otsu cannot form 8 non-empty integer classes from two peaks.
    assert not rec["multi_otsu"].get("integer_thresholds")
    assert ("integer_threshold_error" in rec["multi_otsu"]
            or "error" in rec["multi_otsu"])
    if rec["threshold_sets"]:
        assert len(next(iter(rec["threshold_sets"].values()))) == 7
    else:
        assert rec["recommendation_ok"] is False


def test_normalize_rejects_wrong_count_and_duplicates():
    with pytest.raises(ValueError):
        normalize_integer_thresholds([20, 30], 4, 0, 255)
    with pytest.raises(ValueError):
        normalize_integer_thresholds([20, 20], 3, 0, 255)
    with pytest.raises(ValueError):
        normalize_integer_thresholds([0, 20], 3, 0, 255)


def test_build_model_keeps_n_contiguous_phases():
    hist = _peaks_hist(4)
    model, rec = build_model_from_histogram(hist, classes=4, method="multi_otsu")
    assert len(model.phases) == 4
    assert [p.candidate_name for p in model.phases] == [
        "attenuation_class_01", "attenuation_class_02",
        "attenuation_class_03", "attenuation_class_04"]
    model.validate()
    assert model.phases[0].gray_min == 0.0
    assert model.phases[-1].gray_max == 256.0
    for a, b in zip(model.phases, model.phases[1:]):
        assert a.gray_max == b.gray_min


def test_phase_gap_is_rejected():
    from frreact_workbench.core.labels import RockPhase
    model = RockModel(phases=[
        RockPhase(phase_id=1, candidate_name="a", gray_min=0, gray_max=100),
        RockPhase(phase_id=2, candidate_name="b", gray_min=120, gray_max=200),
    ])
    with pytest.raises(LabelError):
        model.validate()


def test_threshold_half_open_membership_T_minus_1_T_T_plus_1():
    import numpy as np
    from frreact_workbench.core.labels import build_rock_labels
    from frreact_workbench.core.pipeline import phases_from_thresholds
    phases = phases_from_thresholds([1000], 0, 2000, "manual")
    model = RockModel(phases=phases)
    gray = np.asarray([999, 1000, 1001], dtype=np.uint16).reshape(1, 1, 3)
    labels = build_rock_labels(gray, np.ones_like(gray, dtype=bool), model)
    # T-1 belongs to the lower class; T and T+1 belong to the upper class.
    assert labels.ravel().tolist() == [1, 2, 2]



def test_exact_class_counts_use_roi_denominator(demo_project):
    from frreact_workbench.core.pipeline import roi_class_counts
    volume = demo_project.volume()
    lo, hi = volume.value_range()
    cuts = [int(lo + (hi - lo) * 0.33), int(lo + (hi - lo) * 0.66)]
    cuts = [max(int(lo) + 1, min(int(hi) - 1, t)) for t in cuts]
    if cuts[1] <= cuts[0]:
        cuts[1] = cuts[0] + 1
    result = roi_class_counts(volume, demo_project.rois, cuts)
    mask = demo_project.rois.union_mask(volume.shape)
    assert result["total"] == int(mask.sum())
    assert sum(result["counts"]) == int(mask.sum())
    assert len(result["counts"]) == 3
    assert abs(sum(result["fractions"]) - 1.0) < 1e-12
    assert 0 not in result["empty_classes"]


def test_uint16_max_value_is_in_highest_class_and_ranges_use_65536():
    ranges = integer_phase_ranges([3000, 65535], 0, 65535)
    assert ranges == [(0.0, 3000.0), (3000.0, 65535.0), (65535.0, 65536.0)]
    cuts = normalize_integer_thresholds([3000, 65535], 3, 0, 65535)
    assert cuts == [3000, 65535]
    model = RockModel(phases=[
        RockPhase(phase_id=1, candidate_name="low", gray_min=0, gray_max=3000),
        RockPhase(phase_id=2, candidate_name="mid", gray_min=3000, gray_max=65535),
        RockPhase(phase_id=3, candidate_name="high", gray_min=65535, gray_max=65536),
    ])
    model.validate()
    gray = np.asarray([0, 2999, 3000, 65534, 65535], dtype=np.uint16).reshape(1, 1, 5)
    labels = build_rock_labels(gray, np.ones_like(gray, dtype=bool), model)
    assert labels.ravel().tolist() == [1, 1, 2, 2, 3]
    assert int(np.count_nonzero(labels)) == gray.size
