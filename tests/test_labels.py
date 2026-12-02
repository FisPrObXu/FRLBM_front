import numpy as np
import pytest

from frreact_workbench.core.labels import (LabelError, RockModel, RockPhase,
                                         build_flow_labels, build_rock_labels,
                                         label_counts)


def three_phase_model():
    model = RockModel(phases=[
        RockPhase(phase_id=1, candidate_name="attenuation_class_1",
                  gray_min=0, gray_max=1800),
        RockPhase(phase_id=2, candidate_name="attenuation_class_2",
                  gray_min=1800, gray_max=3000),
        RockPhase(phase_id=3, candidate_name="attenuation_class_3",
                  gray_min=3000, gray_max=65536),
    ])
    model.set_flow(1, 10)
    model.set_flow(2, 40)
    model.set_flow(3, 50)
    return model


def test_validate_ok():
    three_phase_model().validate()


def test_overlapping_phases_rejected():
    model = RockModel(phases=[
        RockPhase(phase_id=1, candidate_name="a", gray_min=0, gray_max=2000),
        RockPhase(phase_id=2, candidate_name="b", gray_min=1500, gray_max=3000),
    ])
    with pytest.raises(LabelError):
        model.validate()


def test_empty_name_rejected():
    with pytest.raises(LabelError):
        RockPhase(phase_id=1, candidate_name="  ", gray_min=0, gray_max=10).validate()


def test_mineral_name_requires_sem_evidence():
    with pytest.raises(LabelError):
        RockPhase(phase_id=1, candidate_name="\u77f3\u82f1", gray_min=0, gray_max=10).validate()
    ok = RockPhase(phase_id=1, candidate_name="\u77f3\u82f1", gray_min=0, gray_max=10,
                   validation_status="sem_eds_supported")
    ok.validate()


def test_build_labels_masks_outside_roi():
    model = three_phase_model()
    gray = np.array([[[500, 2000, 4000]],
                     [[500, 2000, 4000]]], dtype=np.uint16)
    roi = np.array([[[True, True, True]],
                    [[True, False, True]]])
    labels = build_rock_labels(gray, roi, model)
    assert labels[0, 0, 0] == 1
    assert labels[0, 0, 1] == 2
    assert labels[0, 0, 2] == 3
    assert labels[1, 0, 1] == 0
    assert labels.dtype == np.uint8


def test_flow_labels_are_independent_from_rock_labels():
    model = three_phase_model()
    gray = np.array([[[500, 2000, 4000]]], dtype=np.uint16)
    roi = np.ones_like(gray, dtype=bool)
    rock = build_rock_labels(gray, roi, model)
    flow = build_flow_labels(rock, model)
    rock_before = rock.copy()
    flow[0, 0, 0] = 99  # mutate flow only
    assert np.array_equal(rock, rock_before)
    flow2 = build_flow_labels(rock, model)
    assert sorted(set(flow2.ravel().tolist())) == [10, 40, 50]
    assert not np.shares_memory(rock, flow2)


def test_default_flow_is_uncertain():
    model = RockModel(phases=[RockPhase(phase_id=1, candidate_name="c",
                                        gray_min=0, gray_max=10)])
    assert model.default_flow_for(model.phases[0]) == 50


def test_merge_and_split():
    model = three_phase_model()
    merged = model.merge_phases(1, 2)
    assert merged.gray_min == 0 and merged.gray_max == 3000
    assert len(model.phases) == 2
    first, second = model.split_phase(merged.phase_id, 1200)
    assert first.gray_max == 1200
    assert second.gray_min == 1200
    model.validate()


def test_split_outside_range_rejected():
    model = three_phase_model()
    with pytest.raises(LabelError):
        model.split_phase(1, 5000)


def test_label_counts_and_fractions(synthetic_volume):
    model = three_phase_model()
    gray = synthetic_volume["array"]
    roi = np.ones(gray.shape, dtype=bool)
    rock = build_rock_labels(gray, roi, model)
    counts = label_counts(rock)
    assert set(counts) == {1, 2, 3}
    assert sum(counts.values()) == gray.size


def test_volume_fractions_sum_to_one(synthetic_volume):
    model = three_phase_model()
    counts = np.histogram(synthetic_volume["array"], bins=256,
                          range=(0, 65536))[0]
    edges = np.linspace(0, 65536, 257)
    fractions = model.volume_fractions(counts, edges)
    assert abs(sum(fractions.values()) - 1.0) < 1e-6
