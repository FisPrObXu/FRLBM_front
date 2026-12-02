"""v1.3 smart selection helpers: entire class, 3-D components and stats."""
import numpy as np

from frreact_workbench.core.selection import (SelectionError, component_at,
                                            label_components, mask_to_runs,
                                            runs_to_mask, select_attenuation_class,
                                            selection_stats)


def test_entire_attenuation_class_respects_roi():
    rock = np.zeros((4, 5, 6), dtype=np.uint8)
    rock[:, :, :3] = 1
    rock[:, :, 3:] = 2
    roi = np.zeros_like(rock, dtype=bool)
    roi[1:3, 1:4, 1:5] = True
    selected = select_attenuation_class(rock, roi, 1)
    assert selected.sum() == 2 * 3 * 2
    assert not (selected & ~roi).any()


def test_component_at_three_connectivity_modes():
    mask = np.zeros((5, 5, 5), dtype=bool)
    mask[1:3, 1:3, 1:3] = True
    mask[3, 3, 3] = True
    # The 26-neighbour component touches the 2x2x2 block diagonally.
    assert component_at(mask, (1, 1, 1), connectivity=26).sum() == 9
    # With 6-neighbour connectivity the isolated diagonal voxel is separate.
    assert component_at(mask, (3, 3, 3), connectivity=6).sum() == 1
    assert component_at(mask, (3, 3, 3), connectivity=18).sum() == 1


def test_label_components_guard_and_shape_validation():
    with np.testing.assert_raises(SelectionError):
        label_components(np.zeros((2, 2), dtype=bool))
    with np.testing.assert_raises(SelectionError):
        label_components(np.zeros((2, 2, 2), dtype=bool), max_voxels=1)


def test_rle_roundtrip_and_stats_global_bbox():
    mask = np.zeros((3, 4, 5), dtype=bool)
    mask[0, 1, 2:5] = True
    mask[2, 3, 0] = True
    runs = mask_to_runs(mask)
    assert runs_to_mask(runs, mask.shape).tolist() == mask.tolist()
    roi = np.ones_like(mask, dtype=bool)
    stats = selection_stats(mask, roi, (10, 13, 20, 24, 30, 35),
                            (0.5, 0.5, 2.0))
    assert stats["voxel_count"] == 4
    assert stats["volume_fraction"] == 4 / mask.size
    assert stats["bbox_zyx_half_open_global"] == [10, 13, 21, 24, 30, 35]
    assert stats["extent_m_xyz"] == [2.5, 1.5, 6.0]
