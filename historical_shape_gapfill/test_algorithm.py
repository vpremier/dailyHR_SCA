"""Deterministic tests for historical-shape allocation."""

import numpy as np

from historical_shape_gapfill.algorithm import (
    coarse_snow_counts,
    reallocate_hidden_pixels,
)


def test_reallocation_preserves_counts_and_observed_pixels():
    snow = np.array(
        [
            [100, 100, 0, 0],
            [0, 0, 100, 100],
            [100, 100, 0, 0],
            [0, 0, 100, 100],
        ],
        dtype=np.int16,
    )
    observed = np.full(snow.shape, 255, dtype=np.uint8)
    observed[0, 0] = 1
    probability = np.where(snow == 100, 0.05, 0.95).astype(np.float32)
    probability[0, 0] = 1
    support = np.full(snow.shape, 30, dtype=np.uint16)

    adjusted, changed, conflicts, diagnostics = reallocate_hidden_pixels(
        snow,
        observed,
        probability,
        support,
        ratio=(2, 2),
        inertia_log_odds=0,
        min_swap_score_gain=0,
        max_changed_fraction_per_cell=0.5,
    )

    np.testing.assert_array_equal(
        coarse_snow_counts(adjusted, (2, 2)),
        coarse_snow_counts(snow, (2, 2)),
    )
    assert adjusted[0, 0] == 100
    assert changed.any()
    assert not conflicts.any()
    assert diagnostics["swaps_accepted"] > 0


def test_visible_anchor_conflict_is_reported_and_anchor_wins():
    snow = np.zeros((2, 2), dtype=np.int16)
    observed = np.full((2, 2), 255, dtype=np.uint8)
    observed[0, 0] = 1
    probability = np.full((2, 2), 0.5, dtype=np.float32)
    support = np.ones((2, 2), dtype=np.uint16)

    adjusted, _, conflicts, diagnostics = reallocate_hidden_pixels(
        snow, observed, probability, support, ratio=(2, 2)
    )

    assert adjusted[0, 0] == 100
    assert conflicts[0, 0]
    assert diagnostics["constraint_conflicts"] == 1


def test_uncertain_history_respects_inertia():
    snow = np.array([[100, 0], [0, 100]], dtype=np.int16)
    observed = np.full((2, 2), 255, dtype=np.uint8)
    probability = np.full((2, 2), 0.5, dtype=np.float32)
    support = np.zeros((2, 2), dtype=np.uint16)

    adjusted, changed, _, diagnostics = reallocate_hidden_pixels(
        snow, observed, probability, support, ratio=(2, 2)
    )

    np.testing.assert_array_equal(adjusted, snow)
    assert not changed.any()
    assert diagnostics["swaps_accepted"] == 0

