"""Tests for reconstruction-method attribution."""

import numpy as np

from reconstruction_provenance import (
    DOWNSCALED_OBSERVED_MODIS,
    EVENT_DRIVEN_SNOWLINE_ADJUSTMENT,
    HISTORICAL_HIGH_RESOLUTION_GAP_FILL,
    INTERPOLATED_MODIS,
    coarse_source_map,
)


def test_observed_modis_takes_precedence():
    observed = np.array([[True, False, False]])
    interpolated = np.array([[True, True, False]])
    source = coarse_source_map(observed.shape, observed, interpolated)
    assert source.tolist() == [[
        DOWNSCALED_OBSERVED_MODIS,
        INTERPOLATED_MODIS,
        HISTORICAL_HIGH_RESOLUTION_GAP_FILL,
    ]]


def test_rejected_modis_is_not_labeled_as_observed():
    observed = np.zeros((1, 2), dtype=bool)
    interpolated = np.array([[True, False]])
    source = coarse_source_map(observed.shape, observed, interpolated)
    assert not np.any(source == DOWNSCALED_OBSERVED_MODIS)
    assert source.tolist() == [[
        INTERPOLATED_MODIS,
        HISTORICAL_HIGH_RESOLUTION_GAP_FILL,
    ]]


def test_event_adjustment_has_a_distinct_flag():
    assert EVENT_DRIVEN_SNOWLINE_ADJUSTMENT not in {
        DOWNSCALED_OBSERVED_MODIS,
        INTERPOLATED_MODIS,
        HISTORICAL_HIGH_RESOLUTION_GAP_FILL,
    }
