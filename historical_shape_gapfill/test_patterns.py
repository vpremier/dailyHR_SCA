"""Tests for target-conditioned historical analogue selection."""

import numpy as np

from historical_shape_gapfill.patterns import HistoricalShapeLibrary
from improved_downscaling.raster_io import RasterGrid


def test_visible_pattern_selects_matching_analogue():
    target = np.array([[1, 255], [0, 255]], dtype=np.uint8)
    matching = np.array([[1, 1], [0, 0]], dtype=np.uint8)
    opposing = np.array([[0, 0], [1, 1]], dtype=np.uint8)
    stack = np.stack([target, matching, opposing])
    library = HistoricalShapeLibrary(
        dates=np.array(["20210428", "20210420", "20210422"]),
        day_of_year=np.array([118, 110, 112]),
        visible_sca=np.array([50.0, 50.0, 50.0]),
        patterns=stack,
        grid=RasterGrid(2, 2, (0, 1, 0, 2, 0, -1), ""),
        persistence=np.full((2, 2), 0.5, dtype=np.float32),
    )

    probability, support, diagnostics = library.conditional_probability(
        "20210428",
        50,
        target,
        top_k=2,
        anchor_mismatch_scale=0.05,
        minimum_anchor_overlap=2,
    )

    assert probability[0, 1] > 0.99
    assert probability[1, 1] < 0.01
    assert 1 <= support[0, 1] < 1.01
    assert diagnostics["patterns_used"] == 2
