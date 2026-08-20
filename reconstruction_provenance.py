"""Reconstruction-method flags shared by the generator and viewer."""

from __future__ import annotations

import numpy as np


NOT_APPLICABLE = 0
HIGH_RESOLUTION_OBSERVATION = 1
DOWNSCALED_OBSERVED_MODIS = 2
INTERPOLATED_MODIS = 3
GAM_GAP_FILL = 4
HISTORICAL_HIGH_RESOLUTION_GAP_FILL = 5
EVENT_DRIVEN_SNOWLINE_ADJUSTMENT = 6
HISTORICAL_SHAPE_ADJUSTMENT = 7


def coarse_source_map(
    shape: tuple[int, ...],
    observed_modis_mask: np.ndarray | None,
    interpolated_modis_mask: np.ndarray | None,
) -> np.ndarray:
    """Classify coarse constraints, giving valid observations precedence."""
    source = np.full(
        shape, HISTORICAL_HIGH_RESOLUTION_GAP_FILL, dtype=np.uint8
    )
    if interpolated_modis_mask is not None:
        interpolated = np.asarray(interpolated_modis_mask, dtype=bool)
        if interpolated.shape != shape:
            raise ValueError("interpolated_modis_mask has the wrong shape")
        source[interpolated] = INTERPOLATED_MODIS
    if observed_modis_mask is not None:
        observed = np.asarray(observed_modis_mask, dtype=bool)
        if observed.shape != shape:
            raise ValueError("observed_modis_mask has the wrong shape")
        source[observed] = DOWNSCALED_OBSERVED_MODIS
    return source
