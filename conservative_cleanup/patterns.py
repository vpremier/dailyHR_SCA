"""Historical Sentinel-2 pattern library used as a continuous spatial prior."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime
from pathlib import Path

import numpy as np

from improved_downscaling.raster_io import RasterGrid, index_sentinel2, read_combined


def _circular_day_distance(first: np.ndarray, second: int) -> np.ndarray:
    difference = np.abs(first - second)
    return np.minimum(difference, 365 - difference)


@dataclass
class SentinelPatternLibrary:
    dates: np.ndarray
    day_of_year: np.ndarray
    sca: np.ndarray
    patterns: np.ndarray
    grid: RasterGrid
    persistence: np.ndarray

    @classmethod
    def load(
        cls,
        directory: Path,
        snow_threshold: float = 15,
        max_zero_fraction: float = 0.98,
    ) -> "SentinelPatternLibrary":
        indexed = index_sentinel2(directory)
        if not indexed:
            raise FileNotFoundError(f"No Sentinel-2 SnowFLAKES rasters found in {directory}")
        dates, patterns, sca = [], [], []
        grid = None
        for date_key, paths in sorted(indexed.items()):
            array, current_grid = read_combined(paths)
            if grid is None:
                grid = current_grid
            elif current_grid != grid:
                raise ValueError(f"Sentinel-2 grid changed on {date_key}")
            valid = (array >= 0) & (array <= 100)
            if not valid.any() or np.mean(array[valid] == 0) >= max_zero_fraction:
                continue
            pattern = np.full(array.shape, 255, dtype=np.uint8)
            pattern[valid] = (array[valid] > snow_threshold).astype(np.uint8)
            dates.append(date_key)
            patterns.append(pattern)
            sca.append(float(np.mean(pattern[valid] == 1) * 100))
        if not patterns or grid is None:
            raise ValueError("No usable Sentinel-2 patterns remained after filtering")
        stack = np.stack(patterns)
        valid_stack = stack != 255
        persistence = np.divide(
            np.where(valid_stack, stack, 0).sum(axis=0),
            valid_stack.sum(axis=0),
            out=np.full(stack.shape[1:], 0.5, dtype=np.float64),
            where=valid_stack.sum(axis=0) > 0,
        ).astype(np.float32)
        doys = np.asarray(
            [datetime.strptime(value, "%Y%m%d").timetuple().tm_yday for value in dates]
        )
        return cls(np.asarray(dates), doys, np.asarray(sca), stack, grid, persistence)

    def probability(
        self,
        date_key: str,
        target_sca: float,
        observed_snow: np.ndarray | None = None,
        observed_mask: np.ndarray | None = None,
        top_k: int = 30,
        doy_scale_days: float = 35,
        sca_scale_percent: float = 12,
        anchor_mismatch_scale: float = 0.2,
    ) -> tuple[np.ndarray, dict]:
        """Weighted snow frequency among seasonally and hydrologically similar maps."""
        day = datetime.strptime(date_key, "%Y%m%d").timetuple().tm_yday
        doy_distance = _circular_day_distance(self.day_of_year, day)
        sca_distance = np.abs(self.sca - target_sca)
        weights = np.exp(
            -0.5 * (doy_distance / doy_scale_days) ** 2
            -0.5 * (sca_distance / sca_scale_percent) ** 2
        )
        weights[self.dates == date_key] = 0

        if observed_snow is not None and observed_mask is not None and observed_mask.any():
            for index, pattern in enumerate(self.patterns):
                overlap = observed_mask & (pattern != 255)
                if overlap.any():
                    mismatch = np.mean(
                        pattern[overlap] != (observed_snow[overlap] == 100)
                    )
                    weights[index] *= np.exp(-mismatch / anchor_mismatch_scale)

        selected = np.flatnonzero(weights > 0)
        if selected.size > top_k:
            selected = selected[np.argsort(weights[selected])[-top_k:]]
        if not selected.size or weights[selected].sum() <= 0:
            return self.persistence.copy(), {"patterns_used": 0, "effective_weight": 0.0}

        chosen = self.patterns[selected]
        chosen_weights = weights[selected, None, None]
        valid = chosen != 255
        denominator = np.sum(chosen_weights * valid, axis=0)
        numerator = np.sum(chosen_weights * np.where(valid, chosen, 0), axis=0)
        probability = np.divide(
            numerator,
            denominator,
            out=self.persistence.astype(np.float64).copy(),
            where=denominator > 0,
        ).astype(np.float32)
        return probability, {
            "patterns_used": int(selected.size),
            "effective_weight": float(weights[selected].sum()),
            "median_doy_distance": float(np.median(doy_distance[selected])),
            "median_sca_distance": float(np.median(sca_distance[selected])),
        }

