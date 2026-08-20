"""Historical Sentinel-2 analogue library conditioned on visible target pixels."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime
from pathlib import Path

import numpy as np

from improved_downscaling.raster_io import (
    RasterGrid,
    index_sentinel2,
    read_combined,
)


def _circular_day_distance(first: np.ndarray, second: int) -> np.ndarray:
    difference = np.abs(first - second)
    return np.minimum(difference, 365 - difference)


@dataclass
class HistoricalShapeLibrary:
    """Binary HR observations and metadata used for analogue retrieval."""

    dates: np.ndarray
    day_of_year: np.ndarray
    visible_sca: np.ndarray
    patterns: np.ndarray
    grid: RasterGrid
    persistence: np.ndarray

    @classmethod
    def load(
        cls,
        directory: Path,
        snow_threshold: float = 15,
        max_zero_fraction: float = 0.98,
    ) -> "HistoricalShapeLibrary":
        indexed = index_sentinel2(directory)
        if not indexed:
            raise FileNotFoundError(
                f"No Sentinel-2 SnowFLAKES rasters found in {directory}"
            )

        dates: list[str] = []
        patterns: list[np.ndarray] = []
        visible_sca: list[float] = []
        grid: RasterGrid | None = None
        for date_key, paths in sorted(indexed.items()):
            array, current_grid = read_combined(paths)
            if grid is None:
                grid = current_grid
            elif current_grid != grid:
                raise ValueError(f"Sentinel-2 grid changed on {date_key}")
            valid = (array >= 0) & (array <= 100)
            if not valid.any():
                continue
            binary = array[valid] > snow_threshold
            if np.mean(~binary) >= max_zero_fraction:
                continue
            pattern = np.full(array.shape, 255, dtype=np.uint8)
            pattern[valid] = binary.astype(np.uint8)
            dates.append(date_key)
            patterns.append(pattern)
            visible_sca.append(float(np.mean(binary) * 100))

        if not patterns or grid is None:
            raise ValueError("No usable Sentinel-2 patterns remained")
        stack = np.stack(patterns)
        valid_stack = stack != 255
        count = valid_stack.sum(axis=0)
        persistence = np.divide(
            np.where(valid_stack, stack, 0).sum(axis=0),
            count,
            out=np.full(stack.shape[1:], 0.5, dtype=np.float64),
            where=count > 0,
        ).astype(np.float32)
        day_of_year = np.asarray(
            [
                datetime.strptime(value, "%Y%m%d").timetuple().tm_yday
                for value in dates
            ]
        )
        return cls(
            dates=np.asarray(dates),
            day_of_year=day_of_year,
            visible_sca=np.asarray(visible_sca),
            patterns=stack,
            grid=grid,
            persistence=persistence,
        )

    def observation(self, date_key: str) -> np.ndarray | None:
        matches = np.flatnonzero(self.dates == date_key)
        return self.patterns[int(matches[0])] if matches.size else None

    def conditional_probability(
        self,
        date_key: str,
        target_sca: float,
        observed_pattern: np.ndarray,
        top_k: int = 30,
        doy_scale_days: float = 35,
        sca_scale_percent: float = 12,
        anchor_mismatch_scale: float = 0.12,
        minimum_anchor_overlap: int = 100,
    ) -> tuple[np.ndarray, np.ndarray, dict]:
        """Return snow probability and support from target-conditioned analogues."""
        day = datetime.strptime(date_key, "%Y%m%d").timetuple().tm_yday
        doy_distance = _circular_day_distance(self.day_of_year, day)
        sca_distance = np.abs(self.visible_sca - target_sca)
        weights = np.exp(
            -0.5 * (doy_distance / doy_scale_days) ** 2
            -0.5 * (sca_distance / sca_scale_percent) ** 2
        )
        weights[self.dates == date_key] = 0

        observed = observed_pattern != 255
        target_binary = observed_pattern == 1
        mismatches = np.full(len(self.patterns), np.nan, dtype=float)
        overlaps = np.zeros(len(self.patterns), dtype=int)
        for index, pattern in enumerate(self.patterns):
            overlap = observed & (pattern != 255)
            overlaps[index] = int(overlap.sum())
            if overlaps[index] < minimum_anchor_overlap:
                weights[index] = 0
                continue
            mismatches[index] = np.mean(
                pattern[overlap] != target_binary[overlap]
            )
            weights[index] *= np.exp(
                -mismatches[index] / anchor_mismatch_scale
            )

        selected = np.flatnonzero(weights > 0)
        if selected.size > top_k:
            order = np.argsort(weights[selected])
            selected = selected[order[-top_k:]]
        if not selected.size or weights[selected].sum() <= 0:
            return (
                self.persistence.copy(),
                np.zeros_like(self.persistence, dtype=np.float32),
                {
                    "patterns_used": 0,
                    "effective_weight": 0.0,
                    "median_anchor_mismatch": np.nan,
                },
            )

        chosen = self.patterns[selected]
        chosen_weights = weights[selected, None, None]
        valid = chosen != 255
        denominator = np.sum(chosen_weights * valid, axis=0)
        squared_weight_sum = np.sum(chosen_weights**2 * valid, axis=0)
        numerator = np.sum(
            chosen_weights * np.where(valid, chosen, 0), axis=0
        )
        probability = np.divide(
            numerator,
            denominator,
            out=self.persistence.astype(np.float64).copy(),
            where=denominator > 0,
        ).astype(np.float32)
        support = np.divide(
            denominator**2,
            squared_weight_sum,
            out=np.zeros_like(denominator, dtype=np.float64),
            where=squared_weight_sum > 0,
        ).astype(np.float32)
        return probability, support, {
            "patterns_used": int(selected.size),
            "effective_weight": float(weights[selected].sum()),
            "median_anchor_mismatch": float(
                np.nanmedian(mismatches[selected])
            ),
            "median_anchor_overlap": float(np.median(overlaps[selected])),
            "median_doy_distance": float(np.median(doy_distance[selected])),
            "median_sca_distance": float(np.median(sca_distance[selected])),
        }
