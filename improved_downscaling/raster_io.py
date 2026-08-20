"""Raster discovery and aligned reading helpers."""

from __future__ import annotations

import re
import warnings
from collections import defaultdict
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

import numpy as np
from osgeo import gdal


# Be explicit now and remain compatible with GDAL 4's future default.
gdal.UseExceptions()


@dataclass(frozen=True)
class RasterGrid:
    rows: int
    cols: int
    transform: tuple[float, ...]
    projection: str

    @property
    def x(self) -> np.ndarray:
        return self.transform[0] + self.transform[1] * (np.arange(self.cols) + 0.5)

    @property
    def y(self) -> np.ndarray:
        return self.transform[3] + self.transform[5] * (np.arange(self.rows) + 0.5)


def index_modis(directory: Path) -> dict[str, tuple[Path, ...]]:
    by_date: defaultdict[str, list[Path]] = defaultdict(list)
    for path in sorted(directory.glob("MOD10*.tif")):
        match = re.search(r"_(20\d{6})(?:\D|$)", path.name)
        if match:
            by_date[match.group(1)].append(path)
    return {key: tuple(value) for key, value in by_date.items()}


def index_sentinel2(directory: Path) -> dict[str, tuple[Path, ...]]:
    by_date: defaultdict[str, list[Path]] = defaultdict(list)
    for path in sorted(directory.glob("*/SCF/*_SnowFLAKES.tif")):
        match = re.search(r"(?:^|_)(20\d{6})T\d{6}", path.name)
        if match:
            by_date[match.group(1)].append(path)
    return {key: tuple(value) for key, value in by_date.items()}


@lru_cache(maxsize=32)
def read_combined(paths: tuple[Path, ...]) -> tuple[np.ndarray, RasterGrid]:
    """Average valid 0-100 values from aligned, same-day rasters."""
    arrays: list[np.ndarray] = []
    first: np.ndarray | None = None
    grid: RasterGrid | None = None

    for path in paths:
        dataset = gdal.Open(str(path), gdal.GA_ReadOnly)
        if dataset is None:
            raise OSError(f"Could not open raster: {path}")
        array = dataset.ReadAsArray().astype(np.float32)
        current_grid = RasterGrid(
            rows=dataset.RasterYSize,
            cols=dataset.RasterXSize,
            transform=tuple(dataset.GetGeoTransform()),
            projection=dataset.GetProjection(),
        )
        dataset = None

        if first is None:
            first = array
            grid = current_grid
        elif current_grid != grid:
            raise ValueError(f"Rasters for one date are not aligned: {path}")
        arrays.append(array)

    if first is None or grid is None:
        raise ValueError("No raster paths supplied")

    stack = np.stack(arrays)
    valid = (stack >= 0) & (stack <= 100)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", category=RuntimeWarning)
        mean = np.nanmean(np.where(valid, stack, np.nan), axis=0)
    combined = first.copy()
    any_valid = valid.any(axis=0)
    combined[any_valid] = mean[any_valid]
    return combined, grid


def read_single(path: Path) -> tuple[np.ndarray, RasterGrid]:
    return read_combined((path,))


def assert_nested_grids(high: RasterGrid, low: RasterGrid) -> tuple[int, int]:
    """Validate aligned integer resolution ratios and return row/column ratios."""
    ratio_y = low.rows and high.rows // low.rows
    ratio_x = low.cols and high.cols // low.cols
    if (
        ratio_y < 1
        or ratio_x < 1
        or high.rows != low.rows * ratio_y
        or high.cols != low.cols * ratio_x
        or not np.isclose(high.transform[0], low.transform[0])
        or not np.isclose(high.transform[3], low.transform[3])
        or not np.isclose(high.transform[1] * ratio_x, low.transform[1])
        or not np.isclose(high.transform[5] * ratio_y, low.transform[5])
    ):
        raise ValueError("High- and low-resolution grids are not exactly nested")
    return ratio_y, ratio_x
