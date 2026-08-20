#!/usr/bin/env python3
"""Derive Sentinel-2 land-to-snow timing maps and analyze them with PCA."""

from __future__ import annotations

import argparse
import csv
import re
from collections import defaultdict
from datetime import date, datetime
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from osgeo import gdal
from sklearn.decomposition import PCA


DATE_PATTERN = re.compile(r"_(20\d{6})T\d{6}")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Find the final observed snow-free day preceding snow cover in each "
            "accumulation season, then perform PCA across seasons."
        )
    )
    parser.add_argument("sentinel_dir", type=Path)
    parser.add_argument("output_dir", type=Path)
    parser.add_argument("--snow-threshold", type=float, default=15.0)
    parser.add_argument("--start-month", type=int, default=10)
    parser.add_argument("--end-month", type=int, default=3)
    parser.add_argument(
        "--min-acquisitions",
        type=int,
        default=15,
        help="Exclude sparsely observed seasons from PCA",
    )
    parser.add_argument(
        "--max-zero-fraction",
        type=float,
        default=0.98,
        help="Reject suspicious scenes dominated by exact zero values",
    )
    parser.add_argument(
        "--min-season-fraction",
        type=float,
        default=0.7,
        help="Fraction of seasons requiring a transition for a pixel to enter PCA",
    )
    parser.add_argument("--components", type=int, default=5)
    return parser.parse_args()


def season_start(day: date, start_month: int, end_month: int) -> int | None:
    if day.month >= start_month:
        return day.year
    if day.month <= end_month:
        return day.year - 1
    return None


def index_scenes(
    directory: Path, start_month: int, end_month: int
) -> dict[int, dict[date, tuple[Path, ...]]]:
    indexed: defaultdict[int, defaultdict[date, list[Path]]] = defaultdict(
        lambda: defaultdict(list)
    )
    for path in sorted(directory.glob("*/SCF/*_SnowFLAKES.tif")):
        match = DATE_PATTERN.search(path.name)
        if not match:
            continue
        day = datetime.strptime(match.group(1), "%Y%m%d").date()
        start_year = season_start(day, start_month, end_month)
        if start_year is not None:
            indexed[start_year][day].append(path)
    return {
        year: {day: tuple(paths) for day, paths in sorted(by_day.items())}
        for year, by_day in sorted(indexed.items())
    }


def read_combined(paths: tuple[Path, ...]) -> tuple[np.ndarray, tuple, str]:
    arrays = []
    grid = None
    projection = ""
    for path in paths:
        dataset = gdal.Open(str(path), gdal.GA_ReadOnly)
        if dataset is None:
            raise OSError(f"Could not read {path}")
        array = dataset.ReadAsArray().astype(np.float32)
        current_grid = (array.shape, dataset.GetGeoTransform())
        if grid is None:
            grid = current_grid
            projection = dataset.GetProjection()
        elif current_grid != grid:
            raise ValueError(f"Raster grid mismatch: {path}")
        arrays.append(array)
        dataset = None

    stack = np.stack(arrays)
    valid = (stack >= 0) & (stack <= 100)
    counts = valid.sum(axis=0)
    combined = np.full(stack.shape[1:], np.nan, dtype=np.float32)
    np.divide(
        np.where(valid, stack, 0).sum(axis=0),
        counts,
        out=combined,
        where=counts > 0,
    )
    assert grid is not None
    return combined, grid[1], projection


def transition_map(
    acquisitions: dict[date, tuple[Path, ...]],
    start_year: int,
    start_month: int,
    snow_threshold: float,
    max_zero_fraction: float,
) -> tuple[np.ndarray, np.ndarray, tuple, str]:
    candidate_land = None
    last_land = None
    first_snow = None
    geotransform = None
    projection = ""
    origin = date(start_year, start_month, 1)

    for day, paths in acquisitions.items():
        array, current_transform, current_projection = read_combined(paths)
        valid_values = array[np.isfinite(array)]
        zero_fraction = (
            np.mean(valid_values == 0) if valid_values.size > 0 else np.nan
        )
        if np.isfinite(zero_fraction) and zero_fraction >= max_zero_fraction:
            print(
                f"Skipping suspicious scene {day}: "
                f"{zero_fraction * 100:.1f}% exact zeros"
            )
            continue
        if geotransform is None:
            geotransform = current_transform
            projection = current_projection
            candidate_land = np.full(array.shape, np.nan, dtype=np.float32)
            last_land = np.full(array.shape, np.nan, dtype=np.float32)
            first_snow = np.full(array.shape, np.nan, dtype=np.float32)
        elif current_transform != geotransform or array.shape != candidate_land.shape:
            raise ValueError(f"Raster grid mismatch on {day}")

        day_number = float((day - origin).days)
        valid = np.isfinite(array)
        land = valid & (array <= snow_threshold)
        snow = valid & (array > snow_threshold)
        candidate_land[land] = day_number

        # Record only a new land-to-snow transition. Repeated snowy observations
        # must not move the first-snow bound forward in time.
        new_transition = snow & np.isfinite(candidate_land) & (
            ~np.isfinite(last_land) | (candidate_land > last_land)
        )
        last_land[new_transition] = candidate_land[new_transition]
        first_snow[new_transition] = day_number

    if geotransform is None or last_land is None or first_snow is None:
        raise ValueError(f"No acquisitions found for {start_year}-{start_year + 1}")
    return last_land, first_snow, geotransform, projection


def write_geotiff(
    path: Path,
    array: np.ndarray,
    geotransform: tuple,
    projection: str,
    descriptions: list[str],
) -> None:
    if array.ndim == 2:
        array = array[np.newaxis, ...]
    driver = gdal.GetDriverByName("GTiff")
    dataset = driver.Create(
        str(path),
        array.shape[2],
        array.shape[1],
        array.shape[0],
        gdal.GDT_Float32,
        options=["COMPRESS=DEFLATE", "TILED=YES"],
    )
    dataset.SetGeoTransform(geotransform)
    dataset.SetProjection(projection)
    for index, (band_array, description) in enumerate(zip(array, descriptions), start=1):
        band = dataset.GetRasterBand(index)
        band.SetNoDataValue(-9999)
        band.SetDescription(description)
        band.WriteArray(np.where(np.isfinite(band_array), band_array, -9999))
    dataset = None


def plot_summary(
    output_path: Path,
    seasons: list[str],
    maps: np.ndarray,
    scores: np.ndarray,
    loadings: np.ndarray,
    explained: np.ndarray,
) -> None:
    component_count = min(3, loadings.shape[0])
    figure, axes = plt.subplots(2, 3, figsize=(15, 9), constrained_layout=True)
    valid_counts = np.isfinite(maps).sum(axis=0)
    mean_map = np.full(maps.shape[1:], np.nan, dtype=np.float32)
    np.divide(
        np.nansum(maps, axis=0),
        valid_counts,
        out=mean_map,
        where=valid_counts > 0,
    )
    image = axes[0, 0].imshow(mean_map, cmap="viridis")
    axes[0, 0].set_title("Mean last-land day after 1 October")
    figure.colorbar(image, ax=axes[0, 0], shrink=0.8)

    x = np.arange(len(seasons))
    for component in range(component_count):
        axes[0, 1].plot(
            x, scores[:, component], marker="o", label=f"PC{component + 1}"
        )
    axes[0, 1].set_xticks(x, seasons, rotation=45, ha="right")
    axes[0, 1].set_title("Season scores")
    axes[0, 1].legend()

    axes[0, 2].bar(
        np.arange(1, len(explained) + 1), explained * 100, color="steelblue"
    )
    axes[0, 2].set_xlabel("Component")
    axes[0, 2].set_ylabel("Explained variance [%]")
    axes[0, 2].set_title("PCA variance")

    for component in range(3):
        axis = axes[1, component]
        if component >= component_count:
            axis.set_visible(False)
            continue
        loading = loadings[component]
        limit = np.nanpercentile(np.abs(loading), 99)
        image = axis.imshow(loading, cmap="RdBu_r", vmin=-limit, vmax=limit)
        axis.set_title(f"PC{component + 1} spatial loading")
        figure.colorbar(image, ax=axis, shrink=0.8)

    for axis in axes.ravel():
        axis.set_xticks([]) if axis not in (axes[0, 1], axes[0, 2]) else None
        axis.set_yticks([]) if axis not in (axes[0, 1], axes[0, 2]) else None
    figure.savefig(output_path, dpi=180)
    plt.close(figure)


def main() -> None:
    args = parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    indexed = index_scenes(args.sentinel_dir, args.start_month, args.end_month)
    indexed = {
        year: acquisitions
        for year, acquisitions in indexed.items()
        if len(acquisitions) >= args.min_acquisitions
    }
    if len(indexed) < 2:
        raise ValueError("At least two accumulation seasons are required for PCA")

    maps = []
    snow_bounds = []
    seasons = []
    acquisition_counts = []
    geotransform = None
    projection = ""
    for year, acquisitions in indexed.items():
        last_land, first_snow, transform, current_projection = transition_map(
            acquisitions,
            year,
            args.start_month,
            args.snow_threshold,
            args.max_zero_fraction,
        )
        if geotransform is None:
            geotransform = transform
            projection = current_projection
        elif transform != geotransform or last_land.shape != maps[0].shape:
            raise ValueError(f"Season {year}-{year + 1} uses a different grid")
        maps.append(last_land)
        snow_bounds.append(first_snow)
        seasons.append(f"{year}-{year + 1}")
        acquisition_counts.append(len(acquisitions))

    map_stack = np.stack(maps)
    snow_stack = np.stack(snow_bounds)
    minimum_seasons = max(2, int(np.ceil(args.min_season_fraction * len(seasons))))
    pca_mask = np.isfinite(map_stack).sum(axis=0) >= minimum_seasons
    matrix = map_stack[:, pca_mask]
    medians = np.nanmedian(matrix, axis=0)
    missing = np.where(~np.isfinite(matrix))
    matrix[missing] = medians[missing[1]]

    component_count = min(args.components, len(seasons) - 1, matrix.shape[1])
    pca = PCA(n_components=component_count, svd_solver="full")
    scores = pca.fit_transform(matrix)
    loading_maps = np.full(
        (component_count, *pca_mask.shape), np.nan, dtype=np.float32
    )
    loading_maps[:, pca_mask] = pca.components_.astype(np.float32)

    np.savez_compressed(
        args.output_dir / "last_land_pca.npz",
        seasons=np.asarray(seasons),
        last_land_day=map_stack,
        first_snow_day=snow_stack,
        pca_mask=pca_mask,
        pca_matrix=matrix,
        scores=scores,
        loadings=loading_maps,
        explained_variance_ratio=pca.explained_variance_ratio_,
        acquisition_counts=np.asarray(acquisition_counts),
        snow_threshold=args.snow_threshold,
    )
    assert geotransform is not None
    write_geotiff(
        args.output_dir / "last_land_days.tif",
        map_stack,
        geotransform,
        projection,
        seasons,
    )
    write_geotiff(
        args.output_dir / "pca_loadings.tif",
        loading_maps,
        geotransform,
        projection,
        [f"PC{index + 1}" for index in range(component_count)],
    )

    with (args.output_dir / "pca_scores.csv").open("w", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(
            [
                "season",
                "acquisitions",
                "transition_pixels",
                "median_last_land_day",
                "median_transition_window_days",
                *[f"PC{i + 1}" for i in range(component_count)],
            ]
        )
        for index, (season, count, season_scores) in enumerate(
            zip(seasons, acquisition_counts, scores)
        ):
            valid = np.isfinite(map_stack[index])
            transition_window = snow_stack[index] - map_stack[index]
            writer.writerow(
                [
                    season,
                    count,
                    int(valid.sum()),
                    float(np.nanmedian(map_stack[index])),
                    float(np.nanmedian(transition_window)),
                    *season_scores,
                ]
            )

    plot_summary(
        args.output_dir / "last_land_pca_summary.png",
        seasons,
        map_stack,
        scores,
        loading_maps,
        pca.explained_variance_ratio_,
    )
    print(f"Seasons: {len(seasons)}")
    print(f"PCA pixels: {pca_mask.sum()} / {pca_mask.size}")
    print(
        "Explained variance: "
        + ", ".join(
            f"PC{i + 1}={value * 100:.1f}%"
            for i, value in enumerate(pca.explained_variance_ratio_)
        )
    )
    print(f"Outputs: {args.output_dir.resolve()}")


if __name__ == "__main__":
    main()
