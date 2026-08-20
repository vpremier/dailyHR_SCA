#!/usr/bin/env python3
"""Run the isolated event-driven SCA reconstruction prototype."""

from __future__ import annotations

import argparse
import json
import re
import sys
from collections import defaultdict
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import xarray as xr
from osgeo import gdal

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from event_driven_sca.algorithm import (  # noqa: E402
    DEFAULT_LAPSE_RATES,
    apply_snowfall_event,
    detect_snowfall_events,
    interpolate_melt,
    observed_binary,
    pair_sca,
    snowfall_line_elevation,
)


DATE_PATTERN = re.compile(r"_(20\d{6})T\d{6}")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "config",
        nargs="?",
        type=Path,
        default=Path(__file__).with_name("config_rofental.json"),
    )
    return parser.parse_args()


def read_config(path: Path) -> dict:
    with path.open() as stream:
        config = json.load(stream)
    config["_base_dir"] = path.resolve().parent
    output = Path(config["output_path"])
    if not output.is_absolute():
        output = config["_base_dir"] / output
    config["output_path"] = output
    return config


def index_sentinel2(directory: Path) -> dict[pd.Timestamp, tuple[Path, ...]]:
    indexed: defaultdict[pd.Timestamp, list[Path]] = defaultdict(list)
    for path in sorted(directory.glob("*/SCF/*_SnowFLAKES.tif")):
        match = DATE_PATTERN.search(path.name)
        if match:
            indexed[pd.to_datetime(match.group(1), format="%Y%m%d")].append(path)
    return {day: tuple(paths) for day, paths in sorted(indexed.items())}


def raster_grid(path: Path) -> tuple[tuple[int, int], tuple, str]:
    dataset = gdal.Open(str(path), gdal.GA_ReadOnly)
    if dataset is None:
        raise OSError(f"Could not read {path}")
    result = (
        (dataset.RasterYSize, dataset.RasterXSize),
        dataset.GetGeoTransform(),
        dataset.GetProjection(),
    )
    dataset = None
    return result


def read_combined(paths: tuple[Path, ...]) -> np.ndarray:
    arrays = []
    reference = None
    for path in paths:
        dataset = gdal.Open(str(path), gdal.GA_ReadOnly)
        if dataset is None:
            raise OSError(f"Could not read {path}")
        array = dataset.ReadAsArray().astype(np.float32)
        grid = (array.shape, dataset.GetGeoTransform(), dataset.GetProjection())
        if reference is None:
            reference = grid
        elif grid != reference:
            raise ValueError(f"Sentinel-2 grid mismatch: {path}")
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
    return combined


def warp_raster_to_grid(
    path: Path,
    shape: tuple[int, int],
    transform: tuple,
    projection: str,
    resampling: str,
) -> np.ndarray:
    rows, cols = shape
    xmin = transform[0]
    ymax = transform[3]
    xmax = xmin + cols * transform[1]
    ymin = ymax + rows * transform[5]
    source = gdal.Open(str(path), gdal.GA_ReadOnly)
    if source is None:
        raise OSError(f"Could not read {path}")
    source_projection = source.GetProjection() or "EPSG:25832"
    warped = gdal.Warp(
        "",
        source,
        format="MEM",
        outputBounds=(xmin, ymin, xmax, ymax),
        width=cols,
        height=rows,
        srcSRS=source_projection,
        dstSRS=projection or "EPSG:25832",
        resampleAlg=resampling,
        outputType=gdal.GDT_Float32,
        dstNodata=np.nan,
    )
    if warped is None:
        raise OSError(f"Could not align {path} to the Sentinel-2 grid")
    array = warped.ReadAsArray().astype(np.float32)
    warped = None
    source = None
    return array


def grid_from_xy(xs: np.ndarray, ys: np.ndarray) -> tuple[tuple[int, int], tuple]:
    xres = float(np.median(np.diff(xs)))
    yres = float(np.median(np.diff(ys)))
    transform = (
        float(xs[0] - xres / 2),
        xres,
        0.0,
        float(ys[0] - yres / 2),
        0.0,
        yres,
    )
    return (len(ys), len(xs)), transform


def choose_station(
    dataset: xr.Dataset,
    config: dict,
    model_dem: np.ndarray,
) -> tuple[int, int]:
    xs = dataset.x.values
    ys = dataset.y.values
    if config.get("station_x") is not None and config.get("station_y") is not None:
        col = int(np.abs(xs - config["station_x"]).argmin())
        row = int(np.abs(ys - config["station_y"]).argmin())
        return row, col

    variable = dataset[config["snow_depth_variable"]]
    valid = np.isfinite(variable.isel(time1=0).values) & np.isfinite(model_dem)
    target = float(config.get("automatic_station_target_elevation_m", 2500))
    yy, xx = np.indices(valid.shape)
    center_distance = np.hypot(yy - valid.shape[0] / 2, xx - valid.shape[1] / 2)
    cost = np.abs(model_dem - target) + 0.01 * center_distance
    cost[~valid] = np.inf
    if not np.isfinite(cost).any():
        raise ValueError("No valid model pixel is available for the simulated station")
    return tuple(int(value) for value in np.unravel_index(np.argmin(cost), cost.shape))


def point_series(data_array: xr.DataArray, row: int, col: int) -> pd.Series:
    time_dim = next(dim for dim in data_array.dims if dim.startswith("time"))
    values = data_array.isel(y=row, x=col).values.astype(np.float64)
    dates = pd.DatetimeIndex(data_array[time_dim].values).normalize()
    return pd.Series(values, index=dates).groupby(level=0).mean()


def prepare_observations(
    index: dict[pd.Timestamp, tuple[Path, ...]],
    analysis_mask: np.ndarray,
    station_snow_depth: pd.Series | None,
    start: pd.Timestamp | None,
    end: pd.Timestamp | None,
    max_cloud_fraction: float,
) -> tuple[list[pd.Timestamp], list[np.ndarray]]:
    dates = []
    arrays = []
    for day, paths in index.items():
        if (start is not None and day < start) or (end is not None and day > end):
            continue
        array = read_combined(paths)
        valid = analysis_mask & np.isfinite(array)
        valid_fraction = valid.sum() / analysis_mask.sum()
        zero_fraction = np.mean(array[valid] == 0) if valid.any() else np.nan
        if valid_fraction < 1 - max_cloud_fraction:
            continue
        station_depth = (
            station_snow_depth.get(day, np.nan)
            if station_snow_depth is not None
            else np.nan
        )
        if (
            np.isfinite(zero_fraction)
            and zero_fraction >= 0.98
            and np.isfinite(station_depth)
            and station_depth >= 0.05
        ):
            print(
                f"Skipping inconsistent all-zero Sentinel-2 scene: {day.date()} "
                f"(station HS={station_depth:.2f} m)"
            )
            continue
        dates.append(day)
        arrays.append(array)
    return dates, arrays


def reconstruct(config: dict) -> tuple[xr.Dataset, pd.DataFrame, pd.DataFrame, dict]:
    s2_index = index_sentinel2(Path(config["sentinel2_directory"]))
    if not s2_index:
        raise ValueError("No Sentinel-2 SnowFLAKES rasters found")
    first_path = next(iter(s2_index.values()))[0]
    target_shape, target_transform, projection = raster_grid(first_path)
    dem = warp_raster_to_grid(
        Path(config["dem_path"]), target_shape, target_transform, projection, "bilinear"
    )
    water = warp_raster_to_grid(
        Path(config["water_mask_path"]),
        target_shape,
        target_transform,
        projection,
        "near",
    )
    glacier = warp_raster_to_grid(
        Path(config["glacier_mask_path"]),
        target_shape,
        target_transform,
        projection,
        "near",
    )
    analysis_mask = np.isfinite(dem) & (dem > 0) & (water != 1) & (glacier != 1)

    model_output = config.get("model_output")
    if model_output:
        with xr.open_dataset(model_output) as model:
            model_shape, model_transform = grid_from_xy(model.x.values, model.y.values)
            model_dem = warp_raster_to_grid(
                Path(config["dem_path"]),
                model_shape,
                model_transform,
                str(model.crs.attrs.get("crs_wkt", "EPSG:25832")),
                "bilinear",
            )
            row, col = choose_station(model, config, model_dem)
            station_x = float(model.x.values[col])
            station_y = float(model.y.values[row])
            station_elevation = float(model_dem[row, col])
            snow_depth = point_series(model[config["snow_depth_variable"]], row, col)
            temperature = point_series(model[config["temperature_variable"]], row, col)

        station = pd.concat(
            [snow_depth.rename("snow_depth_m"), temperature.rename("temperature_k")],
            axis=1,
            join="inner",
        ).sort_index()
        events, changes = detect_snowfall_events(
            station.snow_depth_m.values,
            station.temperature_k.values,
            float(config["min_snow_depth_increase_m"]),
            float(config["max_event_temperature_c"]),
        )
        station["snow_depth_change_m"] = changes
        station["snowfall_event"] = events
        lapse_rates = np.asarray(config.get("lapse_rates_k_m", DEFAULT_LAPSE_RATES))
        station["lapse_rate_k_m"] = [
            lapse_rates[day.month - 1] for day in station.index
        ]
        station["snowline_m"] = np.nan
        for day in station.index[events]:
            station.loc[day, "snowline_m"] = snowfall_line_elevation(
                station.loc[day, "temperature_k"],
                station_elevation,
                station.loc[day, "lapse_rate_k_m"],
                273.15 + float(config["snow_phase_temperature_c"]),
                enforce_station_snow=True,
            )
        forcing_mode = "model_station"
        observation_start = station.index.min()
        observation_end = station.index.max()
        station_snow_depth = station.snow_depth_m
    else:
        station = pd.DataFrame(
            columns=[
                "snow_depth_m",
                "temperature_k",
                "snow_depth_change_m",
                "snowfall_event",
                "lapse_rate_k_m",
                "snowline_m",
            ],
            index=pd.DatetimeIndex([], name="date"),
        )
        events = np.zeros(0, dtype=bool)
        row = col = None
        station_x = station_y = station_elevation = None
        forcing_mode = "sentinel_only"
        observation_start = observation_end = None
        station_snow_depth = None

    observation_dates, observations = prepare_observations(
        s2_index,
        analysis_mask,
        station_snow_depth,
        observation_start,
        observation_end,
        float(config["max_cloud_fraction"]),
    )
    if len(observation_dates) < 2:
        raise ValueError("Fewer than two sufficiently clear Sentinel-2 observations")

    daily_dates = pd.date_range(observation_dates[0], observation_dates[-1], freq="D")
    output = np.full((len(daily_dates), *target_shape), 255, dtype=np.int16)
    source = np.full(len(daily_dates), "unassigned", dtype=object)
    date_position = {day: i for i, day in enumerate(daily_dates)}
    first_binary, first_valid = observed_binary(
        observations[0], float(config["snow_fraction_threshold"])
    )
    state = np.zeros(target_shape, dtype=np.float32)
    state[first_valid & analysis_mask] = first_binary[first_valid & analysis_mask]
    state[~analysis_mask] = np.nan
    output[0] = np.where(np.isfinite(state), np.rint(state), 255).astype(np.int16)
    source[0] = "sentinel"
    intervals = []

    for interval_index in range(len(observation_dates) - 1):
        start_day = observation_dates[interval_index]
        end_day = observation_dates[interval_index + 1]
        first_obs = observations[interval_index]
        second_obs = observations[interval_index + 1]
        first_sca, second_sca, common_pixels = pair_sca(
            first_obs,
            second_obs,
            analysis_mask,
            float(config["snow_fraction_threshold"]),
        )
        is_melt = (
            np.isfinite(first_sca)
            and np.isfinite(second_sca)
            and second_sca
            < first_sca - float(config["sca_decrease_tolerance_percent"])
        )
        mode = "melt_interpolation" if is_melt else "hold_or_accumulate"
        start_state = state.copy()
        end_binary, end_valid = observed_binary(
            second_obs, float(config["snow_fraction_threshold"])
        )
        end_state = start_state.copy()
        observed_pixels = analysis_mask & end_valid
        end_state[observed_pixels] = end_binary[observed_pixels]
        interval_days = (end_day - start_day).days
        event_count = 0

        for offset in range(1, interval_days + 1):
            day = start_day + pd.Timedelta(days=offset)
            position = date_position[day]
            if is_melt:
                state = interpolate_melt(
                    start_state, end_state, offset / interval_days, analysis_mask
                )
                source[position] = "melt_interpolation"
            else:
                if day in station.index and bool(station.loc[day, "snowfall_event"]):
                    state = apply_snowfall_event(
                        state,
                        dem,
                        analysis_mask,
                        float(station.loc[day, "snowline_m"]),
                    )
                    event_count += 1
                    source[position] = "snowfall_event"
                else:
                    source[position] = "held_constant"

            if day == end_day:
                state[observed_pixels] = end_binary[observed_pixels]
                source[position] = "sentinel"
            output[position] = np.where(
                np.isfinite(state), np.rint(state), 255
            ).astype(np.int16)

        intervals.append(
            {
                "start_date": start_day.date().isoformat(),
                "end_date": end_day.date().isoformat(),
                "days": interval_days,
                "sca_start_percent": first_sca,
                "sca_end_percent": second_sca,
                "common_valid_pixels": common_pixels,
                "mode": mode,
                "snowfall_events": event_count,
            }
        )

    output[:, water == 1] = 210
    output[:, glacier == 1] = 215
    x = target_transform[0] + (np.arange(target_shape[1]) + 0.5) * target_transform[1]
    y = target_transform[3] + (np.arange(target_shape[0]) + 0.5) * target_transform[5]
    result_attrs = {
        "title": "Experimental event-driven daily SCA reconstruction",
        "crs_wkt": projection,
        "forcing_mode": forcing_mode,
        "method": (
            "Melt intervals are linearly interpolated; stable/increasing "
            "intervals are held constant and expanded above snowfall lines "
            "on model-station snow-depth events."
            if model_output
            else "Sentinel-only fallback: melt intervals are linearly interpolated; "
            "stable/increasing intervals are held constant without snowfall forcing."
        ),
    }
    if model_output:
        result_attrs.update(
            {
                "station_x": station_x,
                "station_y": station_y,
                "station_elevation_m": station_elevation,
                "station_model_row": row,
                "station_model_col": col,
            }
        )

    result = xr.Dataset(
        data_vars={
            "SCA": (("time", "y", "x"), output),
            "source": (("time",), source.astype(str)),
        },
        coords={"time": daily_dates, "y": y, "x": x},
        attrs=result_attrs,
    )
    diagnostics = pd.DataFrame(index=daily_dates)
    diagnostics.index.name = "date"
    diagnostics["source"] = source
    diagnostics["sca_percent"] = [
        np.mean((array >= 0) & (array <= 100) & (array > 15))
        / np.mean((array >= 0) & (array <= 100))
        * 100
        if np.any((array >= 0) & (array <= 100))
        else np.nan
        for array in output
    ]
    diagnostics = diagnostics.join(station, how="left")
    metadata = {
        "forcing_mode": forcing_mode,
        "station_x": station_x,
        "station_y": station_y,
        "station_elevation_m": station_elevation,
        "station_row": row,
        "station_col": col,
        "sentinel_observations": len(observation_dates),
        "snowfall_events": int(events.sum()),
        "analysis_pixels": int(analysis_mask.sum()),
    }
    return result, diagnostics, pd.DataFrame(intervals), metadata


def write_outputs(
    result: xr.Dataset,
    diagnostics: pd.DataFrame,
    intervals: pd.DataFrame,
    metadata: dict,
    output_path: Path,
) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    result.to_netcdf(
        output_path,
        encoding={"SCA": {"zlib": True, "complevel": 4, "dtype": "int16"}},
    )
    diagnostics.to_csv(output_path.with_name(output_path.stem + "_daily.csv"))
    intervals.to_csv(
        output_path.with_name(output_path.stem + "_intervals.csv"), index=False
    )
    output_path.with_name(output_path.stem + "_metadata.json").write_text(
        json.dumps(metadata, indent=2) + "\n"
    )

    figure, axes = plt.subplots(3, 1, figsize=(15, 9), sharex=True)
    axes[0].plot(diagnostics.index, diagnostics.snow_depth_m, color="steelblue")
    event_rows = diagnostics[diagnostics.snowfall_event.fillna(False)]
    axes[0].scatter(
        event_rows.index,
        event_rows.snow_depth_m,
        color="navy",
        s=12,
        label="detected snowfall",
    )
    axes[0].set_ylabel("Station HS [m]")
    if metadata["forcing_mode"] == "model_station":
        axes[0].legend()
    else:
        axes[0].text(
            0.5,
            0.5,
            "Sentinel-only mode: no snow-height forcing",
            ha="center",
            va="center",
            transform=axes[0].transAxes,
        )
    axes[1].plot(diagnostics.index, diagnostics.sca_percent, color="darkgreen")
    axes[1].set_ylabel("Reconstructed SCA [%]")
    axes[2].scatter(
        event_rows.index, event_rows.snowline_m, color="tab:blue", s=12
    )
    axes[2].set_ylabel("Event snowline [m]")
    axes[2].set_xlabel("Date")
    title = "Event-driven SCA prototype"
    if metadata["forcing_mode"] == "model_station":
        title += f" — simulated station {metadata['station_elevation_m']:.0f} m"
    else:
        title += " — Sentinel-only fallback"
    figure.suptitle(title)
    figure.tight_layout()
    figure.savefig(output_path.with_name(output_path.stem + "_summary.png"), dpi=180)
    plt.close(figure)


def main() -> None:
    args = parse_args()
    config = read_config(args.config)
    result, diagnostics, intervals, metadata = reconstruct(config)
    write_outputs(result, diagnostics, intervals, metadata, config["output_path"])
    print(json.dumps(metadata, indent=2))
    print(f"Output: {config['output_path']}")


if __name__ == "__main__":
    main()
