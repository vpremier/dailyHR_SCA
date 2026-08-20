"""Prepare daily snowfall-event forcing for the original SCA workflow."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import xarray as xr
from osgeo import gdal

from event_driven_sca.algorithm import (
    DEFAULT_LAPSE_RATES,
    detect_snowfall_events,
    snowfall_line_elevation,
)


def _model_grid(dataset: xr.Dataset) -> tuple[tuple[int, int], tuple]:
    xs = dataset.x.values
    ys = dataset.y.values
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


def _dem_on_model_grid(path: str | Path, dataset: xr.Dataset) -> np.ndarray:
    shape, transform = _model_grid(dataset)
    rows, cols = shape
    x2 = transform[0] + cols * transform[1]
    y2 = transform[3] + rows * transform[5]
    source = gdal.Open(str(path), gdal.GA_ReadOnly)
    if source is None:
        raise OSError(f"Could not read DEM: {path}")
    model_crs = str(dataset.crs.attrs.get("crs_wkt", "EPSG:25832"))
    warped = gdal.Warp(
        "",
        source,
        format="MEM",
        outputBounds=(
            min(transform[0], x2),
            min(transform[3], y2),
            max(transform[0], x2),
            max(transform[3], y2),
        ),
        width=cols,
        height=rows,
        srcSRS=source.GetProjection() or None,
        dstSRS=model_crs,
        resampleAlg="bilinear",
        outputType=gdal.GDT_Float32,
        dstNodata=np.nan,
    )
    if warped is None:
        raise OSError(f"Could not align DEM to model grid: {path}")
    result = warped.ReadAsArray().astype(np.float32)
    warped = None
    source = None
    return result


def _time_dimension(array: xr.DataArray) -> str:
    candidates = [dim for dim in array.dims if dim.lower().startswith("time")]
    if not candidates:
        raise ValueError(f"No time dimension found in {array.name}")
    return candidates[0]


def _station_index(
    dataset: xr.Dataset,
    snow_depth: xr.DataArray,
    dem: np.ndarray,
    config: dict,
) -> tuple[int, int]:
    if config.get("station_x") is not None and config.get("station_y") is not None:
        col = int(np.abs(dataset.x.values - config["station_x"]).argmin())
        row = int(np.abs(dataset.y.values - config["station_y"]).argmin())
        return row, col

    time_dim = _time_dimension(snow_depth)
    valid = np.isfinite(snow_depth).any(dim=time_dim).values & np.isfinite(dem)
    target = float(config.get("automatic_station_target_elevation_m", 2500))
    yy, xx = np.indices(valid.shape)
    centre_distance = np.hypot(yy - valid.shape[0] / 2, xx - valid.shape[1] / 2)
    cost = np.abs(dem - target) + 0.01 * centre_distance
    cost[~valid] = np.inf
    if not np.isfinite(cost).any():
        raise ValueError("No valid model pixel is available for snowfall forcing")
    return tuple(int(value) for value in np.unravel_index(np.argmin(cost), cost.shape))


def _point_series(array: xr.DataArray, row: int, col: int) -> pd.Series:
    time_dim = _time_dimension(array)
    values = array.isel(y=row, x=col).values.astype(np.float64)
    dates = pd.DatetimeIndex(array[time_dim].values).normalize()
    return pd.Series(values, index=dates).groupby(level=0).mean()


def load_event_snowlines(config: dict) -> tuple[dict[pd.Timestamp, float], dict]:
    """Load a simulated station and return snowlines on detected event days."""
    if not config.get("model_output"):
        return {}, {
            "forcing_mode": "none",
            "station_x": None,
            "station_y": None,
            "station_elevation_m": None,
            "station_model_row": None,
            "station_model_col": None,
            "snowfall_events": 0,
        }

    with xr.open_dataset(config["model_output"]) as model:
        snow_depth = model[config.get("snow_depth_variable", "ens_mean_snowdepth_daily")]
        temperature = model[config.get("temperature_variable", "ens_mean_temp_daily")]
        dem = _dem_on_model_grid(config["dem_path"], model)
        row, col = _station_index(model, snow_depth, dem, config)
        depth_series = _point_series(snow_depth, row, col)
        temperature_series = _point_series(temperature, row, col)
        station_x = float(model.x.values[col])
        station_y = float(model.y.values[row])
        station_elevation = float(dem[row, col])

    station = pd.concat(
        [depth_series.rename("snow_depth"), temperature_series.rename("temperature")],
        axis=1,
        join="inner",
    ).sort_index()
    events, _ = detect_snowfall_events(
        station.snow_depth.values,
        station.temperature.values,
        float(config.get("min_snow_depth_increase_m", 0.02)),
        float(config.get("max_event_temperature_c", 2.0)),
    )
    lapse_rates = np.asarray(config.get("lapse_rates_k_m", DEFAULT_LAPSE_RATES))
    phase_temperature = 273.15 + float(config.get("snow_phase_temperature_c", 0.0))
    snowlines = {}
    for day in station.index[events]:
        snowlines[day] = snowfall_line_elevation(
            float(station.loc[day, "temperature"]),
            station_elevation,
            float(lapse_rates[day.month - 1]),
            phase_temperature,
            enforce_station_snow=True,
        )
    metadata = {
        "forcing_mode": "model_station",
        "station_x": station_x,
        "station_y": station_y,
        "station_elevation_m": station_elevation,
        "station_model_row": row,
        "station_model_col": col,
        "snowfall_events": len(snowlines),
    }
    return snowlines, metadata
