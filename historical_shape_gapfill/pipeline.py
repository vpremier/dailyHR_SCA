"""Standalone historical-shape refinement of an existing SCA reconstruction."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import xarray as xr

from reconstruction_provenance import HISTORICAL_SHAPE_ADJUSTMENT

from .algorithm import coarse_snow_counts, reallocate_hidden_pixels
from .patterns import HistoricalShapeLibrary


def load_config(path: Path) -> dict:
    with path.open() as stream:
        config = json.load(stream)
    config["_config_path"] = str(path.resolve())
    return config


def _date_key(value: np.datetime64) -> str:
    return pd.Timestamp(value).strftime("%Y%m%d")


def _ratio(value: int | list[int]) -> tuple[int, int]:
    if isinstance(value, int):
        return int(value), int(value)
    return int(value[0]), int(value[1])


def run_pipeline(config: dict, limit_days: int | None = None) -> Path:
    input_path = Path(config["input_netcdf"])
    output_path = Path(config["output_netcdf"])
    if output_path.exists() and not config.get("overwrite", False):
        raise FileExistsError(
            f"{output_path} already exists; set overwrite=true to replace it"
        )
    output_path.parent.mkdir(parents=True, exist_ok=True)
    diagnostics_path = output_path.with_suffix(".csv")
    ratio = _ratio(config.get("pixel_ratio", 10))

    source = xr.open_dataset(input_path)
    try:
        variable = config.get("sca_variable", "SCA")
        if variable not in source:
            raise KeyError(f"{variable!r} is not present in {input_path}")
        sca = source[variable].transpose("time", "y", "x")
        if sca.shape[1] % ratio[0] or sca.shape[2] % ratio[1]:
            raise ValueError("SCA grid is not divisible by pixel_ratio")
        method_name = config.get(
            "method_variable", "reconstruction_method"
        )
        methods = (
            source[method_name].transpose("time", "y", "x")
            if method_name in source
            else None
        )

        library = HistoricalShapeLibrary.load(
            Path(config["sentinel2_directory"]),
            snow_threshold=config.get("sentinel_snow_threshold", 15),
            max_zero_fraction=config.get("max_zero_fraction", 0.98),
        )
        if library.patterns.shape[1:] != sca.shape[1:]:
            raise ValueError(
                "Sentinel-2 pattern shape does not match the NetCDF grid"
            )
        if not (
            np.allclose(library.grid.x, sca.x.values, atol=1e-3)
            and np.allclose(library.grid.y, sca.y.values, atol=1e-3)
        ):
            raise ValueError(
                "Sentinel-2 and reconstruction coordinates are not aligned"
            )

        original_values = sca.values.copy()
        adjusted_values = original_values.copy()
        probability_values = np.full(
            original_values.shape, 255, dtype=np.uint8
        )
        support_values = np.zeros(
            original_values.shape, dtype=np.float32
        )
        observed_values = np.zeros(
            original_values.shape, dtype=np.uint8
        )
        changed_values = np.zeros(
            original_values.shape, dtype=np.uint8
        )
        coarse_shape = (
            original_values.shape[0],
            original_values.shape[1] // ratio[0],
            original_values.shape[2] // ratio[1],
        )
        conflict_values = np.zeros(coarse_shape, dtype=np.uint8)
        output_methods = methods.values.copy() if methods is not None else None
        diagnostics: list[dict] = []
        count = (
            sca.sizes["time"]
            if limit_days is None
            else min(limit_days, sca.sizes["time"])
        )

        for index in range(count):
            date_key = _date_key(sca.time.values[index])
            snow = original_values[index]
            valid = np.isin(snow, (0, 100))
            observation = library.observation(date_key)
            reason = ""
            if observation is None:
                reason = "no_sentinel2"
            elif not valid.any():
                reason = "no_valid_reconstruction"

            if not reason:
                observed = valid & (observation != 255)
                visible_fraction = float(observed.sum() / valid.sum())
                obscured_fraction = 1 - visible_fraction
                if (
                    visible_fraction
                    < config.get("minimum_visible_fraction", 0.05)
                ):
                    reason = "too_few_visible_pixels"
                elif (
                    obscured_fraction
                    < config.get("minimum_obscured_fraction", 0.02)
                ):
                    reason = "too_few_obscured_pixels"
            else:
                observed = np.zeros_like(valid)
                visible_fraction = 0.0
                obscured_fraction = 1.0

            if reason:
                diagnostics.append(
                    {
                        "date": pd.Timestamp(
                            sca.time.values[index]
                        ).date().isoformat(),
                        "processed": False,
                        "skip_reason": reason,
                        "visible_fraction": visible_fraction,
                        "obscured_fraction": obscured_fraction,
                        "patterns_used": 0,
                        "pixels_changed": 0,
                        "swaps_accepted": 0,
                        "constraint_conflicts": 0,
                    }
                )
                print(f"{date_key} ({index + 1}/{count}): skipped ({reason})")
                continue

            target_sca = float(np.mean(snow[valid] == 100) * 100)
            probability, support, pattern_info = (
                library.conditional_probability(
                    date_key,
                    target_sca,
                    observation,
                    top_k=config.get("pattern_top_k", 30),
                    doy_scale_days=config.get("doy_scale_days", 35),
                    sca_scale_percent=config.get(
                        "sca_scale_percent", 12
                    ),
                    anchor_mismatch_scale=config.get(
                        "anchor_mismatch_scale", 0.12
                    ),
                    minimum_anchor_overlap=config.get(
                        "minimum_anchor_overlap", 100
                    ),
                )
            )
            adjusted, changed, conflicts, allocation_info = (
                reallocate_hidden_pixels(
                    snow,
                    observation,
                    probability,
                    support,
                    ratio,
                    historical_weight=config.get(
                        "historical_weight", 1.0
                    ),
                    inertia_log_odds=config.get(
                        "inertia_log_odds", 0.25
                    ),
                    support_scale=config.get("support_scale", 8.0),
                    min_swap_score_gain=config.get(
                        "min_swap_score_gain", 0.2
                    ),
                    max_changed_fraction_per_cell=config.get(
                        "max_changed_fraction_per_cell", 0.2
                    ),
                )
            )
            before_counts = coarse_snow_counts(snow, ratio)
            after_counts = coarse_snow_counts(adjusted, ratio)
            if np.any((before_counts != after_counts) & ~conflicts):
                raise AssertionError(
                    "A non-conflicting MODIS cell changed its snow count"
                )

            adjusted_values[index] = adjusted
            changed_values[index] = changed.astype(np.uint8)
            observed_values[index] = observed.astype(np.uint8)
            probability_values[index] = np.where(
                valid,
                np.rint(np.clip(probability, 0, 1) * 100),
                255,
            ).astype(np.uint8)
            support_values[index] = np.where(valid, support, 0)
            conflict_values[index] = conflicts.astype(np.uint8)
            if output_methods is not None:
                output_methods[index][changed] = (
                    HISTORICAL_SHAPE_ADJUSTMENT
                )

            diagnostics.append(
                {
                    "date": pd.Timestamp(
                        sca.time.values[index]
                    ).date().isoformat(),
                    "processed": True,
                    "skip_reason": "",
                    "visible_fraction": visible_fraction,
                    "obscured_fraction": obscured_fraction,
                    **pattern_info,
                    **allocation_info,
                }
            )
            print(
                f"{date_key} ({index + 1}/{count}): "
                f"visible={visible_fraction:.1%}, "
                f"patterns={pattern_info['patterns_used']}, "
                f"changed={allocation_info['pixels_changed']}, "
                f"conflicts={allocation_info['constraint_conflicts']}"
            )

        output = xr.Dataset(
            data_vars={
                "SCA": sca.copy(data=adjusted_values),
                "SCA_original": sca.copy(data=original_values),
                "historical_shape_probability": sca.copy(
                    data=probability_values
                ),
                "historical_shape_support": sca.copy(
                    data=support_values
                ),
                "historical_shape_observed": sca.copy(
                    data=observed_values
                ),
                "historical_shape_changed": sca.copy(
                    data=changed_values
                ),
                "historical_shape_conflict": (
                    ("time", "modis_y", "modis_x"),
                    conflict_values,
                ),
            },
            coords={
                "time": sca.time,
                "y": sca.y,
                "x": sca.x,
                "modis_y": np.arange(coarse_shape[1]),
                "modis_x": np.arange(coarse_shape[2]),
            },
            attrs=dict(source.attrs),
        )
        if output_methods is not None:
            output[method_name] = methods.copy(data=output_methods)
            output[method_name].attrs.update(
                flag_values=np.arange(8, dtype=np.uint8),
                flag_meanings=(
                    "not_applicable high_resolution_observation "
                    "downscaled_observed_modis interpolated_modis "
                    "gam_gap_fill historical_high_resolution_gap_fill "
                    "event_driven_snowline_adjustment "
                    "historical_shape_adjustment"
                ),
            )
        if "spatial_ref" in source:
            output["spatial_ref"] = source["spatial_ref"]
        output.attrs.update(
            title="Historical-shape-constrained daily snow cover",
            source_netcdf=str(input_path.resolve()),
            source_config=config["_config_path"],
            method=(
                "Target-conditioned Sentinel-2 analogues and "
                "within-MODIS-cell snow/bare exchanges"
            ),
        )
        output["SCA"].attrs.update(
            description="Historical-shape-adjusted binary SCA"
        )
        output["SCA_original"].attrs.update(
            description="Unmodified input reconstruction"
        )
        output["historical_shape_probability"].attrs.update(
            units="percent",
            description="Conditional historical Sentinel-2 snow probability",
        )
        output["historical_shape_support"].attrs.update(
            units="1",
            description="Effective number of selected analogues at each pixel",
        )
        output["historical_shape_observed"].attrs.update(
            units="1",
            flag_values=np.array([0, 1], dtype=np.uint8),
            flag_meanings="obscured directly_observed_sentinel2",
        )
        output["historical_shape_changed"].attrs.update(
            units="1",
            flag_values=np.array([0, 1], dtype=np.uint8),
            flag_meanings="unchanged historical_shape_adjustment",
        )
        output["historical_shape_conflict"].attrs.update(
            flag_values=np.array([0, 1], dtype=np.uint8),
            flag_meanings="no_conflict sentinel_modis_count_conflict",
        )

        encoding = {
            "SCA": {
                "zlib": True,
                "complevel": 6,
                "dtype": sca.dtype,
            },
            "SCA_original": {
                "zlib": True,
                "complevel": 6,
                "dtype": sca.dtype,
            },
            "historical_shape_probability": {
                "zlib": True,
                "complevel": 6,
                "dtype": "uint8",
            },
            "historical_shape_support": {
                "zlib": True,
                "complevel": 6,
                "dtype": "float32",
            },
            "historical_shape_observed": {
                "zlib": True,
                "complevel": 6,
                "dtype": "uint8",
            },
            "historical_shape_changed": {
                "zlib": True,
                "complevel": 6,
                "dtype": "uint8",
            },
            "historical_shape_conflict": {
                "zlib": True,
                "complevel": 6,
                "dtype": "uint8",
            },
        }
        if output_methods is not None:
            encoding[method_name] = {
                "zlib": True,
                "complevel": 6,
                "dtype": "uint8",
            }
        output.to_netcdf(output_path, encoding=encoding)
        pd.DataFrame(diagnostics).to_csv(diagnostics_path, index=False)
    finally:
        source.close()

    print(f"Wrote {output_path}")
    print(f"Wrote {diagnostics_path}")
    return output_path
