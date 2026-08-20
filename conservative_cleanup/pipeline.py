"""End-to-end conservative cleanup of an existing daily SCA NetCDF."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import xarray as xr

from .algorithm import cleanup_map, coarse_snow_counts, detect_boundary_artifacts
from .patterns import SentinelPatternLibrary


def load_config(path: Path) -> dict:
    with path.open() as stream:
        config = json.load(stream)
    config["_config_path"] = str(path.resolve())
    return config


def _date_key(value: np.datetime64) -> str:
    return pd.Timestamp(value).strftime("%Y%m%d")


def run_pipeline(config: dict, limit_days: int | None = None) -> Path:
    input_path = Path(config["input_netcdf"])
    output_path = Path(config["output_netcdf"])
    output_path.parent.mkdir(parents=True, exist_ok=True)
    diagnostics_path = output_path.with_suffix(".csv")
    ratio_value = config.get("pixel_ratio", 10)
    ratio = (
        (int(ratio_value), int(ratio_value))
        if isinstance(ratio_value, int)
        else (int(ratio_value[0]), int(ratio_value[1]))
    )

    source = xr.open_dataset(input_path)
    variable = config.get("sca_variable", "SCA")
    if variable not in source:
        raise KeyError(f"{variable!r} is not present in {input_path}")
    sca = source[variable].transpose("time", "y", "x")
    method_name = config.get("method_variable", "reconstruction_method")
    methods = source[method_name].transpose("time", "y", "x") if method_name in source else None

    library = SentinelPatternLibrary.load(
        Path(config["sentinel2_directory"]),
        snow_threshold=config.get("sentinel_snow_threshold", 15),
        max_zero_fraction=config.get("max_zero_fraction", 0.98),
    )
    if library.patterns.shape[1:] != sca.shape[1:]:
        raise ValueError(
            f"Sentinel shape {library.patterns.shape[1:]} does not match NetCDF shape {sca.shape[1:]}"
        )
    if not (
        np.allclose(library.grid.x, sca.x.values, atol=1e-3)
        and np.allclose(library.grid.y, sca.y.values, atol=1e-3)
    ):
        raise ValueError("Sentinel-2 and NetCDF coordinates are not aligned")

    count = sca.sizes["time"] if limit_days is None else min(limit_days, sca.sizes["time"])
    original_values = sca.values.copy()
    cleaned_values = original_values.copy()
    probability_values = np.full(original_values.shape, 255, dtype=np.uint8)
    changed_values = np.zeros(original_values.shape, dtype=np.uint8)
    diagnostics: list[dict] = []
    detector_options = {
        "min_boundary_rate": config.get("min_boundary_rate", 0.4),
        "min_boundary_excess": config.get("min_boundary_excess", 0.2),
        "min_valid_pairs": config.get("min_valid_pairs", 4),
    }

    for index in range(count):
        snow = original_values[index]
        valid = np.isin(snow, (0, 100))
        date_key = _date_key(sca.time.values[index])
        target_sca = float(np.mean(snow[valid] == 100) * 100) if valid.any() else np.nan
        method = methods.values[index] if methods is not None else None
        observed = (method == 1) & valid if method is not None else np.zeros_like(valid)
        mutable = valid & (method != 1) if method is not None else valid

        probability, pattern_info = library.probability(
            date_key,
            target_sca,
            observed_snow=snow,
            observed_mask=observed,
            top_k=config.get("pattern_top_k", 30),
            doy_scale_days=config.get("doy_scale_days", 35),
            sca_scale_percent=config.get("sca_scale_percent", 12),
            anchor_mismatch_scale=config.get("anchor_mismatch_scale", 0.2),
        )
        probability_values[index] = np.where(
            valid, np.rint(np.clip(probability, 0, 1) * 100), 255
        ).astype(np.uint8)
        artifacts_before = detect_boundary_artifacts(snow, ratio, **detector_options)
        cleaned, changed, cleanup_info = cleanup_map(
            snow,
            probability,
            mutable,
            ratio,
            artifacts=artifacts_before,
            band_width=config.get("band_width_pixels", 2),
            max_changed_fraction_per_cell=config.get(
                "max_changed_fraction_per_cell", 0.1
            ),
            max_candidates_per_class=config.get("max_candidates_per_class", 16),
            spatial_weight=config.get("spatial_weight", 0.35),
            boundary_weight=config.get("boundary_weight", 1.5),
        )
        artifacts_after = detect_boundary_artifacts(cleaned, ratio, **detector_options)
        if not np.array_equal(
            coarse_snow_counts(snow, ratio), coarse_snow_counts(cleaned, ratio)
        ):
            raise AssertionError("Cleanup changed a MODIS-cell snow count")
        cleaned_values[index] = cleaned
        changed_values[index] = changed.astype(np.uint8)
        diagnostics.append(
            {
                "date": pd.Timestamp(sca.time.values[index]).date().isoformat(),
                "catchment_sca_percent": target_sca,
                "patterns_used": pattern_info["patterns_used"],
                "median_pattern_doy_distance": pattern_info.get("median_doy_distance", np.nan),
                "median_pattern_sca_distance": pattern_info.get("median_sca_distance", np.nan),
                "artifacts_before": len(artifacts_before),
                "artifacts_after": len(artifacts_after),
                "swaps_accepted": cleanup_info["swaps_accepted"],
                "pixels_changed": cleanup_info["pixels_changed"],
            }
        )
        print(
            f"{date_key} ({index + 1}/{count}): patterns={pattern_info['patterns_used']}, "
            f"artifacts={len(artifacts_before)}->{len(artifacts_after)}, "
            f"changed={cleanup_info['pixels_changed']}"
        )

    output = xr.Dataset(
        data_vars={
            "SCA": sca.copy(data=cleaned_values),
            "SCA_original": sca.copy(data=original_values),
            "cleanup_probability": sca.copy(data=probability_values),
            "cleanup_changed": sca.copy(data=changed_values),
        },
        coords={"time": sca.time, "y": sca.y, "x": sca.x},
        attrs=dict(source.attrs),
    )
    if methods is not None:
        output[method_name] = methods
    if "spatial_ref" in source:
        output["spatial_ref"] = source["spatial_ref"]
    output.attrs.update(
        title="Conservatively cleaned daily snow cover",
        cleanup_method=(
            "Sentinel-2 conditional pattern prior and within-MODIS-cell class swaps"
        ),
        source_netcdf=str(input_path.resolve()),
        source_config=config["_config_path"],
    )
    output["SCA"].attrs.update(description="Cleaned binary SCA; original special codes retained")
    output["SCA_original"].attrs.update(description="Unmodified input SCA")
    output["cleanup_probability"].attrs.update(
        units="percent", description="Historical Sentinel-2 conditional snow probability"
    )
    output["cleanup_changed"].attrs.update(
        flag_values=np.array([0, 1], dtype=np.uint8),
        flag_meanings="unchanged changed_by_cleanup",
    )
    encoding = {
        "SCA": {"zlib": True, "complevel": 6, "dtype": sca.dtype},
        "SCA_original": {"zlib": True, "complevel": 6, "dtype": sca.dtype},
        "cleanup_probability": {"zlib": True, "complevel": 6, "dtype": "uint8"},
        "cleanup_changed": {"zlib": True, "complevel": 6, "dtype": "uint8"},
    }
    if methods is not None:
        encoding[method_name] = {"zlib": True, "complevel": 6, "dtype": "uint8"}
    output.to_netcdf(output_path, encoding=encoding)
    pd.DataFrame(diagnostics).to_csv(diagnostics_path, index=False)
    source.close()
    print(f"Wrote {output_path}")
    print(f"Wrote {diagnostics_path}")
    return output_path
