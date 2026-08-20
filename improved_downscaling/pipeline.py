"""End-to-end experimental downscaling pipeline."""

from __future__ import annotations

import json
from bisect import bisect_left
from datetime import datetime
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import sklearn
import xarray as xr
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import accuracy_score, brier_score_loss, roc_auc_score

from .algorithm import (
    FEATURE_NAMES,
    aggregate_binary,
    calibrate_probabilities,
    constrained_binary,
    expand_nearest,
    feature_matrix,
    fill_spatial_nearest,
    interpolate_modis_time,
    smooth_masked,
)
from .raster_io import (
    RasterGrid,
    assert_nested_grids,
    index_modis,
    index_sentinel2,
    read_combined,
    read_single,
)


def load_config(path: Path) -> dict:
    with path.open() as stream:
        config = json.load(stream)
    config["_config_path"] = str(path.resolve())
    return config


def valid_fraction(array: np.ndarray) -> np.ndarray:
    return np.where((array >= 0) & (array <= 100), array, np.nan).astype(np.float32)


def prepare_terrain(config: dict) -> tuple[dict[str, np.ndarray], RasterGrid, np.ndarray]:
    elevation, grid = read_single(Path(config["dem_path"]))
    slope, slope_grid = read_single(Path(config["slope_path"]))
    aspect, aspect_grid = read_single(Path(config["aspect_path"]))
    water, water_grid = read_single(Path(config["water_mask_path"]))
    if not (grid == slope_grid == aspect_grid == water_grid):
        raise ValueError("DEM, slope, aspect, and water mask must share one grid")
    radians = np.deg2rad(aspect)
    terrain = {
        "elevation": elevation.astype(np.float32),
        "slope": slope.astype(np.float32),
        "northness": np.cos(radians).astype(np.float32),
        "eastness": np.sin(radians).astype(np.float32),
    }
    valid = np.isfinite(elevation) & (water != 1)
    return terrain, grid, valid


def compute_persistence(
    s2_index: dict[str, tuple[Path, ...]],
    shape: tuple[int, int],
    valid_land: np.ndarray,
    threshold: float,
) -> np.ndarray:
    snow_sum = np.zeros(shape, dtype=np.float64)
    valid_count = np.zeros(shape, dtype=np.uint16)
    for number, paths in enumerate(s2_index.values(), start=1):
        array, _ = read_combined(paths)
        valid = (array >= 0) & (array <= 100) & valid_land
        snow_sum[valid] += array[valid] > threshold
        valid_count[valid] += 1
        if number % 100 == 0:
            print(f"  persistence: {number}/{len(s2_index)} Sentinel-2 dates")
    return np.divide(
        snow_sum,
        valid_count,
        out=np.full(shape, 0.5, dtype=np.float64),
        where=valid_count > 0,
    ).astype(np.float32)


def choose_training_dates(
    paired: list[str], config: dict, rng: np.random.Generator
) -> list[str]:
    start = config.get("training_date_start")
    end = config.get("training_date_end")
    selected = [date for date in paired if (not start or date >= start.replace("-", ""))]
    selected = [date for date in selected if (not end or date <= end.replace("-", ""))]
    maximum = config.get("max_training_scenes")
    if maximum and len(selected) > maximum:
        positions = np.sort(rng.choice(len(selected), size=maximum, replace=False))
        selected = [selected[position] for position in positions]
    return selected


def balanced_sample(
    labels: np.ndarray, candidates: np.ndarray, maximum: int, rng: np.random.Generator
) -> np.ndarray:
    snow = candidates[labels[candidates] == 1]
    bare = candidates[labels[candidates] == 0]
    half = maximum // 2
    snow_n = min(half, snow.size)
    bare_n = min(half, bare.size)
    selected = [
        rng.choice(snow, snow_n, replace=False) if snow_n else np.array([], dtype=int),
        rng.choice(bare, bare_n, replace=False) if bare_n else np.array([], dtype=int),
    ]
    remainder = maximum - snow_n - bare_n
    if remainder:
        unused = np.setdiff1d(candidates, np.concatenate(selected), assume_unique=False)
        if unused.size:
            selected.append(rng.choice(unused, min(remainder, unused.size), replace=False))
    return np.concatenate(selected).astype(int)


def train_model(
    config: dict,
    modis_index: dict[str, tuple[Path, ...]],
    s2_index: dict[str, tuple[Path, ...]],
    terrain: dict[str, np.ndarray],
    persistence: np.ndarray,
    valid_land: np.ndarray,
    ratio: tuple[int, int],
) -> tuple[HistGradientBoostingClassifier, dict]:
    rng = np.random.default_rng(config.get("random_seed", 42))
    paired = sorted(set(modis_index) & set(s2_index))
    dates = choose_training_dates(paired, config, rng)
    if len(dates) < 5:
        raise ValueError("At least five paired MODIS/Sentinel-2 dates are required")
    validation_stride = max(2, int(round(1 / config.get("validation_fraction", 0.2))))
    validation_dates = set(dates[::validation_stride])
    threshold = config.get("sentinel_snow_threshold", 15)
    samples_per_scene = config.get("samples_per_scene", 750)
    x_train, y_train, x_valid, y_valid = [], [], [], []

    for number, date in enumerate(dates, start=1):
        s2, _ = read_combined(s2_index[date])
        modis_raw, _ = read_combined(modis_index[date])
        modis = valid_fraction(modis_raw)
        modis_predictor = fill_spatial_nearest(modis)
        modis_hr_valid = np.isfinite(expand_nearest(modis, ratio))
        labels = (s2.ravel() > threshold).astype(np.uint8)
        candidates = np.flatnonzero(
            valid_land.ravel()
            & (s2.ravel() >= 0)
            & (s2.ravel() <= 100)
            & modis_hr_valid.ravel()
        )
        if not candidates.size:
            continue
        selected = balanced_sample(labels, candidates, samples_per_scene, rng)
        features = feature_matrix(
            modis_predictor,
            **terrain,
            persistence=persistence,
            date_key=date,
            ratio=ratio,
            indices=selected,
        )
        if date in validation_dates:
            x_valid.append(features)
            y_valid.append(labels[selected])
        else:
            x_train.append(features)
            y_train.append(labels[selected])
        if number % 50 == 0:
            print(f"  training data: {number}/{len(dates)} paired dates")

    x_train_array = np.vstack(x_train)
    y_train_array = np.concatenate(y_train)
    model = HistGradientBoostingClassifier(
        learning_rate=config.get("learning_rate", 0.07),
        max_iter=config.get("max_iter", 200),
        max_leaf_nodes=config.get("max_leaf_nodes", 31),
        l2_regularization=config.get("l2_regularization", 1.0),
        class_weight="balanced",
        random_state=config.get("random_seed", 42),
    ).fit(x_train_array, y_train_array)

    metrics = {
        "training_dates": len(dates) - len(validation_dates),
        "validation_dates": len(validation_dates),
        "training_samples": int(y_train_array.size),
        "features": FEATURE_NAMES,
    }
    if x_valid:
        x_valid_array = np.vstack(x_valid)
        y_valid_array = np.concatenate(y_valid)
        probability = model.predict_proba(x_valid_array)[:, 1]
        metrics.update(
            validation_samples=int(y_valid_array.size),
            validation_accuracy=float(accuracy_score(y_valid_array, probability >= 0.5)),
            validation_brier=float(brier_score_loss(y_valid_array, probability)),
            validation_auc=float(roc_auc_score(y_valid_array, probability)),
        )
    return model, metrics


def temporal_guidance(
    date_key: str,
    sorted_s2_dates: list[str],
    s2_index: dict[str, tuple[Path, ...]],
    threshold: float,
    decay_days: float,
    shape: tuple[int, int],
) -> tuple[np.ndarray, np.ndarray]:
    """Blend the closest preceding/following S2 maps, excluding the current day."""
    position = bisect_left(sorted_s2_dates, date_key)
    candidates: list[str] = []
    if position > 0:
        candidates.append(sorted_s2_dates[position - 1])
    next_position = position + (position < len(sorted_s2_dates) and sorted_s2_dates[position] == date_key)
    if next_position < len(sorted_s2_dates):
        candidates.append(sorted_s2_dates[next_position])

    numerator = np.zeros(shape, dtype=np.float32)
    weights = np.zeros(shape, dtype=np.float32)
    current = datetime.strptime(date_key, "%Y%m%d")
    for candidate in candidates:
        array, _ = read_combined(s2_index[candidate])
        valid = (array >= 0) & (array <= 100)
        distance = abs((datetime.strptime(candidate, "%Y%m%d") - current).days)
        weight = float(np.exp(-distance / decay_days))
        numerator[valid] += weight * (array[valid] > threshold)
        weights[valid] += weight
    guidance = np.divide(
        numerator, weights, out=np.full(shape, 0.5, dtype=np.float32), where=weights > 0
    )
    confidence = np.clip(weights, 0, 1)
    return guidance, confidence


def run_pipeline(config: dict, limit_days: int | None = None) -> Path:
    output_path = Path(config["output_netcdf"])
    output_path.parent.mkdir(parents=True, exist_ok=True)
    diagnostics_path = output_path.with_suffix(".csv")
    model_path = output_path.with_name(output_path.stem + "_model.joblib")
    metrics_path = output_path.with_name(output_path.stem + "_metrics.json")
    persistence_path = output_path.with_name(output_path.stem + "_persistence.npz")

    modis_index = index_modis(Path(config["modis_directory"]))
    s2_index = index_sentinel2(Path(config["sentinel2_directory"]))
    terrain, high_grid, valid_land = prepare_terrain(config)
    first_modis, low_grid = read_combined(next(iter(modis_index.values())))
    ratio = assert_nested_grids(high_grid, low_grid)
    print(f"Grid ratio: {ratio[0]} x {ratio[1]}; fine grid: {high_grid.rows} x {high_grid.cols}")

    threshold = config.get("sentinel_snow_threshold", 15)
    if persistence_path.exists() and not config.get("overwrite_model", False):
        saved = np.load(persistence_path)
        if saved["persistence"].shape != valid_land.shape or saved["threshold"] != threshold:
            raise ValueError(
                "Saved persistence is incompatible; set overwrite_model=true to rebuild it"
            )
        persistence = saved["persistence"]
        print(f"Loaded existing persistence: {persistence_path}")
    else:
        print(f"Computing snow persistence from {len(s2_index)} Sentinel-2 dates...")
        persistence = compute_persistence(
            s2_index, valid_land.shape, valid_land, threshold
        )
        np.savez_compressed(
            persistence_path, persistence=persistence, threshold=threshold
        )

    model = None
    metrics = None
    if model_path.exists() and not config.get("overwrite_model", False):
        saved_version = None
        if metrics_path.exists():
            try:
                with metrics_path.open() as stream:
                    saved_version = json.load(stream).get("sklearn_version")
            except (OSError, ValueError):
                pass

        if saved_version != sklearn.__version__:
            reason = (
                "version metadata is unavailable"
                if saved_version is None
                else f"it uses scikit-learn {saved_version}"
            )
            print(
                f"Existing model cache is incompatible ({reason}; active version "
                f"is {sklearn.__version__})."
            )
            print("Retraining it with the active Python environment...")
        else:
            try:
                payload = joblib.load(model_path)
                model = payload["model"]
                metrics = payload["metrics"]
                print(f"Loaded existing model: {model_path}")
            except Exception as error:
                print(f"Could not load the existing model cache ({error}).")
                print("Retraining it with the active Python environment...")

    if model is None:
        print("Training fine-scale suitability model...")
        model, metrics = train_model(
            config, modis_index, s2_index, terrain, persistence, valid_land, ratio
        )
        metrics["sklearn_version"] = sklearn.__version__
        joblib.dump(
            {
                "model": model,
                "metrics": metrics,
                "sklearn_version": sklearn.__version__,
            },
            model_path,
        )
    with metrics_path.open("w") as stream:
        json.dump(metrics, stream, indent=2)
    print("Validation:", metrics)

    dates = pd.date_range(config["date_start"], config["date_end"], freq="D")
    if limit_days:
        dates = dates[:limit_days]
    date_keys = [date.strftime("%Y%m%d") for date in dates]
    missing_modis = [date for date in date_keys if date not in modis_index]
    if missing_modis:
        raise FileNotFoundError(f"Missing MODIS files for {len(missing_modis)} target dates")
    raw_modis = np.stack([read_combined(modis_index[date])[0] for date in date_keys])
    modis_stack = interpolate_modis_time(raw_modis)

    probability_stack = np.full(
        (len(dates), high_grid.rows, high_grid.cols), 255, dtype=np.int16
    )
    binary_stack = np.full_like(probability_stack, 255)
    diagnostics: list[dict] = []
    sorted_s2_dates = sorted(s2_index)
    water, _ = read_single(Path(config["water_mask_path"]))

    for time_index, (date, date_key) in enumerate(zip(dates, date_keys)):
        target = modis_stack[time_index]
        predictor = fill_spatial_nearest(target)
        features = feature_matrix(
            predictor,
            **terrain,
            persistence=persistence,
            date_key=date_key,
            ratio=ratio,
        )
        base_probability = model.predict_proba(features)[:, 1].reshape(valid_land.shape)
        logits = np.log(np.clip(base_probability, 1e-5, 1 - 1e-5)) - np.log(
            np.clip(1 - base_probability, 1e-5, 1)
        )
        guidance, confidence = temporal_guidance(
            date_key,
            sorted_s2_dates,
            s2_index,
            threshold,
            config.get("temporal_decay_days", 20),
            valid_land.shape,
        )
        guide_logits = np.log(np.clip(guidance, 0.05, 0.95)) - np.log(
            np.clip(1 - guidance, 0.05, 0.95)
        )
        logits += config.get("temporal_guidance_weight", 0.8) * confidence * guide_logits
        logits = smooth_masked(
            logits, valid_land, config.get("spatial_smoothing_sigma_pixels", 1.2)
        )

        fixed = None
        s2_pixels = 0
        if config.get("preserve_same_day_sentinel", True) and date_key in s2_index:
            current_s2, _ = read_combined(s2_index[date_key])
            observed = (current_s2 >= 0) & (current_s2 <= 100) & valid_land
            fixed = np.full(valid_land.shape, np.nan, dtype=np.float32)
            fixed[observed] = current_s2[observed] > threshold
            s2_pixels = int(observed.sum())

        probabilities, conflicts = calibrate_probabilities(
            logits, target, valid_land, ratio, fixed=fixed
        )
        binary = constrained_binary(probabilities, target, valid_land, ratio, fixed=fixed)
        probability_output = np.where(
            np.isfinite(probabilities), np.rint(probabilities * 100), 255
        ).astype(np.int16)
        probability_output[~valid_land] = 255
        binary[~valid_land] = 255

        # Preserve the established water code in both products.
        probability_output[water == 1] = 210
        binary[water == 1] = 210
        probability_stack[time_index] = probability_output
        binary_stack[time_index] = binary

        aggregated = aggregate_binary(binary, valid_land, ratio)
        coarse_valid = np.isfinite(target) & np.isfinite(aggregated)
        diagnostics.append(
            {
                "date": date.date().isoformat(),
                "s2_observed_pixels": s2_pixels,
                "constraint_conflicts": int(conflicts.sum()),
                "coarse_mae_percent": float(
                    np.mean(np.abs(aggregated[coarse_valid] - target[coarse_valid]))
                ),
                "catchment_sca_percent": float(np.mean(binary[valid_land] == 100) * 100),
            }
        )
        print(
            f"  {date.date()} ({time_index + 1}/{len(dates)}): "
            f"S2 pixels={s2_pixels}, conflicts={conflicts.sum()}"
        )

    output = xr.Dataset(
        data_vars={
            "snow_probability": (("time", "y", "x"), probability_stack),
            "SCA": (("time", "y", "x"), binary_stack),
        },
        coords={"time": dates, "y": high_grid.y, "x": high_grid.x},
        attrs={
            "title": "Area-conserving MODIS snow downscaling",
            "method": (
                "Fine-scale suitability model, temporal Sentinel-2 guidance, "
                "logistic coarse-fraction calibration, constrained binary allocation"
            ),
            "crs_wkt": high_grid.projection,
            "source_config": config["_config_path"],
        },
    )
    output["snow_probability"].attrs.update(
        units="percent", description="Calibrated fine-scale probability; special codes >100"
    )
    output["SCA"].attrs.update(
        units="percent", description="Area-constrained binary snow class (0 or 100)"
    )
    encoding = {
        variable: {"zlib": True, "complevel": 6, "dtype": "int16"}
        for variable in ["snow_probability", "SCA"]
    }
    output.to_netcdf(output_path, encoding=encoding)
    pd.DataFrame(diagnostics).to_csv(diagnostics_path, index=False)
    print(f"Wrote {output_path}")
    print(f"Wrote {diagnostics_path}")
    return output_path
