"""Feature construction, coarse-fraction calibration, and allocation."""

from __future__ import annotations

from datetime import datetime

import numpy as np
from scipy.ndimage import distance_transform_edt, gaussian_filter, zoom


FEATURE_NAMES = [
    "modis_scf",
    "modis_context",
    "elevation",
    "slope",
    "northness",
    "eastness",
    "snow_persistence",
    "doy_sin",
    "doy_cos",
]


def interpolate_modis_time(stack: np.ndarray) -> np.ndarray:
    """Linearly fill invalid MODIS observations through time per coarse pixel."""
    result = np.where((stack >= 0) & (stack <= 100), stack, np.nan).astype(np.float32)
    time_index = np.arange(result.shape[0])
    flat = result.reshape(result.shape[0], -1)
    for column in range(flat.shape[1]):
        valid = np.isfinite(flat[:, column])
        if valid.any():
            flat[:, column] = np.interp(
                time_index, time_index[valid], flat[valid, column]
            )
    return flat.reshape(result.shape)


def expand_nearest(coarse: np.ndarray, ratio: tuple[int, int]) -> np.ndarray:
    return coarse.repeat(ratio[0], axis=0).repeat(ratio[1], axis=1)


def fill_spatial_nearest(coarse: np.ndarray) -> np.ndarray:
    """Fill missing coarse cells only for use as model predictors."""
    valid = np.isfinite(coarse)
    if valid.all():
        return coarse
    if not valid.any():
        return np.full_like(coarse, 50, dtype=np.float32)
    nearest = distance_transform_edt(~valid, return_distances=False, return_indices=True)
    return coarse[tuple(nearest)].astype(np.float32)


def smooth_coarse_context(coarse: np.ndarray, shape: tuple[int, int]) -> np.ndarray:
    """Create a non-blocky contextual SCF field; it is not used as a constraint."""
    factors = (shape[0] / coarse.shape[0], shape[1] / coarse.shape[1])
    context = zoom(coarse, factors, order=1, mode="nearest", prefilter=False)
    return context[: shape[0], : shape[1]]


def feature_matrix(
    modis: np.ndarray,
    elevation: np.ndarray,
    slope: np.ndarray,
    northness: np.ndarray,
    eastness: np.ndarray,
    persistence: np.ndarray,
    date_key: str,
    ratio: tuple[int, int],
    indices: np.ndarray | None = None,
) -> np.ndarray:
    shape = elevation.shape
    local = expand_nearest(modis, ratio)
    context = smooth_coarse_context(modis, shape)
    doy = datetime.strptime(date_key, "%Y%m%d").timetuple().tm_yday
    angle = 2 * np.pi * doy / 365.25
    layers = [
        local,
        context,
        elevation,
        slope,
        northness,
        eastness,
        persistence,
        np.full(shape, np.sin(angle), dtype=np.float32),
        np.full(shape, np.cos(angle), dtype=np.float32),
    ]
    matrix = np.column_stack([layer.ravel() for layer in layers]).astype(np.float32)
    return matrix if indices is None else matrix[indices]


def smooth_masked(score: np.ndarray, valid: np.ndarray, sigma: float) -> np.ndarray:
    if sigma <= 0:
        return score
    weights = gaussian_filter(valid.astype(np.float32), sigma=sigma, mode="nearest")
    numerator = gaussian_filter(
        np.where(valid, score, 0).astype(np.float32), sigma=sigma, mode="nearest"
    )
    return np.divide(numerator, weights, out=score.copy(), where=weights > 1e-6)


def calibrate_probabilities(
    logits: np.ndarray,
    target_fraction: np.ndarray,
    valid_hr: np.ndarray,
    ratio: tuple[int, int],
    fixed: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Calibrate fine probabilities to each coarse fraction with logistic offsets."""
    probabilities = np.full(logits.shape, np.nan, dtype=np.float32)
    conflicts = np.zeros(target_fraction.shape, dtype=bool)
    fixed_valid = np.isfinite(fixed) if fixed is not None else np.zeros_like(valid_hr)

    for row in range(target_fraction.shape[0]):
        r0, r1 = row * ratio[0], (row + 1) * ratio[0]
        for col in range(target_fraction.shape[1]):
            c0, c1 = col * ratio[1], (col + 1) * ratio[1]
            target = target_fraction[row, col]
            block_valid = valid_hr[r0:r1, c0:c1]
            if not np.isfinite(target) or not block_valid.any():
                continue

            block_fixed = fixed_valid[r0:r1, c0:c1] & block_valid
            block_unknown = block_valid & ~block_fixed
            n_valid = int(block_valid.sum())
            fixed_sum = (
                float(np.nansum(fixed[r0:r1, c0:c1][block_fixed]))
                if fixed is not None
                else 0.0
            )
            desired_sum = float(target) / 100 * n_valid
            desired_unknown = desired_sum - fixed_sum

            output_block = probabilities[r0:r1, c0:c1]
            if fixed is not None:
                output_block[block_fixed] = fixed[r0:r1, c0:c1][block_fixed]
            n_unknown = int(block_unknown.sum())
            if n_unknown == 0:
                conflicts[row, col] = abs(desired_unknown) > 0.5
                continue
            if desired_unknown <= 0:
                output_block[block_unknown] = 0
                conflicts[row, col] = desired_unknown < -0.5
                continue
            if desired_unknown >= n_unknown:
                output_block[block_unknown] = 1
                conflicts[row, col] = desired_unknown > n_unknown + 0.5
                continue

            values = logits[r0:r1, c0:c1][block_unknown]
            low, high = -25.0, 25.0
            for _ in range(35):
                offset = (low + high) / 2
                total = np.sum(1 / (1 + np.exp(-np.clip(values + offset, -30, 30))))
                if total < desired_unknown:
                    low = offset
                else:
                    high = offset
            output_block[block_unknown] = 1 / (
                1 + np.exp(-np.clip(values + (low + high) / 2, -30, 30))
            )
    return probabilities, conflicts


def constrained_binary(
    probabilities: np.ndarray,
    target_fraction: np.ndarray,
    valid_hr: np.ndarray,
    ratio: tuple[int, int],
    fixed: np.ndarray | None = None,
) -> np.ndarray:
    """Select the most suitable fine pixels while matching coarse snow counts."""
    result = np.full(probabilities.shape, 255, dtype=np.int16)
    fixed_valid = np.isfinite(fixed) if fixed is not None else np.zeros_like(valid_hr)

    for row in range(target_fraction.shape[0]):
        r0, r1 = row * ratio[0], (row + 1) * ratio[0]
        for col in range(target_fraction.shape[1]):
            c0, c1 = col * ratio[1], (col + 1) * ratio[1]
            block_valid = valid_hr[r0:r1, c0:c1]
            target = target_fraction[row, col]
            if not np.isfinite(target) or not block_valid.any():
                continue
            block = result[r0:r1, c0:c1]
            block[block_valid] = 0
            block_fixed = fixed_valid[r0:r1, c0:c1] & block_valid
            if fixed is not None:
                block[block_fixed] = np.where(
                    fixed[r0:r1, c0:c1][block_fixed] >= 0.5, 100, 0
                )
            unknown = block_valid & ~block_fixed
            target_count = int(round(float(target) / 100 * block_valid.sum()))
            fixed_snow = int(np.sum(block[block_fixed] == 100))
            select = int(np.clip(target_count - fixed_snow, 0, unknown.sum()))
            if select:
                locations = np.flatnonzero(unknown)
                scores = probabilities[r0:r1, c0:c1].ravel()[locations]
                chosen = locations[np.argpartition(scores, -select)[-select:]]
                chosen_rows, chosen_cols = np.unravel_index(chosen, block.shape)
                block[chosen_rows, chosen_cols] = 100
    return result


def aggregate_binary(
    binary: np.ndarray, valid_hr: np.ndarray, ratio: tuple[int, int]
) -> np.ndarray:
    rows = binary.shape[0] // ratio[0]
    cols = binary.shape[1] // ratio[1]
    output = np.full((rows, cols), np.nan, dtype=np.float32)
    for row in range(rows):
        for col in range(cols):
            r = slice(row * ratio[0], (row + 1) * ratio[0])
            c = slice(col * ratio[1], (col + 1) * ratio[1])
            valid = valid_hr[r, c]
            if valid.any():
                output[row, col] = np.mean(binary[r, c][valid] == 100) * 100
    return output
