"""Basin-SCA-constrained reconstruction for missing coarse snow maps."""

from __future__ import annotations

import numpy as np


def _pixel_ratio(pixel_ratio):
    if isinstance(pixel_ratio, (int, np.integer)):
        ratio_y = ratio_x = int(pixel_ratio)
    else:
        ratio_y, ratio_x = (int(value) for value in pixel_ratio)
    if ratio_y <= 0 or ratio_x <= 0:
        raise ValueError("pixel_ratio must contain positive integers")
    return ratio_y, ratio_x


def lr_cell_weights_from_mask(mask_hr, pixel_ratio, target_shape=None):
    """Return the number of in-basin HR pixels represented by each LR cell."""
    mask_hr = np.asarray(mask_hr, dtype=bool)
    if mask_hr.ndim != 2:
        raise ValueError("mask_hr must be two-dimensional")
    ratio_y, ratio_x = _pixel_ratio(pixel_ratio)
    rows_lr = mask_hr.shape[0] // ratio_y
    cols_lr = mask_hr.shape[1] // ratio_x
    if target_shape is not None and (rows_lr, cols_lr) != tuple(target_shape):
        raise ValueError(
            "The HR mask and pixel_ratio do not match the LR shape; "
            f"got {(rows_lr, cols_lr)} and {tuple(target_shape)}"
        )
    trimmed = mask_hr[:rows_lr * ratio_y, :cols_lr * ratio_x]
    blocks = trimmed.reshape(rows_lr, ratio_y, cols_lr, ratio_x)
    return (~blocks).sum(axis=(1, 3), dtype=np.int32)


def _valid_scf(values):
    return np.isfinite(values) & (values >= 0) & (values <= 100)


def _weighted_mean(values, valid, weights):
    selected_weights = np.where(valid, weights, 0.0)
    denominator = selected_weights.sum()
    if denominator <= 0:
        return np.nan
    return float(np.sum(np.where(valid, values, 0.0) * selected_weights) /
                 denominator)


def _day_of_year(dates):
    days = np.asarray(dates, dtype="datetime64[D]")
    years = days.astype("datetime64[Y]")
    return (days - years).astype(int) + 1


def _circular_doy_distance(first, second):
    difference = abs(int(first) - int(second))
    return min(difference, 366 - difference)


def _calibrate_missing(
    template, fill_mask, fixed_map, target_sca, weights, minimum_values=None,
    maximum_values=None,
):
    """Shift a template within cell bounds toward the requested weighted SCA."""
    result = fixed_map.copy()
    total_weight = float(weights.sum())
    fill_weight = np.where(fill_mask, weights, 0.0)
    capacity = float(fill_weight.sum())
    if total_weight <= 0 or capacity <= 0 or not np.isfinite(target_sca):
        return result

    fixed_valid = _valid_scf(result) & ~fill_mask & (weights > 0)
    fixed_mass = float(np.sum(result[fixed_valid] * weights[fixed_valid]))
    requested_mass = target_sca * total_weight - fixed_mass
    if minimum_values is None:
        minimum = np.zeros(np.count_nonzero(fill_mask), dtype=float)
    else:
        minimum = np.asarray(minimum_values, dtype=float)[fill_mask]
        minimum = np.where(np.isfinite(minimum), np.clip(minimum, 0, 100), 0)
    if maximum_values is None:
        maximum = np.full(np.count_nonzero(fill_mask), 100.0)
    else:
        maximum = np.asarray(maximum_values, dtype=float)[fill_mask]
        maximum = np.where(np.isfinite(maximum), np.clip(maximum, 0, 100), 100)
    selected_weights = fill_weight[fill_mask]
    minimum_mass = float(np.sum(minimum * selected_weights))
    maximum_mass = float(np.sum(maximum * selected_weights))
    requested_mass = float(np.clip(
        requested_mass, minimum_mass, maximum_mass
    ))
    if requested_mass == minimum_mass:
        result[fill_mask] = minimum
        return result
    if requested_mass == maximum_mass:
        result[fill_mask] = maximum
        return result

    probabilities = np.clip(template[fill_mask] / 100.0, 1e-4, 1 - 1e-4)
    logits = np.log(probabilities / (1.0 - probabilities))

    lower = -40.0
    upper = 40.0
    for _ in range(60):
        midpoint = (lower + upper) / 2.0
        values = 100.0 / (1.0 + np.exp(-(logits + midpoint)))
        mass = float(np.sum(np.clip(values, minimum, maximum) * selected_weights))
        if mass < requested_mass:
            lower = midpoint
        else:
            upper = midpoint
    result[fill_mask] = np.clip(
        100.0 / (1.0 + np.exp(-(logits + (lower + upper) / 2.0))),
        minimum, maximum,
    )
    return result


def reconstruct_scf_from_sca(
    stack_scf,
    historical_scf,
    target_dates,
    historical_dates,
    *,
    mask_lr=None,
    cell_weights=None,
    anchor_observation_mask=None,
    max_anchor_cloud_fraction=0.1,
    pixelwise_window_days=5,
    top_k=10,
    pixelwise_as_sca_constraint=True,
    seasonal_penalty=5.0,
    spatial_penalty=0.25,
):
    """Fill SCF gaps from a common SCA curve and historical spatial patterns.

    Dates with sufficient clear LR area are basin-SCA anchors. For every gap,
    basin SCA is interpolated between the same pair of temporal anchors. Each
    missing date selects its own historical analogue from SCA, season, and its
    position-specific endpoint-pattern similarity. The selected spatial ranking
    is monotonically shifted so the filled map has the requested area-weighted
    basin SCA. Pixel-wise lower bounds are converted into an effective basin
    SCA before analogue selection, so the template is calibrated around the
    minimum feasible total. Existing valid SCF cells are hard constraints. If supplied,
    ``anchor_observation_mask`` distinguishes direct LR/HR evidence from values
    produced by an earlier reconstruction, which may not define SCA anchors.
    """
    stack = np.asarray(stack_scf)
    historical = np.asarray(historical_scf)
    if stack.ndim != 3 or historical.ndim != 3:
        raise ValueError("SCF stacks must have dimensions (row, column, time)")
    if stack.shape[:2] != historical.shape[:2]:
        raise ValueError("Target and historical SCF grids must match")
    if len(target_dates) != stack.shape[2]:
        raise ValueError("target_dates must match the target time dimension")
    if len(historical_dates) != historical.shape[2]:
        raise ValueError("historical_dates must match the historical time dimension")
    if not 0 <= max_anchor_cloud_fraction < 1:
        raise ValueError("max_anchor_cloud_fraction must be in [0, 1)")
    if pixelwise_window_days <= 0:
        raise ValueError("pixelwise_window_days must be positive")
    if not isinstance(top_k, (int, np.integer)) or top_k <= 0:
        raise ValueError("top_k must be a positive integer")
    if seasonal_penalty < 0 or spatial_penalty < 0:
        raise ValueError("Analogue-selection penalties cannot be negative")

    spatial_shape = stack.shape[:2]
    if mask_lr is None:
        mask_lr = np.zeros(spatial_shape, dtype=bool)
    else:
        mask_lr = np.asarray(mask_lr, dtype=bool)
    if mask_lr.shape != spatial_shape:
        raise ValueError("mask_lr must match the SCF spatial dimensions")

    if cell_weights is None:
        weights = (~mask_lr).astype(float)
    else:
        weights = np.asarray(cell_weights, dtype=float)
        if weights.shape != spatial_shape:
            raise ValueError("cell_weights must match the SCF spatial dimensions")
        weights = np.where(~mask_lr & np.isfinite(weights) & (weights > 0),
                           weights, 0.0)
    total_weight = float(weights.sum())
    if total_weight <= 0:
        raise ValueError("At least one LR cell must have positive basin weight")

    corrected = stack.astype(np.float32, copy=True)
    valid = _valid_scf(corrected) & ~mask_lr[:, :, None]
    source_valid = valid.copy()
    if anchor_observation_mask is None:
        anchor_valid = valid
    else:
        anchor_observation_mask = np.asarray(
            anchor_observation_mask, dtype=bool
        )
        if anchor_observation_mask.shape != stack.shape:
            raise ValueError(
                "anchor_observation_mask must match the target SCF stack"
            )
        anchor_valid = valid & anchor_observation_mask
    clear_weight = np.sum(anchor_valid * weights[:, :, None], axis=(0, 1))
    coverage = clear_weight / total_weight
    observed_sca = np.full(stack.shape[2], np.nan, dtype=float)
    for index in range(stack.shape[2]):
        observed_sca[index] = _weighted_mean(
            corrected[:, :, index], anchor_valid[:, :, index], weights
        )
    anchors = np.isfinite(observed_sca) & (
        coverage >= 1.0 - max_anchor_cloud_fraction
    )

    target_days = np.asarray(target_dates, dtype="datetime64[D]")
    if np.any(np.diff(target_days).astype(int) <= 0):
        raise ValueError("target_dates must be strictly increasing")
    target_sca = np.full(stack.shape[2], np.nan, dtype=float)
    target_sca[anchors] = observed_sca[anchors]
    anchor_indices = np.flatnonzero(anchors)
    bracket_keys = [None] * stack.shape[2]
    for index in range(stack.shape[2]):
        if anchors[index]:
            bracket_keys[index] = (index, index)
            continue
        before = anchor_indices[anchor_indices < index]
        after = anchor_indices[anchor_indices > index]
        if before.size == 0 or after.size == 0:
            continue
        first = int(before[-1])
        second = int(after[0])
        duration = float((target_days[second] - target_days[first]).astype(int))
        if duration <= 0:
            continue
        fraction = (
            float((target_days[index] - target_days[first]).astype(int))
            / duration
        )
        target_sca[index] = (
            (1.0 - fraction) * observed_sca[first]
            + fraction * observed_sca[second]
        )
        bracket_keys[index] = (first, second)

    # Compute local positive-SCF lower bounds before selecting analogues. This
    # lets the lower-bound mass raise the basin target used for analogue
    # selection and calibration, instead of patching the map afterward.
    pixelwise_lower_bound = np.full(stack.shape, np.nan, dtype=np.float32)
    previous_by_date = np.full(stack.shape, -1, dtype=np.int32)
    next_by_date = np.full(stack.shape, -1, dtype=np.int32)
    last = np.full(spatial_shape, -1, dtype=np.int32)
    for index in range(stack.shape[2]):
        previous_by_date[:, :, index] = last
        last = np.where(source_valid[:, :, index], index, last)
    last.fill(-1)
    for index in range(stack.shape[2] - 1, -1, -1):
        next_by_date[:, :, index] = last
        last = np.where(source_valid[:, :, index], index, last)

    target_days_numeric = target_days.astype("datetime64[D]").astype(np.int64)
    for index, key in enumerate(bracket_keys):
        missing = ~valid[:, :, index] & ~mask_lr
        if key is None or not np.isfinite(target_sca[index]) or not np.any(missing):
            continue
        previous_index = previous_by_date[:, :, index]
        next_index = next_by_date[:, :, index]
        has_pair = missing & (previous_index >= 0) & (next_index >= 0)
        if not np.any(has_pair):
            continue
        previous_safe = np.maximum(previous_index, 0)
        next_safe = np.maximum(next_index, 0)
        previous_value = np.take_along_axis(
            stack, previous_safe[:, :, None], axis=2
        )[:, :, 0]
        next_value = np.take_along_axis(
            stack, next_safe[:, :, None], axis=2
        )[:, :, 0]
        positive_pair = has_pair & (previous_value > 0) & (next_value > 0)
        gap_days = (
            target_days_numeric[next_safe] - target_days_numeric[previous_safe]
        )
        short_gap = positive_pair & (gap_days <= pixelwise_window_days)
        if not np.any(short_gap):
            continue
        elapsed = target_days_numeric[index] - target_days_numeric[previous_safe]
        denominator = np.maximum(gap_days, 1)
        pixelwise = previous_value + (
            next_value - previous_value
        ) * (elapsed / denominator)
        pixelwise_lower_bound[:, :, index][short_gap] = pixelwise[short_gap]

    effective_sca = target_sca.copy()
    for index, key in enumerate(bracket_keys):
        if key is None or not np.isfinite(target_sca[index]):
            continue
        fill = ~valid[:, :, index] & ~mask_lr & (weights > 0)
        fixed = valid[:, :, index] & ~fill & (weights > 0)
        fixed_mass = float(np.sum(corrected[:, :, index][fixed] * weights[fixed]))
        lower = np.where(
            fill & np.isfinite(pixelwise_lower_bound[:, :, index]),
            pixelwise_lower_bound[:, :, index],
            0.0,
        )
        lower_mass = float(np.sum(lower * weights))
        effective_floor = (fixed_mass + lower_mass) / total_weight
        if pixelwise_as_sca_constraint:
            effective_sca[index] = max(target_sca[index], effective_floor)

    historical_valid = _valid_scf(historical) & ~mask_lr[:, :, None]
    historical_coverage = (
        np.sum(historical_valid * weights[:, :, None], axis=(0, 1)) /
        total_weight
    )
    historical_sca = np.array([
        _weighted_mean(historical[:, :, index], historical_valid[:, :, index], weights)
        for index in range(historical.shape[2])
    ])
    usable_history = np.isfinite(historical_sca) & (
        historical_coverage >= 1.0 - max_anchor_cloud_fraction
    )
    historical_days = np.asarray(historical_dates, dtype="datetime64[D]")
    historical_doy = _day_of_year(historical_days)
    target_doy = _day_of_year(target_days)

    interpolation_mask = np.zeros(stack.shape, dtype=bool)
    analogue_indices = np.full(stack.shape[2], -1, dtype=np.int32)
    analogue_members = np.full((stack.shape[2], top_k), -1, dtype=np.int32)
    for index, key in enumerate(bracket_keys):
        missing = ~valid[:, :, index] & ~mask_lr
        if key is None or not np.isfinite(effective_sca[index]) or not np.any(missing):
            continue

        reference = np.full(spatial_shape, np.nan, dtype=float)
        first, second = key
        if first == second:
            reference[:] = corrected[:, :, first]
        else:
            duration = float((target_days[second] - target_days[first]).astype(int))
            fraction = (
                float((target_days[index] - target_days[first]).astype(int))
                / duration
            )
            before_map = corrected[:, :, first]
            after_map = corrected[:, :, second]
            both = _valid_scf(before_map) & _valid_scf(after_map) & ~mask_lr
            reference[both] = (
                (1.0 - fraction) * before_map[both] + fraction * after_map[both]
            )

        scores = np.full(historical.shape[2], np.inf, dtype=float)
        for history_index in np.flatnonzero(usable_history):
            if historical_days[history_index] == target_days[index]:
                continue
            score = abs(historical_sca[history_index] - effective_sca[index])
            score += seasonal_penalty * (
                _circular_doy_distance(
                    historical_doy[history_index], target_doy[index]
                ) / 183.0
            )
            comparable = (
                _valid_scf(reference)
                & historical_valid[:, :, history_index]
                & (weights > 0)
            )
            if np.any(comparable):
                difference = np.abs(
                    historical[:, :, history_index] - reference
                )
                score += spatial_penalty * _weighted_mean(
                    difference, comparable, weights
                )
            scores[history_index] = score

        finite_scores = np.flatnonzero(np.isfinite(scores))
        if finite_scores.size:
            ordered = finite_scores[
                np.argsort(scores[finite_scores], kind="stable")
            ]
            selected = ordered[:top_k]
            analogue_index = int(selected[0])
            analogue_members[index, :selected.size] = selected
            template = np.nanmedian(
                historical[:, :, selected], axis=2
            ).astype(float, copy=False)
        else:
            analogue_index = -1
            template = reference.copy()

        template_valid = _valid_scf(template) & ~mask_lr
        reference_valid = _valid_scf(reference) & ~mask_lr
        template[~template_valid & reference_valid] = reference[
            ~template_valid & reference_valid
        ]
        template_valid = _valid_scf(template) & ~mask_lr
        template[~template_valid & ~mask_lr] = effective_sca[index]

        fill = missing & (weights > 0)
        corrected[:, :, index] = _calibrate_missing(
            template,
            fill,
            corrected[:, :, index],
            effective_sca[index],
            weights,
            minimum_values=(
                pixelwise_lower_bound[:, :, index]
                if pixelwise_as_sca_constraint else None
            ),
        )
        filled = fill & _valid_scf(corrected[:, :, index])
        interpolation_mask[:, :, index] = filled
        analogue_indices[index] = analogue_index

    achieved_sca = np.full(stack.shape[2], np.nan, dtype=float)
    for index in range(stack.shape[2]):
        current_valid = _valid_scf(corrected[:, :, index]) & ~mask_lr
        achieved_sca[index] = _weighted_mean(
            corrected[:, :, index], current_valid, weights
        )

    diagnostics = {
        "anchor_mask": anchors,
        "anchor_coverage": coverage,
        "observed_sca": observed_sca,
        "target_sca": target_sca,
        "effective_sca": effective_sca,
        "achieved_sca": achieved_sca,
        "analogue_indices": analogue_indices,
        "analogue_members": analogue_members,
        "pixelwise_lower_bound": pixelwise_lower_bound,
    }
    return corrected, interpolation_mask, diagnostics
