"""Historical analogue bounds for low-resolution snow-cover fraction maps."""

import numpy as np


def aggregate_hr_stack_to_scf(
    stack_hr,
    pixel_ratio=20,
    nv_thres=40,
    time_chunk_size=8,
    *,
    mask_hr=None,
    return_bounds=False,
):
    """Aggregate a binary HR snow stack to LR fractional snow cover.

    Values in the inclusive range 0--100 are treated as valid. Other values
    are no-data. An LR cell is valid when it contains fewer than ``nv_thres``
    no-data HR pixels, matching the convention used by ``utils.scf``.
    When requested, also return lower and upper SCF bounds using the full
    unmasked area of each block. Unknown pixels contribute 0 to the lower
    bound and 100 to the upper bound.
    """
    stack_hr = np.asarray(stack_hr)
    if stack_hr.ndim != 3:
        raise ValueError("stack_hr must have dimensions (row, column, time)")

    if isinstance(pixel_ratio, int):
        ratio_y = ratio_x = pixel_ratio
    else:
        ratio_y, ratio_x = pixel_ratio
    if ratio_y <= 0 or ratio_x <= 0:
        raise ValueError("pixel_ratio must contain positive integers")
    if not isinstance(time_chunk_size, (int, np.integer)) or time_chunk_size <= 0:
        raise ValueError("time_chunk_size must be a positive integer")

    rows_lr = stack_hr.shape[0] // ratio_y
    cols_lr = stack_hr.shape[1] // ratio_x
    if rows_lr == 0 or cols_lr == 0:
        raise ValueError("pixel_ratio is larger than the HR stack")

    trimmed = stack_hr[
        :rows_lr * ratio_y,
        :cols_lr * ratio_x,
        :,
    ]
    blocks = trimmed.reshape(
        rows_lr, ratio_y, cols_lr, ratio_x, stack_hr.shape[2]
    )
    block_size = ratio_y * ratio_x
    if mask_hr is not None:
        mask_hr = np.asarray(mask_hr, dtype=bool)
        if mask_hr.shape != stack_hr.shape[:2]:
            raise ValueError("mask_hr must match the HR spatial dimensions")
        within_basin = (~mask_hr[:trimmed.shape[0], :trimmed.shape[1]]).reshape(blocks.shape[:4])
        block_area = within_basin.sum(axis=(1, 3))[:, :, None]
    else:
        block_area = block_size
    stack_scf = np.full(
        (rows_lr, cols_lr, stack_hr.shape[2]),
        205.0,
        dtype=np.float32,
    )
    if return_bounds:
        lower = np.zeros_like(stack_scf)
        upper = np.full_like(stack_scf, 100)
    for start in range(0, stack_hr.shape[2], time_chunk_size):
        stop = min(start + time_chunk_size, stack_hr.shape[2])
        block_chunk = blocks[:, :, :, :, start:stop]
        valid = block_chunk >= 0
        valid &= block_chunk <= 100
        if mask_hr is not None:
            valid &= within_basin[..., None]
        valid_count = valid.sum(axis=(1, 3))
        invalid_count = block_size - valid_count
        snow_sum = np.sum(
            block_chunk,
            axis=(1, 3),
            dtype=np.float64,
            where=valid,
        )

        usable = np.logical_and(invalid_count < nv_thres, valid_count > 0)
        result_chunk = stack_scf[:, :, start:stop]
        result_chunk[usable] = snow_sum[usable] / valid_count[usable]
        if return_bounds:
            np.divide(snow_sum, block_area, out=lower[:, :, start:stop], where=block_area > 0)
            np.divide(
                snow_sum + 100 * (block_area - valid_count), block_area,
                out=upper[:, :, start:stop], where=block_area > 0,
            )
    if return_bounds:
        return stack_scf, lower, upper
    return stack_scf


def _same_date(target_date, historical_date):
    if target_date is None or historical_date is None:
        return False
    return np.datetime64(target_date) == np.datetime64(historical_date)


def _bounds_for_map(
    target_scf,
    historical_scf,
    mask_lr,
    cloud_mask,
    target_date,
    historical_dates,
    sca_thres,
    sim_thres,
    occur_thres,
    cloud_thres,
    history_chunk_size,
):
    target_valid = np.logical_and.reduce(
        (
            np.isfinite(target_scf),
            target_scf >= 0,
            target_scf <= 100,
            ~mask_lr,
            ~cloud_mask,
        )
    )
    empty_float = np.full(target_scf.shape, np.nan, dtype=float)
    empty_count = np.zeros(target_scf.shape, dtype=np.int32)
    if not np.any(target_valid):
        return empty_float, empty_float.copy(), empty_count

    target_sca = np.mean(target_scf[target_valid])
    n_target_valid = np.sum(target_valid)
    n_historical = historical_scf.shape[2]
    overlap_count = np.zeros(n_historical, dtype=np.int64)
    historical_sum = np.zeros(n_historical, dtype=np.float64)
    difference_sum = np.zeros(n_historical, dtype=np.float64)

    # Limit all spatial-by-history temporaries to a small time chunk. The old
    # implementation broadcast over the complete historical archive several
    # times, which could require multiple archive-sized arrays simultaneously.
    for start in range(0, n_historical, history_chunk_size):
        stop = min(start + history_chunk_size, n_historical)
        historical_chunk = historical_scf[:, :, start:stop]
        valid_chunk = np.isfinite(historical_chunk)
        valid_chunk &= historical_chunk >= 0
        valid_chunk &= historical_chunk <= 100
        overlap = valid_chunk & target_valid[:, :, None]

        overlap_count[start:stop] = overlap.sum(axis=(0, 1))
        historical_sum[start:stop] = np.sum(
            historical_chunk,
            axis=(0, 1),
            dtype=np.float64,
            where=overlap,
        )
        difference = historical_chunk - target_scf[:, :, None]
        np.abs(difference, out=difference)
        difference_sum[start:stop] = np.sum(
            difference,
            axis=(0, 1),
            dtype=np.float64,
            where=overlap,
        )

    candidate_cloud_fraction = 1 - overlap_count / n_target_valid

    candidate_sca = np.full(n_historical, np.nan, dtype=float)
    mean_difference = np.full(n_historical, np.nan, dtype=float)
    np.divide(
        historical_sum,
        overlap_count,
        out=candidate_sca,
        where=overlap_count > 0,
    )
    np.divide(
        difference_sum,
        overlap_count,
        out=mean_difference,
        where=overlap_count > 0,
    )

    similar = np.logical_and.reduce(
        (
            overlap_count > 0,
            candidate_cloud_fraction < cloud_thres,
            np.abs(candidate_sca - target_sca) < sca_thres,
            mean_difference < sim_thres,
        )
    )
    if historical_dates is not None and target_date is not None:
        same_date = np.array([
            _same_date(target_date, date) for date in historical_dates
        ])
        similar[same_date] = False
    if not np.any(similar):
        return empty_float, empty_float.copy(), empty_count

    bound_dtype = np.result_type(historical_scf.dtype, np.float32)
    minimum = np.full(target_scf.shape, np.inf, dtype=bound_dtype)
    maximum = np.full(target_scf.shape, -np.inf, dtype=bound_dtype)
    occurrence = np.zeros(target_scf.shape, dtype=np.int32)

    for start in range(0, n_historical, history_chunk_size):
        stop = min(start + history_chunk_size, n_historical)
        similar_chunk = similar[start:stop]
        if not np.any(similar_chunk):
            continue

        historical_chunk = historical_scf[:, :, start:stop]
        valid_analogue = np.isfinite(historical_chunk)
        valid_analogue &= historical_chunk >= 0
        valid_analogue &= historical_chunk <= 100
        valid_analogue &= similar_chunk[None, None, :]
        occurrence += valid_analogue.sum(axis=2, dtype=np.int32)

        chunk_minimum = np.min(
            historical_chunk,
            axis=2,
            where=valid_analogue,
            initial=np.inf,
        )
        chunk_maximum = np.max(
            historical_chunk,
            axis=2,
            where=valid_analogue,
            initial=-np.inf,
        )
        np.minimum(minimum, chunk_minimum, out=minimum)
        np.maximum(maximum, chunk_maximum, out=maximum)

    enough_history = np.logical_and(occurrence > occur_thres, ~mask_lr)
    minimum[~enough_history] = np.nan
    maximum[~enough_history] = np.nan
    return minimum, maximum, occurrence


def constrain_scf_with_historical_bounds(
    stack_scf,
    historical_scf,
    mask_lr=None,
    cloud_mask=None,
    target_dates=None,
    historical_dates=None,
    sca_thres=5,
    sim_thres=5,
    occur_thres=10,
    cloud_thres=0.1,
    history_chunk_size=32,
    inplace=False,
    return_diagnostics=True,
    return_change_count=False,
    stack_hr=None,
    pixel_ratio=20,
    nv_thres=40,
    clip_valid=True,
):
    """Prefer same-date HR-derived SCF, then apply historical min/max bounds.

    When ``stack_hr`` is supplied, it is first aggregated to the LR grid. Every
    valid same-date aggregate replaces the corresponding value in ``stack_scf``
    and is not subsequently clipped by analogue bounds. Similarity is evaluated
    from this combined map, only where it is clear and outside the LR mask. An
    explicit ``cloud_mask`` can preserve the pre-interpolation cloud footprint;
    cells replaced from HR are considered clear. The tests mirror historical HR
    gap-filling: catchment mean SCA and mean absolute pixelwise SCF difference
    must both be within their respective thresholds. Same-date historical maps
    are excluded when dates are supplied.

    By default, returns the corrected stack, historical minimum, historical
    maximum, and number of valid analogue observations for every LR pixel and
    date. ``inplace=True`` avoids copying a floating-point target stack.
    ``return_diagnostics=False`` avoids allocating the three diagnostic stacks.
    If ``return_change_count`` is enabled, the number of cells changed by
    either same-date HR replacement or historical bounds is appended to the
    result (or returned with the corrected stack when diagnostics are
    disabled).
    """
    stack_scf = np.asarray(stack_scf)
    historical_scf = np.asarray(historical_scf)
    if not np.issubdtype(stack_scf.dtype, np.floating):
        stack_scf = stack_scf.astype(np.float32)
    if not np.issubdtype(historical_scf.dtype, np.floating):
        historical_scf = historical_scf.astype(np.float32)
    if stack_scf.ndim != 3 or historical_scf.ndim != 3:
        raise ValueError("SCF stacks must have dimensions (row, column, time)")
    if stack_scf.shape[:2] != historical_scf.shape[:2]:
        raise ValueError("Target and historical SCF grids must match")

    hr_derived_scf = None
    if stack_hr is not None:
        hr_derived_scf = aggregate_hr_stack_to_scf(
            stack_hr,
            pixel_ratio=pixel_ratio,
            nv_thres=nv_thres,
        )
        if hr_derived_scf.shape != stack_scf.shape:
            raise ValueError(
                "Aggregated stack_hr must match the target SCF stack; "
                f"got {hr_derived_scf.shape} and {stack_scf.shape}"
            )

    if mask_lr is None:
        mask_lr = np.zeros(stack_scf.shape[:2], dtype=bool)
    else:
        mask_lr = np.asarray(mask_lr, dtype=bool)
    if mask_lr.shape != stack_scf.shape[:2]:
        raise ValueError("mask_lr must match the SCF spatial dimensions")
    if cloud_mask is None:
        cloud_mask = np.logical_or(
            ~np.isfinite(stack_scf),
            np.logical_or(stack_scf < 0, stack_scf > 100),
        )
    else:
        cloud_mask = np.asarray(cloud_mask, dtype=bool)
    if cloud_mask.shape != stack_scf.shape:
        raise ValueError("cloud_mask must match the target SCF stack")
    if target_dates is not None and len(target_dates) != stack_scf.shape[2]:
        raise ValueError("target_dates must match the target time dimension")
    if historical_dates is not None and len(historical_dates) != historical_scf.shape[2]:
        raise ValueError("historical_dates must match the historical time dimension")
    if not 0 <= cloud_thres <= 1:
        raise ValueError("cloud_thres must be between 0 and 1")
    if not isinstance(history_chunk_size, (int, np.integer)) or history_chunk_size <= 0:
        raise ValueError("history_chunk_size must be a positive integer")

    corrected = stack_scf if inplace else stack_scf.copy()
    hr_available = np.zeros(stack_scf.shape, dtype=bool)
    changed_count = 0
    if hr_derived_scf is not None:
        hr_available = np.logical_and.reduce(
            (
                np.isfinite(hr_derived_scf),
                hr_derived_scf >= 0,
                hr_derived_scf <= 100,
            )
        )
        hr_available &= ~mask_lr[:, :, None]
        replaced = hr_available & (
            ~np.isfinite(corrected) | (corrected != hr_derived_scf)
        )
        changed_count += np.count_nonzero(replaced)
        corrected[hr_available] = hr_derived_scf[hr_available]
        cloud_mask = cloud_mask & ~hr_available

    if return_diagnostics:
        diagnostic_dtype = np.result_type(historical_scf.dtype, np.float32)
        lower_stack = np.full(stack_scf.shape, np.nan, dtype=diagnostic_dtype)
        upper_stack = np.full(stack_scf.shape, np.nan, dtype=diagnostic_dtype)
        occurrence_stack = np.zeros(stack_scf.shape, dtype=np.int32)
    for i in range(stack_scf.shape[2]):
        target_date = None if target_dates is None else target_dates[i]
        lower, upper, occurrence = _bounds_for_map(
            corrected[:, :, i],
            historical_scf,
            mask_lr,
            cloud_mask[:, :, i],
            target_date,
            historical_dates,
            sca_thres,
            sim_thres,
            occur_thres,
            cloud_thres,
            history_chunk_size,
        )
        if return_diagnostics:
            lower_stack[:, :, i] = lower
            upper_stack[:, :, i] = upper
            occurrence_stack[:, :, i] = occurrence

        valid_target = np.logical_and.reduce(
            (
                np.isfinite(corrected[:, :, i]),
                corrected[:, :, i] >= 0,
                corrected[:, :, i] <= 100,
                ~mask_lr,
                ~hr_available[:, :, i],
            )
        )
        below = np.logical_and(
            valid_target & clip_valid, corrected[:, :, i] < lower
        )
        above = np.logical_and(
            valid_target & clip_valid, corrected[:, :, i] > upper
        )
        changed_count += np.count_nonzero(below) + np.count_nonzero(above)
        corrected[:, :, i][below] = lower[below]
        corrected[:, :, i][above] = upper[above]

    if return_diagnostics:
        result = (corrected, lower_stack, upper_stack, occurrence_stack)
        if return_change_count:
            return (*result, changed_count)
        return result
    if return_change_count:
        return corrected, changed_count
    return corrected


def constrain_and_reconstruct_scf(
    stack_scf,
    historical_scf,
    target_dates,
    historical_dates,
    *,
    stack_hr=None,
    mask_lr=None,
    cell_weights=None,
    anchor_observation_mask=None,
    pixel_ratio=20,
    nv_thres=40,
    top_k=10,
    pixelwise_window_days=5,
    max_anchor_cloud_fraction=0.1,
    seasonal_penalty=5.0,
    spatial_penalty=0.25,
):
    """Correct same-date HR SCF and reconstruct missing SCF in one operation."""
    target = np.asarray(stack_scf)
    if stack_hr is not None:
        target = constrain_scf_with_historical_bounds(
            target,
            historical_scf,
            mask_lr=mask_lr,
            stack_hr=stack_hr,
            pixel_ratio=pixel_ratio,
            nv_thres=nv_thres,
            clip_valid=False,
            target_dates=target_dates,
            historical_dates=historical_dates,
            return_diagnostics=False,
        )
    from sca_constrained_reconstruction import reconstruct_scf_from_sca
    return reconstruct_scf_from_sca(
        target,
        historical_scf,
        target_dates,
        historical_dates,
        mask_lr=mask_lr,
        cell_weights=cell_weights,
        anchor_observation_mask=anchor_observation_mask,
        max_anchor_cloud_fraction=max_anchor_cloud_fraction,
        pixelwise_window_days=pixelwise_window_days,
        top_k=top_k,
        pixelwise_as_sca_constraint=False,
        seasonal_penalty=seasonal_penalty,
        spatial_penalty=spatial_penalty,
    )
