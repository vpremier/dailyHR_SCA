"""Historical analogue bounds for low-resolution snow-cover fraction maps."""

import numpy as np


def aggregate_hr_stack_to_scf(
    stack_hr,
    pixel_ratio=20,
    nv_thres=40,
    time_chunk_size=8,
):
    """Aggregate a binary HR snow stack to LR fractional snow cover.

    Values in the inclusive range 0--100 are treated as valid. Other values
    are no-data. An LR cell is valid when it contains fewer than ``nv_thres``
    no-data HR pixels, matching the convention used by ``utils.scf``.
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
    stack_scf = np.full(
        (rows_lr, cols_lr, stack_hr.shape[2]),
        205.0,
        dtype=np.float32,
    )
    for start in range(0, stack_hr.shape[2], time_chunk_size):
        stop = min(start + time_chunk_size, stack_hr.shape[2])
        block_chunk = blocks[:, :, :, :, start:stop]
        valid = block_chunk >= 0
        valid &= block_chunk <= 100
        valid_count = valid.sum(axis=(1, 3))
        invalid_count = ratio_y * ratio_x - valid_count
        snow_sum = np.sum(
            block_chunk,
            axis=(1, 3),
            dtype=np.float64,
            where=valid,
        )

        usable = np.logical_and(invalid_count < nv_thres, valid_count > 0)
        result_chunk = stack_scf[:, :, start:stop]
        result_chunk[usable] = snow_sum[usable] / valid_count[usable]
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
):
    """Constrain SCF maps using min/max values from similar HR-derived maps.

    Similarity is evaluated only where the target map is clear and outside the
    LR mask. An explicit ``cloud_mask`` can preserve the pre-interpolation cloud
    footprint while evaluating an interpolated stack. The tests mirror
    historical HR gap-filling: catchment mean SCA and mean absolute pixelwise
    SCF difference must both be within their respective thresholds. Same-date
    historical maps are excluded when dates are supplied.

    By default, returns the corrected stack, historical minimum, historical
    maximum, and number of valid analogue observations for every LR pixel and
    date. ``inplace=True`` avoids copying a floating-point target stack.
    ``return_diagnostics=False`` avoids allocating the three diagnostic stacks.
    If ``return_change_count`` is enabled, the number of adjusted cells is
    appended to the result (or returned with the corrected stack when
    diagnostics are disabled).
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
    if return_diagnostics:
        diagnostic_dtype = np.result_type(historical_scf.dtype, np.float32)
        lower_stack = np.full(stack_scf.shape, np.nan, dtype=diagnostic_dtype)
        upper_stack = np.full(stack_scf.shape, np.nan, dtype=diagnostic_dtype)
        occurrence_stack = np.zeros(stack_scf.shape, dtype=np.int32)
    changed_count = 0

    for i in range(stack_scf.shape[2]):
        target_date = None if target_dates is None else target_dates[i]
        lower, upper, occurrence = _bounds_for_map(
            stack_scf[:, :, i],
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
            )
        )
        below = np.logical_and(valid_target, corrected[:, :, i] < lower)
        above = np.logical_and(valid_target, corrected[:, :, i] > upper)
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
