"""LR SCF correction and interpolation for the clean experimental workflow."""

import numpy as np

from historical_scf_bounds import aggregate_hr_stack_to_scf
from sca_constrained_reconstruction import (
    _calibrate_missing,
    _weighted_mean,
    lr_cell_weights_from_mask,
)


def _valid(values):
    return np.isfinite(values) & (values >= 0) & (values <= 100)


def correct_scf_with_hr(stack_scf, stack_hr, pixel_ratio=20, nv_thres=40):
    """Replace LR SCF with same-date HR aggregation where HR is usable."""
    scf = np.asarray(stack_scf, dtype=np.float32).copy()
    hr_scf = aggregate_hr_stack_to_scf(
        stack_hr, pixel_ratio=pixel_ratio, nv_thres=nv_thres
    )
    available = _valid(hr_scf)
    if available.shape != scf.shape:
        raise ValueError("HR and LR stacks must have matching spatial/time dimensions")
    changed = available & (~_valid(scf) | (np.abs(scf - hr_scf) > 1e-6))
    scf[available] = hr_scf[available]
    return scf, changed, available


def interpolate_pixelwise(stack_scf, dates, max_window_days=5):
    """Fill short gaps when both nearest SCF endpoints have the same state.

    A pair is eligible when both endpoints are exactly zero or both are
    positive, and the complete endpoint-to-endpoint gap is at most the window.
    Mixed zero/positive pairs are left for the SCA/template reconstruction.
    """
    result = np.asarray(stack_scf, dtype=np.float32).copy()
    if result.ndim != 3:
        raise ValueError("stack_scf must have dimensions (row, column, time)")
    days = np.asarray(dates, dtype="datetime64[D]")
    if days.size != result.shape[2] or np.any(np.diff(days).astype(int) <= 0):
        raise ValueError("dates must match the stack and be strictly increasing")

    valid = _valid(result)
    rows, cols, ntime = result.shape
    previous = np.full((rows, cols), -1, dtype=np.int32)
    previous_index = np.full(result.shape, -1, dtype=np.int32)
    for t in range(ntime):
        previous_index[:, :, t] = previous
        previous = np.where(valid[:, :, t], t, previous)
    following = np.full((rows, cols), -1, dtype=np.int32)
    next_index = np.full(result.shape, -1, dtype=np.int32)
    for t in range(ntime - 1, -1, -1):
        next_index[:, :, t] = following
        following = np.where(valid[:, :, t], t, following)

    filled = np.zeros(result.shape, dtype=bool)
    day_numbers = days.astype(np.int64)
    for t in range(ntime):
        missing = ~valid[:, :, t]
        pi, ni = previous_index[:, :, t], next_index[:, :, t]
        eligible = missing & (pi >= 0) & (ni >= 0)
        if not np.any(eligible):
            continue
        ps, ns = np.maximum(pi, 0), np.maximum(ni, 0)
        pv = np.take_along_axis(result, ps[:, :, None], axis=2)[:, :, 0]
        nv = np.take_along_axis(result, ns[:, :, None], axis=2)[:, :, 0]
        same_state = ((pv == 0) & (nv == 0)) | ((pv > 0) & (nv > 0))
        gap = day_numbers[ns] - day_numbers[ps]
        eligible &= same_state & (gap <= int(max_window_days))
        if not np.any(eligible):
            continue
        elapsed = day_numbers[t] - day_numbers[ps]
        fraction = elapsed / np.maximum(gap, 1)
        value = pv + (nv - pv) * fraction
        result[:, :, t][eligible] = value[eligible]
        filled[:, :, t] = eligible
        valid[:, :, t] |= eligible
    return result, filled


def interpolate_lr_scf(
    stack_scf, dates, historical_scf, historical_dates, mask_lr=None,
    cell_weights=None, anchor_observation_mask=None, max_window_days=5,
    stack_hr=None, pixel_ratio=20, nv_thres=40,
    max_anchor_cloud_fraction=0.1, max_template_cloud_fraction=0.1,
    template_top_k=10,
):
    """Correct from HR, then fill gaps using historical HR-derived patterns.

    Historical templates passing the cloud limit are ranked by proximity of
    their SCA max to interpolated SCA. Only pixels with usable same-date
    aggregated HR SCF are preserved as hard output values.
    """
    correction_mask = np.zeros_like(stack_scf, dtype=bool)
    hr_available = np.zeros_like(stack_scf, dtype=bool)
    if stack_hr is not None:
        stack_scf, correction_mask, hr_available = correct_scf_with_hr(
            stack_scf, stack_hr, pixel_ratio=pixel_ratio, nv_thres=nv_thres
        )
    pixelwise, pixelwise_mask = interpolate_pixelwise(
        stack_scf, dates, max_window_days=max_window_days
    )
    reconstructed, template_mask, diagnostics = reconstruct_from_lr_scf(
        pixelwise, dates, historical_scf, historical_dates,
        mask_lr=mask_lr, cell_weights=cell_weights,
        preserve_mask=hr_available,
        anchor_observation_mask=anchor_observation_mask,
        max_anchor_cloud_fraction=max_anchor_cloud_fraction,
        max_cloud_fraction=max_template_cloud_fraction,
        top_k=template_top_k,
    )
    diagnostics["pixelwise_mask"] = pixelwise_mask
    diagnostics["template_mask"] = template_mask
    diagnostics["hr_correction_mask"] = correction_mask
    diagnostics["hr_available_mask"] = hr_available
    diagnostics["interpolation_mask"] = pixelwise_mask | template_mask
    return reconstructed, diagnostics


def reconstruct_from_lr_scf(
    stack_scf, dates, historical_scf=None, historical_dates=None, *,
    mask_lr=None, cell_weights=None, preserve_mask=None,
    anchor_observation_mask=None, max_anchor_cloud_fraction=0.1,
    max_cloud_fraction=0.1, top_k=10,
):
    """Reconstruct non-HR pixels from SCA- and pattern-matched HR scenes.

    For each historical scene, cloudy cells are assigned first 0 and then 100
    to define conservative basin ``SCA min`` and ``SCA max`` values. A scene is
    eligible only when its weighted cloud fraction does not exceed
    ``max_cloud_fraction``. Eligible scenes are ranked by the absolute distance
    between their SCA max and the interpolated target SCA. Less-cloudy scenes
    are preferred when that distance is equal. The final template is the
    pixel-wise mean of the best ``top_k`` scenes (ten by default).
    """
    source = np.asarray(stack_scf, dtype=np.float32)
    templates = (
        source
        if historical_scf is None
        else np.asarray(historical_scf, dtype=np.float32)
    )
    days = np.asarray(dates, dtype="datetime64[D]")
    if source.ndim != 3 or templates.ndim != 3:
        raise ValueError("SCF stacks must have dimensions (row, column, time)")
    valid = _valid(source)
    rows, cols, ntime = source.shape
    if templates.shape[:2] != source.shape[:2]:
        raise ValueError("Historical and target SCF grids must match")
    if days.size != ntime:
        raise ValueError("dates must match the target time dimension")
    if historical_dates is None:
        historical_dates = dates
    historical_days = np.asarray(historical_dates, dtype="datetime64[D]")
    if historical_days.size != templates.shape[2]:
        raise ValueError("historical_dates must match the historical time dimension")
    if not 0 <= max_anchor_cloud_fraction < 1:
        raise ValueError("max_anchor_cloud_fraction must be in [0, 1)")
    if not 0 <= max_cloud_fraction <= 1:
        raise ValueError("max_cloud_fraction must be in [0, 1]")
    if not isinstance(top_k, (int, np.integer)) or top_k <= 0:
        raise ValueError("top_k must be a positive integer")
    if mask_lr is None:
        mask_lr = np.zeros((rows, cols), dtype=bool)
    else:
        mask_lr = np.asarray(mask_lr, dtype=bool)
    if mask_lr.shape != (rows, cols):
        raise ValueError("mask_lr must match the SCF spatial dimensions")
    if cell_weights is None:
        weights = (~mask_lr).astype(float)
    else:
        weights = np.asarray(cell_weights, dtype=float)
        if weights.shape != (rows, cols):
            raise ValueError("cell_weights must match the SCF spatial dimensions")
        if np.any(~np.isfinite(weights)) or np.any(weights < 0):
            raise ValueError("cell_weights must be finite and non-negative")
        weights = np.where(mask_lr, 0.0, weights)
    historical_valid = _valid(templates) & ~mask_lr[:, :, None]
    if preserve_mask is None:
        preserve_mask = np.zeros_like(source, dtype=bool)
    elif np.shape(preserve_mask) != source.shape:
        raise ValueError("preserve_mask must match the SCF stack")
    preserve_mask = (
        np.asarray(preserve_mask, dtype=bool) & valid & ~mask_lr[:, :, None]
    )
    if anchor_observation_mask is None:
        anchor_valid = valid
    else:
        anchor_observation_mask = np.asarray(anchor_observation_mask, dtype=bool)
        if anchor_observation_mask.shape != source.shape:
            raise ValueError("anchor_observation_mask must match the SCF stack")
        anchor_valid = valid & anchor_observation_mask

    total_weight = float(weights.sum())
    if total_weight <= 0:
        raise ValueError("At least one LR cell must have positive basin weight")
    historical_coverage = np.sum(
        historical_valid * weights[:, :, None], axis=(0, 1)
    ) / total_weight
    historical_mass = np.sum(
        np.where(historical_valid, templates, 0.0) * weights[:, :, None],
        axis=(0, 1),
    )
    historical_sca_min = historical_mass / total_weight
    historical_sca_max = historical_sca_min + 100.0 * (
        1.0 - historical_coverage
    )
    historical_cloud_fraction = 1.0 - historical_coverage
    historical_clear_sca = np.array([
        _weighted_mean(templates[:, :, t], historical_valid[:, :, t], weights)
        for t in range(templates.shape[2])
    ])
    historical_sca = historical_sca_max
    usable_history = np.isfinite(historical_clear_sca)
    observed_sca = np.array([
        _weighted_mean(source[:, :, t], anchor_valid[:, :, t], weights)
        for t in range(ntime)
    ])
    coverage = np.array([
        np.sum(anchor_valid[:, :, t] * weights) / total_weight for t in range(ntime)
    ])
    anchors = np.isfinite(observed_sca) & (
        coverage >= 1.0 - max_anchor_cloud_fraction
    )
    anchor_indices = np.flatnonzero(anchors)
    target_sca = np.full(ntime, np.nan)
    for t in range(ntime):
        if anchors[t]:
            target_sca[t] = observed_sca[t]
            continue
        before = anchor_indices[anchor_indices < t]
        after = anchor_indices[anchor_indices > t]
        if before.size and after.size:
            i, j = before[-1], after[0]
            fraction = (days[t] - days[i]).astype(int) / max(
                (days[j] - days[i]).astype(int), 1
            )
            target_sca[t] = (1 - fraction) * observed_sca[i] + fraction * observed_sca[j]

    output = np.full_like(source, np.nan)
    output[preserve_mask] = source[preserve_mask]
    interpolation_mask = np.zeros_like(valid, dtype=bool)
    analogue_indices = np.full(ntime, -1, dtype=np.int32)
    analogue_scores = np.full(ntime, np.nan)
    analogue_sca_errors = np.full(ntime, np.nan)
    analogue_candidate_counts = np.zeros(ntime, dtype=np.int32)
    analogue_members = np.full((ntime, top_k), -1, dtype=np.int32)
    analogue_selected_counts = np.zeros(ntime, dtype=np.int32)
    for t in range(ntime):
        # if t==25:
        #     break
        fill = ~preserve_mask[:, :, t] & ~mask_lr & np.isfinite(target_sca[t])
        if not np.any(fill):
            continue
        sca_errors = np.abs(historical_sca - target_sca[t])
        candidate_pool = (
            usable_history
            & (historical_cloud_fraction <= max_cloud_fraction)
        )
        if templates is source:
            candidate_pool &= historical_days != days[t]
        analogue_candidate_counts[t] = np.count_nonzero(candidate_pool)

        scores = np.full(templates.shape[2], np.inf)
        for candidate in np.flatnonzero(candidate_pool):
            scores[candidate] = sca_errors[candidate]
        candidates = np.flatnonzero(np.isfinite(scores))
        if candidates.size:
            ordered = candidates[
                np.lexsort((
                    historical_cloud_fraction[candidates],
                    scores[candidates],
                ))
            ]
            selected = ordered[:top_k]
            candidate = int(selected[0])
            analogue_members[t, :selected.size] = selected
            analogue_selected_counts[t] = selected.size
            selected_values = templates[:, :, selected]
            selected_valid = _valid(selected_values) & ~mask_lr[:, :, None]
            selected_sum = np.sum(
                selected_values, axis=2, where=selected_valid, initial=0.0
            )
            selected_count = np.sum(selected_valid, axis=2)
            template = np.full((rows, cols), np.nan, dtype=np.float32)
            np.divide(
                selected_sum,
                selected_count,
                out=template,
                where=selected_count > 0,
            )
            analogue_indices[t] = candidate
            analogue_scores[t] = scores[candidate]
            analogue_sca_errors[t] = sca_errors[candidate]
        else:
            template = np.full((rows, cols), target_sca[t], dtype=np.float32)
        template_valid = _valid(template) & ~mask_lr
        template[~template_valid] = target_sca[t]
        calibrated = _calibrate_missing(
            template, fill, output[:, :, t], target_sca[t], weights
        )
        output[:, :, t] = calibrated
        interpolation_mask[:, :, t] = fill & _valid(calibrated)

    diagnostics = {
        "observed_sca": observed_sca,
        "target_sca": target_sca,
        "anchor_mask": anchors,
        "anchor_coverage": coverage,
        "historical_sca": historical_sca,
        "historical_clear_sca": historical_clear_sca,
        "historical_sca_min": historical_sca_min,
        "historical_sca_max": historical_sca_max,
        "historical_cloud_fraction": historical_cloud_fraction,
        "historical_coverage": historical_coverage,
        "achieved_sca": np.array([
            _weighted_mean(output[:, :, t], _valid(output[:, :, t]), weights)
            for t in range(ntime)
        ]),
        "analogue_indices": analogue_indices,
        "analogue_scores": analogue_scores,
        "analogue_sca_errors": analogue_sca_errors,
        "analogue_candidate_counts": analogue_candidate_counts,
        "analogue_members": analogue_members,
        "analogue_selected_counts": analogue_selected_counts,
    }
    return output, interpolation_mask, diagnostics
