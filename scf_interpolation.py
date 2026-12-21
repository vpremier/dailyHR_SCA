"""LR SCF correction and interpolation for the clean experimental workflow."""

import numpy as np

from historical_scf_bounds import aggregate_hr_stack_to_scf
from sca_constrained_reconstruction import (
    _calibrate_missing,
    _weighted_mean,
)


def _valid(values):
    return np.isfinite(values) & (values >= 0) & (values <= 100)


def _replace_scf_with_hr(stack_scf, hr_scf):
    scf = np.asarray(stack_scf, dtype=np.float32).copy()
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
    template_top_k=10, template_spatial_weight=0.5,
    template_min_overlap_fraction=0.9,
    mask_hr=None,
    historical_stack_hr=None,
    hr_mean_max_cloud_fraction=None,
    hr_max_disagreement_percent=10.0,
):
    """Correct from HR, then fill gaps using historical HR-derived patterns.

    Historical templates passing the cloud limit are ranked by basin SCA
    error and spatial SCF MAE against same-day observations. Only pixels with
    usable same-date aggregated HR SCF are preserved as hard output values.
    Partial HR observations bound the reconstructed SCF in the other cells.
    The basin target is floored by interpolated observed minimum SCA, with
    clouds treated as snow-free and the full basin area as denominator.
    """
    correction_mask = np.zeros_like(stack_scf, dtype=bool)
    hr_available = np.zeros_like(stack_scf, dtype=bool)
    hr_bounds = None
    if stack_hr is not None:
        hr_scf, hr_min, hr_max = aggregate_hr_stack_to_scf(
            stack_hr, pixel_ratio=pixel_ratio, nv_thres=nv_thres,
            mask_hr=mask_hr, return_bounds=True,
        )
        stack_scf, correction_mask, hr_available = _replace_scf_with_hr(
            stack_scf, hr_scf
        )
        hr_bounds = (hr_min, hr_max)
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
        spatial_observation_mask=_valid(stack_scf),
        spatial_weight=template_spatial_weight,
        min_overlap_fraction=template_min_overlap_fraction,
        hr_bounds=hr_bounds,
        target_stack_hr=stack_hr if historical_stack_hr is not None else None,
        historical_stack_hr=historical_stack_hr,
        mask_hr=mask_hr,
        hr_mean_max_cloud_fraction=hr_mean_max_cloud_fraction,
        same_day_scf=stack_scf,
        hr_max_disagreement_percent=hr_max_disagreement_percent,
    )
    diagnostics["pixelwise_mask"] = pixelwise_mask
    diagnostics["template_mask"] = template_mask
    diagnostics["hr_correction_mask"] = correction_mask
    diagnostics["hr_available_mask"] = hr_available
    if hr_bounds is not None:
        diagnostics["hr_scf_min"], diagnostics["hr_scf_max"] = hr_bounds
    diagnostics["interpolation_mask"] = pixelwise_mask | template_mask
    return reconstructed, diagnostics


def _rank_hr_patterns(target, history, candidates, mask, min_overlap_fraction):
    """Rank SCA-shortlisted scenes by their clear HR pixel disagreement."""
    clear = ((target == 0) | (target == 100)) & ~mask
    clear_count = int(np.count_nonzero(clear))
    if clear_count == 0 or clear_count < 0.05 * np.count_nonzero(~mask):
        return []
    rows, cols = np.nonzero(clear)
    target_labels = target[rows, cols]
    matches = []
    for candidate in candidates:
        labels = history[rows, cols, candidate]
        shared = (labels == 0) | (labels == 100)
        overlap = np.count_nonzero(shared) / clear_count
        if overlap > 0 and overlap >= min_overlap_fraction:
            disagreement = 100.0 * np.mean(labels[shared] != target_labels[shared])
            matches.append((candidate, disagreement, overlap))
    # Stable sort retains the SCA and cloudiness ordering for equal scores.
    return sorted(matches, key=lambda match: match[1])


def _pack_clear_hr_history(history, mask, max_cloud_fraction):
    """Pack clear and snow labels for scenes meeting the basin HR coverage limit."""
    basin_size = int(np.count_nonzero(~mask))
    packed_size = (mask.size + 7) // 8
    clear_bits = np.empty((history.shape[2], packed_size), dtype=np.uint8)
    snow_bits = np.empty_like(clear_bits)
    scene_indices = []
    for i in range(history.shape[2]):
        scene = history[:, :, i]
        snow = (scene == 100) & ~mask
        clear = snow | ((scene == 0) & ~mask)
        clear_count = np.count_nonzero(clear)
        if clear_count > 0 and basin_size - clear_count <= max_cloud_fraction * basin_size:
            row = len(scene_indices)
            clear_bits[row] = np.packbits(clear)
            snow_bits[row] = np.packbits(snow)
            scene_indices.append(i)
    n = len(scene_indices)
    return np.asarray(scene_indices, dtype=int), clear_bits[:n], snow_bits[:n]


def _rank_clear_hr_history(
    target, mask, packed, different_date, min_overlap_fraction,
    max_disagreement_percent=10.0,
):
    """Compare every eligible scene without expanding the full archive on each day."""
    snow = (target == 100) & ~mask
    clear = snow | ((target == 0) & ~mask)
    clear_count = int(np.count_nonzero(clear))
    if clear_count == 0 or clear_count < 0.05 * np.count_nonzero(~mask):
        return []
    target_clear = np.packbits(clear)
    target_snow = np.packbits(snow)
    scenes, clear_bits, snow_bits = packed
    rows = np.flatnonzero(different_date[scenes])
    matches = []
    for start in range(0, rows.size, 16):
        batch = rows[start:start + 16]
        shared = clear_bits[batch] & target_clear
        shared_count = np.bitwise_count(shared).sum(axis=1)
        eligible = (shared_count > 0) & (shared_count >= min_overlap_fraction * clear_count)
        disagreement = np.bitwise_count(
            (snow_bits[batch[eligible]] ^ target_snow) & shared[eligible]
        ).sum(axis=1)
        for row, count, total in zip(batch[eligible], disagreement, shared_count[eligible]):
            matches.append((scenes[row], 100 * count / total, total / clear_count))
    matches = [
        match for match in matches
        if match[1] <= max_disagreement_percent
    ]
    return sorted(matches, key=lambda match: (match[1], -match[2]))


def _mean_reference_scf(templates, selected, mask_lr):
    """Average each coarse cell over references with valid SCF there."""
    values = templates[:, :, selected]
    valid = _valid(values) & ~mask_lr[:, :, None]
    mean = np.full(mask_lr.shape, np.nan, dtype=np.float32)
    count = valid.sum(axis=2)
    np.divide(np.sum(values, axis=2, where=valid), count, out=mean, where=count > 0)
    return mean


def reconstruct_from_lr_scf(
    stack_scf, dates, historical_scf=None, historical_dates=None, *,
    mask_lr=None, cell_weights=None, preserve_mask=None,
    anchor_observation_mask=None, max_anchor_cloud_fraction=0.1,
    max_cloud_fraction=0.1, top_k=10, spatial_observation_mask=None,
    spatial_weight=0.5, min_overlap_fraction=0.9,
    hr_bounds=None,
    target_stack_hr=None, historical_stack_hr=None, mask_hr=None,
    hr_mean_max_cloud_fraction=None, same_day_scf=None,
    hr_max_disagreement_percent=10.0,
):
    """Reconstruct non-HR pixels from SCA- and pattern-matched HR scenes.

    For each historical scene, cloudy cells are assigned first 0 and then 100
    to define conservative basin ``SCA min`` and ``SCA max`` values. A scene is
    eligible only when its weighted cloud fraction does not exceed
    ``max_cloud_fraction``. Ranking combines absolute SCA-max error with
    area-weighted SCF MAE on jointly valid observed cells. The spatial weight
    is multiplied by observed basin coverage, reducing its influence on cloudy
    days. Candidates must cover at least ``min_overlap_fraction`` of observed
    target area. If none qualify, ranking falls back to SCA error alone.
    ``spatial_observation_mask`` excludes interpolated values from comparison;
    by default all valid source values count as observations. A zero spatial
    weight restores basin-only ranking. Less-cloudy scenes break score ties.
    The template averages the best ``top_k`` scenes (ten by default).
    When HR stacks are supplied, shortlist the closest three times ``top_k``
    scenes by basin SCA and rank them by clear HR pixel agreement. If less
    than 5% of the target basin has clear HR or no candidate has sufficient
    HR overlap, keep the SCA ranking.
    With ``hr_mean_max_cloud_fraction``, rank the full eligible HR archive
    by clear-pixel disagreement. Only scenes at or below
    ``hr_max_disagreement_percent`` are retained, and up to ``top_k`` are
    averaged. Use the reference mean where supported and same-day MODIS where
    needed, applying cell bounds without calibrating to a basin target. If no
    scene meets the agreement threshold, use the basin-SCA fallback.

    Same-day observations also define a minimum basin SCA, treating missing
    cells as snow-free. This minimum is linearly interpolated between dates
    with observations and floors the anchor-based target before reference
    selection and calibration. Where no anchor-based estimate exists, the
    minimum curve supplies the target. Neither curve is extrapolated. Short-gap
    interpolated cells excluded by ``spatial_observation_mask`` do not supply
    minimum-SCA observations.
    Optional HR bounds limit each filled cell, even when the requested basin
    SCA lies outside the range achievable within those bounds.
    """
    source = np.asarray(stack_scf, dtype=np.float32)
    if hr_bounds is not None and any(bound.shape != source.shape for bound in hr_bounds):
        raise ValueError("HR bounds must match the SCF stack")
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
    if np.any(np.isnat(days)) or np.any(np.diff(days).astype(int) <= 0):
        raise ValueError("dates must be valid and strictly increasing")
    if historical_dates is None:
        historical_dates = dates
    historical_days = np.asarray(historical_dates, dtype="datetime64[D]")
    if historical_days.size != templates.shape[2]:
        raise ValueError("historical_dates must match the historical time dimension")
    match_hr = historical_stack_hr is not None
    if match_hr:
        target_stack_hr = np.asarray(target_stack_hr)
        historical_stack_hr = np.asarray(historical_stack_hr)
        if (
            target_stack_hr.ndim != 3 or historical_stack_hr.ndim != 3
            or target_stack_hr.shape[:2] != historical_stack_hr.shape[:2]
            or target_stack_hr.shape[2] != ntime
            or historical_stack_hr.shape[2] != templates.shape[2]
        ):
            raise ValueError("HR stacks must share a grid and match the SCF dates")
        if mask_hr is None:
            mask_hr = np.zeros(target_stack_hr.shape[:2], dtype=bool)
        else:
            mask_hr = np.asarray(mask_hr, dtype=bool)
        if mask_hr.shape != target_stack_hr.shape[:2]:
            raise ValueError("mask_hr must match the HR spatial dimensions")
    if not 0 <= max_anchor_cloud_fraction < 1:
        raise ValueError("max_anchor_cloud_fraction must be in [0, 1)")
    if not 0 <= max_cloud_fraction <= 1:
        raise ValueError("max_cloud_fraction must be in [0, 1]")
    if not isinstance(top_k, (int, np.integer)) or top_k <= 0:
        raise ValueError("top_k must be a positive integer")
    if not 0 <= spatial_weight <= 1:
        raise ValueError("spatial_weight must be in [0, 1]")
    if not 0 <= min_overlap_fraction <= 1:
        raise ValueError("min_overlap_fraction must be in [0, 1]")
    if not 0 <= hr_max_disagreement_percent <= 100:
        raise ValueError("hr_max_disagreement_percent must be in [0, 100]")
    packed_history = None
    if hr_mean_max_cloud_fraction is not None:
        if not match_hr or same_day_scf is None or same_day_scf.shape != source.shape:
            raise ValueError("HR reference means require paired HR stacks and same-day SCF")
        if not 0 <= hr_mean_max_cloud_fraction <= 1:
            raise ValueError("hr_mean_max_cloud_fraction must be in [0, 1]")
        packed_history = _pack_clear_hr_history(
            historical_stack_hr, mask_hr, hr_mean_max_cloud_fraction,
        )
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
    if spatial_observation_mask is None:
        spatial_valid = valid & ~mask_lr[:, :, None]
    else:
        if np.shape(spatial_observation_mask) != source.shape:
            raise ValueError("spatial_observation_mask must match the SCF stack")
        spatial_valid = (
            valid & np.asarray(spatial_observation_mask, dtype=bool)
            & ~mask_lr[:, :, None]
        )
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

    anchor_target_sca = target_sca.copy()
    # Use the whole basin as denominator: clouds contribute no snow mass.
    # spatial_valid retains same-day observations before pixelwise gap filling.
    observed_min_sca = np.array([
        np.sum(
            np.where(spatial_valid[:, :, t], source[:, :, t], 0.0) * weights
        ) / total_weight
        if np.any(spatial_valid[:, :, t] & (weights > 0)) else np.nan
        for t in range(ntime)
    ])
    minimum_sca = np.full(ntime, np.nan)
    minimum_indices = np.flatnonzero(np.isfinite(observed_min_sca))
    if minimum_indices.size:
        day_numbers = days.astype(np.int64)
        minimum_sca = np.interp(
            day_numbers, day_numbers[minimum_indices],
            observed_min_sca[minimum_indices], left=np.nan, right=np.nan,
        )
        bounded = np.isfinite(minimum_sca)
        # A minimum still provides a conservative target before the first
        # anchor, after the last anchor, or when no clear anchors exist.
        target_sca[bounded] = np.fmax(target_sca[bounded], minimum_sca[bounded])

    output = np.full_like(source, np.nan)
    output[preserve_mask] = source[preserve_mask]
    interpolation_mask = np.zeros_like(valid, dtype=bool)
    analogue_indices = np.full(ntime, -1, dtype=np.int32)
    analogue_scores = np.full(ntime, np.nan)
    analogue_sca_errors = np.full(ntime, np.nan)
    analogue_spatial_errors = np.full(ntime, np.nan)
    analogue_overlap_fractions = np.full(ntime, np.nan)
    analogue_spatial_weights = np.zeros(ntime)
    analogue_candidate_counts = np.zeros(ntime, dtype=np.int32)
    analogue_members = np.full((ntime, top_k), -1, dtype=np.int32)
    analogue_selected_counts = np.zeros(ntime, dtype=np.int32)
    analogue_hr_pattern_used = np.zeros(ntime, dtype=bool)
    analogue_hr_mean_used = np.zeros(ntime, dtype=bool)
    for t in range(ntime):
        fill = ~preserve_mask[:, :, t] & ~mask_lr
        if not np.any(fill):
            continue
        minimum, maximum = (None, None) if hr_bounds is None else (
            hr_bounds[0][:, :, t], hr_bounds[1][:, :, t],
        )
        sca_errors = np.abs(historical_sca - target_sca[t])
        if packed_history is not None:
            matches = _rank_clear_hr_history(
                target_stack_hr[:, :, t], mask_hr, packed_history,
                historical_days != days[t], min_overlap_fraction,
                hr_max_disagreement_percent,
            )
            if matches:
                selected = [match[0] for match in matches[:top_k]]
                candidate, disagreement, overlap = matches[0]
                template = _mean_reference_scf(templates, selected, mask_lr)
                modis = same_day_scf[:, :, t]
                values = np.where(_valid(template), template, np.where(_valid(modis), modis, np.nan))
                if hr_bounds is not None:
                    values = np.clip(values, minimum, maximum)
                output[:, :, t][fill] = values[fill]
                interpolation_mask[:, :, t] = fill & _valid(values)
                analogue_hr_pattern_used[t] = analogue_hr_mean_used[t] = True
                analogue_candidate_counts[t] = len(matches)
                analogue_selected_counts[t] = len(selected)
                analogue_members[t, :len(selected)] = selected
                analogue_indices[t] = candidate
                analogue_scores[t] = analogue_spatial_errors[t] = disagreement
                analogue_sca_errors[t] = sca_errors[candidate]
                analogue_overlap_fractions[t] = overlap
                continue
        if not np.isfinite(target_sca[t]):
            continue
        candidate_pool = (
            usable_history
            & (historical_cloud_fraction <= max_cloud_fraction)
        )
        if templates is source or match_hr:
            candidate_pool &= historical_days != days[t]
        scores = np.full(templates.shape[2], np.inf)
        spatial_errors = np.full(templates.shape[2], np.nan)
        overlap_fractions = np.zeros(templates.shape[2])
        observed = spatial_valid[:, :, t] & (weights > 0)
        observed_weight = float(weights[observed].sum())
        effective_weight = 0.0 if match_hr else spatial_weight * observed_weight / total_weight
        if effective_weight > 0:
            for candidate in np.flatnonzero(candidate_pool):
                overlap = observed & historical_valid[:, :, candidate]
                overlap_weight = float(weights[overlap].sum())
                overlap_fractions[candidate] = overlap_weight / observed_weight
                if overlap_weight > 0:
                    spatial_errors[candidate] = np.average(
                        np.abs(
                            templates[:, :, candidate][overlap]
                            - source[:, :, t][overlap]
                        ),
                        weights=weights[overlap],
                    )
            spatial_candidates = (
                candidate_pool & np.isfinite(spatial_errors)
                & (overlap_fractions >= min_overlap_fraction)
            )
            if np.any(spatial_candidates):
                candidate_pool = spatial_candidates
            else:
                effective_weight = 0.0
        analogue_candidate_counts[t] = np.count_nonzero(candidate_pool)
        analogue_spatial_weights[t] = effective_weight
        for candidate in np.flatnonzero(candidate_pool):
            scores[candidate] = sca_errors[candidate]
            if effective_weight > 0:
                scores[candidate] = (
                    (1 - effective_weight) * sca_errors[candidate]
                    + effective_weight * spatial_errors[candidate]
                )
        candidates = np.flatnonzero(np.isfinite(scores))
        if candidates.size:
            ordered = candidates[
                np.lexsort((
                    historical_cloud_fraction[candidates],
                    scores[candidates],
                ))
            ]
            if match_hr:
                matches = _rank_hr_patterns(
                    target_stack_hr[:, :, t], historical_stack_hr,
                    ordered[:3 * top_k], mask_hr, min_overlap_fraction,
                )
                if matches:
                    ordered = np.array([match[0] for match in matches])
                    for index, disagreement, overlap in matches:
                        spatial_errors[index] = scores[index] = disagreement
                        overlap_fractions[index] = overlap
                    analogue_hr_pattern_used[t] = True
            selected = ordered[:top_k]
            candidate = int(selected[0])
            analogue_members[t, :selected.size] = selected
            analogue_selected_counts[t] = selected.size
            template = _mean_reference_scf(templates, selected, mask_lr)
            analogue_indices[t] = candidate
            analogue_scores[t] = scores[candidate]
            analogue_sca_errors[t] = sca_errors[candidate]
            analogue_spatial_errors[t] = spatial_errors[candidate]
            if analogue_hr_pattern_used[t] or (
                not match_hr and observed_weight > 0 and spatial_weight > 0
            ):
                analogue_overlap_fractions[t] = overlap_fractions[candidate]
        else:
            template = np.full((rows, cols), target_sca[t], dtype=np.float32)
        template_valid = _valid(template) & ~mask_lr
        template[~template_valid] = target_sca[t]
        calibrated = _calibrate_missing(
            template, fill, output[:, :, t], target_sca[t], weights,
            minimum_values=minimum, maximum_values=maximum,
        )
        output[:, :, t] = calibrated
        interpolation_mask[:, :, t] = fill & _valid(calibrated)

    diagnostics = {
        "observed_sca": observed_sca,
        "observed_min_sca": observed_min_sca,
        "minimum_sca": minimum_sca,
        "anchor_target_sca": anchor_target_sca,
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
        "analogue_spatial_errors": analogue_spatial_errors,
        "analogue_overlap_fractions": analogue_overlap_fractions,
        "analogue_spatial_weights": analogue_spatial_weights,
        "analogue_candidate_counts": analogue_candidate_counts,
        "analogue_members": analogue_members,
        "analogue_selected_counts": analogue_selected_counts,
        "analogue_hr_pattern_used": analogue_hr_pattern_used,
        "analogue_hr_mean_used": analogue_hr_mean_used,
    }
    return output, interpolation_mask, diagnostics
