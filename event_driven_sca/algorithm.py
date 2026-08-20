"""Core state-transition functions for event-driven SCA reconstruction."""

from __future__ import annotations

import numpy as np


# Upper Danube monthly temperature lapse rates used as openAMUNDSEN defaults
# (K m-1), January through December.
DEFAULT_LAPSE_RATES = np.array(
    [
        -0.0026,
        -0.0035,
        -0.0047,
        -0.0053,
        -0.0052,
        -0.0053,
        -0.0049,
        -0.0047,
        -0.0042,
        -0.0033,
        -0.0035,
        -0.0031,
    ],
    dtype=np.float32,
)


def detect_snowfall_events(
    snow_depth: np.ndarray,
    temperature_k: np.ndarray,
    min_depth_increase_m: float,
    max_event_temperature_c: float,
) -> tuple[np.ndarray, np.ndarray]:
    """Detect snowfall-like positive snow-depth changes at one station."""
    depth_change = np.full(snow_depth.shape, np.nan, dtype=np.float32)
    depth_change[1:] = np.diff(snow_depth)
    events = (
        np.isfinite(depth_change)
        & np.isfinite(temperature_k)
        & (depth_change >= min_depth_increase_m)
        & (temperature_k <= 273.15 + max_event_temperature_c)
    )
    return events, depth_change


def snowfall_line_elevation(
    station_temperature_k: float,
    station_elevation_m: float,
    lapse_rate_k_m: float,
    phase_temperature_k: float,
    enforce_station_snow: bool = True,
) -> float:
    """Return the elevation where distributed temperature reaches the phase threshold."""
    if not np.isfinite(station_temperature_k) or lapse_rate_k_m == 0:
        return np.nan
    elevation = station_elevation_m + (
        phase_temperature_k - station_temperature_k
    ) / lapse_rate_k_m
    if enforce_station_snow:
        # A positive snow-depth change is direct evidence of snowfall at the
        # station, even when daily mean temperature would place the line higher.
        elevation = min(elevation, station_elevation_m)
    return float(elevation)


def observed_binary(
    observation: np.ndarray,
    snow_threshold: float,
) -> tuple[np.ndarray, np.ndarray]:
    """Convert valid fractional observations to binary snow/no-snow."""
    valid = np.isfinite(observation) & (observation >= 0) & (observation <= 100)
    binary = np.full(observation.shape, np.nan, dtype=np.float32)
    binary[valid] = np.where(observation[valid] > snow_threshold, 100.0, 0.0)
    return binary, valid


def pair_sca(
    first: np.ndarray,
    second: np.ndarray,
    analysis_mask: np.ndarray,
    snow_threshold: float,
) -> tuple[float, float, int]:
    """Calculate endpoint SCA over pixels valid in both observations."""
    valid = (
        analysis_mask
        & np.isfinite(first)
        & np.isfinite(second)
        & (first >= 0)
        & (first <= 100)
        & (second >= 0)
        & (second <= 100)
    )
    count = int(valid.sum())
    if count == 0:
        return np.nan, np.nan, 0
    return (
        float(np.mean(first[valid] > snow_threshold) * 100),
        float(np.mean(second[valid] > snow_threshold) * 100),
        count,
    )


def apply_snowfall_event(
    state: np.ndarray,
    dem: np.ndarray,
    analysis_mask: np.ndarray,
    snowline_m: float,
) -> np.ndarray:
    """Add snow above the event snowfall line without removing existing snow."""
    updated = state.copy()
    if np.isfinite(snowline_m):
        updated[analysis_mask & (dem >= snowline_m)] = 100.0
    return updated


def interpolate_melt(
    first: np.ndarray,
    second: np.ndarray,
    fraction: float,
    analysis_mask: np.ndarray,
) -> np.ndarray:
    """Linearly interpolate between endpoint SCA states during melt."""
    result = first.copy()
    valid = analysis_mask & np.isfinite(first) & np.isfinite(second)
    result[valid] = (1 - fraction) * first[valid] + fraction * second[valid]
    return result


def retime_binary_snow_accumulation(
    baseline_sca: np.ndarray,
    interpolated_scf_mask: np.ndarray,
    dates,
    snowline_by_date,
    dem: np.ndarray,
    valid_mask: np.ndarray,
    pixel_ratio: int,
    observed_hr_mask: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray, dict]:
    """Snap reconstructed 50 m accumulation onsets to snowfall-event dates.

    The normal reconstruction supplies the spatial pattern and all melt dates.
    Within each bounded run of temporally interpolated coarse SCF, existing
    fine-pixel transitions from bare (0) to snow (100) are retimed. The first
    compatible event before that snow episode melts is used as the onset.
    Valid high-resolution observations are hard anchors and are never changed.
    Snow-to-bare transitions are consequently untouched.
    """
    baseline = np.asarray(baseline_sca)
    coarse_mask = np.asarray(interpolated_scf_mask, dtype=bool)
    adjusted = baseline.copy()
    if baseline.ndim != 3 or coarse_mask.ndim != 3:
        raise ValueError("baseline_sca and interpolated_scf_mask must be 3-D")
    if baseline.shape[2] != coarse_mask.shape[2]:
        raise ValueError("fine and coarse arrays must have the same time length")
    expected_fine_shape = (
        coarse_mask.shape[0] * pixel_ratio,
        coarse_mask.shape[1] * pixel_ratio,
    )
    if baseline.shape[:2] != expected_fine_shape:
        raise ValueError(
            "Fine-grid shape must equal coarse-grid shape multiplied by "
            f"pixel_ratio; expected {expected_fine_shape}, got {baseline.shape[:2]}"
        )
    if dem.shape != baseline.shape[:2] or valid_mask.shape != baseline.shape[:2]:
        raise ValueError("DEM and valid_mask must match the fine-grid shape")
    if len(dates) != baseline.shape[2]:
        raise ValueError("dates must have one entry per time step")
    if observed_hr_mask is None:
        observed_hr = np.zeros(baseline.shape, dtype=bool)
    else:
        observed_hr = np.asarray(observed_hr_mask, dtype=bool)
        if observed_hr.shape != baseline.shape:
            raise ValueError("observed_hr_mask must match baseline_sca")

    date_days = np.asarray(dates, dtype="datetime64[D]")
    event_by_index = {}
    event_days = {
        np.datetime64(day, "D"): float(line)
        for day, line in snowline_by_date.items()
        if np.isfinite(line)
    }
    for index, day in enumerate(date_days):
        if day in event_days:
            event_by_index[index] = event_days[day]

    changed = np.zeros(baseline.shape, dtype=bool)
    transitions_retimed = 0
    gaps_considered = 0
    for coarse_row in range(coarse_mask.shape[0]):
        row_slice = slice(
            coarse_row * pixel_ratio, (coarse_row + 1) * pixel_ratio
        )
        for coarse_col in range(coarse_mask.shape[1]):
            series = coarse_mask[coarse_row, coarse_col]
            starts = np.flatnonzero(series & ~np.r_[False, series[:-1]])
            ends = np.flatnonzero(series & ~np.r_[series[1:], False])
            col_slice = slice(
                coarse_col * pixel_ratio, (coarse_col + 1) * pixel_ratio
            )
            for gap_start, gap_end in zip(starts, ends):
                start = gap_start - 1
                end = gap_end + 1
                if start < 0 or end >= baseline.shape[2]:
                    continue
                candidate_events = [
                    index
                    for index in event_by_index
                    if gap_start <= index <= gap_end
                ]
                if not candidate_events:
                    continue
                gaps_considered += 1

                for row in range(row_slice.start, row_slice.stop):
                    for col in range(col_slice.start, col_slice.stop):
                        if not valid_mask[row, col] or not np.isfinite(dem[row, col]):
                            continue
                        # Partial Sentinel scenes inside a coarse MODIS gap are
                        # additional hard anchors for this individual pixel.
                        internal = np.flatnonzero(
                            observed_hr[row, col, gap_start:gap_end + 1]
                        ) + gap_start
                        anchors = np.unique(np.r_[start, internal, end])
                        for first, second in zip(anchors[:-1], anchors[1:]):
                            values = baseline[row, col, first:second + 1]
                            accumulation_onsets = np.flatnonzero(
                                (values[:-1] == 0) & (values[1:] == 100)
                            ) + first + 1
                            for original_onset in accumulation_onsets:
                                later_melts = np.flatnonzero(
                                    (values[:-1] == 100) & (values[1:] == 0)
                                ) + first + 1
                                later_melts = later_melts[
                                    later_melts > original_onset
                                ]
                                melt = (
                                    int(later_melts[0])
                                    if later_melts.size
                                    else second + 1
                                )
                                earlier_melts = np.flatnonzero(
                                    (values[:-1] == 100) & (values[1:] == 0)
                                ) + first + 1
                                earlier_melts = earlier_melts[
                                    earlier_melts < original_onset
                                ]
                                bare_start = (
                                    int(earlier_melts[-1])
                                    if earlier_melts.size
                                    else first + 1
                                )
                                compatible = [
                                    index
                                    for index in candidate_events
                                    if bare_start <= index < melt
                                    and dem[row, col] >= event_by_index[index]
                                ]
                                if not compatible:
                                    continue
                                # The first elevation-compatible snowfall starts
                                # the episode; lower pixels may therefore switch
                                # on a later event with a lower snowline.
                                onset = compatible[0]
                                transition_changed = False
                                lower = min(onset, original_onset)
                                upper = max(onset, original_onset)
                                for index in range(lower, upper):
                                    if observed_hr[row, col, index]:
                                        continue
                                    if not coarse_mask[coarse_row, coarse_col, index]:
                                        continue
                                    if baseline[row, col, index] not in (0, 100):
                                        continue
                                    desired = 100 if onset < original_onset else 0
                                    if adjusted[row, col, index] != desired:
                                        adjusted[row, col, index] = desired
                                        changed[row, col, index] = True
                                        transition_changed = True
                                transitions_retimed += int(transition_changed)

    diagnostics = {
        "changed_pixel_times": int(changed.sum()),
        "retimed_transitions": transitions_retimed,
        "event_gaps_considered": gaps_considered,
    }
    return adjusted, changed, diagnostics
