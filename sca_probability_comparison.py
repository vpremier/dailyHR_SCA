"""Compare low-resolution SCF observations with SCA probability maps.

This module is intentionally independent from the reconstruction workflow: it
can be imported without changing any of the existing processing scripts.
"""

from __future__ import annotations

from typing import Dict, Mapping, Optional, Tuple, Union

import numpy as np


Array = np.ndarray
RangeDictionary = Mapping[str, Tuple[float, float]]


def aggregate_probability_maps(
    CP_sca_dic: Mapping[str, Array], target_shape: Tuple[int, int]
) -> Dict[str, Array]:
    """Block-average high-resolution probability maps onto an SCF grid.

    Values outside the probability interval [0, 1] (for example the 255
    no-data value used by the workflow) are ignored. A low-resolution cell is
    NaN when none of its high-resolution pixels contains a valid probability.

    Parameters
    ----------
    CP_sca_dic
        SCA-class keys mapped to 2-D, high-resolution probability arrays.
    target_shape
        ``(rows, columns)`` of one low-resolution SCF map.
    """
    if len(target_shape) != 2 or any(size <= 0 for size in target_shape):
        raise ValueError("target_shape must contain two positive dimensions")
    if not CP_sca_dic:
        raise ValueError("CP_sca_dic cannot be empty")

    target_rows, target_cols = target_shape
    aggregated = {}

    for key, probability_map in CP_sca_dic.items():
        probability = np.asarray(probability_map, dtype=float)
        if probability.ndim != 2:
            raise ValueError(f"CP_sca_dic[{key!r}] must be a 2-D array")

        rows, cols = probability.shape
        if rows % target_rows or cols % target_cols:
            raise ValueError(
                f"Probability map {key!r} with shape {probability.shape} cannot "
                f"be block-aggregated exactly to {target_shape}"
            )

        row_factor = rows // target_rows
        col_factor = cols // target_cols
        blocks = probability.reshape(
            target_rows, row_factor, target_cols, col_factor
        )
        valid = np.isfinite(blocks) & (blocks >= 0.0) & (blocks <= 1.0)
        totals = np.where(np.ceil(valid), blocks, 0.0).sum(axis=(1, 3))
        counts = valid.sum(axis=(1, 3))
        low_resolution = np.full(target_shape, np.nan, dtype=float)
        np.divide(totals, counts, out=low_resolution, where=counts > 0)
        aggregated[key] = low_resolution

    return aggregated


def calculate_sca_bounds(
    scf_map: Array,
    cloud_code: Union[int, float] = 205,
    valid_mask: Optional[Array] = None,
) -> Tuple[float, float]:
    """Return minimum and maximum basin SCA percentages for one SCF map.

    SCF values from 0 to 100 are clear observations. For the minimum SCA,
    cloudy cells are treated as 0% snow; for the maximum they are treated as
    100% snow. Other values and NaNs are no-data and do not enter the basin
    denominator. The calculation assumes equal-area low-resolution cells.
    """
    scf = np.asarray(scf_map, dtype=float)
    if scf.ndim != 2:
        raise ValueError("scf_map must be a 2-D array")

    included = np.ones(scf.shape, dtype=bool)
    if valid_mask is not None:
        included = np.asarray(valid_mask, dtype=bool)
        if included.shape != scf.shape:
            raise ValueError("valid_mask must have the same shape as scf_map")

    clear = included & np.isfinite(scf) & (scf >= 0.0) & (scf <= 100.0)
    cloudy = included & np.isfinite(scf) & (scf == cloud_code)
    cell_count = int(clear.sum() + cloudy.sum())
    if cell_count == 0:
        return np.nan, np.nan

    clear_snow_sum = float(scf[clear].sum())
    sca_min = clear_snow_sum / cell_count
    sca_max = (clear_snow_sum + 100.0 * cloudy.sum()) / cell_count
    return sca_min, sca_max


def _class_for_value(value: float, ranges: RangeDictionary) -> Optional[str]:
    ordered = sorted(ranges.items(), key=lambda item: (item[1][0], item[1][1]))
    for index, (key, (lower, upper)) in enumerate(ordered):
        lower_match = value >= lower if index == 0 else value > lower
        if lower_match and value <= upper:
            return key
    return None


def compare_scf_to_sca_probabilities(
    stack_SCF: Array,
    CP_sca_dic: Mapping[str, Array],
    sca_range_dic: RangeDictionary,
    *,
    cloud_code: Union[int, float] = 205,
    valid_mask: Optional[Array] = None,
) -> Array:
    """Constrain each observed SCF map using its lower/upper SCA classes.

    For each date, the function calculates the minimum and maximum basin SCA.
    It then selects and aggregates the probability maps belonging to both SCA
    classes. Clear observed SCF pixels are corrected as follows:

    * observed SCF < lower-class estimate -> use the lower-class estimate;
    * observed SCF > upper-class estimate -> use the upper-class estimate.

    Cloud and no-data cells are retained unchanged. If an empirical lower-class
    estimate is greater than the upper-class estimate at a pixel, neither rule
    is applied there because the two constraints conflict.

    Parameters
    ----------
    stack_SCF
        Three-dimensional SCF stack in the workflow's current
        ``(rows, columns, time)`` layout.
    CP_sca_dic
        High-resolution snow probability map for each SCA class (0--1).
    sca_range_dic
        Class keys mapped to inclusive SCA ranges in percent. Its keys must
        match those in ``CP_sca_dic``.
    valid_mask
        Optional 2-D boolean basin mask; True cells are included.

    Returns
    -------
    np.ndarray
        Corrected SCF stack with the same ``(rows, columns, time)`` shape as
        ``stack_SCF``. The returned dtype is float because aggregated
        probabilities generally produce non-integer SCF values.
    """
    stack = np.asarray(stack_SCF, dtype=float)
    if stack.ndim != 3:
        raise ValueError("stack_SCF must be a 3-D array")
    if not CP_sca_dic:
        raise ValueError("CP_sca_dic cannot be empty")
    if set(CP_sca_dic) != set(sca_range_dic):
        missing_ranges = sorted(set(CP_sca_dic) - set(sca_range_dic))
        missing_maps = sorted(set(sca_range_dic) - set(CP_sca_dic))
        raise ValueError(
            "CP_sca_dic and sca_range_dic keys must match; "
            f"missing ranges={missing_ranges}, missing maps={missing_maps}"
        )
    spatial_shape = stack.shape[:2]
    if valid_mask is not None and np.asarray(valid_mask).shape != spatial_shape:
        raise ValueError(f"valid_mask must have shape {spatial_shape}")

    probability_lr = aggregate_probability_maps(CP_sca_dic, spatial_shape)
    corrected_scf = stack.copy()

    included = (
        np.ones(spatial_shape, dtype=bool)
        if valid_mask is None
        else np.asarray(valid_mask, dtype=bool)
    )

    for index in range(stack.shape[2]):
        observed = stack[:, :, index]
        lower, upper = calculate_sca_bounds(observed, cloud_code, included)
        lower_key = None if np.isnan(lower) else _class_for_value(lower, sca_range_dic)
        upper_key = None if np.isnan(upper) else _class_for_value(upper, sca_range_dic)

        clear = included & np.isfinite(observed) & (observed >= 0) & (observed <= 100)
        lower_expected = (
            probability_lr[lower_key] * 100.0 if lower_key is not None else None
        )
        upper_expected = (
            probability_lr[upper_key] * 100.0 if upper_key is not None else None
        )

        lower_comparable = (
            clear & np.isfinite(lower_expected)
            if lower_expected is not None
            else np.zeros(spatial_shape, dtype=bool)
        )
        upper_comparable = (
            clear & np.isfinite(upper_expected)
            if upper_expected is not None
            else np.zeros(spatial_shape, dtype=bool)
        )

        conflict = np.zeros(spatial_shape, dtype=bool)
        if lower_expected is not None and upper_expected is not None:
            conflict = (
                lower_comparable
                & upper_comparable
                & (lower_expected > upper_expected)
            )

        if lower_expected is not None:
            correct_lower = (
                lower_comparable & ~conflict & (observed < lower_expected)
            )
            corrected_scf[:, :, index][correct_lower] = lower_expected[correct_lower]

        if upper_expected is not None:
            correct_upper = (
                upper_comparable & ~conflict & (observed > upper_expected)
            )
            corrected_scf[:, :, index][correct_upper] = upper_expected[correct_upper]

    return corrected_scf


def compare_hr_to_sca_probabilities(
    stack_HR: Array,
    CP_sca_dic: Mapping[str, Array],
    sca_range_dic: RangeDictionary,
    *,
    valid_mask: Optional[Array] = None,
) -> Array:
    """Apply definitive SCA-class probabilities to a final HR stack.

    For every date, the basin SCA is calculated as the mean of the valid
    high-resolution values (0--100). The probability map belonging to that SCA
    class is then used to correct only definitive pixels:

    * probability 0 -> set the HR pixel to 0 (no snow);
    * probability 1 -> set the HR pixel to 100 (snow).

    Probabilities between 0 and 1, invalid probability values (including the
    workflow's 255 no-data value), and dates whose SCA does not belong to a
    configured class are left unchanged. When supplied, ``valid_mask`` uses
    True for basin pixels that may be corrected.

    Parameters
    ----------
    stack_HR
        Final high-resolution stack in ``(rows, columns, time)`` layout.
    CP_sca_dic
        High-resolution snow probability map (0--1) for each SCA class.
    sca_range_dic
        Class keys mapped to inclusive SCA ranges in percent. Its keys must
        match those in ``CP_sca_dic``.
    valid_mask
        Optional 2-D boolean basin mask; True cells are included.

    Returns
    -------
    np.ndarray
        Corrected HR stack with the same shape and dtype as ``stack_HR``.
    """
    stack = np.asarray(stack_HR)
    if stack.ndim != 3:
        raise ValueError("stack_HR must be a 3-D array")
    if not CP_sca_dic:
        raise ValueError("CP_sca_dic cannot be empty")
    if set(CP_sca_dic) != set(sca_range_dic):
        missing_ranges = sorted(set(CP_sca_dic) - set(sca_range_dic))
        missing_maps = sorted(set(sca_range_dic) - set(CP_sca_dic))
        raise ValueError(
            "CP_sca_dic and sca_range_dic keys must match; "
            f"missing ranges={missing_ranges}, missing maps={missing_maps}"
        )

    spatial_shape = stack.shape[:2]
    included = np.ones(spatial_shape, dtype=bool)
    if valid_mask is not None:
        included = np.asarray(valid_mask, dtype=bool)
        if included.shape != spatial_shape:
            raise ValueError(f"valid_mask must have shape {spatial_shape}")

    probability_maps = {}
    for key, probability_map in CP_sca_dic.items():
        probability = np.asarray(probability_map, dtype=float)
        if probability.shape != spatial_shape:
            raise ValueError(
                f"CP_sca_dic[{key!r}] must have shape {spatial_shape}, "
                f"got {probability.shape}"
            )
        probability_maps[key] = probability

    corrected_hr = stack.copy()
    for index in range(stack.shape[2]):
        current = stack[:, :, index]
        clear = included & np.isfinite(current) & (current >= 0) & (current <= 100)
        if not np.any(clear):
            continue

        sca = float(np.mean(current[clear]))
        class_key = _class_for_value(sca, sca_range_dic)
        if class_key is None:
            continue

        probability = probability_maps[class_key]
        corrected_hr[:, :, index][included & (probability <= 0.1)] = 0
        corrected_hr[:, :, index][included & (probability >= 0.9)] = 100

    return corrected_hr
