"""Count-constrained reallocation using a conditional historical shape prior."""

from __future__ import annotations

import numpy as np


def coarse_snow_counts(
    snow: np.ndarray, ratio: tuple[int, int]
) -> np.ndarray:
    """Count binary snow pixels in each coarse block."""
    rows = snow.shape[0] // ratio[0]
    cols = snow.shape[1] // ratio[1]
    output = np.zeros((rows, cols), dtype=np.int16)
    for row in range(rows):
        for col in range(cols):
            block = snow[
                row * ratio[0] : (row + 1) * ratio[0],
                col * ratio[1] : (col + 1) * ratio[1],
            ]
            output[row, col] = np.count_nonzero(block == 100)
    return output


def reliable_probability(
    probability: np.ndarray,
    support: np.ndarray,
    support_scale: float,
) -> np.ndarray:
    """Shrink poorly supported historical probabilities toward uncertainty."""
    if support_scale <= 0:
        return np.clip(probability, 0, 1)
    reliability = support / (support + support_scale)
    return np.clip(0.5 + reliability * (probability - 0.5), 0, 1)


def suitability_score(
    snow: np.ndarray,
    probability: np.ndarray,
    support: np.ndarray,
    historical_weight: float = 1.0,
    inertia_log_odds: float = 1.0,
    support_scale: float = 8.0,
) -> np.ndarray:
    """Combine historical evidence with a preference to retain the baseline."""
    trusted = reliable_probability(probability, support, support_scale)
    clipped = np.clip(trusted, 1e-4, 1 - 1e-4)
    historical_logit = np.log(clipped / (1 - clipped))
    inertia = np.where(snow == 100, inertia_log_odds, -inertia_log_odds)
    return historical_weight * historical_logit + inertia


def reallocate_hidden_pixels(
    snow: np.ndarray,
    observed_pattern: np.ndarray,
    probability: np.ndarray,
    support: np.ndarray,
    ratio: tuple[int, int],
    historical_weight: float = 1.0,
    inertia_log_odds: float = 0.25,
    support_scale: float = 8.0,
    min_swap_score_gain: float = 0.2,
    max_changed_fraction_per_cell: float = 0.2,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, dict]:
    """Rearrange obscured binary pixels while retaining coarse snow counts.

    Same-day HR observations are immutable. If they conflict with the baseline
    coarse count, they take precedence and the affected coarse cell is flagged.
    """
    if not (
        snow.shape == observed_pattern.shape == probability.shape == support.shape
    ):
        raise ValueError("All high-resolution arrays must have the same shape")
    if snow.shape[0] % ratio[0] or snow.shape[1] % ratio[1]:
        raise ValueError("High-resolution shape must be divisible by ratio")

    result = snow.copy()
    changed = np.zeros(snow.shape, dtype=bool)
    conflicts = np.zeros(
        (snow.shape[0] // ratio[0], snow.shape[1] // ratio[1]),
        dtype=bool,
    )
    score = suitability_score(
        snow,
        probability,
        support,
        historical_weight=historical_weight,
        inertia_log_odds=inertia_log_odds,
        support_scale=support_scale,
    )
    swaps = 0

    for row in range(conflicts.shape[0]):
        r = slice(row * ratio[0], (row + 1) * ratio[0])
        for col in range(conflicts.shape[1]):
            c = slice(col * ratio[1], (col + 1) * ratio[1])
            original = snow[r, c]
            output = result[r, c]
            block_observation = observed_pattern[r, c]
            block_probability = score[r, c]
            valid = np.isin(original, (0, 100))
            fixed = valid & (block_observation != 255)
            mutable = valid & ~fixed
            if not valid.any() or not mutable.any():
                continue

            target_count = int(np.count_nonzero(original[valid] == 100))
            output[fixed] = np.where(
                block_observation[fixed] == 1, 100, 0
            )
            fixed_snow = int(np.count_nonzero(output[fixed] == 100))
            desired_mutable = target_count - fixed_snow
            if desired_mutable < 0 or desired_mutable > int(mutable.sum()):
                conflicts[row, col] = True
                desired_mutable = int(
                    np.clip(desired_mutable, 0, mutable.sum())
                )

            # First restore the required count after applying immutable anchors.
            mutable_snow = mutable & (output == 100)
            difference = desired_mutable - int(mutable_snow.sum())
            if difference > 0:
                candidates = np.flatnonzero(mutable & (output == 0))
                chosen = candidates[
                    np.argsort(block_probability.ravel()[candidates])[
                        -difference:
                    ]
                ]
                chosen_rows, chosen_cols = np.unravel_index(
                    chosen, output.shape
                )
                output[chosen_rows, chosen_cols] = 100
            elif difference < 0:
                candidates = np.flatnonzero(mutable & (output == 100))
                chosen = candidates[
                    np.argsort(block_probability.ravel()[candidates])[
                        : -difference
                    ]
                ]
                chosen_rows, chosen_cols = np.unravel_index(
                    chosen, output.shape
                )
                output[chosen_rows, chosen_cols] = 0

            # Then accept only probability-supported snow/bare exchanges.
            max_swaps = int(
                np.floor(max_changed_fraction_per_cell * valid.sum() / 2)
            )
            for _ in range(max_swaps):
                snow_candidates = np.flatnonzero(mutable & (output == 100))
                bare_candidates = np.flatnonzero(mutable & (output == 0))
                if not snow_candidates.size or not bare_candidates.size:
                    break
                remove = snow_candidates[
                    np.argmin(block_probability.ravel()[snow_candidates])
                ]
                add = bare_candidates[
                    np.argmax(block_probability.ravel()[bare_candidates])
                ]
                gain = (
                    block_probability.ravel()[add]
                    - block_probability.ravel()[remove]
                )
                if gain < min_swap_score_gain:
                    break
                remove_row, remove_col = np.unravel_index(
                    remove, output.shape
                )
                add_row, add_col = np.unravel_index(add, output.shape)
                output[remove_row, remove_col] = 0
                output[add_row, add_col] = 100
                swaps += 1

            changed[r, c] = output != original

    return result, changed, conflicts, {
        "swaps_accepted": swaps,
        "pixels_changed": int(changed.sum()),
        "constraint_conflicts": int(conflicts.sum()),
    }
