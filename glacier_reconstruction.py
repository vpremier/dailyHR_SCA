"""Carry observed glacier classifications forward into daily HR gaps."""

import numpy as np


def propagate_glacier_values(stack_hr, dates, history, history_dates):
    """Fill gaps in place only while the latest clear HR value is 215.

    Clear observations are values 0--100 or 215. Clouds do not reset the
    latest observation, and a newer snow/no-snow observation ends the glacier
    carry-forward. History before the first target date seeds the state.
    Return a boolean mask identifying propagated pixels.
    """
    dates = np.asarray(dates, dtype="datetime64[ns]")
    history_dates = np.asarray(history_dates, dtype="datetime64[ns]")
    latest = np.full(stack_hr.shape[:2], 205, dtype=stack_hr.dtype)
    propagated = np.zeros(stack_hr.shape, dtype=bool)
    if not len(dates):
        return propagated
    for i in np.argsort(history_dates):
        if history_dates[i] >= dates.min():
            break
        observed = history[:, :, i]
        clear = ((observed >= 0) & (observed <= 100)) | (observed == 215)
        latest[clear] = observed[clear]
    for i in np.argsort(dates):
        observed = stack_hr[:, :, i]
        clear = ((observed >= 0) & (observed <= 100)) | (observed == 215)
        latest[clear] = observed[clear]
        fill = (observed == 205) & (latest == 215)
        observed[fill] = 215
        propagated[:, :, i] = fill
    return propagated
