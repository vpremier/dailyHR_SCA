import numpy as np
import pandas as pd

from gam import get_temporal_label_values


def test_temporal_labels_skip_invalid_values_and_target_date():
    stack = np.array(
        [
            [
                [0, 205, 100, 205, 0],
                [205, 100, 205, 0, 205],
            ],
            [
                [255, 205, 0, 100, 205],
                [100, 205, 205, 205, 0],
            ],
        ]
    )
    dates = pd.date_range('2020-01-01', periods=5)
    rows = np.array([0, 0, 1, 1])
    columns = np.array([0, 1, 0, 1])

    before = get_temporal_label_values(
        stack, dates, dates[2], rows, columns, 'before'
    )
    after = get_temporal_label_values(
        stack, dates, dates[2], rows, columns, 'after'
    )

    np.testing.assert_equal(before, [0, 100, np.nan, 100])
    np.testing.assert_equal(after, [0, 0, 100, 0])


def test_temporal_labels_require_strictly_earlier_or_later_dates():
    stack = np.array([[[100]]])
    dates = pd.DatetimeIndex(['2020-01-01'])

    before = get_temporal_label_values(
        stack, dates, dates[0], [0], [0], 'before'
    )
    after = get_temporal_label_values(
        stack, dates, dates[0], [0], [0], 'after'
    )

    assert np.isnan(before[0])
    assert np.isnan(after[0])


def test_temporal_labels_use_date_order_not_stack_order():
    stack = np.array([[[0, 100, 205]]])
    dates = pd.DatetimeIndex([
        '2020-01-03', '2020-01-01', '2020-01-02'
    ])

    before = get_temporal_label_values(
        stack, dates, '2020-01-02 12:00', [0], [0], 'before'
    )
    after = get_temporal_label_values(
        stack, dates, '2020-01-02 12:00', [0], [0], 'after'
    )

    assert before[0] == 100
    assert after[0] == 0
