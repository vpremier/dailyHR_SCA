import numpy as np

from historical_scf_bounds import (
    aggregate_hr_stack_to_scf,
    constrain_scf_with_historical_bounds,
)


def test_aggregate_hr_stack_to_scf_preserves_time_and_nodata_rules():
    stack_hr = np.array(
        [
            [[100, 0], [100, 0], [0, 100], [0, 100]],
            [[100, 0], [100, 0], [0, 100], [205, 100]],
            [[0, 100], [0, 100], [100, 0], [100, 0]],
            [[0, 100], [0, 100], [100, 0], [100, 0]],
        ]
    )

    result = aggregate_hr_stack_to_scf(
        stack_hr, pixel_ratio=2, nv_thres=1
    )

    assert result.shape == (2, 2, 2)
    assert np.array_equal(result[:, :, 0], [[100, 205], [0, 100]])
    assert np.array_equal(result[:, :, 1], [[0, 100], [100, 0]])


def test_historical_bounds_clip_only_valid_target_cells():
    historical = np.array(
        [
            [[20, 30, 25], [60, 70, 65]],
        ],
        dtype=float,
    )
    target = np.array([[[10], [80]]], dtype=float)

    corrected, lower, upper, occurrence = \
        constrain_scf_with_historical_bounds(
            target,
            historical,
            sca_thres=100,
            sim_thres=100,
            occur_thres=0,
            cloud_thres=1,
        )

    assert np.array_equal(lower[:, :, 0], [[20, 60]])
    assert np.array_equal(upper[:, :, 0], [[30, 70]])
    assert np.array_equal(occurrence[:, :, 0], [[3, 3]])
    assert np.array_equal(corrected[:, :, 0], [[20, 70]])


def test_historical_bounds_ignore_clouds_and_exclude_same_date():
    historical = np.array(
        [
            [[10, 40, 30], [205, 80, 205]],
        ],
        dtype=float,
    )
    target = np.array([[[20], [205]]], dtype=float)
    target_dates = np.array(['2020-01-02'], dtype='datetime64[D]')
    historical_dates = np.array(
        ['2020-01-01', '2020-01-02', '2020-01-03'], dtype='datetime64[D]'
    )

    corrected, lower, upper, occurrence = \
        constrain_scf_with_historical_bounds(
            target,
            historical,
            target_dates=target_dates,
            historical_dates=historical_dates,
            sca_thres=100,
            sim_thres=100,
            occur_thres=0,
            cloud_thres=1,
        )

    assert lower[0, 0, 0] == 10
    assert upper[0, 0, 0] == 30
    assert occurrence[0, 0, 0] == 2
    assert corrected[0, 1, 0] == 205
    assert np.isnan(lower[0, 1, 0])


def test_explicit_cloud_mask_is_used_for_interpolated_values():
    historical = np.array(
        [
            [[20, 21], [60, 70]],
        ],
        dtype=float,
    )
    interpolated = np.array([[[20], [0]]], dtype=float)
    original_cloud_mask = np.array([[[False], [True]]])

    corrected, lower, upper, _ = constrain_scf_with_historical_bounds(
        interpolated,
        historical,
        cloud_mask=original_cloud_mask,
        sca_thres=5,
        sim_thres=5,
        occur_thres=0,
        cloud_thres=0.1,
    )

    assert lower[0, 1, 0] == 60
    assert upper[0, 1, 0] == 70
    assert corrected[0, 1, 0] == 60


def test_low_memory_mode_updates_in_place_and_counts_changes():
    historical = np.array(
        [
            [[20, 30, 25], [60, 70, 65]],
        ],
        dtype=np.float32,
    )
    target = np.array([[[10], [80]]], dtype=np.float32)

    corrected, changed_count = constrain_scf_with_historical_bounds(
        target,
        historical,
        sca_thres=100,
        sim_thres=100,
        occur_thres=0,
        cloud_thres=1,
        history_chunk_size=1,
        inplace=True,
        return_diagnostics=False,
        return_change_count=True,
    )

    assert corrected is target
    assert changed_count == 2
    assert np.array_equal(target[:, :, 0], [[20, 70]])


def test_chunk_size_does_not_change_historical_bounds():
    historical = np.array(
        [
            [[10, 40, 30, 35], [205, 80, 60, 70]],
            [[5, 15, 25, 35], [100, 90, 80, 70]],
        ],
        dtype=np.float32,
    )
    target = np.array(
        [
            [[20], [75]],
            [[20], [85]],
        ],
        dtype=np.float32,
    )

    unchunked = constrain_scf_with_historical_bounds(
        target,
        historical,
        sca_thres=100,
        sim_thres=100,
        occur_thres=0,
        cloud_thres=1,
        history_chunk_size=historical.shape[2],
    )
    chunked = constrain_scf_with_historical_bounds(
        target,
        historical,
        sca_thres=100,
        sim_thres=100,
        occur_thres=0,
        cloud_thres=1,
        history_chunk_size=1,
    )

    for unchunked_array, chunked_array in zip(unchunked, chunked):
        assert np.allclose(
            unchunked_array,
            chunked_array,
            equal_nan=True,
        )
