import numpy as np
import pandas as pd

from event_driven_sca.algorithm import (
    apply_snowfall_event,
    detect_snowfall_events,
    interpolate_melt,
    retime_binary_snow_accumulation,
    snowfall_line_elevation,
)
from event_driven_sca.run import reconstruct, write_outputs
from event_driven_sca.forcing import load_event_snowlines


def test_detect_snowfall_events():
    depth = np.array([0.0, 0.0, 0.03, 0.04, 0.08])
    temp = np.array([273.0, 273.0, 274.0, 280.0, 278.0])
    events, changes = detect_snowfall_events(depth, temp, 0.02, 2.0)
    assert events.tolist() == [False, False, True, False, False]
    assert np.isclose(changes[2], 0.03)


def test_event_forcing_without_model_is_a_noop():
    snowlines, metadata = load_event_snowlines({})
    assert snowlines == {}
    assert metadata["forcing_mode"] == "none"
    assert metadata["snowfall_events"] == 0


def test_snowline_honors_station_observation():
    line = snowfall_line_elevation(275.15, 2500, -0.005, 273.15, True)
    assert line == 2500
    unconstrained = snowfall_line_elevation(275.15, 2500, -0.005, 273.15, False)
    assert np.isclose(unconstrained, 2900)


def test_event_adds_but_does_not_remove_snow():
    state = np.array([[100.0, 0.0], [0.0, 0.0]])
    dem = np.array([[2000.0, 2400.0], [2600.0, 2800.0]])
    mask = np.ones((2, 2), dtype=bool)
    result = apply_snowfall_event(state, dem, mask, 2500)
    assert result.tolist() == [[100.0, 0.0], [100.0, 100.0]]


def test_melt_interpolation():
    first = np.array([[100.0, 100.0]])
    second = np.array([[0.0, 100.0]])
    result = interpolate_melt(first, second, 0.5, np.ones_like(first, dtype=bool))
    assert result.tolist() == [[50.0, 100.0]]


def test_retimes_accumulation_but_preserves_later_melt():
    dates = pd.date_range("2020-01-01", periods=7)
    baseline = np.array([[[0, 0, 0, 100, 100, 0, 0]]], dtype=np.int16)
    interpolated = np.array([[[False, True, True, True, True, False, False]]])
    adjusted, changed, diagnostics = retime_binary_snow_accumulation(
        baseline,
        interpolated,
        dates,
        {dates[2]: 2000.0},
        np.array([[2500.0]]),
        np.array([[True]]),
        pixel_ratio=1,
    )
    assert adjusted[0, 0].tolist() == [0, 0, 100, 100, 100, 0, 0]
    assert changed[0, 0].tolist() == [False, False, True, False, False, False, False]
    assert diagnostics["retimed_transitions"] == 1


def test_snowline_controls_each_fine_pixel_without_changing_endpoint_pattern():
    dates = pd.date_range("2020-01-01", periods=4)
    baseline = np.zeros((2, 2, 4), dtype=np.int16)
    baseline[:, :, 3] = np.array([[100, 100], [0, 100]])
    interpolated = np.array([[[False, True, True, False]]])
    dem = np.array([[2200.0, 2600.0], [2200.0, 2600.0]])
    adjusted, _, _ = retime_binary_snow_accumulation(
        baseline,
        interpolated,
        dates,
        {dates[1]: 2500.0, dates[2]: 2100.0},
        dem,
        np.ones_like(dem, dtype=bool),
        pixel_ratio=2,
    )
    assert adjusted[:, :, 1].tolist() == [[0, 100], [0, 100]]
    assert adjusted[:, :, 2].tolist() == [[100, 100], [0, 100]]
    assert adjusted[:, :, 3].tolist() == baseline[:, :, 3].tolist()


def test_high_resolution_observation_is_a_hard_anchor():
    dates = pd.date_range("2020-01-01", periods=5)
    baseline = np.array([[[0, 0, 0, 0, 100]]], dtype=np.int16)
    interpolated = np.array([[[False, True, True, True, False]]])
    observed = np.zeros_like(baseline, dtype=bool)
    observed[0, 0, 2] = True
    adjusted, _, _ = retime_binary_snow_accumulation(
        baseline,
        interpolated,
        dates,
        {dates[1]: 1000.0, dates[3]: 1000.0},
        np.array([[2000.0]]),
        np.array([[True]]),
        pixel_ratio=1,
        observed_hr_mask=observed,
    )
    # The observed bare pixel on day 3 splits the interval; snowfall before
    # that anchor cannot make it snowy, while the later event can.
    assert adjusted[0, 0].tolist() == [0, 0, 0, 100, 100]


def test_incompatible_snowline_and_noninterpolated_dates_are_unchanged():
    dates = pd.date_range("2020-01-01", periods=4)
    baseline = np.array([[[0, 0, 100, 100]]], dtype=np.int16)
    interpolated = np.zeros((1, 1, 4), dtype=bool)
    adjusted, changed, diagnostics = retime_binary_snow_accumulation(
        baseline,
        interpolated,
        dates,
        {dates[1]: 3000.0},
        np.array([[2000.0]]),
        np.array([[True]]),
        pixel_ratio=1,
    )
    assert adjusted.tolist() == baseline.tolist()
    assert not changed.any()
    assert diagnostics["retimed_transitions"] == 0


def test_standalone_reconstruction_falls_back_to_sentinel_only(
    monkeypatch, tmp_path
):
    dates = [pd.Timestamp("2021-01-01"), pd.Timestamp("2021-01-03")]
    sentinel_index = {day: (f"scene-{day.date()}",) for day in dates}
    observations = [
        np.zeros((2, 2), dtype=np.float32),
        np.full((2, 2), 100.0, dtype=np.float32),
    ]

    monkeypatch.setattr(
        "event_driven_sca.run.index_sentinel2", lambda _directory: sentinel_index
    )
    monkeypatch.setattr(
        "event_driven_sca.run.raster_grid",
        lambda _path: ((2, 2), (0, 1, 0, 2, 0, -1), "EPSG:25832"),
    )
    monkeypatch.setattr(
        "event_driven_sca.run.warp_raster_to_grid",
        lambda path, *_args: (
            np.full((2, 2), 2000.0, dtype=np.float32)
            if str(path).endswith("dem.tif")
            else np.zeros((2, 2), dtype=np.float32)
        ),
    )
    monkeypatch.setattr(
        "event_driven_sca.run.prepare_observations",
        lambda *_args: (dates, observations),
    )

    result, diagnostics, intervals, metadata = reconstruct(
        {
            "sentinel2_directory": "sentinel",
            "dem_path": "dem.tif",
            "water_mask_path": "water.tif",
            "glacier_mask_path": "glacier.tif",
            "snow_fraction_threshold": 15,
            "max_cloud_fraction": 0.2,
            "sca_decrease_tolerance_percent": 1.0,
        }
    )

    assert metadata["forcing_mode"] == "sentinel_only"
    assert metadata["snowfall_events"] == 0
    assert metadata["station_elevation_m"] is None
    assert result.attrs["forcing_mode"] == "sentinel_only"
    assert diagnostics.source.tolist() == ["sentinel", "held_constant", "sentinel"]
    assert intervals.iloc[0].snowfall_events == 0

    output_path = tmp_path / "sentinel_only.nc"
    write_outputs(result, diagnostics, intervals, metadata, output_path)
    assert output_path.exists()
    assert output_path.with_name("sentinel_only_summary.png").exists()
