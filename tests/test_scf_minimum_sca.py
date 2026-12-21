import unittest

import numpy as np

from historical_scf_bounds import aggregate_hr_stack_to_scf
from scf_interpolation import interpolate_lr_scf, reconstruct_from_lr_scf
from utils import hr_scf_invalid_cutoff, scf


class MinimumSCATests(unittest.TestCase):
    def test_default_invalid_percentage_is_inclusive_for_both_grid_sizes(self):
        for ratio, allowed in ((10, 20), (20, 80)):
            with self.subTest(ratio=ratio):
                cutoff = hr_scf_invalid_cutoff({"pixel_ratio": ratio})
                hr = np.full((ratio, ratio, 2), 100, dtype=np.int16)
                hr.reshape(-1, 2)[:allowed, :] = 205
                hr.reshape(-1, 2)[allowed, 1] = 205
                np.testing.assert_array_equal(
                    aggregate_hr_stack_to_scf(hr, pixel_ratio=ratio, nv_thres=cutoff),
                    [[[100, 205]]],
                )
                self.assertEqual(scf(hr[:, :, 0], pixel_ratio=ratio, nv_thres=cutoff).item(), 100)
                self.assertEqual(scf(hr[:, :, 1], pixel_ratio=ratio, nv_thres=cutoff).item(), 255)

    def test_configured_invalid_percentage_has_precedence_and_legacy_counts_work(self):
        config = {"pixel_ratio": (10, 20), "nv_thres": 40}
        self.assertEqual(hr_scf_invalid_cutoff(config), 40)
        config["max_invalid_hr_percent"] = 12.5
        self.assertEqual(hr_scf_invalid_cutoff(config), 26)
        config["max_invalid_hr_percent"] = 100
        cutoff = hr_scf_invalid_cutoff(config)
        self.assertEqual(scf(np.full((10, 20), 205), pixel_ratio=(10, 20),
                             nv_thres=cutoff).item(), 255)
        config["max_invalid_hr_percent"] = 101
        with self.assertRaisesRegex(ValueError, "max_invalid_hr_percent"):
            hr_scf_invalid_cutoff(config)

    def reconstruct(self, source, dates, **kwargs):
        source = np.asarray(source, dtype=np.float32)[None, :, :]
        history = np.full((*source.shape[:2], 1), 50, dtype=np.float32)
        return reconstruct_from_lr_scf(
            source, dates, history, ['2019-01-01'], **kwargs,
        )

    def test_cloudy_observation_raises_target_and_reconstructed_mean(self):
        for spatial_weight in (0, 0.5):
            with self.subTest(spatial_weight=spatial_weight):
                output, _, diagnostics = self.reconstruct(
                    [[10, 100, 10], [10, 205, 10]],
                    ['2020-01-01', '2020-01-02', '2020-01-03'],
                    spatial_weight=spatial_weight,
                    preserve_mask=np.array([[[False, True, False], [False, False, False]]]),
                )
                np.testing.assert_array_equal(diagnostics['anchor_mask'], [True, False, True])
                np.testing.assert_allclose(diagnostics['anchor_target_sca'], [10, 10, 10])
                np.testing.assert_allclose(diagnostics['observed_min_sca'], [10, 50, 10])
                np.testing.assert_allclose(diagnostics['target_sca'], [10, 50, 10])
                np.testing.assert_allclose(output.mean(axis=(0, 1)), [10, 50, 10], atol=1e-4)
                self.assertEqual(output[0, 0, 1], 100)

    def test_minimum_interpolation_uses_elapsed_days(self):
        output, _, diagnostics = self.reconstruct(
            [[10, 100, 205, 0, 10], [10, 205, 205, 205, 10]],
            ['2020-01-01', '2020-01-02', '2020-01-03', '2020-01-06', '2020-01-07'],
        )
        self.assertTrue(np.isnan(diagnostics['observed_min_sca'][2]))
        np.testing.assert_allclose(diagnostics['minimum_sca'], [10, 50, 37.5, 0, 10])
        np.testing.assert_allclose(diagnostics['target_sca'], [10, 50, 37.5, 10, 10])
        np.testing.assert_allclose(output.mean(axis=(0, 1)), diagnostics['target_sca'], atol=1e-4)

    def test_minimum_uses_basin_weights_and_excludes_masked_cells(self):
        _, _, diagnostics = self.reconstruct(
            [[10, 100, 10], [10, 205, 10], [100, 100, 100]],
            ['2020-01-01', '2020-01-02', '2020-01-03'],
            cell_weights=np.array([[3, 1, 100]]),
            mask_lr=np.array([[False, False, True]]),
        )
        np.testing.assert_allclose(diagnostics['observed_min_sca'], [10, 75, 10])
        self.assertEqual(diagnostics['target_sca'][1], 75)

    def test_short_gap_fills_do_not_supply_minimum_observations(self):
        source = np.array([[[0, 205, 0], [100, 205, 100]]], dtype=np.float32)
        _, diagnostics = interpolate_lr_scf(
            source, ['2020-01-01', '2020-01-02', '2020-01-03'],
            np.array([[[0], [100]]], dtype=np.float32), ['2019-01-01'],
        )
        self.assertTrue(diagnostics['pixelwise_mask'][:, :, 1].all())
        self.assertTrue(np.isnan(diagnostics['observed_min_sca'][1]))
        np.testing.assert_allclose(diagnostics['minimum_sca'], [50, 50, 50])

    def test_hr_correction_contributes_to_minimum(self):
        source = np.full((1, 2, 3), 10, dtype=np.float32)
        source[:, :, 1] = 205
        hr = np.full_like(source, 205)
        hr[0, 0, 1] = 100
        _, diagnostics = interpolate_lr_scf(
            source, ['2020-01-01', '2020-01-02', '2020-01-03'],
            np.full((1, 2, 1), 50, dtype=np.float32), ['2019-01-01'],
            stack_hr=hr, pixel_ratio=1, nv_thres=1, max_window_days=0,
        )
        self.assertEqual(diagnostics['observed_min_sca'][1], 50)
        self.assertEqual(diagnostics['target_sca'][1], 50)

    def test_partial_hr_bounds_redistribute_snow_without_changing_feasible_target(self):
        source = np.full((1, 4, 1), 40, dtype=np.float32)
        history = np.array([[[0], [100], [60], [100]]], dtype=np.float32)
        hr = np.array([[
            100, 100, 205, 205, 0, 0, 205, 205,
            205, 205, 205, 205, 100, 100, 100, 100,
        ]], dtype=np.int16)[..., None]
        output, diagnostics = interpolate_lr_scf(
            source, ['2020-01-01'], history, ['2019-01-01'],
            stack_hr=hr, pixel_ratio=(1, 4), nv_thres=2, template_spatial_weight=0,
        )
        np.testing.assert_allclose(output[0, :, 0], [50, 50, 20, 100], atol=1e-4)
        np.testing.assert_array_equal(diagnostics['hr_available_mask'][0, :, 0],
                                      [False, False, False, True])
        np.testing.assert_allclose(diagnostics['achieved_sca'], diagnostics['target_sca'])

    def test_partial_hr_bounds_limit_infeasible_target_and_exclude_masked_pixels(self):
        hr = np.array([[[100], [0], [205], [100]]], dtype=np.int16)
        mask_hr = np.array([[False, False, False, True]])
        for requested, expected in ((0, 100 / 3), (100, 200 / 3)):
            with self.subTest(requested=requested):
                source = np.full((1, 1, 1), requested, dtype=np.float32)
                output, diagnostics = interpolate_lr_scf(
                    source, ['2020-01-01'], source, ['2019-01-01'],
                    stack_hr=hr, pixel_ratio=(1, 4), nv_thres=2, mask_hr=mask_hr,
                )
                np.testing.assert_allclose(output.item(), expected)
                np.testing.assert_allclose(diagnostics['target_sca'], [requested])
                np.testing.assert_allclose(diagnostics['achieved_sca'], [expected])

    def test_minimum_supplies_target_without_anchors_without_extrapolation(self):
        output, _, diagnostics = self.reconstruct(
            [[205, 100, 205], [205, 205, 205]],
            ['2020-01-01', '2020-01-02', '2020-01-03'],
        )
        np.testing.assert_allclose(diagnostics['minimum_sca'], [np.nan, 50, np.nan])
        np.testing.assert_allclose(diagnostics['target_sca'], [np.nan, 50, np.nan])
        self.assertTrue(np.isnan(output[:, :, [0, 2]]).all())
        self.assertAlmostEqual(float(output[:, :, 1].mean()), 50, places=4)

    def test_minimum_fills_both_ends_of_anchor_period(self):
        output, _, diagnostics = self.reconstruct(
            [[100, 205, 10, 20, 205, 80], [205, 205, 10, 20, 205, 205]],
            np.arange('2020-01-01', '2020-01-07', dtype='datetime64[D]'),
        )
        np.testing.assert_array_equal(
            diagnostics['anchor_mask'], [False, False, True, True, False, False],
        )
        np.testing.assert_allclose(
            diagnostics['anchor_target_sca'], [np.nan, np.nan, 10, 20, np.nan, np.nan],
        )
        np.testing.assert_allclose(diagnostics['target_sca'], [50, 30, 10, 20, 30, 40])
        np.testing.assert_allclose(output.mean(axis=(0, 1)), diagnostics['target_sca'], atol=1e-4)

    def test_minimum_interpolates_cloudy_dates_when_no_anchors_exist(self):
        output, _, diagnostics = self.reconstruct(
            [[100, 205, 60], [205, 205, 205]],
            ['2020-01-01', '2020-01-02', '2020-01-03'],
        )
        self.assertFalse(diagnostics['anchor_mask'].any())
        np.testing.assert_allclose(diagnostics['target_sca'], [50, 40, 30])
        np.testing.assert_allclose(output.mean(axis=(0, 1)), [50, 40, 30], atol=1e-4)

    def test_all_missing_has_no_minimum(self):
        _, _, diagnostics = self.reconstruct(
            [[205, 205], [205, 205]], ['2020-01-01', '2020-01-02'],
        )
        self.assertTrue(np.isnan(diagnostics['observed_min_sca']).all())
        self.assertTrue(np.isnan(diagnostics['minimum_sca']).all())


if __name__ == '__main__':
    unittest.main()
