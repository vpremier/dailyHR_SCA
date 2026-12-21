import unittest

import numpy as np

from scf_interpolation import interpolate_lr_scf, reconstruct_from_lr_scf


class ReferenceSelectionTests(unittest.TestCase):
    def reconstruct(self, target, references, **kwargs):
        source = np.asarray(target, dtype=np.float32)[None, :, None]
        history = np.asarray(references, dtype=np.float32).T[None, :, :]
        return reconstruct_from_lr_scf(
            source, ['2020-01-01'], history,
            np.datetime64('2019-01-01') + np.arange(len(references)),
            **kwargs,
        )

    def test_spatial_match_can_outweigh_smaller_basin_error(self):
        references = [[100, 0], [0, 80]]
        _, _, diagnostics = self.reconstruct([0, 100], references, top_k=1)
        self.assertEqual(diagnostics['analogue_indices'][0], 1)
        self.assertAlmostEqual(diagnostics['analogue_sca_errors'][0], 10)
        self.assertAlmostEqual(diagnostics['analogue_spatial_errors'][0], 10)
        self.assertAlmostEqual(diagnostics['analogue_scores'][0], 10)
        _, _, basin_only = self.reconstruct(
            [0, 100], references, top_k=1, spatial_weight=0,
        )
        self.assertEqual(basin_only['analogue_indices'][0], 0)

    def test_selects_ten_best_and_calibrates_mean(self):
        references = [[100, 0]] * 2 + [[0, 80]] * 10
        output, _, diagnostics = self.reconstruct([0, 100], references)
        np.testing.assert_array_equal(
            diagnostics['analogue_members'][0], np.arange(2, 12),
        )
        self.assertEqual(diagnostics['analogue_selected_counts'][0], 10)
        self.assertAlmostEqual(float(output.mean()), 50, places=4)

    def test_area_weights_and_mask_control_spatial_error(self):
        _, _, diagnostics = self.reconstruct(
            [0, 100, 100], [[100, 0, 0]],
            cell_weights=np.array([[1, 3, 100]]),
            mask_lr=np.array([[False, False, True]]),
        )
        self.assertAlmostEqual(diagnostics['analogue_spatial_errors'][0], 100)
        self.assertAlmostEqual(diagnostics['analogue_sca_errors'][0], 50)
        self.assertAlmostEqual(diagnostics['analogue_scores'][0], 75)

    def test_rejects_insufficient_overlap_and_tapers_spatial_weight(self):
        _, _, diagnostics = self.reconstruct(
            [0, 100, 205], [[0, 205, 50], [20, 80, 50]],
            max_anchor_cloud_fraction=0.5, max_cloud_fraction=0.5,
            top_k=1,
        )
        self.assertEqual(diagnostics['analogue_indices'][0], 1)
        self.assertEqual(diagnostics['analogue_candidate_counts'][0], 1)
        self.assertAlmostEqual(diagnostics['analogue_overlap_fractions'][0], 1)
        self.assertAlmostEqual(diagnostics['analogue_spatial_weights'][0], 1 / 3)

    def test_falls_back_when_no_candidate_has_sufficient_overlap(self):
        _, _, diagnostics = self.reconstruct(
            [0, 100, 205], [[0, 205, 50]],
            max_anchor_cloud_fraction=0.5, max_cloud_fraction=0.5,
        )
        self.assertEqual(diagnostics['analogue_indices'][0], 0)
        self.assertEqual(diagnostics['analogue_spatial_weights'][0], 0)
        self.assertAlmostEqual(
            diagnostics['analogue_scores'][0], diagnostics['analogue_sca_errors'][0],
        )

    def test_short_gap_values_are_excluded_from_spatial_comparison(self):
        source = np.array([[[0, 205, 0], [100, 205, 100]]], dtype=np.float32)
        history = np.array([[[0], [100]]], dtype=np.float32)
        _, diagnostics = interpolate_lr_scf(
            source, ['2020-01-01', '2020-01-02', '2020-01-03'],
            history, ['2019-01-01'],
        )
        self.assertTrue(diagnostics['pixelwise_mask'][:, :, 1].all())
        np.testing.assert_allclose(diagnostics['analogue_spatial_weights'], [0.5, 0, 0.5])
        self.assertTrue(np.isnan(diagnostics['analogue_spatial_errors'][1]))

    def test_preserves_hr_values_and_rejects_cloudy_references(self):
        source = np.array([[[0], [100]]], dtype=np.float32)
        output, _, diagnostics = reconstruct_from_lr_scf(
            source, ['2020-01-01'],
            np.array([[[0, 20], [205, 80]]], dtype=np.float32),
            ['2019-01-01', '2019-01-02'],
            preserve_mask=np.array([[[True], [False]]]),
        )
        self.assertEqual(diagnostics['analogue_indices'][0], 1)
        self.assertEqual(output[0, 0, 0], 0)
        self.assertAlmostEqual(float(output.mean()), 50, places=4)

    def test_hr_matching_distinguishes_scenes_with_the_same_coarse_scf(self):
        source = np.full((1, 2, 1), 50, dtype=np.float32)
        history = np.repeat(source, 3, axis=2)
        target_hr = np.array([[[0], [100], [205], [205], [205], [205], [205], [205]]])
        matching = [0, 100, 0, 100, 0, 100, 0, 100]
        disagreeing = [100, 0, 100, 0, 0, 100, 0, 100]
        history_hr = np.array([matching, disagreeing, matching]).T[None, :, :]
        for day_labels, selected, matched in (
            (target_hr, 2, True),
            (np.full_like(target_hr, 205), 1, False),
        ):
            with self.subTest(matched=matched):
                _, diagnostics = interpolate_lr_scf(
                    source, ['2020-01-01'], history, ['2020-01-01', '2019-01-01', '2019-01-02'],
                    stack_hr=day_labels, historical_stack_hr=history_hr, pixel_ratio=(1, 4),
                    nv_thres=2, template_top_k=1,
                )
                self.assertEqual(diagnostics['analogue_indices'][0], selected)
                self.assertEqual(diagnostics['analogue_hr_pattern_used'][0], matched)
                self.assertFalse(diagnostics['hr_available_mask'].any())
                if matched:
                    self.assertEqual(diagnostics['analogue_spatial_errors'][0], 0)
                    self.assertEqual(diagnostics['analogue_overlap_fractions'][0], 1)

    def test_hr_matching_skips_analogues_with_low_clear_overlap(self):
        source = np.full((1, 1, 1), 50, dtype=np.float32)
        history = np.repeat(source, 2, axis=2)
        target_hr = np.array([[[0], [100], [0], [100]]])
        history_hr = np.array([[[0, 0], [205, 0], [205, 0], [205, 100]]])
        _, _, diagnostics = reconstruct_from_lr_scf(
            source, ['2020-01-01'], history, ['2019-01-01', '2019-01-02'],
            target_stack_hr=target_hr, historical_stack_hr=history_hr,
            min_overlap_fraction=0.5, top_k=1,
        )
        self.assertEqual(diagnostics['analogue_indices'][0], 1)
        self.assertEqual(diagnostics['analogue_spatial_errors'][0], 25)

    def test_hr_agreement_mean_preserves_values_without_basin_calibration(self):
        source = np.array([[[10], [0], [42], [100], [205]]], dtype=np.float32)
        history = np.array([[
            [90, 90, 95, 45], [80, 80, 205, 80], [25, 25, 205, 205],
            [17, 17, 17, 17], [25, 25, 205, 205],
        ]], dtype=np.float32)
        target_labels = np.array([100, 0, 100, 0, 100, 205, 205, 205, 205, 205])
        target_hr = target_labels[None, :, None]
        history_hr = np.array([
            [100, 0, 100, 0, 100, 0, 0, 0, 0, 0],
            [100, 0, 100, 0, 100, 0, 0, 205, 205, 205],  # 30% missing
            [100, 0, 100, 0, 100, 0, 0, 0, 205, 205],    # 20% missing
            [100, 0, 100, 0, 0, 0, 0, 0, 0, 0],
        ]).T[None, :, :]
        output, _, diagnostics = reconstruct_from_lr_scf(
            source, ['2020-01-01'], history,
            ['2020-01-01', '2019-01-01', '2019-01-02', '2019-01-03'],
            target_stack_hr=target_hr, historical_stack_hr=history_hr,
            hr_mean_max_cloud_fraction=0.2, same_day_scf=source, top_k=2,
            hr_bounds=(np.zeros_like(source), np.array([[[65], [100], [35], [100], [100]]])),
            preserve_mask=np.array([[[False], [False], [False], [True], [False]]]),
        )
        np.testing.assert_array_equal(diagnostics['analogue_members'], [[2, 3]])
        self.assertTrue(diagnostics['analogue_hr_mean_used'][0])
        np.testing.assert_array_equal(output[0, :, 0], [65, 80, 35, 100, np.nan])

    def test_hr_agreement_mean_falls_back_to_basin_target_on_no_hr_day(self):
        source = np.array([[[25], [25]]], dtype=np.float32)
        history = np.array([[[0], [100]]], dtype=np.float32)
        output, _, diagnostics = reconstruct_from_lr_scf(
            source, ['2020-01-01'], history, ['2019-01-01'],
            target_stack_hr=np.full((1, 2, 1), 205),
            historical_stack_hr=np.array([[[0], [100]]]),
            hr_mean_max_cloud_fraction=0.2, same_day_scf=source,
        )
        self.assertFalse(diagnostics['analogue_hr_mean_used'][0])
        expected, _, _ = reconstruct_from_lr_scf(
            source, ['2020-01-01'], history, ['2019-01-01'],
        )
        np.testing.assert_array_equal(output, expected)

    def test_validates_new_parameters(self):
        for kwargs in (
            {'spatial_weight': -0.1}, {'spatial_weight': np.nan},
            {'min_overlap_fraction': 1.1},
            {'spatial_observation_mask': np.ones((2, 2), dtype=bool)},
        ):
            with self.subTest(kwargs=kwargs), self.assertRaises(ValueError):
                self.reconstruct([0, 100], [[0, 100]], **kwargs)


if __name__ == '__main__':
    unittest.main()
