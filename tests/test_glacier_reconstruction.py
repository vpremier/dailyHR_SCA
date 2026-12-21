import unittest

import numpy as np

from glacier_reconstruction import propagate_glacier_values


class GlacierReconstructionTests(unittest.TestCase):
    def test_carry_forward_stops_at_new_clear_observation(self):
        stack = np.array([[[205, 215, 205, 205, 100, 205, 0, 205]]])
        dates = np.arange('2020-01-01', '2020-01-09', dtype='datetime64[D]')
        propagated = propagate_glacier_values(
            stack, dates, stack[:, :, :0], []
        )
        np.testing.assert_array_equal(
            stack[0, 0], [205, 215, 215, 215, 100, 205, 0, 205]
        )
        np.testing.assert_array_equal(
            propagated[0, 0], [False, False, True, True, False, False, False, False]
        )

    def test_history_seeds_pixels_without_future_leakage(self):
        history = np.array([[[215, 205, 100], [215, 0, 215], [205, 205, 215]]])
        original = history.copy()
        stack = np.array([[[205, 255], [205, 205], [205, 205]]])
        propagated = propagate_glacier_values(
            stack, ['2020-01-03', '2020-01-04'], history,
            ['2020-01-01', '2020-01-02', '2020-01-05'],
        )
        np.testing.assert_array_equal(stack, [[[215, 255], [205, 205], [205, 205]]])
        self.assertEqual(propagated.sum(), 1)
        np.testing.assert_array_equal(history, original)

    def test_each_pixel_uses_its_own_last_observation(self):
        stack = np.array([[[215, 205, 0], [0, 205, 215], [100, 205, 205]]])
        propagate_glacier_values(
            stack, ['2020-01-01', '2020-01-02', '2020-01-03'], stack[:, :, :0], []
        )
        np.testing.assert_array_equal(stack, [[[215, 215, 0], [0, 205, 215], [100, 205, 205]]])


if __name__ == '__main__':
    unittest.main()
