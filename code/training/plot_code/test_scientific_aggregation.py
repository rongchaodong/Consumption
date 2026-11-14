"""Small numerical checks for the scientific conversions introduced here."""
import unittest
import json
from pathlib import Path
import tempfile
from types import SimpleNamespace

import numpy as np

from plot_global_comparison import weighted_mean, edges, annual_budget, cell_areas
from plot_high_resolution_10m import class_fraction
from plot_regional_comparison import paired_rmse
from common import require_selected_checkpoints


class ScientificAggregationTests(unittest.TestCase):
    def test_daily_means_use_actual_days_including_leap_february(self):
        result = weighted_mean(np.array([[1., 4.], [3., 4.]]), [31, 29])
        np.testing.assert_allclose(result, [(31 + 3 * 29) / 60, 4])

    def test_memo_month_totals_are_not_weighted_twice(self):
        # A constant 2 mg/day uptake integrated over January and leap February.
        result = weighted_mean(np.array([[62.], [58.]]), [31, 29], True, True)
        np.testing.assert_allclose(result, [-2.])

    def test_partial_month_support_stays_missing_and_zero_stays_valid(self):
        result = weighted_mean(np.array([[0., 2., np.nan], [0., np.nan, np.nan]]), [31, 28])
        self.assertEqual(result[0], 0.)
        self.assertTrue(np.isnan(result[1:]).all())

    def test_gwl_ocean_unknown_and_source_invalid_are_excluded(self):
        fraction, coverage = class_fraction(np.array([[0, 180, 187, 188, 255, 0]]),
                                            np.array([[True, True, True, True, True, False]]))
        np.testing.assert_equal(fraction, [[1, 0, 0, np.nan, np.nan, np.nan]])
        np.testing.assert_array_equal(coverage, [[1, 1, 1, 0, 0, 0]])

    def test_new_undefined_gwl_class_requires_review(self):
        with self.assertRaises(ValueError):
            class_fraction(np.array([[179]]), np.array([[True]]))

    def test_native_centers_are_preserved_at_poles(self):
        np.testing.assert_equal(edges([90, 89.5, 89], True), [90, 89.75, 89.25, 88.75])

    def test_spherical_areas_sum_to_whole_earth(self):
        areas = cell_areas([-45., 45.], [-90., 90.])
        self.assertAlmostEqual(areas.sum() / (4 * np.pi * 6371000.**2), 1.)

    def test_annual_budget_uses_actual_period_days_and_retains_emissions(self):
        flux = np.array([[-2., 1.], [np.nan, -1.]])
        result = annual_budget(flux, [-45., 45.], [-90., 90.], 731, 2)
        cell_area = np.pi * 6371000.**2
        expected_net_flux = (-2 + 1 - 1) * cell_area * 365.5 * 1e-15
        self.assertAlmostEqual(result["signed_net_flux_tg_ch4_year"], expected_net_flux)
        self.assertAlmostEqual(result["net_uptake_tg_ch4_year"], -expected_net_flux)
        self.assertEqual(result["valid_cells"], 3)

    def test_rmse_uses_individual_observations_on_common_support(self):
        n, scores = paired_rmse([-1., -3., -4.], [0., -1., -3.], [-2., -2., np.nan])
        self.assertEqual(n, 2)
        np.testing.assert_allclose(scores, [np.sqrt(2.5), 1.])

    def test_old_product_cannot_silently_replace_seed42(self):
        with self.assertRaises(ValueError):
            require_selected_checkpoints({"base_checkpoint": "old.pth", "unet_checkpoint": "old_unet.pth"})

    def test_native_inference_rejects_unet_from_previous_base(self):
        from plot_local_residual_diagnostics import load_models

        with tempfile.TemporaryDirectory() as directory:
            base = Path(directory) / 'base.pth'
            base.write_bytes(b'retrained base')
            unet = Path(directory) / 'unet.pth'
            unet.with_suffix('.json').write_text(json.dumps({'base_checkpoint_sha256': 'previous base'}))
            with self.assertRaisesRegex(ValueError, 'different Base checkpoint'):
                load_models(SimpleNamespace(base_lstm_ckpt=str(base)), unet)


if __name__ == "__main__":
    unittest.main()
