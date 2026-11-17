"""Small numerical checks for the scientific conversions introduced here."""
import unittest
import hashlib
import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
from unittest.mock import patch
from matplotlib.axes import Axes

import numpy as np

from plot_global_comparison import weighted_mean, edges, annual_budget, cell_areas
from plot_high_resolution_10m import class_fraction, local_aridity
from plot_regional_comparison import paired_rmse, raw_lstm_region
from common import require_selected_checkpoints, postprocess_product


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

    def test_aridity_completes_gwl_only_products_without_duplicate_masks(self):
        import rasterio
        from rasterio.transform import from_origin
        from upland_postprocessing import GWL_FORMULA, ARIDITY_FORMULA

        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            profile = dict(driver='GTiff', height=2, width=2, count=1, dtype='float32',
                           crs='EPSG:4326', transform=from_origin(0, 1, .05, .05), nodata=np.nan)
            mask = root / 'aridity.tif'
            with rasterio.open(mask, 'w', **profile) as target:
                target.write(np.array([[.5, 0], [1, np.nan]], np.float32), 1)
                target.update_tags(threshold_ai='0.03', climatology='1970-2000')
            product = root / 'flux.tif'
            raw = np.array([[-4, -2], [np.nan, -1]], np.float32)
            with rasterio.open(product, 'w', **profile) as target:
                target.write(raw, 1)
                target.update_tags(postprocessing_formula=GWL_FORMULA)
            config = dict(aridity_path=mask)
            with rasterio.open(product) as source:
                processed, tags = postprocess_product(raw, source, config)
            np.testing.assert_equal(processed, [[-2, 0], [np.nan, np.nan]])
            self.assertEqual(tags['postprocessing_formula'], ARIDITY_FORMULA)
            with rasterio.open(product, 'r+') as target:
                target.write(processed, 1)
                target.update_tags(**tags)
            with rasterio.open(product) as source:
                repeated, _ = postprocess_product(source.read(1), source, config)
            np.testing.assert_equal(repeated, processed)
            with rasterio.open(product, 'r+') as target:
                target.update_tags(aridity_fraction_sha256='previous mask')
            with rasterio.open(product) as source:
                with self.assertRaisesRegex(ValueError, 'different aridity mask'):
                    postprocess_product(processed, source, config)

    def test_native_aridity_preserves_coarse_fraction_and_missing_support(self):
        import rasterio
        from rasterio.transform import from_origin

        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            mask = root / 'aridity.tif'
            transform = from_origin(0, .1, .05, .05)
            with rasterio.open(mask, 'w', driver='GTiff', height=2, width=2, count=1,
                               dtype='float32', crs='EPSG:4326', transform=transform, nodata=np.nan) as target:
                target.write(np.array([[0, 1], [.25, np.nan]], np.float32), 1)
                target.update_tags(threshold_ai='0.03', climatology='1970-2000')
            fraction, _ = local_aridity(dict(aridity_path=mask, cache_dir=root), (10, 10),
                                        from_origin(0, .1, .01, .01), 'EPSG:4326', 'case')
            expected = np.repeat(np.repeat([[0, 1], [.25, np.nan]], 5, axis=0), 5, axis=1)
            np.testing.assert_equal(fraction, expected)

    def test_regional_raw_lstm_recovers_values_even_where_stored_flux_is_zero(self):
        import rasterio
        from rasterio.transform import from_origin
        from rasterio.windows import Window
        import torch

        class KnownBase(torch.nn.Module):
            def forward(self, inputs):
                return None, inputs[:, :, 0]

        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            checkpoint = root / 'base.pth'
            checkpoint.write_bytes(b'fixed test checkpoint')
            coarse = np.lib.format.open_memmap(root / 'coarse_drivers_2004.npy', mode='w+',
                                              dtype=np.float32, shape=(360, 720, 12, 15))
            for row, col, value in [(180, 359, -2), (180, 360, -1), (179, 359, -3), (179, 360, np.nan)]:
                coarse[row, col, :, 0] = value
            coarse.flush()
            del coarse
            np.savez(root / 'normalization_all.npz', x_mean=np.zeros(15, np.float32),
                     x_std=np.ones(15, np.float32), y_mean=np.full(12, 2, np.float32),
                     y_std=np.full(12, 3, np.float32))
            path = root / 'processed.tif'
            with rasterio.open(path, 'w', driver='GTiff', height=2, width=2, count=1,
                               dtype='float32', crs='EPSG:4326',
                               transform=from_origin(-.05, .05, .05, .05)) as target:
                target.write(np.zeros((2, 2), np.float32), 1)
                target.update_tags(base_checkpoint=str(checkpoint), base_checkpoint_sha256='test')
            with rasterio.open(path) as source, patch('train_residual_downscaler.load_base_lstm', return_value=KnownBase()):
                raw, tags = raw_lstm_region(dict(driver_dir=root, device='cpu'), 2004, 7,
                                            source, Window(0, 0, 2, 2))
            np.testing.assert_equal(raw, [[-4, -1], [-7, np.nan]])
            self.assertEqual(tags['postprocessing_formula'], 'none')

    def test_old_product_cannot_silently_replace_seed42(self):
        with self.assertRaises(ValueError):
            require_selected_checkpoints({"base_checkpoint": "old.pth", "unet_checkpoint": "old_unet.pth"})

    def test_same_checkpoint_path_rejects_products_from_previous_weights(self):
        with tempfile.TemporaryDirectory() as directory:
            base, unet = [Path(directory) / name for name in ('base.pth', 'unet.pth')]
            base.write_bytes(b'current base')
            unet.write_bytes(b'current unet')
            tags = {}
            for name, path in (('base', base), ('unet', unet)):
                tags[f'{name}_checkpoint'] = str(path)
                tags[f'{name}_checkpoint_sha256'] = hashlib.sha256(path.read_bytes()).hexdigest()
            with patch('config.BASE_CHECKPOINT', base), patch('config.UNET_CHECKPOINT', unet):
                require_selected_checkpoints(tags)
                for name in ('base', 'unet'):
                    stale = {**tags, f'{name}_checkpoint_sha256': 'previous weights'}
                    with self.assertRaisesRegex(ValueError, 'different checkpoint contents'):
                        require_selected_checkpoints(stale)

    def test_native_inference_rejects_unet_from_previous_base(self):
        from plot_local_residual_diagnostics import load_models

        with tempfile.TemporaryDirectory() as directory:
            base = Path(directory) / 'base.pth'
            base.write_bytes(b'retrained base')
            unet = Path(directory) / 'unet.pth'
            unet.with_suffix('.json').write_text(json.dumps({'base_checkpoint_sha256': 'previous base'}))
            with self.assertRaisesRegex(ValueError, 'different Base checkpoint'):
                load_models(SimpleNamespace(base_lstm_ckpt=str(base)), unet)

    def test_yearly_maps_always_show_uptake_and_write_only_pdf(self):
        import rasterio
        from rasterio.transform import from_origin
        import plot_yearly_maps as yearly
        from extrapolation_005deg import budget_tags

        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            annual = root/'annual'; annual.mkdir()
            output = root/'figures'; output.mkdir()
            checkpoints = dict(base_checkpoint='base.pth', base_checkpoint_sha256='base-hash',
                               unet_checkpoint='unet.pth', unet_checkpoint_sha256='unet-hash')
            for name, _, _, _, processed in yearly.MAPS:
                with rasterio.open(annual/name.format(year=2020), 'w', driver='GTiff',
                                   height=2, width=2, count=1, dtype='float32', crs='EPSG:4326',
                                   transform=from_origin(0, 1, .05, .05), nodata=np.nan) as target:
                    target.write(-np.ones((2, 2), np.float32), 1)
                    target.update_tags(**checkpoints, year='2020', units=yearly.UNITS,
                        postprocessing_formula='monthly_physical_flux * annual_upland_fraction' if processed else 'none',
                        **budget_tags(2020, 2.5, 4))
            titles = []
            original = Axes.set_title
            def title(axis, label, *args, **kwargs):
                titles.append(label)
                return original(axis, label, *args, **kwargs)
            with patch.object(Axes, 'set_title', new=title):
                paths = yearly.plot_year(2020, annual, dict(output_dir=output, global_limits=[-4, 1]),
                                         checkpoints, [])
            self.assertEqual(len(paths), 3)
            self.assertTrue(all('Annual net uptake: 2.50 Tg CH₄ yr⁻¹' in value for value in titles))
            self.assertEqual(len(titles), 3)
            self.assertEqual({p.suffix for p in output.iterdir()}, {'.pdf'})
            from verify_seed42_figures import verify_yearly
            with patch('verify_seed42_figures.selected_checkpoints', return_value=checkpoints):
                verify_yearly([2020], annual, output)
            with self.assertRaisesRegex(ValueError, 'Annual uptake is missing'):
                yearly.annual_uptake(2020, annual/'missing.tif', -np.ones((2, 2)), {})


if __name__ == "__main__":
    unittest.main()
