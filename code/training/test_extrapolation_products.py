"""Check monthly products, ERA5 parent grids, and unique observation windows."""

from contextlib import ExitStack
import calendar
import shutil
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np
import rasterio
from rasterio.transform import from_origin
from rasterio.windows import Window

import extrapolation_005deg as production
from train_residual_downscaler import ResidualTileDataset, sample_driver_tile


class MonthlyProductTests(unittest.TestCase):
    def setUp(self):
        self.source = SimpleNamespace(
            height=512, width=512, crs=rasterio.crs.CRS.from_epsg(4326),
            transform=from_origin(-180, 90, 0.05, 0.05),
        )
        raw = np.array([[-12, -8, np.nan], [-4, 2, 6]], dtype=np.float32)
        self.months = np.arange(1, 13, dtype=np.float32)[:, None, None] * raw
        self.fraction = np.array([[1, 0.5, 0], [np.nan, 0, 1]], dtype=np.float32)
        self.valid = np.isfinite(raw)
        self.valid[1, 2] = False
        self.expected = np.arange(1, 13, dtype=np.float32)[:, None, None] * np.array(
            [[-12, -4, np.nan], [np.nan, 0, np.nan]], dtype=np.float32)

    def write_products(self, directory):
        paths = production.product_paths(directory, 2020)
        with ExitStack() as stack:
            for name, path in paths.items():
                target = production.open_monthly_product(
                    stack, path, self.source, 2020, name, Path('upland.nc'), Path('ae.tif'))
                values = production.process_monthly_tile(self.months, self.fraction, self.valid)
                target.write(values, window=Window(0, 0, 3, 2))
        return paths

    def test_signed_monthly_fraction_and_invalid_pixels(self):
        actual = production.process_monthly_tile(self.months, self.fraction, self.valid)
        np.testing.assert_array_equal(actual, self.expected)
        self.assertEqual(actual.dtype, np.float32)
        for bad in (-0.1, 1.1, np.inf):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                production.process_monthly_tile(self.months, np.full((2, 3), bad), self.valid)

    def test_optional_aridity_applies_to_all_months_after_gwl_and_propagates_missing(self):
        aridity = np.array([[0, .25, 1], [1, np.nan, 1]], np.float32)
        actual = production.process_monthly_tile(self.months, self.fraction, self.valid, aridity)
        np.testing.assert_array_equal(actual, self.expected * aridity)
        np.testing.assert_array_equal(production.process_monthly_tile(self.months, self.fraction, self.valid), self.expected)
        for bad in (-.1, 1.1, np.inf):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                production.process_monthly_tile(self.months, self.fraction, self.valid, np.full((2, 3), bad))

    def test_aridity_metadata_does_not_mark_unprocessed_base_as_masked(self):
        with tempfile.TemporaryDirectory() as directory, ExitStack() as stack:
            tags = {"aridity_fraction_source": "/static/aridity.tif", "aridity_fraction_sha256": "test"}
            for processed, name in ((True, "unet"), (False, "base")):
                target = production.open_monthly_product(
                    stack, Path(directory)/f"{name}.tif", self.source, 2020, name,
                    Path("upland.nc"), Path("ae.tif"), processed=processed, aridity_tags=tags)
                self.assertEqual(target.tags()["postprocessing_formula"], production.ARIDITY_FORMULA if processed else "none")
                self.assertEqual(target.tags().get("aridity_fraction_source"), tags["aridity_fraction_source"] if processed else None)

    def test_skip_existing_rejects_changed_aridity_contents_at_same_path(self):
        with tempfile.TemporaryDirectory() as directory:
            paths = self.write_products(directory)
            mask = Path(directory) / "aridity.tif"
            with rasterio.open(mask, "w", driver="GTiff", height=512, width=512, count=1,
                               dtype="float32", crs=self.source.crs, transform=self.source.transform,
                               nodata=np.nan) as target:
                target.write(np.ones((512, 512), np.float32), 1)
                target.update_tags(threshold_ai="0.03", climatology="1970-2000")
            tags = production.aridity_metadata(mask)
            for path in paths.values():
                with rasterio.open(path, "r+") as target:
                    target.update_tags(**tags, postprocessing_formula=production.ARIDITY_FORMULA)
            with rasterio.open(mask, "r+") as target:
                target.write(np.array([[.5]], np.float32), 1, window=Window(0, 0, 1, 1))
            with self.assertRaisesRegex(ValueError, "different checkpoints or postprocessing"):
                production.run_unet(2020, output_dir=directory, skip_existing=True, aridity_path=mask)

    def test_annual_uptake_uses_actual_days_native_area_and_signed_flux(self):
        transform = from_origin(-180, 90, 90, 90)
        monthly = np.zeros((12, 2, 2), np.float32)
        monthly[:, 0, 0] = -2
        monthly[:, 0, 1] = 1  # Emission offsets uptake, rather than being discarded.
        monthly[:, 1, 0] = np.nan
        monthly[:, 1, 1] = -1
        monthly[1, 1, 1] = -5
        cell_area = np.pi/2 * 6371000.**2
        for year in (2019, 2020):
            days = np.array([calendar.monthrange(year, m)[1] for m in range(1, 13)])
            expected = (2*days.sum()+4*days[1])*cell_area*1e-15
            self.assertAlmostEqual(production.uptake_budget(monthly, transform, year), expected)
            mean_times_year = -np.nansum(monthly.mean(0))*days.sum()*cell_area*1e-15
            self.assertNotAlmostEqual(expected, mean_times_year)
        monthly[0, 0, 0] = np.nan
        with self.assertRaisesRegex(ValueError, 'common finite footprint'):
            production.uptake_budget(monthly, transform, 2020)

    def test_reproducibility_check_rejects_changed_predictions(self):
        with tempfile.TemporaryDirectory() as directory:
            old = self.write_products(directory)['base']
            regenerated = Path(directory) / 'regenerated.tif'
            shutil.copyfile(old, regenerated)
            self.assertEqual(production.verify_same_predictions(old, regenerated), 0.)
            with rasterio.open(regenerated, 'r+') as target:
                values = target.read(1, window=Window(0, 0, 1, 1))
                target.write(values + 1, 1, window=Window(0, 0, 1, 1))
            with self.assertRaises(AssertionError):
                production.verify_same_predictions(old, regenerated)

    def test_twelve_bands_chronology_and_unwritten_ocean_is_nan(self):
        with tempfile.TemporaryDirectory() as directory:
            paths = self.write_products(directory)
            self.assertEqual({p.name for p in paths.values()},
                             {'05deg_base_2020.tif', '005deg_residual_2020.tif'})
            for path in paths.values():
                production.validate_monthly_product(path, 2020, (512, 512), expected_valid=3)
                with rasterio.open(path) as source:
                    np.testing.assert_array_equal(source.read(window=Window(0, 0, 3, 2)), self.expected)
                    self.assertTrue(np.isnan(source.read(window=Window(256, 256, 256, 256))).all())
                    self.assertEqual(source.tags(2)['period_end'], '2020-02-29')
                    self.assertEqual(source.tags(12)['time'], '2020-12-01')
                    self.assertEqual(source.units, (production.FLUX_UNITS,) * 12)
                    self.assertEqual(source.tags()['upland_mask_year'], '2020')
            self.assertEqual(len(list(Path(directory).iterdir())), 2)

    def test_optional_annual_mean_comes_from_twelve_months(self):
        with tempfile.TemporaryDirectory() as directory:
            paths = self.write_products(directory)
            yearly = Path(directory) / 'yearly'
            self.assertFalse(yearly.exists())
            with patch.object(production, 'plot_map') as plot:
                production.write_yearly_products(2020, paths, yearly)
                self.assertEqual(plot.call_count, 2)
            for prefix in production.PRODUCT_PREFIXES.values():
                with rasterio.open(yearly / f'{prefix}_2020_yearly.tif') as source:
                    self.assertEqual(source.count, 1)
                    self.assertEqual(source.tags()['temporal_resolution'], 'annual')
                    self.assertEqual(source.tags()['base_checkpoint'], str(production.BASE_CHECKPOINT.resolve()))
                    self.assertEqual(source.tags()['budget_method'], production.BUDGET_METHOD)
                    self.assertEqual(source.tags()['budget_days'], '366')
                    self.assertTrue(np.isfinite(float(source.tags()['net_uptake_tg_ch4_year'])))
                    np.testing.assert_array_equal(source.read(1, window=Window(0, 0, 3, 2)),
                                                  self.expected.mean(axis=0))

    def test_unprocessed_base_preserves_valid_flux_without_upland_support(self):
        with tempfile.TemporaryDirectory() as directory, ExitStack() as stack:
            path = Path(directory) / 'base.tif'
            target = production.open_monthly_product(
                stack, path, self.source, 2020, 'base', Path('upland.nc'), Path('ae.tif'),
                processed=False, checkpoint_hashes={'base': 'base-digest'})
            actual = production.process_monthly_tile(self.months, np.ones_like(self.fraction), self.valid)
            target.write(actual, window=Window(0, 0, 3, 2))
            self.assertTrue(np.isfinite(actual[:, 1, 0]).all())
            np.testing.assert_array_equal(actual[:, self.valid], self.months[:, self.valid])
            self.assertEqual(target.tags()['postprocessing_formula'], 'none')
            self.assertEqual(target.tags()['upland_fraction_source'], 'none')
            self.assertEqual(target.tags()['base_checkpoint_sha256'], 'base-digest')

    def test_edge_tiles_cover_every_global_cell_once(self):
        coverage = np.zeros((3600, 7200), dtype=np.uint8)
        row_starts = production.tile_starts(3600, 256)
        col_starts = production.tile_starts(7200, 256)
        for i, row in enumerate(row_starts):
            row_start = max(row, row_starts[i - 1] + 256) if i else row
            for j, col in enumerate(col_starts):
                col_start = max(col, col_starts[j - 1] + 256) if j else col
                coverage[row_start:row + 256, col_start:col + 256] += 1
        self.assertTrue((coverage == 1).all())

    def test_checkpoint_tags_follow_selected_model_pair(self):
        with tempfile.TemporaryDirectory() as directory:
            paths = self.write_products(directory)
            for name, path in paths.items():
                with rasterio.open(path) as source:
                    self.assertEqual(source.tags()['base_checkpoint'],
                                     str(production.BASE_CHECKPOINT.resolve()))
                    if name == 'unet':
                        self.assertEqual(source.tags()['unet_checkpoint'],
                                         str(production.UNET_CHECKPOINT.resolve()))

    def test_skip_existing_rejects_previous_model_products(self):
        with tempfile.TemporaryDirectory() as directory:
            paths = self.write_products(directory)
            with rasterio.open(paths['base'], 'r+') as source:
                source.update_tags(base_checkpoint='/previous/base.pth')
            with self.assertRaisesRegex(ValueError, 'different checkpoints'):
                production.run_unet(2020, output_dir=directory, skip_existing=True)

    def test_overwrite_keeps_old_products_if_recompute_fails(self):
        with tempfile.TemporaryDirectory() as directory:
            paths = self.write_products(directory)
            previous = {name: path.read_bytes() for name, path in paths.items()}
            with patch.object(production, 'Config', side_effect=RuntimeError('recompute failed')):
                with self.assertRaisesRegex(RuntimeError, 'recompute failed'):
                    production.run_unet(2020, output_dir=directory, overwrite=True)
            for name, path in paths.items():
                self.assertEqual(path.read_bytes(), previous[name])

    def test_alphaearth_extra_edges_are_excluded_without_changing_coordinates(self):
        source = SimpleNamespace(height=3601, width=7201, count=64,
                                 crs=self.source.crs, transform=self.source.transform)
        grid = production.global_product_grid(source)
        self.assertEqual(grid.shape, (3600, 7200))
        self.assertEqual(grid.transform, source.transform)
        self.assertEqual(grid.crs, source.crs)


class Era5GridTests(unittest.TestCase):
    def test_global_inference_ownership_matches_training_and_keeps_full_parents(self):
        for size in (3600, 7200):
            starts = production.tile_starts(size, 256, stride=250)
            owners = np.full(size, -1)
            counts = np.zeros(size, dtype=int)
            for index, origin in enumerate(starts):
                start, end = index * 250, min((index + 1) * 250, size)
                self.assertGreaterEqual(start, origin)
                self.assertLessEqual(end, origin + 256)
                owners[start:end] = origin
                counts[start:end] += 1
            pixels = np.arange(size)
            np.testing.assert_array_equal(counts, np.ones(size))
            np.testing.assert_array_equal(owners, np.minimum(pixels // 250 * 250, size - 256))
            parent_start = pixels // 10 * 10
            self.assertTrue((parent_start >= owners).all())
            self.assertTrue((parent_start + 10 <= owners + 256).all())

    def test_all_fine_pixels_and_features_share_the_correct_parent(self):
        encoded = (np.arange(360, dtype=np.float32)[:, None] * 1000
                   + np.arange(720, dtype=np.float32)[None, :])
        coarse = encoded[:, :, None, None] + np.arange(15, dtype=np.float32)[None, None, None, :]
        coarse = np.broadcast_to(coarse, (360, 720, 12, 15))
        latitude = 90 - (np.arange(3600) + 0.5) * 0.05
        longitude = -180 + (np.arange(7200) + 0.5) * 0.05
        for lat, lon, rows, cols in (
            (latitude, longitude[:1], 359 - np.arange(3600) // 10, np.array([0])),
            (latitude[:1], longitude, np.array([359]), np.arange(7200) // 10),
        ):
            drivers, parent_id = sample_driver_tile(coarse, lat, lon)
            expected = rows[:, None] * 1000 + cols[None, :]
            self.assertEqual(drivers.shape, (len(lat), len(lon), 12, 15))
            np.testing.assert_array_equal(
                drivers, np.broadcast_to(
                    expected[:, :, None, None] + np.arange(15, dtype=np.float32), drivers.shape))
            np.testing.assert_array_equal(parent_id, rows[:, None] * 720 + cols[None, :])

    def test_previous_split_and_17_driver_caches_are_rejected(self):
        for columns in (14, 16):
            coarse = np.broadcast_to(np.float32(1), (360, 720, 12, columns))
            with self.assertRaisesRegex(ValueError, 'rebuild the residual cache'):
                sample_driver_tile(coarse, np.array([0.]), np.array([0.]))

    def test_owner_windows_keep_full_parents_and_count_each_observation_once(self):
        rows = np.array([0, 29, 30, 31, 31, 249, 250, 255, 256, 3570, 3599])
        cols = np.array([0, 29, 29, 31, 31, 249, 250, 255, 256, 7170, 7199])
        labels = -np.arange(len(rows) * 12, dtype=np.float32).reshape(-1, 12)
        labels[2, 3] = np.nan
        chamber = dict(row=rows, col=cols, labels=labels,
                       latitude=90 - (rows + 0.5) * 0.05,
                       longitude=-180 + (cols + 0.5) * 0.05,
                       split=np.zeros(len(rows)))
        files = {
            'coarse_drivers_2020.npy': np.broadcast_to(np.float32(1), (360, 720, 12, 15)),
            'chamber_2020.npz': chamber,
        }
        stats = dict(x_mean=np.zeros(15, dtype=np.float32),
                     x_std=np.ones(15, dtype=np.float32),
                     y_mean=np.zeros(12, dtype=np.float32),
                     y_std=np.ones(12, dtype=np.float32))
        with patch('train_residual_downscaler.np.load',
                   side_effect=lambda path, **kw: files[Path(path).name]), \
                patch('train_residual_downscaler.rasterio.open') as source:
            source.return_value.__enter__.return_value.read.return_value = np.ma.array(
                np.ones((64, 32, 32), dtype=np.float32))
            small = ResidualTileDataset(2020, 32, normalization=stats,
                                       data_dir='/unused/test-cache')
            for dataset in (small, ResidualTileDataset(
                    2020, 256, normalization=stats, data_dir='/unused/test-cache')):
                parent_start = np.column_stack([rows // 10 * 10, cols // 10 * 10])
                self.assertTrue((parent_start >= dataset.site_origins).all())
                self.assertTrue((parent_start + 10 <= dataset.site_origins + dataset.tile_size).all())
                ownership = sum(dataset.site_mask(*origin) for origin in dataset.origins)
                np.testing.assert_array_equal(ownership, np.ones(len(rows)))
            count = total = 0
            for index in range(len(small)):
                item = small[index]
                count += int(item['label_count'].sum())
                total += float((item['labels'] * item['label_count']).sum())
            self.assertEqual(count, np.isfinite(labels).sum())
            self.assertEqual(total, np.nansum(labels))


if __name__ == '__main__':
    unittest.main()
