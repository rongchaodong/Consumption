"""Check monthly products, ERA5 parent grids, and unique observation windows."""

from contextlib import ExitStack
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
                    np.testing.assert_array_equal(source.read(1, window=Window(0, 0, 3, 2)),
                                                  self.expected.mean(axis=0))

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

    def test_alphaearth_extra_edges_are_excluded_without_changing_coordinates(self):
        source = SimpleNamespace(height=3601, width=7201, count=64,
                                 crs=self.source.crs, transform=self.source.transform)
        grid = production.global_product_grid(source)
        self.assertEqual(grid.shape, (3600, 7200))
        self.assertEqual(grid.transform, source.transform)
        self.assertEqual(grid.crs, source.crs)


class Era5GridTests(unittest.TestCase):
    def test_all_fine_pixels_and_features_share_the_correct_parent(self):
        encoded = (np.arange(360, dtype=np.float32)[:, None] * 1000
                   + np.arange(720, dtype=np.float32)[None, :])
        coarse = np.broadcast_to(encoded[:, :, None, None], (360, 720, 12, 16))
        soil = np.broadcast_to(encoded[None], (12, 360, 720))
        latitude = 90 - (np.arange(3600) + 0.5) * 0.05
        longitude = -180 + (np.arange(7200) + 0.5) * 0.05
        for lat, lon, rows, cols in (
            (latitude, longitude[:1], 359 - np.arange(3600) // 10, np.array([0])),
            (latitude[:1], longitude, np.array([359]), np.arange(7200) // 10),
        ):
            drivers, parent_id = sample_driver_tile(coarse, soil, lat, lon)
            expected = rows[:, None] * 1000 + cols[None, :]
            np.testing.assert_array_equal(
                drivers, np.broadcast_to(expected[:, :, None, None], drivers.shape))
            np.testing.assert_array_equal(parent_id, rows[:, None] * 720 + cols[None, :])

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
            'coarse_drivers_2020.npy': np.broadcast_to(np.float32(1), (360, 720, 12, 16)),
            'soil_moisture_2020.npy': np.broadcast_to(np.float32(1), (12, 360, 720)),
            'chamber_2020.npz': chamber,
        }
        stats = dict(x_mean=np.zeros(17, dtype=np.float32),
                     x_std=np.ones(17, dtype=np.float32),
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
