"""Check monthly chronology, upland masking, streamed TIFFs, and optional annual output."""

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


if __name__ == '__main__':
    unittest.main()
