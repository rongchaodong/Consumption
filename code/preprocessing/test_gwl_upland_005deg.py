import json
import tempfile
from pathlib import Path
import unittest
from unittest.mock import patch

import numpy as np
import rasterio
from rasterio.transform import from_origin

from gwl_upland_005deg import count_tile, grid, netcdf, resume_download, download, fractions, ALGORITHM, validate


class CountingTests(unittest.TestCase):
    def test_existing_directory_lock_blocks_second_downloader(self):
        with tempfile.TemporaryDirectory() as directory:
            base = Path(directory)
            lock = base / 'raw/GWL_FCS30_2020.download_lock'
            lock.mkdir(parents=True)
            with patch('gwl_upland_005deg.download_unlocked') as writer:
                with self.assertRaisesRegex(RuntimeError, 'Another download owns'):
                    download(2020, base)
                writer.assert_not_called()

    def test_ranged_download_resumes_and_assembles_exact_bytes(self):
        payload = bytes(range(100))
        requests = []

        class Response:
            status_code = 206

            def __init__(self, start, end):
                self.start, self.end = start, end
                self.headers = {'Content-Range': f'bytes {start}-{end}/100'}

            def __enter__(self):
                return self

            def __exit__(self, *args):
                pass

            def raise_for_status(self):
                pass

            def iter_content(self, chunk_size):
                yield payload[self.start:self.end + 1]

        def get(url, headers, **kwargs):
            start, end = map(int, headers['Range'].removeprefix('bytes=').split('-'))
            requests.append((start, end))
            return Response(start, end)

        with tempfile.TemporaryDirectory() as directory:
            part = Path(directory) / 'archive.zip.part'
            part.write_bytes(payload[:20])
            shards = part.with_suffix('.ranges')
            shards.mkdir()
            from gwl_upland_005deg import atomic_json
            atomic_json(shards / 'plan.json', {
                'checksum': 'test', 'prefix_bytes': 20,
                'ranges': [[20, 39], [40, 59], [60, 79], [80, 99]],
            })
            (shards / '0.part').write_bytes(payload[20:25])
            with patch('gwl_upland_005deg.requests.get', side_effect=get):
                resume_download({'size': 100, 'checksum': 'test', 'links': {'self': 'test'}}, part)
            self.assertEqual(part.read_bytes(), payload)
            self.assertIn((25, 39), requests)
            self.assertNotIn((20, 39), requests)

    def test_counts_match_independent_pixel_loop_and_chunk_sizes(self):
        with tempfile.TemporaryDirectory() as directory:
            directory = Path(directory)
            reference = directory / 'methane.tif'
            with rasterio.open(reference, 'w', driver='GTiff', height=10, width=10, count=1,
                               dtype='float32', crs='EPSG:4326',
                               transform=from_origin(0, 5, .5, .5)) as dst:
                dst.write(np.ones((10, 10), dtype='float32'), 1)
            g = grid(reference)
            data = np.zeros((12, 12), dtype='uint8')
            data[0, :8] = [0, 180, 255, 181, 182, 183, 184, 185]
            data[1, :2] = [186, 187]
            data[2, 0] = 188
            data[4:6, 4:6] = [[0, 180], [188, 255]]
            data[3, 3] = 254
            data[6, 4] = 188
            data[-1, :] = 42
            data[:, -1] = 42
            source = directory / 'GWL_FCS30D_2020Maps_E0N5.tif'
            transform = from_origin(0, 5, .45, .45)
            with rasterio.open(source, 'w', driver='GTiff', height=12, width=12, count=1,
                               dtype='uint8', crs='EPSG:4326', transform=transform, nodata=254) as dst:
                dst.write(data, 1)
            entry = {'name': source.name, 'path': str(source), 'crc': 123,
                     'nominal_bounds': [0, 0, 5, 5]}
            expected = {name: np.zeros((10, 10), dtype='uint32')
                        for name in ('upland', 'valid', 'source', 'ocean', 'unknown')}
            histogram = np.zeros(256, dtype='uint64')
            for r in range(12):
                for c in range(12):
                    x, y = transform * (c + .5, r + .5)
                    if not (0 <= x < 5 and 0 < y <= 5):
                        continue
                    row, col = int((5 - y) / .5), int(x / .5)
                    value = int(data[r, c])
                    histogram[value] += 1
                    expected['source'][row, col] += 1
                    expected['ocean'][row, col] += int(value == 255)
                    expected['unknown'][row, col] += int(value == 188)
                    if value in {0, *range(180, 188)}:
                        expected['valid'][row, col] += 1
                        expected['upland'][row, col] += int(value == 0)
            for chunk in (1, 3, 256):
                with self.subTest(chunk_rows=chunk):
                    cache = directory / f'counts_{chunk}.npz'
                    count_tile((entry, g, str(cache), chunk))
                    with np.load(cache) as z:
                        r0, r1, c0, c1 = z['bounds']
                        for name, exp in expected.items():
                            actual = np.zeros_like(exp)
                            actual[r0:r1, c0:c1] = z[name]
                            np.testing.assert_array_equal(actual, exp, err_msg=name)
                        np.testing.assert_array_equal(z['histogram'], histogram)
                        self.assertEqual(int(z['invalid_pixels']), 1)
                        self.assertEqual(int(z['nodata_only']), 1)
                        self.assertEqual(int(z['histogram'][254]), 1)
                        self.assertEqual(int(z['histogram'][188]), 3)
                        self.assertEqual(int(z['histogram'][255]), 2)
                        self.assertEqual(int(z['histogram'][42]), 0)
            upland_fraction, valid_fraction = fractions(
                expected['upland'], expected['valid'], expected['source'])
            self.assertEqual(float(upland_fraction[4, 4]), .5)
            self.assertEqual(float(valid_fraction[4, 4]), .5)
            for row, col in ((0, 2), (2, 0), (3, 3)):
                self.assertTrue(np.isnan(upland_fraction[row, col]))
                self.assertEqual(float(valid_fraction[row, col]), 0.)

    def test_fraction_denominators_and_empty_cells(self):
        upland = np.array([[7, 0, 0, 0, 2]], dtype='uint32')
        valid = np.array([[10, 0, 0, 0, 2]], dtype='uint32')
        source = np.array([[20, 12, 0, 5, 2]], dtype='uint32')
        upland_fraction, valid_fraction = fractions(upland, valid, source)
        self.assertEqual(upland_fraction.dtype, np.dtype('float32'))
        self.assertEqual(valid_fraction.dtype, np.dtype('float32'))
        np.testing.assert_allclose(upland_fraction, [[.7, np.nan, np.nan, np.nan, 1]],
                                   rtol=1e-7, equal_nan=True)
        np.testing.assert_allclose(valid_fraction, [[.5, 0, np.nan, 0, 1]],
                                   rtol=1e-7, equal_nan=True)

    def test_netcdf_keeps_reference_coordinates_and_coverage_diagnostics(self):
        with tempfile.TemporaryDirectory() as directory:
            directory = Path(directory)
            reference = directory / 'methane.tif'
            with rasterio.open(reference, 'w', driver='GTiff', height=4, width=6, count=1,
                               dtype='float32', crs='EPSG:4326',
                               transform=from_origin(-1, 2, .5, .5)) as dst:
                dst.write(np.ones((4, 6), dtype='float32'), 1)
            g = grid(reference)
            with netcdf(directory / 'fraction.nc', g, [2000, 2020]) as f:
                np.testing.assert_array_equal(f['lat'][:], g['lat'])
                np.testing.assert_array_equal(f['lon'][:], g['lon'])
                np.testing.assert_array_equal(f['year'][:], [2000, 2020])
                for name in ('lat', 'lon'):
                    np.testing.assert_array_equal(f[name + '_bounds'][:], np.column_stack([
                        g[name + '_edges'][:-1], g[name + '_edges'][1:]]))
                for name in ('upland_fraction', 'valid_fraction', 'upland_count', 'valid_count',
                             'source_count', 'ocean_count', 'unknown_count'):
                    self.assertEqual(f[name].dimensions, ('year', 'lat', 'lon'))
                    self.assertEqual(f[name].shape, (2, 4, 6))
                for name in ('upland_fraction', 'valid_fraction'):
                    self.assertEqual(f[name].dtype, np.dtype('float32'))
                    self.assertTrue(np.isnan(f[name]._FillValue))
                self.assertIn('188', f.class_mapping)
                self.assertIn('255', f.class_mapping)

    def test_masked_pixels_keep_raw_coverage_and_class_diagnostics(self):
        with tempfile.TemporaryDirectory() as directory:
            directory = Path(directory)
            source = directory / 'GWL_FCS30D_2020Maps_E0N5.tif'
            data = np.array([[0, 180, 188], [255, 254, 187]], dtype='uint8')
            mask = np.array([[0, 255, 0], [0, 0, 255]], dtype='uint8')
            with rasterio.open(source, 'w', driver='GTiff', height=2, width=3, count=1,
                               dtype='uint8', crs='EPSG:4326',
                               transform=from_origin(0, 5, 5 / 3, 2.5)) as dst:
                dst.write(data, 1)
                dst.write_mask(mask)
            g = grid(source)
            entry = {'name': source.name, 'path': str(source), 'crc': 321,
                     'nominal_bounds': [0, 0, 5, 5]}
            cache = directory / 'masked.npz'
            count_tile((entry, g, str(cache), 1))
            with np.load(cache) as z:
                np.testing.assert_array_equal(z['source'], np.ones(data.shape, dtype='uint32'))
                np.testing.assert_array_equal(z['upland'], np.zeros(data.shape, dtype='uint32'))
                np.testing.assert_array_equal(z['valid'], [[0, 1, 0], [0, 0, 1]])
                np.testing.assert_array_equal(z['ocean'], data == 255)
                np.testing.assert_array_equal(z['unknown'], data == 188)
                self.assertEqual(int(z['invalid_pixels']), 4)
                self.assertEqual(int(z['nodata_only']), 2)
                self.assertEqual(int(z['masked_valid_pixels']), 1)
                self.assertEqual(int(z['masked_upland_pixels']), 1)
                self.assertEqual(int(z['histogram'].sum()), 6)

    def test_compatible_old_cache_migrates_without_reading_raster(self):
        with tempfile.TemporaryDirectory() as directory:
            cache = Path(directory) / 'old.npz'
            g = {'signature': 'reference-signature'}
            entry = {'crc': 123, 'mask_flags': [['all_valid']], 'nodata': None}
            source = np.ones((2, 2), dtype='uint32')
            ocean = np.array([[0, 1], [0, 0]], dtype='uint32')
            upland = np.array([[1, 0], [0, 0]], dtype='uint32')
            histogram = np.zeros(256, dtype='uint64')
            histogram[[0, 180, 181, 255]] = 1
            np.savez_compressed(
                cache, identity='native_pixel_center_counts_nominal_tile_clip_v1:reference-signature:123',
                bounds=[0, 2, 0, 2], upland=upland, valid=source, ocean=ocean,
                histogram=histogram, invalid_pixels=0, seconds=1.,
            )
            with patch('gwl_upland_005deg.rasterio.open', side_effect=AssertionError('unnecessary raster read')):
                count_tile((entry, g, str(cache), 1))
            with np.load(cache) as z:
                self.assertEqual(z['identity'].item(), f'{ALGORITHM}:reference-signature:123')
                np.testing.assert_array_equal(z['source'], source)
                np.testing.assert_array_equal(z['valid'], source - ocean)
                np.testing.assert_array_equal(z['upland'], upland)
                np.testing.assert_array_equal(z['unknown'], np.zeros_like(source))
                self.assertTrue(bool(z['reused_policy_migration']))

    def test_old_cache_containing_188_recounts_source(self):
        with tempfile.TemporaryDirectory() as directory:
            directory = Path(directory)
            source = directory / 'GWL_FCS30D_2020Maps_E0N5.tif'
            data = np.array([[0, 255], [188, 180]], dtype='uint8')
            with rasterio.open(source, 'w', driver='GTiff', height=2, width=2, count=1,
                               dtype='uint8', crs='EPSG:4326',
                               transform=from_origin(0, 5, 2.5, 2.5)) as dst:
                dst.write(data, 1)
            g = grid(source)
            entry = {'name': source.name, 'path': str(source), 'crc': 123,
                     'nominal_bounds': [0, 0, 5, 5], 'mask_flags': [['all_valid']], 'nodata': None}
            cache = directory / 'old188.npz'
            histogram = np.zeros(256, dtype='uint64')
            histogram[[0, 180, 188, 255]] = 1
            np.savez_compressed(
                cache, identity=f"native_pixel_center_counts_nominal_tile_clip_v1:{g['signature']}:123",
                bounds=[0, 2, 0, 2], upland=(data == 0).astype('uint32'),
                valid=np.ones(data.shape, dtype='uint32'), ocean=(data == 255).astype('uint32'),
                histogram=histogram, invalid_pixels=0, seconds=1.,
            )
            count_tile((entry, g, str(cache), 1))
            with np.load(cache) as z:
                np.testing.assert_array_equal(z['valid'], [[1, 0], [0, 1]])
                np.testing.assert_array_equal(z['unknown'], [[0, 0], [1, 0]])
                self.assertNotIn('reused_policy_migration', z.files)

    def test_validator_writes_json_for_ocean_unknown_and_nodata_cells(self):
        with tempfile.TemporaryDirectory() as directory:
            base = Path(directory)
            reference = base / 'methane.tif'
            with rasterio.open(reference, 'w', driver='GTiff', height=360, width=720, count=1,
                               dtype='float32', crs='EPSG:4326',
                               transform=from_origin(-180, 90, .5, .5)) as dst:
                dst.write(np.ones((360, 720), dtype='float32'), 1)
            g = grid(reference)
            shape = (g['height'], g['width'])
            counts = {name: np.ones(shape, dtype='uint32')
                      for name in ('upland_count', 'valid_count', 'source_count')}
            counts.update({name: np.zeros(shape, dtype='uint32')
                           for name in ('ocean_count', 'unknown_count')})

            def index(lat, lon):
                return int((90 - lat) / .5), int((lon + 180) / .5)

            ocean_cells = [index(0, -150), index(28, -15)]
            unknown_cell = index(63.919192, 57.081441)
            nodata_cell = (10, 10)
            uncovered_cell = (0, 0)
            for cell in [*ocean_cells, unknown_cell, nodata_cell, uncovered_cell]:
                counts['upland_count'][cell] = 0
                counts['valid_count'][cell] = 0
            for cell in ocean_cells:
                counts['ocean_count'][cell] = 1
            counts['unknown_count'][unknown_cell] = 1
            counts['source_count'][uncovered_cell] = 0
            uf, vf = fractions(counts['upland_count'], counts['valid_count'], counts['source_count'])
            output = base / 'upland_005deg/GWL_FCS30D_upland_fraction_2021_005deg.nc'
            output.parent.mkdir()
            with netcdf(output, g, [2021]) as f:
                f['upland_fraction'][0] = uf
                f['valid_fraction'][0] = vf
                for name, values in counts.items():
                    f[name][0] = values
            metadata = base / 'metadata'
            metadata.mkdir()
            (metadata / 'inventory_2021.json').write_text(json.dumps({'tiles': []}))

            def independent_counts(entries, target_grid, row, col):
                self.assertEqual(entries, [])
                return np.array([counts[name][row, col] for name in (
                    'upland_count', 'valid_count', 'source_count', 'ocean_count', 'unknown_count')],
                    dtype='uint64')

            with patch('gwl_upland_005deg.source_cell_counts', side_effect=independent_counts) as checker, \
                    patch('builtins.print'):
                report = validate(2021, base, reference)
            stored = json.loads((output.parent / 'qa_2021.json').read_text())
            self.assertEqual(report, stored)
            self.assertTrue(stored['passed_automatic_checks'])
            self.assertTrue(all(type(value) is bool for value in stored['checks'].values()))
            self.assertEqual(checker.call_count, len(stored['samples']))
            self.assertEqual(stored['pure_ocean_cells'], 2)
            self.assertEqual(stored['unknown_pixel_count'], 1)
            self.assertEqual(stored['excluded_only_cells'], 4)
            self.assertEqual(stored['methane_valid_without_source'], 1)
            self.assertTrue(all(item['pairs'] > 0 for item in stored['tile_seam_differences']))
            for cell in [*ocean_cells, unknown_cell, nodata_cell]:
                self.assertTrue(np.isnan(uf[cell]))
                self.assertEqual(float(vf[cell]), 0.)
            self.assertTrue(np.isnan(vf[uncovered_cell]))
            for sample in stored['samples']:
                if sample['kind'] == 'ocean':
                    self.assertIsNone(sample['fraction'])
                    self.assertEqual(sample['valid_fraction'], 0.)

    def test_unknown_valid_class_stops_processing(self):
        with tempfile.TemporaryDirectory() as directory:
            directory = Path(directory)
            source = directory / 'GWL_FCS30D_2020Maps_E0N5.tif'
            with rasterio.open(source, 'w', driver='GTiff', height=2, width=2, count=1,
                               dtype='uint8', crs='EPSG:4326',
                               transform=from_origin(0, 5, 2.5, 2.5)) as dst:
                dst.write(np.array([[0, 42], [255, 180]], dtype='uint8'), 1)
            g = grid(source)
            entry = {'name': source.name, 'path': str(source), 'crc': 1,
                     'nominal_bounds': [0, 0, 5, 5]}
            with self.assertRaisesRegex(ValueError, 'Undocumented valid classes'):
                count_tile((entry, g, str(directory / 'bad.npz'), 1))


if __name__ == '__main__':
    unittest.main()
