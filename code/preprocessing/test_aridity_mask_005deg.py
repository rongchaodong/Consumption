"""Threshold, original-input validity, spherical area, grid and selective download checks."""

import io
from pathlib import Path
import tempfile
import unittest
from unittest.mock import MagicMock, patch
import zipfile

import numpy as np
import rasterio
from rasterio.transform import from_origin
from rasterio.windows import Window

from aridity_mask_005deg import aggregate_binary, build_mask, download_ai, AI_NAME


class AridityMaskTests(unittest.TestCase):
    def test_threshold_equality_zero_saturation_and_nodata(self):
        raw = np.full((6, 18), 65535, np.uint16)
        valid = np.zeros(raw.shape, bool)
        raw[0, :4] = [0, 299, 300, 301]
        valid[0, :4] = True
        valid[:, 12:] = True  # 65535 is valid saturated humid AI, unless flagged missing.
        result = aggregate_binary(raw, valid, from_origin(0, 60, 1/120, 1/120))
        np.testing.assert_array_equal(result, [[.5, np.nan, 1.]])

    def test_polar_area_weights_match_independent_pixel_integral(self):
        raw = np.zeros((6, 6), np.uint16)
        raw[0] = 300
        transform = from_origin(0, 89.95, 1/120, 1/120)
        numerator = denominator = 0.
        for row in range(6):
            north = np.deg2rad(transform.f + row * transform.e)
            south = np.deg2rad(transform.f + (row + 1) * transform.e)
            for col in range(6):
                area = np.sin(north) - np.sin(south)
                denominator += area
                if raw[row, col] >= 300:
                    numerator += area
        fraction = aggregate_binary(raw, np.ones(raw.shape, bool), transform)[0, 0]
        self.assertAlmostEqual(float(fraction), numerator/denominator, places=7)
        self.assertGreater(abs(fraction - 1/6), .01)

    def write_raster(self, path, values, transform, nodata=None):
        with rasterio.open(path, "w", driver="GTiff", height=values.shape[0], width=values.shape[1],
                           count=1, dtype=values.dtype, crs="EPSG:4326", transform=transform,
                           nodata=nodata) as target:
            target.write(values, 1)

    def test_global_alignment_missing_extent_and_original_input_footprint(self):
        with tempfile.TemporaryDirectory() as temporary:
            directory = Path(temporary)
            reference, ai, footprint, output = [directory / n for n in ("reference.tif", "ai.tif", "valid.tif", "mask.tif")]
            transform = from_origin(0, 60, 1/120, 1/120)
            with rasterio.open(reference, "w", driver="GTiff", height=3600, width=7200, count=1,
                               dtype="float32", crs="EPSG:4326", transform=from_origin(-180, 90, .05, .05),
                               nodata=np.nan, tiled=True):
                pass
            raw = np.full((12, 12), 600, np.uint16)
            raw[6:, 6:] = 0  # Untagged source background must not become valid hyper-arid area.
            raw[0, :4] = [0, 299, 300, 301]  # Real land zero must remain valid.
            valid = np.ones(raw.shape, np.uint8)
            valid[6:, 6:] = 0
            self.write_raster(ai, raw, transform)
            self.write_raster(footprint, valid, transform, nodata=0)
            build_mask(ai, reference, output, validity_path=footprint)
            with rasterio.open(output) as result, rasterio.open(reference) as ref:
                self.assertEqual((result.shape, result.crs, result.transform), (ref.shape, ref.crs, ref.transform))
                self.assertTrue(np.isnan(result.nodata))
                self.assertTrue(np.isnan(result.read(1, window=Window(0, 0, 1, 1))).all())
                expected = aggregate_binary(raw, valid.astype(bool), transform)
                np.testing.assert_array_equal(result.read(1, window=Window(3600, 600, 2, 2)), expected)
                self.assertEqual(result.tags()["native_valid"], "108")
                self.assertEqual(result.tags()["native_hyper_arid"], "2")
            shifted = directory / "shifted.tif"
            self.write_raster(shifted, valid, from_origin(.0041666667, 60, 1/120, 1/120), nodata=0)
            with self.assertRaisesRegex(ValueError, "footprint must match"):
                build_mask(ai, reference, directory / "bad.tif", validity_path=shifted)
            self.assertFalse((directory / "bad.tif.part").exists())

    def test_only_annual_ai_zip_member_is_downloaded_and_crc_checked(self):
        data = np.random.default_rng(42).bytes(16000)
        buffer = io.BytesIO()
        with zipfile.ZipFile(buffer, "w", compression=zipfile.ZIP_DEFLATED) as archive:
            archive.writestr("annual/et0.tif", np.random.default_rng(0).bytes(240000))
            archive.writestr("annual/" + AI_NAME, data)
        archive_bytes = buffer.getvalue()
        ranges = []

        class Response:
            def __init__(self, start=None, end=None):
                self.status_code = 206
                self.headers = {"Content-Range": f"bytes {start}-{end}/{len(archive_bytes)}"}
                self.content = archive_bytes[start:end+1] if start is not None else b""

            def raise_for_status(self):
                pass

            def json(self):
                return {"files": [{"id": 56300327, "name": "annual.zip", "size": len(archive_bytes)}]}

            def iter_content(self, size):
                yield self.content

            def __enter__(self):
                return self

            def __exit__(self, *args):
                pass

        def fetch(url, **kwargs):
            if "headers" not in kwargs:
                return Response()
            start, end = map(int, kwargs["headers"]["Range"].removeprefix("bytes=").split("-"))
            ranges.append((start, end))
            return Response(start, end)

        session = MagicMock()
        session.__enter__.return_value = session
        session.get.side_effect = fetch
        with tempfile.TemporaryDirectory() as directory, patch("aridity_mask_005deg.requests.Session", return_value=session):
            path = download_ai(directory)
            self.assertEqual(path.read_bytes(), data)
            self.assertLess(sum(b-a+1 for a, b in ranges), len(archive_bytes)//2)
            path.write_bytes(data[:-1])
            with self.assertRaisesRegex(ValueError, "differs from published"):
                download_ai(directory)


if __name__ == "__main__":
    unittest.main()
