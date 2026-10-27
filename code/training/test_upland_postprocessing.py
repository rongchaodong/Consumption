"""Small file and numerical checks for optional GWL upland postprocessing."""

import hashlib
from pathlib import Path
import tempfile
import unittest

import netCDF4
import numpy as np
import rasterio
from rasterio.transform import from_origin
import xarray as xr

from upland_postprocessing import (
    assert_grid_alignment,
    clamp_mask_year,
    multiply_upland,
    postprocess_year,
)


class UplandPostprocessingTests(unittest.TestCase):
    transform = from_origin(-180.0, 90.0, 0.05, 0.05)

    def dataset(self):
        t = self.transform
        lat_edges = t.f + np.arange(3) * t.e
        lon_edges = t.c + np.arange(4) * t.a
        first = np.array([[1.0, 0.5, 0.25], [np.nan, 0.0, 0.75]], dtype=np.float32)
        last = np.array([[0.25, 1.0, 0.0], [0.5, np.nan, 1.0]], dtype=np.float32)
        fractions = np.concatenate([np.repeat(first[None], 22, axis=0), last[None]], axis=0)
        return xr.Dataset(
            data_vars={
                "upland_fraction": (("year", "lat", "lon"), fractions),
                "valid_fraction": (("year", "lat", "lon"), np.where(np.isfinite(fractions), 0.2, 0.0).astype(np.float32)),
                "source_count": (("year", "lat", "lon"), np.full(fractions.shape, 100, dtype=np.uint32)),
                "unknown_count": (("year", "lat", "lon"), (~np.isfinite(fractions)).astype(np.uint32)),
                "lat_bounds": (("lat", "nv"), np.column_stack([lat_edges[:-1], lat_edges[1:]])),
                "lon_bounds": (("lon", "nv"), np.column_stack([lon_edges[:-1], lon_edges[1:]])),
                "crs": xr.DataArray(np.int32(0), attrs={"epsg_code": "EPSG:4326", "grid_mapping_name": "latitude_longitude"}),
            },
            coords={
                "year": np.arange(2000, 2023, dtype=np.int32),
                "lat": t.f + (np.arange(2) + 0.5) * t.e,
                "lon": t.c + (np.arange(3) + 0.5) * t.a,
            },
            attrs={"reprojection": "None", "class_mapping": "0 upland; 180-187 non-upland; 188/255 excluded"},
        )

    def write_raster(self, path, values, transform=None):
        with rasterio.open(
            path, "w", driver="GTiff", height=2, width=3, count=1,
            dtype="float32", crs="EPSG:4326",
            transform=transform or self.transform, nodata=np.nan,
        ) as dst:
            dst.write(values.astype(np.float32), 1)

    def test_clamp_year_at_both_boundaries(self):
        for year, expected in [(1979, 2000), (1999, 2000), (2000, 2000), (2020, 2020),
                               (2022, 2022), (2023, 2022), (2025, 2022)]:
            with self.subTest(year=year):
                self.assertEqual(clamp_mask_year(year), expected)

    def test_continuous_signed_multiplication_and_nan_propagation(self):
        raw = np.array([[-4.0, -8.0, np.nan], [-12.0, 2.0, -6.0]], dtype=np.float32)
        fraction = np.array([[1.0, 0.5, 0.25], [np.nan, 0.0, 0.75]], dtype=np.float32)
        original_raw = raw.copy()
        original_fraction = fraction.copy()
        actual = multiply_upland(raw, fraction)
        expected = np.array([[-4.0, -4.0, np.nan], [np.nan, 0.0, -4.5]], dtype=np.float32)
        np.testing.assert_array_equal(actual, expected)
        np.testing.assert_array_equal(raw, original_raw)
        np.testing.assert_array_equal(fraction, original_fraction)

    def test_multiplication_rejects_misaligned_shape_and_invalid_fraction(self):
        raw = np.ones((2, 3), dtype=np.float32)
        with self.assertRaises(ValueError):
            multiply_upland(raw, np.ones((3, 2), dtype=np.float32))
        for value in (-0.1, 1.1):
            with self.subTest(fraction=value), self.assertRaises(ValueError):
                multiply_upland(raw, np.full(raw.shape, value, dtype=np.float32))

    def test_exact_alignment_accepts_reference_centers_and_bounds(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "raw.tif"
            mask = Path(directory) / "mask.nc"
            self.write_raster(path, np.ones((2, 3), dtype=np.float32))
            self.dataset().to_netcdf(mask)
            with rasterio.open(path) as source, netCDF4.Dataset(mask) as dataset:
                assert_grid_alignment(source, dataset)

    def test_shifted_and_reversed_coordinates_fail(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "raw.tif"
            self.write_raster(path, np.ones((2, 3), dtype=np.float32))
            cases = {
                "half_cell_longitude_shift": self.dataset().assign_coords(lon=self.dataset().lon.values + 0.025),
                "half_cell_latitude_shift": self.dataset().assign_coords(lat=self.dataset().lat.values + 0.025),
                "reversed_latitude": self.dataset().isel(lat=slice(None, None, -1)),
                "reversed_longitude": self.dataset().isel(lon=slice(None, None, -1)),
            }
            with rasterio.open(path) as source:
                for name, dataset in cases.items():
                    mask = Path(directory) / (name + ".nc")
                    dataset.to_netcdf(mask)
                    with self.subTest(case=name), netCDF4.Dataset(mask) as nc, self.assertRaises(ValueError):
                        assert_grid_alignment(source, nc)

    def test_shifted_raster_transform_fails(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "raw.tif"
            mask = Path(directory) / "mask.nc"
            self.write_raster(path, np.ones((2, 3), dtype=np.float32),
                              from_origin(-179.975, 90.0, 0.05, 0.05))
            self.dataset().to_netcdf(mask)
            with rasterio.open(path) as source, netCDF4.Dataset(mask) as nc, self.assertRaises(ValueError):
                assert_grid_alignment(source, nc)

    def test_shifted_bounds_fail_even_with_identical_centers(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "raw.tif"
            self.write_raster(path, np.ones((2, 3), dtype=np.float32))
            with rasterio.open(path) as source:
                for axis in ("lat", "lon"):
                    dataset = self.dataset()
                    original_centers = dataset[axis].values.copy()
                    dataset[axis + "_bounds"] = dataset[axis + "_bounds"] + 0.025
                    np.testing.assert_array_equal(dataset[axis].values, original_centers)
                    mask = Path(directory) / (axis + "_bounds_shift.nc")
                    dataset.to_netcdf(mask)
                    with self.subTest(axis=axis), netCDF4.Dataset(mask) as nc, self.assertRaises(ValueError):
                        assert_grid_alignment(source, nc)

    def test_processed_directory_cannot_be_raw_directory(self):
        with tempfile.TemporaryDirectory() as directory:
            base = Path(directory)
            raw_dir = base / "raw"
            raw_dir.mkdir()
            mask = base / "upland.nc"
            self.dataset().to_netcdf(mask)
            for model in ("lstm", "lstm_alphaearth_unet"):
                self.write_raster(raw_dir / f"Global_CH4_Map_{model}_2000_005deg_ynorm.tif",
                                  -np.ones((2, 3), dtype=np.float32))
            before = {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in raw_dir.iterdir()}
            with self.assertRaises(ValueError):
                postprocess_year(2000, upland_path=mask, raw_dir=raw_dir, output_dir=raw_dir)
            after = {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in raw_dir.iterdir()}
            self.assertEqual(before, after)

    def test_file_postprocessing_preserves_raw_and_uses_clamped_mask_year(self):
        raw = np.array([[-4.0, -8.0, np.nan], [-12.0, 2.0, -6.0]], dtype=np.float32)
        with tempfile.TemporaryDirectory() as directory:
            base = Path(directory)
            raw_dir = base / "raw"
            raw_dir.mkdir()
            mask = base / "upland.nc"
            dataset = self.dataset()
            dataset.to_netcdf(mask)
            families = (
                "Global_CH4_Map_lstm",
                "Global_CH4_Map_lstm_alphaearth_unet",
                "Global_CH4_Map_lstm_alphaearth_v3",
            )
            diagnostics = (
                "Global_CH4_Residual_unet",
                "Global_CH4_Gate_unet",
                "Global_CH4_MaxAbsResidual_unet",
                "Global_CH4_MaxGate_unet",
                "Global_CH4_Residual_v3",
            )
            for year in (1979, 2025):
                for index, family in enumerate(families):
                    self.write_raster(raw_dir / f"{family}_{year}_005deg_ynorm.tif", raw * (index + 1))
                for diagnostic in diagnostics:
                    self.write_raster(raw_dir / f"{diagnostic}_{year}_005deg_ynorm.tif",
                                      np.full((2, 3), 0.8, dtype=np.float32))
            before = {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in raw_dir.glob("*.tif")}
            for year, mask_year in ((1979, 2000), (2025, 2022)):
                output_dir = base / f"processed_{year}"
                postprocess_year(year, upland_path=mask, raw_dir=raw_dir, output_dir=output_dir,
                                 review=False, plot_png=False)
                outputs = list(output_dir.glob("*.tif"))
                self.assertEqual(len(outputs), len(families))
                fraction = dataset.upland_fraction.sel(year=mask_year).values
                for index, family in enumerate(families):
                    matches = [p for p in outputs if p.name.startswith(f"{family}_{year}_")]
                    self.assertEqual(len(matches), 1)
                    with rasterio.open(matches[0]) as processed:
                        np.testing.assert_array_equal(processed.read(1), raw * (index + 1) * fraction)
                        self.assertEqual(processed.transform, self.transform)
                        self.assertEqual(processed.crs, rasterio.crs.CRS.from_epsg(4326))
                        self.assertTrue(np.isnan(processed.nodata))
                        self.assertEqual(processed.tags()["upland_mask_year"], str(mask_year))
                        self.assertEqual(processed.tags()["postprocessing_formula"], "raw_uptake * upland_fraction")
                self.assertFalse(any("Gate" in p.name or "Residual" in p.name for p in outputs))
            after = {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in raw_dir.glob("*.tif")}
            self.assertEqual(before, after)


if __name__ == "__main__":
    unittest.main()
