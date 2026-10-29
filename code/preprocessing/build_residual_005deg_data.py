"""Build yearly drivers and chamber locations on the AlphaEarth 0.05° grid."""

import argparse
from pathlib import Path

import numpy as np
import rasterio
import xarray as xr


ROOT = Path(__file__).resolve().parents[2]
DRIVER_DIR = ROOT / "Dataset/driver"
AE_DIR = ROOT / "Dataset/AlphaEarthEmbedding"
CHAMBER_DIR = ROOT / "data_processed/chamber/all"
ERA5_DIR = ROOT.parent / "data_processed"
OUTPUT_DIR = ROOT / "data_processed/residual_005deg_era5"

HEIGHT, WIDTH = 3600, 7200
RESOLUTION = 0.05
COARSE_LATITUDE = np.arange(-89.75, 90, 0.5)
COARSE_LONGITUDE = np.arange(-179.75, 180, 0.5)
STATIC = [
    "clelev", "Clay", "Sand", "Silt", "cltveg", "Ph", "Bd",
    "vegetation_type_11", "climatetype", "SOC",
]
CLIMATE = ["PREC", "SOLR", "TAIR", "VAPR"]
DRIVER_NAMES = STATIC + ["CH4", "CO2"] + CLIMATE + ["SM"]
STATIC_AE = AE_DIR / "AlphaEarth_64D_2017_2025_0p05deg_temporal_mean.tif"


def alphaearth_path(year):
    if year < 2017:
        return STATIC_AE
    return AE_DIR / f"AlphaEarth_64D_{year}_0p05deg_mean.vrt"


def load_array(path, variable):
    with xr.open_dataset(path) as dataset:
        return dataset[variable].values.astype(np.float32)


def load_era5(year, variable):
    name = "soil" if variable == "SM" else variable
    path = ERA5_DIR / f"monthly_ERA5_{name}_{year}.nc"
    with xr.open_dataset(path) as dataset:
        values = dataset[variable]
        np.testing.assert_array_equal(dataset.latitude.values, COARSE_LATITUDE)
        np.testing.assert_array_equal(dataset.longitude.values, COARSE_LONGITUDE)
        if (values.dims != ("latitude", "longitude", "time")
                or not np.array_equal(dataset.time.dt.month.values, np.arange(1, 13))
                or not np.all(dataset.time.dt.year.values == year)):
            raise ValueError(f"Expected January–December on the unified 0.5° grid: {path}")
        return values.values.astype(np.float32)


def load_year_value(path, year):
    with open(path) as file:
        values = {int(line.split()[0]): float(line.split()[1]) for line in file}
    return values[year]


def chamber_data():
    train_x = np.load(CHAMBER_DIR / "train_data_x.npy")
    train_y = np.load(CHAMBER_DIR / "train_data_y.npy")
    test_x = np.load(CHAMBER_DIR / "test_data_x.npy")
    test_y = np.load(CHAMBER_DIR / "test_data_y.npy")
    x = np.concatenate([train_x, test_x])
    y = np.concatenate([train_y, test_y]).astype(np.float32)
    split = np.concatenate([
        np.zeros(len(train_x), dtype=np.int8),
        np.ones(len(test_x), dtype=np.int8),
    ])
    return x, y, split


def write_chamber(year, vrt_path, x, y, split, output_dir=OUTPUT_DIR):
    years = 1950 + (np.rint(x[:, 0, 0]).astype(int) - 1) // 12
    keep = years == year

    with rasterio.open(vrt_path) as source:
        locations = [
            source.index(float(lon), float(lat))
            for lat, lon in x[keep, 0, 1:3]
        ]
    rows = np.asarray([row for row, _ in locations], dtype=np.int32)
    cols = np.asarray([col for _, col in locations], dtype=np.int32)
    latitude = x[keep, 0, 1]
    coarse_row = (latitude + 90) * 2
    # Raster rows descend southwards; an exact coarse boundary belongs north,
    # matching chamber.ipynb's floor lookup on the ascending 0.5° grid.
    boundary = ((latitude > -90) & (latitude < 90)
                & (coarse_row == np.floor(coarse_row)))
    south_side = 359 - rows // 10 < np.floor(coarse_row)
    rows[boundary & south_side] -= 1
    rows = rows.clip(0, HEIGHT - 1)
    cols = cols.clip(0, WIDTH - 1)

    np.savez(
        output_dir / f"chamber_{year}.npz",
        row=rows,
        col=cols,
        latitude=x[keep, 0, 1],
        longitude=x[keep, 0, 2],
        labels=y[keep],
        split=split[keep],
    )


def write_stats(x, y, output_dir=OUTPUT_DIR):
    x_for_stats = x.astype(np.float32)
    np.savez(
        output_dir / "normalization_all.npz",
        x_mean=np.nanmean(x_for_stats, axis=(0, 1))[3:],
        x_std=np.nanstd(x_for_stats, axis=(0, 1))[3:],
        y_mean=np.nanmean(y, axis=0),
        y_std=np.nanstd(y, axis=0),
        driver_names=np.asarray(DRIVER_NAMES),
    )


def write_drivers(year, output_dir=OUTPUT_DIR):
    static = np.stack(
        [load_array(DRIVER_DIR / f"{name}.nc", name) for name in STATIC],
        axis=-1,
    )
    climate = np.stack(
        [load_era5(year, name) for name in CLIMATE],
        axis=-1,
    )
    soil = load_era5(year, "SM").transpose(2, 0, 1)

    ch4 = load_year_value(DRIVER_DIR / "ch4-1979-2025.txt", year)
    co2 = load_year_value(DRIVER_DIR / "kco21979-2025.txt", year)

    coarse = np.empty((360, 720, 12, 16), dtype=np.float32)
    coarse[:, :, :, :10] = static[:, :, None, :]
    coarse[:, :, :, 10] = ch4
    coarse[:, :, :, 11] = co2
    coarse[:, :, :, 12:16] = climate

    np.save(output_dir / f"coarse_drivers_{year}.npy", coarse)
    np.save(output_dir / f"soil_moisture_{year}.npy", soil)
    print(f"Saved coarse drivers {coarse.shape} and soil moisture {soil.shape}", flush=True)


def write_grid(output_dir=OUTPUT_DIR):
    np.savez(
        output_dir / "grid.npz",
        height=HEIGHT,
        width=WIDTH,
        resolution=RESOLUTION,
        transform=np.asarray([RESOLUTION, 0, -180, 0, -RESOLUTION, 90]),
        coarse_latitude=COARSE_LATITUDE,
        coarse_longitude=COARSE_LONGITUDE,
        soil_latitude=COARSE_LATITUDE,
        soil_longitude=COARSE_LONGITUDE,
    )


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--years", type=int, nargs="+", default=list(range(1979, 2026)))
    parser.add_argument("--output-dir", type=Path, default=OUTPUT_DIR)
    args = parser.parse_args()

    args.output_dir.mkdir(parents=True, exist_ok=True)
    x, y, split = chamber_data()
    write_stats(x, y, args.output_dir)
    write_grid(args.output_dir)
    sample_years = 1950 + (np.rint(x[:, 0, 0]).astype(int) - 1) // 12
    for year in args.years:
        write_chamber(year, alphaearth_path(year), x, y, split, args.output_dir)
        write_drivers(year, args.output_dir)
        print(f"Saved {(sample_years == year).sum()} chamber site-years for {year}", flush=True)
    print(f"Saved residual-downscaling data in {args.output_dir}", flush=True)


if __name__ == "__main__":
    main()
