"""Build 2020 drivers and chamber locations on the AlphaEarth 0.05° grid."""

import argparse
from pathlib import Path

import numpy as np
import rasterio
import xarray as xr


ROOT = Path(__file__).resolve().parents[2]
DRIVER_DIR = ROOT / "Dataset/driver"
AE_DIR = ROOT / "Dataset/AlphaEarthEmbedding"
CHAMBER_DIR = ROOT / "data_processed/chamber/all"
OUTPUT_DIR = ROOT / "data_processed/residual_005deg"

HEIGHT, WIDTH = 3600, 7200
RESOLUTION = 0.05
STATIC = [
    "clelev", "Clay", "Sand", "Silt", "cltveg", "Ph", "Bd",
    "vegetation_type_11", "climatetype", "SOC",
]
CLIMATE = ["PREC", "SOLR", "TAIR", "VAPR"]
DRIVER_NAMES = STATIC + ["CH4", "CO2"] + CLIMATE + ["SM"]


def load_array(path, variable):
    with xr.open_dataset(path) as dataset:
        return dataset[variable].values.astype(np.float32)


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


def write_chamber_and_stats(year, vrt_path):
    x, y, split = chamber_data()
    years = 1950 + (np.rint(x[:, 0, 0]).astype(int) - 1) // 12
    keep = years == year

    with rasterio.open(vrt_path) as source:
        rows, cols = zip(*[
            source.index(float(lon), float(lat))
            for lat, lon in x[keep, 0, 1:3]
        ])

    np.savez(
        OUTPUT_DIR / f"chamber_{year}.npz",
        row=np.asarray(rows, dtype=np.int32),
        col=np.asarray(cols, dtype=np.int32),
        latitude=x[keep, 0, 1],
        longitude=x[keep, 0, 2],
        labels=y[keep],
        split=split[keep],
    )
    x_for_stats = x.astype(np.float32)
    np.savez(
        OUTPUT_DIR / "normalization_all.npz",
        x_mean=np.nanmean(x_for_stats, axis=(0, 1))[3:],
        x_std=np.nanstd(x_for_stats, axis=(0, 1))[3:],
        y_mean=np.nanmean(y, axis=0),
        y_std=np.nanstd(y, axis=0),
        driver_names=np.asarray(DRIVER_NAMES),
    )
    print(f"Saved {keep.sum()} chamber site-years for {year}")


def write_drivers(year):
    static = np.stack(
        [load_array(DRIVER_DIR / f"{name}.nc", name) for name in STATIC],
        axis=-1,
    )
    climate = np.stack(
        [
            load_array(DRIVER_DIR / f"monthly_ERA5_{name}_{year}.nc", name)
            for name in CLIMATE
        ],
        axis=-1,
    )
    with xr.open_dataset(DRIVER_DIR / "ERA5_monthly_SM_layer1_1979_2025.nc") as dataset:
        soil = dataset["swvl1"].sel(valid_time=str(year)).values.astype(np.float32)
        soil_latitude = dataset["latitude"].values
        soil_longitude = dataset["longitude"].values

    ch4 = load_year_value(DRIVER_DIR / "ch4-1979-2025.txt", year)
    co2 = load_year_value(DRIVER_DIR / "kco21979-2025.txt", year)

    coarse = np.empty((360, 720, 12, 16), dtype=np.float32)
    coarse[:, :, :, :10] = static[:, :, None, :]
    coarse[:, :, :, 10] = ch4
    coarse[:, :, :, 11] = co2
    coarse[:, :, :, 12:16] = climate

    np.save(OUTPUT_DIR / f"coarse_drivers_{year}.npy", coarse)
    np.save(OUTPUT_DIR / f"soil_moisture_{year}.npy", soil)
    np.savez(
        OUTPUT_DIR / "grid.npz",
        height=HEIGHT,
        width=WIDTH,
        resolution=RESOLUTION,
        transform=np.asarray([RESOLUTION, 0, -180, 0, -RESOLUTION, 90]),
        soil_latitude=soil_latitude,
        soil_longitude=soil_longitude,
    )
    print(f"Saved coarse drivers {coarse.shape} and soil moisture {soil.shape}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--year", type=int, default=2020)
    args = parser.parse_args()

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    vrt = AE_DIR / f"AlphaEarth_64D_{args.year}_0p05deg_mean.vrt"
    write_chamber_and_stats(args.year, vrt)
    write_drivers(args.year)
    print(f"Saved residual-downscaling data in {OUTPUT_DIR}")


if __name__ == "__main__":
    main()
