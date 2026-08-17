"""Stream 2020 global inference on the native 0.05-degree AlphaEarth grid."""

from pathlib import Path

import cartopy.crs as ccrs
import cartopy.feature as cfeature
import matplotlib.pyplot as plt
import numpy as np
import rasterio
from rasterio.windows import Window
import torch
import xarray as xr

from alpha_earth import Base_LSTM, LSTM_AlphaEarth_v3
from config import Config


ROOT = Path(__file__).resolve().parents[2]
DRIVER_DIR = ROOT / "Dataset/driver"
VRT = ROOT / "Dataset/AlphaEarthEmbedding/AlphaEarth_64D_2020_0p05deg_mean.vrt"
OUTPUT_DIR = Path(__file__).resolve().parent / "extrapolation_maps"
YEAR = 2020

STATIC = [
    "clelev", "Clay", "Sand", "Silt", "cltveg", "Ph", "Bd",
    "vegetation_type_11", "climatetype", "SOC",
]
CLIMATE = ["PREC", "SOLR", "TAIR", "VAPR"]


def load_array(path, variable):
    with xr.open_dataset(path) as dataset:
        return dataset[variable].values.astype(np.float32)


def load_year_value(path, year):
    with open(path) as file:
        values = {int(line.split()[0]): float(line.split()[1]) for line in file}
    return values[year]


def load_inputs():
    static = np.stack(
        [load_array(DRIVER_DIR / f"{name}.nc", name) for name in STATIC],
        axis=-1,
    )
    climate = np.stack(
        [
            load_array(DRIVER_DIR / f"monthly_ERA5_{name}_{YEAR}.nc", name)
            for name in CLIMATE
        ],
        axis=-1,
    )

    with xr.open_dataset(DRIVER_DIR / "ERA5_monthly_SM_layer1_1979_2025.nc") as dataset:
        soil = dataset["swvl1"].sel(valid_time=str(YEAR)).values.astype(np.float32)
        soil_lat = dataset.indexes["latitude"]
        soil_lon = dataset.indexes["longitude"]

    data_dir = ROOT / "data_processed/chamber/all"
    x = np.concatenate(
        [np.load(data_dir / "train_data_x.npy"), np.load(data_dir / "test_data_x.npy")]
    )
    y = np.concatenate(
        [np.load(data_dir / "train_data_y.npy"), np.load(data_dir / "test_data_y.npy")]
    )
    x_mean = np.nanmean(x, axis=(0, 1)).astype(np.float32)[3:]
    x_std = np.nanstd(x, axis=(0, 1)).astype(np.float32)[3:]
    y_mean = np.nanmean(y, axis=0).astype(np.float32)
    y_std = np.nanstd(y, axis=0).astype(np.float32)

    valid = np.isfinite(static).all(axis=-1) & np.isfinite(climate).all(axis=(2, 3))
    return static, climate, soil, soil_lat, soil_lon, valid, x_mean, x_std, y_mean, y_std


def load_models(config):
    base = Base_LSTM(config).to(config.device)
    base.load_state_dict(torch.load(
        ROOT / "code/model_save/lstm/chamber_all_baseline.pth",
        map_location=config.device,
        weights_only=True,
    ))
    residual = LSTM_AlphaEarth_v3(config, use_spatial_attn=False).to(config.device)
    residual.load_state_dict(torch.load(
        ROOT / "code/model_save/alpha/chamber_all_base_alpha_005deg_residual.pth",
        map_location=config.device,
        weights_only=True,
    ))
    base.eval()
    residual.eval()
    return base, residual


def save_geotiff(path, values, crs, transform):
    with rasterio.open(
        path,
        "w",
        driver="GTiff",
        width=values.shape[1],
        height=values.shape[0],
        count=1,
        dtype="float32",
        crs=crs,
        transform=transform,
        nodata=np.nan,
        tiled=True,
        blockxsize=256,
        blockysize=256,
        compress="deflate",
        predictor=3,
        BIGTIFF="IF_SAFER",
    ) as output:
        output.write(values, 1)


def plot_map(values, title, path, cmap, vmin, vmax):
    figure = plt.figure(figsize=(14, 7))
    axis = plt.axes(projection=ccrs.Robinson())
    axis.coastlines(resolution="110m", linewidth=0.5)
    axis.add_feature(cfeature.BORDERS, linewidth=0.3, linestyle=":")
    image = axis.imshow(
        values,
        origin="upper",
        extent=(-180, 180, -90, 90),
        transform=ccrs.PlateCarree(),
        cmap=cmap,
        vmin=vmin,
        vmax=vmax,
        interpolation="nearest",
        regrid_shape=2000,
    )
    colorbar = plt.colorbar(image, ax=axis, orientation="horizontal", pad=0.05, shrink=0.6)
    colorbar.set_label(r"CH$_4$ Flux (mg m$^{-2}$ day$^{-1}$)")
    plt.title(title)
    plt.savefig(path, dpi=300, bbox_inches="tight")
    plt.close(figure)


def run():
    config = Config()
    if config.device.type == "cpu":
        torch.set_num_threads(8)
    base_model, residual_model = load_models(config)
    (
        static, climate, soil, soil_lat, soil_lon, coarse_valid,
        x_mean, x_std, y_mean, y_std,
    ) = load_inputs()

    height, width = 3600, 7200
    latitudes = 90.0 - (np.arange(height) + 0.5) * 0.05
    longitudes = -180.0 + (np.arange(width) + 0.5) * 0.05

    # Match chamber preprocessing for the 0.5-degree drivers.
    coarse_rows = np.rint((latitudes + 90.0) * 2.0).astype(int).clip(0, 359)
    coarse_cols = np.rint((longitudes + 180.0) * 2.0).astype(int).clip(0, 719)

    # Chamber training samples native 0.25-degree ERA5 soil moisture by coordinate.
    soil_rows = soil_lat.get_indexer(latitudes, method="nearest")
    soil_lons = np.where(longitudes < 0, longitudes + 360.0, longitudes)
    soil_cols = soil_lon.get_indexer(soil_lons, method="nearest")

    base_map = np.full((height, width), np.nan, dtype=np.float32)
    final_map = np.full((height, width), np.nan, dtype=np.float32)
    delta_map = np.full((height, width), np.nan, dtype=np.float32)

    x_mean = x_mean[None, None, :]
    x_std = x_std[None, None, :]
    y_mean_t = torch.from_numpy(y_mean).to(config.device)
    y_std_t = torch.from_numpy(y_std).to(config.device)
    ch4 = load_year_value(DRIVER_DIR / "ch4-1979-2025.txt", YEAR)
    co2 = load_year_value(DRIVER_DIR / "kco21979-2025.txt", YEAR)

    tile_height, tile_width, model_batch = 128, 1024, 8192
    predicted = 0
    with rasterio.open(VRT) as source, torch.inference_mode():
        for row_start in range(0, height, tile_height):
            row_end = min(row_start + tile_height, height)
            fine_rows = np.arange(row_start, row_end)
            driver_rows = coarse_rows[fine_rows]
            sm_rows = soil_rows[fine_rows]

            for col_start in range(0, width, tile_width):
                col_end = min(col_start + tile_width, width)
                fine_cols = np.arange(col_start, col_end)
                driver_cols = coarse_cols[fine_cols]
                sm_cols = soil_cols[fine_cols]
                window = Window(col_start, row_start, col_end - col_start, row_end - row_start)
                alphaearth = source.read(window=window, masked=True).filled(np.nan).astype(np.float32)

                valid = coarse_valid[driver_rows[:, None], driver_cols[None, :]]
                valid &= np.isfinite(alphaearth).all(axis=0)
                local_rows, local_cols = np.where(valid)
                if not len(local_rows):
                    continue

                global_rows = fine_rows[local_rows]
                global_cols = fine_cols[local_cols]
                rows_05 = driver_rows[local_rows]
                cols_05 = driver_cols[local_cols]

                drivers = np.empty((len(local_rows), 12, 17), dtype=np.float32)
                drivers[:, :, :10] = static[rows_05, cols_05, None, :]
                drivers[:, :, 10] = ch4
                drivers[:, :, 11] = co2
                drivers[:, :, 12:16] = climate[rows_05, cols_05]
                drivers[:, :, 16] = soil[:, sm_rows[local_rows], sm_cols[local_cols]].T
                drivers = (drivers - x_mean) / x_std
                embeddings = alphaearth[:, local_rows, local_cols].T[:, None, :]

                base_values = np.empty(len(local_rows), dtype=np.float32)
                delta_values = np.empty(len(local_rows), dtype=np.float32)
                for start in range(0, len(local_rows), model_batch):
                    end = min(start + model_batch, len(local_rows))
                    x_batch = torch.from_numpy(drivers[start:end]).to(config.device)
                    ae_batch = torch.from_numpy(embeddings[start:end]).to(config.device)
                    _, base_norm = base_model(x_batch)
                    _, delta_norm = residual_model(base_norm, ae_batch)
                    base_values[start:end] = (
                        base_norm * y_std_t + y_mean_t
                    ).mean(dim=1).cpu().numpy()
                    delta_values[start:end] = (
                        delta_norm * y_std_t
                    ).mean(dim=1).cpu().numpy()

                base_map[global_rows, global_cols] = base_values
                delta_map[global_rows, global_cols] = delta_values
                final_map[global_rows, global_cols] = base_values + delta_values
                predicted += len(local_rows)

            print(f"Finished rows {row_start}:{row_end}; predicted {predicted:,} cells")

        crs, transform = source.crs, source.transform

    OUTPUT_DIR.mkdir(exist_ok=True)
    base_tif = OUTPUT_DIR / f"Global_CH4_Map_lstm_{YEAR}_005deg.tif"
    final_tif = OUTPUT_DIR / f"Global_CH4_Map_lstm_alphaearth_v3_{YEAR}_005deg.tif"
    delta_tif = OUTPUT_DIR / f"Global_CH4_Residual_v3_{YEAR}_005deg.tif"
    save_geotiff(base_tif, base_map, crs, transform)
    save_geotiff(final_tif, final_map, crs, transform)
    save_geotiff(delta_tif, delta_map, crs, transform)

    valid = np.isfinite(final_map)
    scale_values = np.concatenate([base_map[valid], final_map[valid]])
    vmin, vmax = np.percentile(scale_values, [2, 98])
    delta_limit = np.percentile(np.abs(delta_map[valid]), 99)

    dlat = dlon = np.deg2rad(0.05)
    lat_rad = np.deg2rad(latitudes)
    area = 6371000.0 ** 2 * dlon * (
        np.sin(lat_rad + dlat / 2) - np.sin(lat_rad - dlat / 2)
    )
    base_budget = np.nansum(base_map * area[:, None]) * 365e-15
    final_budget = np.nansum(final_map * area[:, None]) * 365e-15

    plot_map(
        base_map,
        f"Global CH4 Flux - {YEAR} | Base LSTM | {base_budget:.2f} Tg CH4/yr",
        OUTPUT_DIR / f"Global_CH4_Map_lstm_{YEAR}_005deg.png",
        "Blues_r", vmin, vmax,
    )
    plot_map(
        final_map,
        f"Global CH4 Flux - {YEAR} | Base + 0.05-degree AlphaEarth Residual | {final_budget:.2f} Tg CH4/yr",
        OUTPUT_DIR / f"Global_CH4_Map_lstm_alphaearth_v3_{YEAR}_005deg.png",
        "Blues_r", vmin, vmax,
    )
    plot_map(
        delta_map,
        f"Global CH4 Residual - {YEAR} | Final - Base",
        OUTPUT_DIR / f"Global_CH4_Residual_v3_{YEAR}_005deg.png",
        "RdBu_r", -delta_limit, delta_limit,
    )

    absolute_delta = np.abs(delta_map[valid])
    print(f"Valid 0.05-degree cells: {valid.sum():,}")
    print(f"Base budget: {base_budget:.4f} Tg CH4/yr")
    print(f"Final budget: {final_budget:.4f} Tg CH4/yr")
    print(f"Budget difference: {final_budget - base_budget:.4f} Tg CH4/yr")
    print(
        "Annual |residual|: "
        f"mean={absolute_delta.mean():.6f}, "
        f"p95={np.percentile(absolute_delta, 95):.6f}, "
        f"max={absolute_delta.max():.6f} mg m-2 day-1"
    )
    print(f"Maps saved in {OUTPUT_DIR}")


if __name__ == "__main__":
    run()
