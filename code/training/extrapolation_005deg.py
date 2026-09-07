"""Stream global inference on the native 0.05-degree AlphaEarth grid."""

import argparse
import csv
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
from train_residual_downscaler import ResidualUNetDownscaler, base_lstm_for_tiles


ROOT = Path(__file__).resolve().parents[2]
DRIVER_DIR = ROOT / "Dataset/driver"
VRT = ROOT / "Dataset/AlphaEarthEmbedding/AlphaEarth_64D_2020_0p05deg_mean.vrt"
AE_DIR = ROOT / "Dataset/AlphaEarthEmbedding"
STATIC_AE = AE_DIR / "AlphaEarth_64D_2017_2025_0p05deg_temporal_mean.tif"
UNET_CHECKPOINT = (
    ROOT / "code/model_save/residual_unet/"
    "residual_downscaler_005deg_history_static_ae_ynorm.pth"
)
OUTPUT_DIR = Path(__file__).resolve().parent / "extrapolation_maps/static_ae_history"
YEAR = 2020

STATIC = [
    "clelev", "Clay", "Sand", "Silt", "cltveg", "Ph", "Bd",
    "vegetation_type_11", "climatetype", "SOC",
]
CLIMATE = ["PREC", "SOLR", "TAIR", "VAPR"]


def alphaearth_path(year):
    if year < 2017:
        return STATIC_AE
    return AE_DIR / f"AlphaEarth_64D_{year}_0p05deg_mean.vrt"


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

    stats = np.load(ROOT / "data_processed/residual_005deg/normalization_all.npz")
    x_mean = stats["x_mean"].astype(np.float32)
    x_std = stats["x_std"].astype(np.float32)
    y_mean = stats["y_mean"].astype(np.float32)
    y_std = stats["y_std"].astype(np.float32)

    valid = np.isfinite(static).all(axis=-1) & np.isfinite(climate).all(axis=(2, 3))
    return static, climate, soil, soil_lat, soil_lon, valid, x_mean, x_std, y_mean, y_std


def load_models(config):
    base = Base_LSTM(config).to(config.device)
    base.load_state_dict(torch.load(
        ROOT / "code/model_save/lstm/chamber_all_baseline_ynorm.pth",
        map_location=config.device,
        weights_only=True,
    ))
    residual = LSTM_AlphaEarth_v3(config, use_spatial_attn=False).to(config.device)
    residual.load_state_dict(torch.load(
        ROOT / "code/model_save/alpha/chamber_all_base_alpha_005deg_residual_ynorm.pth",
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


def plot_map(values, title, path, cmap, vmin, vmax, colorbar_label=None):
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
    colorbar.set_label(
        colorbar_label or r"CH$_4$ Flux (mg m$^{-2}$ day$^{-1}$)"
    )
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
                    _, base_pred = base_model(x_batch)
                    _, delta = residual_model(base_pred, ae_batch)
                    base_physical = base_pred.cpu().numpy() * y_std + y_mean
                    delta_physical = delta.cpu().numpy() * y_std
                    base_values[start:end] = base_physical.mean(axis=1)
                    delta_values[start:end] = delta_physical.mean(axis=1)

                base_map[global_rows, global_cols] = base_values
                delta_map[global_rows, global_cols] = delta_values
                final_map[global_rows, global_cols] = base_values + delta_values
                predicted += len(local_rows)

            print(f"Finished rows {row_start}:{row_end}; predicted {predicted:,} cells")

        crs, transform = source.crs, source.transform

    OUTPUT_DIR.mkdir(exist_ok=True)
    base_tif = OUTPUT_DIR / f"Global_CH4_Map_lstm_{YEAR}_005deg_ynorm.tif"
    final_tif = OUTPUT_DIR / f"Global_CH4_Map_lstm_alphaearth_v3_{YEAR}_005deg_ynorm.tif"
    delta_tif = OUTPUT_DIR / f"Global_CH4_Residual_v3_{YEAR}_005deg_ynorm.tif"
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
        OUTPUT_DIR / f"Global_CH4_Map_lstm_{YEAR}_005deg_ynorm.png",
        "Blues_r", vmin, vmax,
    )
    plot_map(
        final_map,
        f"Global CH4 Flux - {YEAR} | Base + 0.05-degree AlphaEarth Residual | {final_budget:.2f} Tg CH4/yr",
        OUTPUT_DIR / f"Global_CH4_Map_lstm_alphaearth_v3_{YEAR}_005deg_ynorm.png",
        "Blues_r", vmin, vmax,
    )
    plot_map(
        delta_map,
        f"Global CH4 Residual - {YEAR} | Final - Base",
        OUTPUT_DIR / f"Global_CH4_Residual_v3_{YEAR}_005deg_ynorm.png",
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


def run_unet(year):
    config = Config()
    if config.device.type == "cpu":
        torch.set_num_threads(8)

    data_dir = ROOT / "data_processed/residual_005deg"
    coarse = np.load(data_dir / f"coarse_drivers_{year}.npy", mmap_mode="r")
    soil = np.load(data_dir / f"soil_moisture_{year}.npy", mmap_mode="r")
    vrt = alphaearth_path(year)
    ae_label = "static 2017-2025 mean AE" if year < 2017 else f"annual {year} AE"
    stats = np.load(data_dir / "normalization_all.npz")
    x_mean = stats["x_mean"].astype(np.float32)
    x_std = stats["x_std"].astype(np.float32)
    y_mean = stats["y_mean"].astype(np.float32)
    y_std = stats["y_std"].astype(np.float32)

    base_model = Base_LSTM(config).to(config.device)
    base_model.load_state_dict(torch.load(
        ROOT / "code/model_save/lstm/chamber_all_baseline_ynorm.pth",
        map_location=config.device,
        weights_only=True,
    ))
    unet = ResidualUNetDownscaler(
        config.input_size,
        config.alphaearth_channels,
        config.residual_hidden,
        config.residual_depth,
    ).to(config.device)
    unet.load_state_dict(torch.load(
        UNET_CHECKPOINT,
        map_location=config.device,
        weights_only=True,
    ))
    base_model.eval()
    unet.eval()

    height, width, tile_size = 3600, 7200, 256
    row_starts = list(range(0, height - tile_size + 1, tile_size))
    col_starts = list(range(0, width - tile_size + 1, tile_size))
    if row_starts[-1] + tile_size < height:
        row_starts.append(height - tile_size)
    if col_starts[-1] + tile_size < width:
        col_starts.append(width - tile_size)

    base_map = np.full((height, width), np.nan, dtype=np.float32)
    final_map = np.full((height, width), np.nan, dtype=np.float32)
    residual_map = np.full((height, width), np.nan, dtype=np.float32)
    gate_map = np.full((height, width), np.nan, dtype=np.float32)
    max_abs_residual_map = np.full((height, width), np.nan, dtype=np.float32)
    max_gate_map = np.full((height, width), np.nan, dtype=np.float32)

    processed = 0
    with rasterio.open(vrt) as source, torch.inference_mode():
        for row_index, row0 in enumerate(row_starts):
            row_write0 = row0
            if row_index and row0 < row_starts[row_index - 1] + tile_size:
                row_write0 = row_starts[row_index - 1] + tile_size
            local_row0 = row_write0 - row0

            rows = np.arange(row0, row0 + tile_size)
            lat = 90.0 - (rows + 0.5) * 0.05
            rows_05 = np.rint((lat + 90.0) * 2.0).astype(int).clip(0, 359)
            rows_025 = np.rint((90.0 - lat) / 0.25).astype(int).clip(0, 720)

            for col_index, col0 in enumerate(col_starts):
                col_write0 = col0
                if col_index and col0 < col_starts[col_index - 1] + tile_size:
                    col_write0 = col_starts[col_index - 1] + tile_size
                local_col0 = col_write0 - col0

                cols = np.arange(col0, col0 + tile_size)
                lon = -180.0 + (cols + 0.5) * 0.05
                cols_05 = np.rint((lon + 180.0) * 2.0).astype(int).clip(0, 719)
                cols_025 = np.rint(np.mod(lon, 360.0) / 0.25).astype(int) % 1440

                drivers = np.empty((tile_size, tile_size, 12, 17), dtype=np.float32)
                drivers[..., :16] = coarse[rows_05[:, None], cols_05[None, :]]
                drivers[..., 16] = soil[
                    :, rows_025[:, None], cols_025[None, :]
                ].transpose(1, 2, 0)
                alphaearth = source.read(
                    window=Window(col0, row0, tile_size, tile_size),
                    masked=True,
                ).filled(np.nan).astype(np.float32)

                valid = np.isfinite(drivers).all(axis=(2, 3))
                valid &= np.isfinite(alphaearth).all(axis=0)
                write_valid = valid[local_row0:, local_col0:]
                if not write_valid.any():
                    continue

                drivers = (drivers - x_mean) / x_std
                drivers[~np.isfinite(drivers)] = 0
                drivers[~valid] = 0
                alphaearth[:, ~valid] = 0

                drivers_t = torch.from_numpy(
                    drivers.transpose(2, 3, 0, 1).copy()
                )[None].to(config.device)
                alphaearth_t = torch.from_numpy(alphaearth)[None].to(config.device)
                valid_t = torch.from_numpy(valid)[None].to(config.device)

                base = base_lstm_for_tiles(base_model, drivers_t)
                base_2d = base.reshape(12, 1, tile_size, tile_size)
                valid_2d = valid_t[:, None, None].expand(-1, 12, 1, -1, -1)
                valid_2d = valid_2d.reshape(12, 1, tile_size, tile_size)
                base_2d = base_2d.masked_fill(~valid_2d, 0)
                drivers_2d = drivers_t.reshape(12, 17, tile_size, tile_size)
                alphaearth_2d = alphaearth_t.expand(12, -1, -1, -1)
                final, residual, gate = unet(
                    base_2d, drivers_2d, alphaearth_2d
                )

                y_mean_t = torch.from_numpy(y_mean).to(config.device)[:, None, None]
                y_std_t = torch.from_numpy(y_std).to(config.device)[:, None, None]
                base_physical = base_2d[:, 0] * y_std_t + y_mean_t
                final_physical = final[:, 0] * y_std_t + y_mean_t
                residual_physical = residual[:, 0] * y_std_t
                annual_base = base_physical.mean(dim=0).cpu().numpy()
                annual_final = final_physical.mean(dim=0).cpu().numpy()
                annual_residual = residual_physical.mean(dim=0).cpu().numpy()
                annual_gate = gate[:, 0].mean(dim=0).cpu().numpy()
                max_abs_residual = residual_physical.abs().amax(dim=0).cpu().numpy()
                max_gate = gate[:, 0].amax(dim=0).cpu().numpy()

                global_rows = slice(row_write0, row0 + tile_size)
                global_cols = slice(col_write0, col0 + tile_size)
                local_rows = slice(local_row0, tile_size)
                local_cols = slice(local_col0, tile_size)
                targets = (
                    (base_map, annual_base),
                    (final_map, annual_final),
                    (residual_map, annual_residual),
                    (gate_map, annual_gate),
                    (max_abs_residual_map, max_abs_residual),
                    (max_gate_map, max_gate),
                )
                for output, values in targets:
                    target = output[global_rows, global_cols]
                    source_values = values[local_rows, local_cols]
                    target[write_valid] = source_values[write_valid]
                processed += int(write_valid.sum())

            print(
                f"U-Net finished row tile {row_index + 1}/{len(row_starts)}; "
                f"predicted {processed:,} cells"
            )

        crs, transform = source.crs, source.transform

    OUTPUT_DIR.mkdir(exist_ok=True)
    outputs = {
        f"Global_CH4_Map_lstm_{year}_005deg_ynorm.tif": base_map,
        f"Global_CH4_Map_lstm_alphaearth_unet_{year}_005deg_ynorm.tif": final_map,
        f"Global_CH4_Residual_unet_{year}_005deg_ynorm.tif": residual_map,
        f"Global_CH4_Gate_unet_{year}_005deg_ynorm.tif": gate_map,
        f"Global_CH4_MaxAbsResidual_unet_{year}_005deg_ynorm.tif": max_abs_residual_map,
        f"Global_CH4_MaxGate_unet_{year}_005deg_ynorm.tif": max_gate_map,
    }
    for filename, values in outputs.items():
        save_geotiff(OUTPUT_DIR / filename, values, crs, transform)

    valid = np.isfinite(final_map)
    common_values = np.concatenate([base_map[valid], final_map[valid]])
    vmin, vmax = np.percentile(common_values, [2, 98])
    residual_limit = np.percentile(np.abs(residual_map[valid]), 99)

    latitudes = 90.0 - (np.arange(height) + 0.5) * 0.05
    dlat = dlon = np.deg2rad(0.05)
    lat_rad = np.deg2rad(latitudes)
    area = 6371000.0 ** 2 * dlon * (
        np.sin(lat_rad + dlat / 2) - np.sin(lat_rad - dlat / 2)
    )
    base_budget = np.nansum(base_map * area[:, None]) * 365e-15
    final_budget = np.nansum(final_map * area[:, None]) * 365e-15

    plot_map(
        base_map,
        f"Global CH4 Flux - {year} | normalized-Y Base LSTM | {base_budget:.2f} Tg CH4/yr",
        OUTPUT_DIR / f"Global_CH4_Map_lstm_{year}_005deg_ynorm.png",
        "Blues_r", vmin, vmax,
    )
    plot_map(
        final_map,
        f"Global CH4 Flux - {year} | Base + Residual U-Net ({ae_label}) | "
        f"{final_budget:.2f} Tg CH4/yr",
        OUTPUT_DIR / f"Global_CH4_Map_lstm_alphaearth_unet_{year}_005deg_ynorm.png",
        "Blues_r", vmin, vmax,
    )
    plot_map(
        residual_map,
        f"Global annual residual - {year} | U-Net - Base ({ae_label})",
        OUTPUT_DIR / f"Global_CH4_Residual_unet_{year}_005deg_ynorm.png",
        "RdBu_r", -residual_limit, residual_limit,
    )
    plot_map(
        gate_map,
        f"Global annual mean gate - {year} ({ae_label})",
        OUTPUT_DIR / f"Global_CH4_Gate_unet_{year}_005deg_ynorm.png",
        "viridis", 0, 1, "Mean gate (0-1)",
    )

    absolute_residual = np.abs(residual_map[valid])
    print(f"Valid 0.05-degree cells: {valid.sum():,}")
    print(f"Base budget: {base_budget:.4f} Tg CH4/yr")
    print(f"Final budget: {final_budget:.4f} Tg CH4/yr")
    print(f"Budget difference: {final_budget - base_budget:.4f} Tg CH4/yr")
    print(
        "Annual |residual|: "
        f"mean={absolute_residual.mean():.6f}, "
        f"p95={np.percentile(absolute_residual, 95):.6f}, "
        f"p99={np.percentile(absolute_residual, 99):.6f}, "
        f"max={absolute_residual.max():.6f}"
    )
    print(
        "Monthly maximum |residual|: "
        f"p95={np.percentile(max_abs_residual_map[valid], 95):.6f}, "
        f"p99={np.percentile(max_abs_residual_map[valid], 99):.6f}, "
        f"max={np.max(max_abs_residual_map[valid]):.6f}"
    )
    print(
        "Gate: "
        f"mean={gate_map[valid].mean():.6f}, "
        f"p99={np.percentile(gate_map[valid], 99):.6f}, "
        f"monthly_max={np.max(max_gate_map[valid]):.6f}"
    )
    print(f"U-Net maps saved in {OUTPUT_DIR}")
    return {
        "year": year,
        "alphaearth_source": ae_label,
        "valid_cells": int(valid.sum()),
        "base_budget_tg": base_budget,
        "final_budget_tg": final_budget,
        "budget_difference_tg": final_budget - base_budget,
        "residual_abs_mean": absolute_residual.mean(),
        "residual_abs_p95": np.percentile(absolute_residual, 95),
        "residual_abs_p99": np.percentile(absolute_residual, 99),
        "residual_abs_max": absolute_residual.max(),
        "gate_mean": gate_map[valid].mean(),
        "gate_p99": np.percentile(gate_map[valid], 99),
        "gate_monthly_max": np.max(max_gate_map[valid]),
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--years", type=int, nargs="+", default=list(range(1979, 2026)))
    args = parser.parse_args()
    summaries = [run_unet(year) for year in args.years]
    summary_path = OUTPUT_DIR / f"global_unet_{min(args.years)}-{max(args.years)}_summary.csv"
    with open(summary_path, "w", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=summaries[0])
        writer.writeheader()
        writer.writerows(summaries)
    print(f"Summary saved to {summary_path}")
