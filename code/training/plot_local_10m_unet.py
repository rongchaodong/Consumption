"""Run the 0.05-degree residual U-Net directly on native 10 m AE cases."""

import argparse
import csv
from pathlib import Path

import cartopy.crs as ccrs
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
import numpy as np
from pyproj import Transformer
import rasterio
from rasterio.transform import Affine, array_bounds, rowcol
from rasterio.warp import transform_bounds
import torch

from config import Config
from extrapolation_005deg import save_geotiff
from plot_local_residual_diagnostics import OpenStreetMap, load_models


ROOT = Path(__file__).resolve().parents[2]
AE_DIR = ROOT / "Dataset/AlphaEarth_10m_Chamber_Cases"
DATA_DIR = ROOT / "data_processed/residual_005deg"
CHECKPOINT = (
    ROOT / "code/model_save/residual_unet/"
    "residual_downscaler_005deg_history_static_ae_ynorm.pth"
)

CASES = [
    {
        "name": "Kilpisjärvi", "file_name": "Kilpisjarvi", "slug": "kilpisjarvi",
        "year": 2018, "cells": [(418, 4015), (418, 4016), (419, 4016)],
    },
    {
        "name": "Pallas", "file_name": "Pallas", "slug": "pallas",
        "year": 2019, "cells": [(439, 4083), (440, 4083), (440, 4084)],
    },
    {
        "name": "Pallas", "file_name": "Pallas", "slug": "pallas",
        "year": 2020, "cells": [(438, 4082), (439, 4082), (440, 4082)],
    },
    {
        "name": "Norway", "file_name": "Norway", "slug": "norway",
        "year": 2021, "cells": [(599, 3813), (600, 3813), (600, 3814)],
    },
    {
        "name": "Norway", "file_name": "Norway", "slug": "norway",
        "year": 2022, "cells": [(599, 3813), (600, 3813), (600, 3814)],
    },
]


def load_mosaic(case):
    """Return a north-up native-AE mosaic as ``[64,H,W]``."""
    tiles = []
    for grid_row, grid_col in case["cells"]:
        path = AE_DIR / (
            f"AlphaEarth_64D_{case['year']}_10m_{case['file_name']}_"
            f"r{grid_row:04d}_c{grid_col:04d}.tif"
        )
        with rasterio.open(path) as source:
            values = source.read(masked=True).filled(np.nan).astype(np.float32)
            values = values[:, ::-1].copy()
            transform = (
                source.transform
                * Affine.translation(0, source.height)
                * Affine.scale(1, -1)
            )
            tiles.append((values, transform, source.crs))

    crs = tiles[0][2]
    bounds = [array_bounds(values.shape[1], values.shape[2], transform)
              for values, transform, _ in tiles]
    left = min(value[0] for value in bounds)
    bottom = min(value[1] for value in bounds)
    right = max(value[2] for value in bounds)
    top = max(value[3] for value in bounds)
    width = round((right - left) / 10)
    height = round((top - bottom) / 10)
    transform = Affine(10, 0, left, 0, -10, top)
    mosaic = np.full((64, height, width), np.nan, dtype=np.float32)

    for values, tile_transform, _ in tiles:
        tile_left, _, _, tile_top = array_bounds(
            values.shape[1], values.shape[2], tile_transform
        )
        col0 = round((tile_left - left) / 10)
        row0 = round((top - tile_top) / 10)
        target = mosaic[
            :, row0:row0 + values.shape[1], col0:col0 + values.shape[2]
        ]
        valid = np.isfinite(values).all(axis=0)
        target[:, valid] = values[:, valid]

    return mosaic, transform, crs


def load_driver_sequence(case):
    """Return normalized annual drivers as ``[12,17]`` and Y statistics."""
    grid_row, grid_col = case["cells"][0]
    latitude = 90.0 - (grid_row + 0.5) * 0.05
    longitude = -180.0 + (grid_col + 0.5) * 0.05
    coarse_row = int(np.rint((latitude + 90.0) * 2.0))
    coarse_col = int(np.rint((longitude + 180.0) * 2.0))
    soil_row = int(np.rint((90.0 - latitude) / 0.25))
    soil_col = int(np.rint(np.mod(longitude, 360.0) / 0.25)) % 1440

    coarse = np.load(
        DATA_DIR / f"coarse_drivers_{case['year']}.npy", mmap_mode="r"
    )
    soil = np.load(
        DATA_DIR / f"soil_moisture_{case['year']}.npy", mmap_mode="r"
    )
    drivers = np.empty((12, 17), dtype=np.float32)
    drivers[:, :16] = coarse[coarse_row, coarse_col]
    drivers[:, 16] = soil[:, soil_row, soil_col]

    stats = np.load(DATA_DIR / "normalization_all.npz")
    drivers = (drivers - stats["x_mean"]) / stats["x_std"]
    return drivers.astype(np.float32), stats["y_mean"], stats["y_std"]


def load_chambers(case, month):
    """Return longitude, latitude, and flux for the selected grid cells."""
    chamber = np.load(DATA_DIR / f"chamber_{case['year']}.npz")
    labels = chamber["labels"][:, month - 1]
    selected = set(case["cells"])
    keep = np.isfinite(labels) & np.asarray([
        (int(row), int(col)) in selected
        for row, col in zip(chamber["row"], chamber["col"])
    ])
    return chamber["longitude"][keep], chamber["latitude"][keep], labels[keep]


@torch.inference_mode()
def predict_case(case, month, config, base_model, unet):
    """Return Base, final, residual, and gate maps on the native 10 m grid."""
    alphaearth, transform, crs = load_mosaic(case)
    valid = np.isfinite(alphaearth).all(axis=0)
    alphaearth[:, ~valid] = 0
    drivers, y_mean, y_std = load_driver_sequence(case)

    drivers_t = torch.from_numpy(drivers)[None].to(config.device)
    _, base = base_model(drivers_t)
    index = month - 1
    height, width = valid.shape
    mask = torch.from_numpy(valid)[None, None].to(config.device)
    base_hr = base[:, index, None, None].expand(1, 1, height, width) * mask
    drivers_hr = drivers_t[:, index, :, None, None].expand(
        1, 17, height, width
    ) * mask
    alphaearth_hr = torch.from_numpy(alphaearth)[None].to(config.device) * mask
    final, residual, gate = unet(base_hr, drivers_hr, alphaearth_hr)

    scale = float(y_std[index])
    offset = float(y_mean[index])
    outputs = {
        "base": base_hr[0, 0].cpu().numpy() * scale + offset,
        "final": final[0, 0].cpu().numpy() * scale + offset,
        "residual": residual[0, 0].cpu().numpy() * scale,
        "gate": gate[0, 0].cpu().numpy(),
    }
    for values in outputs.values():
        values[~valid] = np.nan
    return outputs, transform, crs


def cell_bounds(grid_row, grid_col):
    west = -180.0 + grid_col * 0.05
    north = 90.0 - grid_row * 0.05
    return west, north - 0.05, west + 0.05, north


def sample_outputs(outputs, transform, crs, longitude, latitude):
    transformer = Transformer.from_crs("EPSG:4326", crs, always_xy=True)
    x, y = transformer.transform(longitude, latitude)
    rows, cols = rowcol(transform, x, y)
    rows, cols = np.asarray(rows), np.asarray(cols)
    return {
        name: values[rows, cols]
        for name, values in outputs.items()
    }


def add_annotations(axis, longitude, latitude, values):
    offsets = [(7, 20), (7, 7), (7, -8), (7, -21)]
    for index, (lon, lat, value) in enumerate(zip(longitude, latitude, values)):
        axis.annotate(
            f"{value:.2f}", (lon, lat),
            xytext=offsets[index % len(offsets)], textcoords="offset points",
            xycoords=ccrs.PlateCarree()._as_mpl_transform(axis),
            fontsize=7, color="darkred",
            bbox={"facecolor": "white", "alpha": 0.8,
                  "edgecolor": "none", "pad": 1},
            arrowprops={"arrowstyle": "-", "color": "red", "lw": 0.5},
            zorder=6,
        )


def plot_case(case, month, outputs, transform, crs, samples, output_dir, basemap):
    longitude, latitude, chamber_flux, predictions = samples
    height, width = outputs["base"].shape
    left, bottom, right, top = array_bounds(height, width, transform)
    west, south, east, north = transform_bounds(
        crs, "EPSG:4326", left, bottom, right, top
    )
    margin = 0.008
    geographic_extent = (west - margin, east + margin, south - margin, north + margin)
    finite = np.isfinite(outputs["final"])
    common = np.concatenate([outputs["base"][finite], outputs["final"][finite]])
    vmin, vmax = np.percentile(common, [1, 99])
    cmap = plt.get_cmap("Blues_r").copy()
    cmap.set_bad("0.9")

    figure = plt.figure(figsize=(15, 5.6), constrained_layout=True)
    axes = [figure.add_subplot(1, 3, i + 1, projection=ccrs.PlateCarree())
            for i in range(3)]
    for axis in axes:
        axis.set_extent(geographic_extent, crs=ccrs.PlateCarree())
        grid = axis.gridlines(draw_labels=True, linewidth=0.35, alpha=0.5)
        grid.top_labels = False
        grid.right_labels = False

    axes[0].add_image(basemap, 12)
    axes[0].set_title(f"Chamber samples (n={len(chamber_flux)})")
    raster_crs = ccrs.epsg(crs.to_epsg())
    images = []
    for axis, values, title in (
        (axes[1], outputs["base"], "Base LSTM (drivers copied to 10 m)"),
        (axes[2], outputs["final"], "Base + residual U-Net (native 10 m AE)"),
    ):
        images.append(axis.imshow(
            values, origin="upper", extent=(left, right, bottom, top),
            transform=raster_crs, cmap=cmap, vmin=vmin, vmax=vmax,
            interpolation="nearest",
        ))
        axis.set_title(title)

    for axis in axes:
        for grid_row, grid_col in case["cells"]:
            cell_left, cell_bottom, cell_right, cell_top = cell_bounds(
                grid_row, grid_col
            )
            axis.add_patch(Rectangle(
                (cell_left, cell_bottom), cell_right - cell_left,
                cell_top - cell_bottom, fill=False, edgecolor="black",
                linewidth=1.0, transform=ccrs.PlateCarree(), zorder=4,
            ))
        axis.scatter(
            longitude, latitude, s=8, color="red", edgecolors="none",
            transform=ccrs.PlateCarree(), zorder=5,
        )

    if len(chamber_flux) <= 10:
        add_annotations(axes[0], longitude, latitude, chamber_flux)
        add_annotations(axes[1], longitude, latitude, predictions["base"])
        add_annotations(axes[2], longitude, latitude, predictions["final"])

    colorbar = figure.colorbar(
        images[0], ax=axes[1:], orientation="horizontal", shrink=0.78, pad=0.08
    )
    colorbar.set_label(r"CH$_4$ flux (mg m$^{-2}$ day$^{-1}$)")
    axes[0].text(
        0.01, 0.01, "© OpenStreetMap contributors", fontsize=6,
        transform=axes[0].transAxes,
        bbox={"facecolor": "white", "alpha": 0.7, "edgecolor": "none"},
    )
    figure.suptitle(
        f"{case['name']} {case['year']} — July — native 10 m AlphaEarth\n"
        "Direct scale transfer from the 0.05°-trained U-Net (no 10 m retraining)",
        fontsize=14,
    )
    path = output_dir / f"{case['slug']}_{case['year']}_july_native_10m_unet.png"
    figure.savefig(path, dpi=300, bbox_inches="tight")
    plt.close(figure)


def write_csv(path, rows):
    with path.open("w", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--month", type=int, default=7)
    parser.add_argument("--checkpoint", type=Path, default=CHECKPOINT)
    parser.add_argument(
        "--output-dir", type=Path,
        default=Path(__file__).resolve().parent / "extrapolation_maps/local_10m",
    )
    args = parser.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)

    config = Config(batch_size=1)
    base_model, unet = load_models(config, args.checkpoint)
    basemap = OpenStreetMap(
        user_agent="uptake-soil-research-map/1.0",
        cache=args.output_dir / "osm_cache",
    )
    detail_rows = []
    summary_rows = []

    for case in CASES:
        outputs, transform, crs = predict_case(
            case, args.month, config, base_model, unet
        )
        longitude, latitude, chamber_flux = load_chambers(case, args.month)
        predictions = sample_outputs(
            outputs, transform, crs, longitude, latitude
        )
        plot_case(
            case, args.month, outputs, transform, crs,
            (longitude, latitude, chamber_flux, predictions),
            args.output_dir, basemap,
        )

        prefix = f"{case['slug']}_{case['year']}_july_native_10m"
        for name, values in outputs.items():
            save_geotiff(
                args.output_dir / f"{prefix}_{name}.tif", values, crs, transform
            )
        for index in range(len(chamber_flux)):
            detail_rows.append({
                "case": case["name"], "year": case["year"],
                "month": args.month, "latitude": float(latitude[index]),
                "longitude": float(longitude[index]),
                "chamber": float(chamber_flux[index]),
                "base": float(predictions["base"][index]),
                "final_10m": float(predictions["final"][index]),
                "residual_10m": float(predictions["residual"][index]),
                "gate_10m": float(predictions["gate"][index]),
            })

        base_error = predictions["base"] - chamber_flux
        final_error = predictions["final"] - chamber_flux
        valid = np.isfinite(outputs["final"])
        summary_rows.append({
            "case": case["name"], "year": case["year"],
            "month": args.month, "chamber_samples": len(chamber_flux),
            "base_rmse": float(np.sqrt(np.mean(base_error ** 2))),
            "final_10m_rmse": float(np.sqrt(np.mean(final_error ** 2))),
            "fraction_samples_improved": float(
                np.mean(np.abs(final_error) < np.abs(base_error))
            ),
            "residual_mean": float(np.nanmean(outputs["residual"])),
            "residual_abs_p95": float(
                np.nanpercentile(np.abs(outputs["residual"]), 95)
            ),
            "gate_mean": float(np.nanmean(outputs["gate"])),
            "valid_10m_pixels": int(valid.sum()),
        })
        print(f"Plotted {case['name']} {case['year']}")

    write_csv(args.output_dir / "native_10m_chamber_predictions.csv", detail_rows)
    write_csv(args.output_dir / "native_10m_case_summary.csv", summary_rows)
    print(f"Saved native 10 m results in {args.output_dir}")


if __name__ == "__main__":
    main()
