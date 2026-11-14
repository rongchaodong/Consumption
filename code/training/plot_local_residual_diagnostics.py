"""Plot chamber, Base, and residual U-Net predictions inside selected 0.5° cells."""

import argparse
import calendar
import csv
import hashlib
import json
from pathlib import Path

import cartopy.crs as ccrs
from cartopy.io.img_tiles import OSM
from cartopy.mpl.ticker import LatitudeFormatter, LongitudeFormatter
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
import numpy as np
import rasterio
from rasterio.windows import Window, bounds
import torch

from config import Config
from train_residual_downscaler import (
    ResidualTileDataset,
    ResidualUNetDownscaler,
    base_lstm_for_tiles,
    alphaearth_path,
    HISTORY_CHECKPOINT,
    load_base_lstm,
)


ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = ROOT / "data_processed/residual_005deg_era5"
AE_DIR = ROOT / "Dataset/AlphaEarthEmbedding"

CASES = [
    {"name": "Kilpisjarvi", "year": 2018, "month": 7, "parent_row": 318, "parent_col": 402},
    {"name": "Pallas", "year": 2019, "month": 7, "parent_row": 316, "parent_col": 408},
    {"name": "Pallas", "year": 2020, "month": 7, "parent_row": 316, "parent_col": 408},
    {"name": "Norway", "year": 2021, "month": 7, "parent_row": 300, "parent_col": 381},
    {"name": "Norway", "year": 2022, "month": 7, "parent_row": 300, "parent_col": 381},
    # Japanese cells chosen by station count, not prediction improvement.
    {"name": "Japan_35N_137p5E", "year": 2003, "month": 7, "parent_row": 250, "parent_col": 635},
    {"name": "Japan_43N_142E", "year": 2003, "month": 7, "parent_row": 266, "parent_col": 644},
    {"name": "Japan_35N_137p5E", "year": 2004, "month": 7, "parent_row": 250, "parent_col": 635},
    {"name": "Japan_43N_142E", "year": 2004, "month": 7, "parent_row": 266, "parent_col": 644},
    {"name": "Japan_35p5N_139E", "year": 2013, "month": 7, "parent_row": 251, "parent_col": 638},
]
PLATE_CARREE = ccrs.PlateCarree()


class OpenStreetMap(OSM):
    def _image_url(self, tile):
        x, y, z = tile
        return f"https://tile.openstreetmap.org/{z}/{x}/{y}.png"


def load_models(config, checkpoint):
    base_path = Path(config.base_lstm_ckpt)
    if not base_path.is_absolute():
        base_path = Path(__file__).resolve().parent / base_path
    metadata = json.loads(Path(checkpoint).with_suffix('.json').read_text())
    if metadata['base_checkpoint_sha256'] != hashlib.sha256(base_path.read_bytes()).hexdigest():
        raise ValueError('U-Net was trained with a different Base checkpoint; train the matching U-Net first')
    base = load_base_lstm(config)
    unet = ResidualUNetDownscaler(
        config.input_size,
        config.alphaearth_channels,
        config.residual_hidden,
        config.residual_depth,
    ).to(config.device)
    unet.load_state_dict(torch.load(
        checkpoint, map_location=config.device, weights_only=True,
    ))
    base.eval()
    unet.eval()
    return base, unet


@torch.inference_mode()
def predict_case(case, config, base_model, unet):
    dataset = ResidualTileDataset(case["year"], tile_size=256)
    target_id = case["parent_row"] * 720 + case["parent_col"]
    selected = np.flatnonzero(
        (parent_ids(dataset.site_rows, dataset.site_cols) == target_id)
        & np.isfinite(dataset.site_labels[:, case["month"] - 1])
    )
    origin = tuple(dataset.site_origins[selected[0]])
    item = dataset[dataset.origins.index(origin)]
    parent_mask = item["parent_id"].numpy() == target_id

    drivers = item["drivers"][None].to(config.device)
    alphaearth = item["alphaearth"][None].to(config.device)
    valid = item["valid"][None].to(config.device)

    base = base_lstm_for_tiles(base_model, drivers)
    base_2d = base.reshape(12, 1, 256, 256)
    valid_2d = valid[:, None, None].expand(-1, 12, 1, -1, -1)
    valid_2d = valid_2d.reshape(12, 1, 256, 256)
    base_2d = base_2d.masked_fill(~valid_2d, 0)
    drivers_2d = drivers.reshape(12, config.input_size, 256, 256)
    alphaearth_2d = alphaearth.expand(12, -1, -1, -1)
    final, residual, gate = unet(base_2d, drivers_2d, alphaearth_2d)

    y_mean = torch.from_numpy(dataset.y_mean).to(config.device)[:, None, None]
    y_std = torch.from_numpy(dataset.y_std).to(config.device)[:, None, None]
    output = {
        "base": (base_2d[:, 0] * y_std + y_mean).cpu().numpy(),
        "final": (final[:, 0] * y_std + y_mean).cpu().numpy(),
        "residual": (residual[:, 0] * y_std).cpu().numpy(),
        "gate": gate[:, 0].cpu().numpy(),
        "labels": (
            item["labels"].numpy() * dataset.y_std[:, None, None]
            + dataset.y_mean[:, None, None]
        ),
        "counts": item["label_count"].numpy(),
        "valid": item["valid"].numpy(),
        "parent_mask": parent_mask,
        "origin": origin,
    }
    return output


def crop_parent(output, margin=10):
    rows, cols = np.where(output["parent_mask"])
    target_row0, target_row1 = rows.min(), rows.max() + 1
    target_col0, target_col1 = cols.min(), cols.max() + 1
    row0, row1 = max(0, target_row0 - margin), min(256, target_row1 + margin)
    col0, col1 = max(0, target_col0 - margin), min(256, target_col1 + margin)
    crop = np.s_[..., row0:row1, col0:col1]
    result = {
        name: values[crop]
        for name, values in output.items()
        if isinstance(values, np.ndarray) and values.ndim >= 2
    }
    result["local_window"] = (row0, row1, col0, col1)
    result["target_window"] = (
        target_row0 - row0, target_row1 - row0,
        target_col0 - col0, target_col1 - col0,
    )
    return result


def add_grid(axis, extent, target_extent):
    left, right, bottom, top = extent
    target_left, target_right, target_bottom, target_top = target_extent

    coarse_left = np.floor(left / 0.5) * 0.5
    coarse_bottom = np.floor(bottom / 0.5) * 0.5
    for x in np.arange(coarse_left, right + 0.01, 0.5):
        axis.plot(
            [x, x], [bottom, top], color="black", linestyle="--",
            linewidth=0.8, alpha=0.55, transform=PLATE_CARREE,
        )
    for y in np.arange(coarse_bottom, top + 0.01, 0.5):
        axis.plot(
            [left, right], [y, y], color="black", linestyle="--",
            linewidth=0.8, alpha=0.55, transform=PLATE_CARREE,
        )

    for x in np.arange(target_left, target_right + 0.01, 0.05):
        axis.plot(
            [x, x], [target_bottom, target_top], color="white",
            linewidth=0.45, alpha=0.8, transform=PLATE_CARREE,
        )
    for y in np.arange(target_bottom, target_top + 0.01, 0.05):
        axis.plot(
            [target_left, target_right], [y, y], color="white",
            linewidth=0.45, alpha=0.8, transform=PLATE_CARREE,
        )
    axis.add_patch(Rectangle(
        (target_left, target_bottom),
        target_right - target_left, target_top - target_bottom,
        fill=False, edgecolor="#d62728", linewidth=2.5,
        transform=PLATE_CARREE,
    ))
    axis.set_extent(extent, crs=PLATE_CARREE)
    axis.set_xticks(
        np.arange(np.ceil(left * 2) / 2, right + 0.01, 0.5),
        crs=PLATE_CARREE,
    )
    axis.set_yticks(
        np.arange(np.ceil(bottom * 2) / 2, top + 0.01, 0.5),
        crs=PLATE_CARREE,
    )
    axis.xaxis.set_major_formatter(LongitudeFormatter())
    axis.yaxis.set_major_formatter(LatitudeFormatter())
    axis.set_xlabel("Longitude")
    axis.set_ylabel("Latitude")


def parent_ids(rows, cols):
    """Keep the original regional case boxes; ERA5 drivers use floor indices."""
    lat = 90.0 - (rows + 0.5) * 0.05
    lon = -180.0 + (cols + 0.5) * 0.05
    return np.rint((lat + 90) * 2).astype(int) * 720 + np.rint((lon + 180) * 2).astype(int)


def observed_samples(case):
    chamber = np.load(DATA_DIR / f"chamber_{case['year']}.npz")
    labels = chamber["labels"][:, case["month"] - 1]
    keep = (
        (parent_ids(chamber["row"], chamber["col"]) == case["parent_row"] * 720 + case["parent_col"])
        & np.isfinite(labels)
    )
    return (chamber["longitude"][keep], chamber["latitude"][keep], labels[keep],
            chamber["row"][keep], chamber["col"][keep])


def write_detail_rows(case, output, crop, extent, rows):
    row0, row1, col0, col1 = crop["local_window"]
    global_row0 = output["origin"][0] + row0
    global_col0 = output["origin"][1] + col0
    left, right, bottom, top = extent
    height, width = row1 - row0, col1 - col0

    for month in range(12):
        observed_rows, observed_cols = np.where(
            (crop["counts"][month] > 0) & crop["parent_mask"]
        )
        for row, col in zip(observed_rows, observed_cols):
            chamber = crop["labels"][month, row, col]
            base = crop["base"][month, row, col]
            final = crop["final"][month, row, col]
            residual = crop["residual"][month, row, col]
            rows.append({
                "case": case["name"],
                "year": case["year"],
                "month": month + 1,
                "parent_center_lat": case["parent_row"] / 2 - 90,
                "parent_center_lon": case["parent_col"] / 2 - 180,
                "fine_center_lat": top - (row + 0.5) * (top - bottom) / height,
                "fine_center_lon": left + (col + 0.5) * (right - left) / width,
                "fine_row": global_row0 + row,
                "fine_col": global_col0 + col,
                "n_chambers": int(crop["counts"][month, row, col]),
                "chamber_mean": float(chamber),
                "base": float(base),
                "final": float(final),
                "residual": float(residual),
                "gate": float(crop["gate"][month, row, col]),
                "base_abs_error": float(abs(base - chamber)),
                "final_abs_error": float(abs(final - chamber)),
                "improved": bool(abs(final - chamber) < abs(base - chamber)),
            })


def plot_case(case, output, crop, extent, output_dir, basemap):
    month = case["month"] - 1
    chamber = crop["labels"][month].copy()
    chamber[crop["counts"][month] == 0] = np.nan
    base = crop["base"][month].copy()
    final = crop["final"][month].copy()
    sample_lon, sample_lat, sample_flux, sample_rows, sample_cols = observed_samples(case)
    valid = crop["valid"]
    for values in (base, final):
        values[~valid] = np.nan

    common = np.concatenate([base[np.isfinite(base)], final[np.isfinite(final)]])
    vmin, vmax = common.min(), common.max()
    flux_cmap = plt.get_cmap("Blues_r").copy()
    flux_cmap.set_bad("0.92")

    figure = plt.figure(figsize=(15, 5.8), constrained_layout=True)
    axes = [
        figure.add_subplot(1, 3, index + 1, projection=PLATE_CARREE)
        for index in range(3)
    ]
    axes[0].set_extent(extent, crs=PLATE_CARREE)
    axes[0].add_image(basemap, 9)
    axes[0].set_title(f"Chamber observations (n={len(sample_flux)})")
    panels = [
        (base, "Base LSTM", flux_cmap, vmin, vmax),
        (final, "Base + residual U-Net", flux_cmap, vmin, vmax),
    ]
    images = []
    for axis, (values, title, cmap, lower, upper) in zip(axes[1:], panels):
        image = axis.imshow(
            values, origin="upper", extent=extent, interpolation="nearest",
            cmap=cmap, vmin=lower, vmax=upper, transform=PLATE_CARREE,
        )
        images.append(image)
        axis.set_title(title)

    target_row0, target_row1, target_col0, target_col1 = crop["target_window"]
    left, right, bottom, top = extent
    cell_width = (right - left) / chamber.shape[1]
    cell_height = (top - bottom) / chamber.shape[0]
    target_extent = (
        left + target_col0 * cell_width,
        left + target_col1 * cell_width,
        top - target_row1 * cell_height,
        top - target_row0 * cell_height,
    )
    for axis in axes:
        add_grid(axis, extent, target_extent)

    # Use saved raster indices, exactly as in training and global evaluation.
    sample_rows = sample_rows - output["origin"][0] - crop["local_window"][0]
    sample_cols = sample_cols - output["origin"][1] - crop["local_window"][2]
    values_at_samples = [
        sample_flux,
        base[sample_rows, sample_cols],
        final[sample_rows, sample_cols],
    ]
    used = np.isfinite(values_at_samples).all(axis=0)
    rmses = [float(np.sqrt(np.mean((values[used].astype(float) - sample_flux[used]) ** 2)))
             for values in values_at_samples[1:]]
    for axis, name, rmse in zip(axes[1:], ("Base LSTM", "U-Net"), rmses):
        axis.set_title(f"{name}\nRMSE: {rmse:.4f} (n={used.sum()})")
    label_offsets = [(8, 24), (8, 8), (8, -8), (8, -24)]
    for axis, values in zip(axes, values_at_samples):
        axis.scatter(
            sample_lon, sample_lat, color="red", s=10,
            edgecolors="none", transform=PLATE_CARREE, zorder=5,
        )
        labelled = zip(sample_lon, sample_lat, values) if len(sample_flux) <= 12 else []
        for index, (lon, lat, value) in enumerate(labelled):
            offset = label_offsets[index % len(label_offsets)]
            axis.annotate(
                f"{value:.2f}", xy=(lon, lat), xytext=offset,
                xycoords=PLATE_CARREE._as_mpl_transform(axis),
                textcoords="offset points", fontsize=7, color="darkred",
                bbox={"facecolor": "white", "alpha": 0.8,
                      "edgecolor": "none", "pad": 1},
                arrowprops={"arrowstyle": "-", "color": "red", "lw": 0.6},
                zorder=6,
            )
    for row, col in zip(*np.where(np.isfinite(chamber))):
        x = left + (col + 0.5) * cell_width
        y = top - (row + 0.5) * cell_height
        for axis in axes[1:]:
            axis.add_patch(Rectangle(
                (x - cell_width / 2, y - cell_height / 2), cell_width, cell_height,
                fill=False, edgecolor="black", linewidth=1.2,
                transform=PLATE_CARREE,
            ))

    axes[0].text(
        0.01, 0.01, "© OpenStreetMap contributors", fontsize=6,
        transform=axes[0].transAxes,
        bbox={"facecolor": "white", "alpha": 0.7, "edgecolor": "none", "pad": 1},
    )
    flux_bar = figure.colorbar(
        images[0], ax=axes[1:], orientation="horizontal", shrink=0.75
    )
    flux_bar.set_label(r"CH$_4$ flux (mg m$^{-2}$ day$^{-1}$)")
    figure.suptitle(
        f"{case['name'].replace('_', ' ')} {case['year']} — {calendar.month_name[case['month']]} — local comparison\n"
        "Red box: selected 0.5° cell; white lines: 0.05° grid; "
        "red points: chambers\n"
        "RMSE: individual chamber observations in the displayed month; all-data fit (not held-out)",
        fontsize=12,
    )
    filename = f"{case['name'].lower()}_{case['year']}_{calendar.month_name[case['month']].lower()}_local_diagnostic.png"
    figure.savefig(output_dir / filename, dpi=300, bbox_inches="tight")
    plt.close(figure)
    samples = [
        {
            "case": case["name"],
            "year": case["year"],
            "month": case["month"],
            "latitude": float(lat),
            "longitude": float(lon),
            "flux": float(flux),
            "base": float(values_at_samples[1][index]),
            "unet": float(values_at_samples[2][index]),
            "used": bool(used[index]),
            "label": f"{lat:.6f}, {lon:.6f}: {flux:.4f}",
        }
        for index, (lon, lat, flux) in enumerate(zip(sample_lon, sample_lat, sample_flux))
    ]
    return samples, {"case": case["name"], "year": case["year"], "month": case["month"],
                     "n_chambers": len(sample_flux), "n_used": int(used.sum()),
                     "base_rmse": rmses[0], "unet_rmse": rmses[1]}


def correlation(x, y):
    if len(x) < 2 or np.std(x) == 0 or np.std(y) == 0:
        return np.nan
    return float(np.corrcoef(x, y)[0, 1])


def summarize(detail_rows):
    summaries = []
    for case_year in sorted({(row["case"], row["year"]) for row in detail_rows}):
        group = [row for row in detail_rows if (row["case"], row["year"]) == case_year]
        chamber = np.asarray([row["chamber_mean"] for row in group])
        base = np.asarray([row["base"] for row in group])
        final = np.asarray([row["final"] for row in group])
        residual = np.asarray([row["residual"] for row in group])
        weights = np.asarray([row["n_chambers"] for row in group])

        residual_anomaly = []
        target_anomaly = []
        for month in sorted({row["month"] for row in group}):
            select = np.asarray([row["month"] == month for row in group])
            residual_anomaly.extend(residual[select] - residual[select].mean())
            needed = chamber[select] - base[select]
            target_anomaly.extend(needed - needed.mean())

        summaries.append({
            "case": case_year[0],
            "year": case_year[1],
            "observed_pixel_months": len(group),
            "chamber_observations": int(weights.sum()),
            "base_rmse_pixel_balanced": float(np.sqrt(np.mean((base - chamber) ** 2))),
            "final_rmse_pixel_balanced": float(np.sqrt(np.mean((final - chamber) ** 2))),
            "base_rmse_chamber_weighted": float(np.sqrt(np.average((base - chamber) ** 2, weights=weights))),
            "final_rmse_chamber_weighted": float(np.sqrt(np.average((final - chamber) ** 2, weights=weights))),
            "fraction_pixel_months_improved": float(np.mean(np.abs(final - chamber) < np.abs(base - chamber))),
            "residual_vs_needed_correction_r": correlation(residual, chamber - base),
            "within_month_spatial_r": correlation(
                np.asarray(residual_anomaly), np.asarray(target_anomaly)
            ),
        })
    return summaries


def write_csv(path, rows):
    with path.open("w", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--checkpoint",
        type=Path,
        default=(Path(__file__).resolve().parent / HISTORY_CHECKPOINT).resolve(),
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path(__file__).resolve().parent / "extrapolation_maps/local_diagnostics",
    )
    args = parser.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)

    config = Config(batch_size=1)
    torch.set_num_threads(4)
    print(f"U-Net checkpoint: {args.checkpoint}", flush=True)
    print("All-data fit; pre-2017 AE = 2017–2025 mean; RMSE in physical flux units", flush=True)
    base_model, unet = load_models(config, args.checkpoint)
    basemap = OpenStreetMap(
        user_agent="uptake-soil-research-map/1.0",
        cache=args.output_dir / "osm_cache",
    )
    detail_rows = []
    sample_rows = []
    plot_metrics = []

    for case in CASES:
        output = predict_case(case, config, base_model, unet)
        crop = crop_parent(output)
        local_row0, local_row1, local_col0, local_col1 = crop["local_window"]
        global_window = (
            output["origin"][0] + local_row0,
            output["origin"][0] + local_row1,
            output["origin"][1] + local_col0,
            output["origin"][1] + local_col1,
        )
        vrt = alphaearth_path(case["year"])
        with rasterio.open(vrt) as source:
            window = Window(
                global_window[2], global_window[0],
                global_window[3] - global_window[2],
                global_window[1] - global_window[0],
            )
            left, bottom, right, top = bounds(window, source.transform)
        extent = (left, right, bottom, top)
        write_detail_rows(case, output, crop, extent, detail_rows)
        samples, metrics = plot_case(case, output, crop, extent, args.output_dir, basemap)
        sample_rows.extend(samples)
        plot_metrics.append(metrics)
        print(f"Plotted {case['name']} {case['year']}: {metrics}", flush=True)

    write_csv(args.output_dir / "local_diagnostic_pixel_summary.csv", detail_rows)
    write_csv(args.output_dir / "local_diagnostic_case_summary.csv", summarize(detail_rows))
    write_csv(args.output_dir / "local_diagnostic_samples.csv", sample_rows)
    write_csv(args.output_dir / "local_diagnostic_plot_metrics.csv", plot_metrics)
    print(f"Saved local diagnostics in {args.output_dir}")


if __name__ == "__main__":
    main()
