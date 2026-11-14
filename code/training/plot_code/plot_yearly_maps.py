"""Draw annual Base/raw U-Net/upland-adjusted U-Net maps from annual TIFFs."""
import argparse
import hashlib
from pathlib import Path

import cartopy.crs as ccrs
from cartopy.io import shapereader
import matplotlib.pyplot as plt
import numpy as np
import rasterio

from common import (FLUX_LABEL, UNITS, cached_coastline, configure_style,
                    flux_cmap, load_config, save_figure, signature)


MAPS = (
    ("05deg_base_{year}_yearly.tif", "base_lstm_{year}_raw", "Base LSTM, raw", False, False),
    ("005deg_residual_{year}_raw_yearly.tif", "unet_{year}_raw", "U-Net, raw", True, False),
    ("005deg_residual_{year}_yearly.tif", "unet_{year}_postprocessed",
     "U-Net, upland adjusted", True, True),
)


def read_yearly(path, year, checkpoints, unet, processed):
    with rasterio.open(path) as source:
        tags = source.tags()
        if (source.count != 1 or source.crs.to_epsg() != 4326
                or source.res != (0.05, 0.05) or tags.get("year") != str(year)
                or tags.get("units") != UNITS):
            raise ValueError(f"Expected an annual physical-unit 0.05-degree map: {path}")
        formula = "monthly_physical_flux * annual_upland_fraction" if processed else "none"
        if tags.get("postprocessing_formula") != formula:
            raise ValueError(f"Unexpected postprocessing in {path}")
        for name in (("base", "unet") if unet else ("base",)):
            for suffix in ("checkpoint", "checkpoint_sha256"):
                key = f"{name}_{suffix}"
                if tags.get(key) != checkpoints[key]:
                    raise ValueError(f"Annual map uses different model weights: {path}: {key}")
        values = source.read(1, masked=True).filled(np.nan)
        transform = source.transform
        lon_edges = transform.c + np.arange(source.width + 1) * transform.a
        lat_edges = transform.f + np.arange(source.height + 1) * transform.e
    return values, lon_edges, lat_edges, tags


def plot_year(year, yearly_dir, config, checkpoints, coastline):
    paths = []
    for filename, stem, title, unet, processed in MAPS:
        source = yearly_dir / filename.format(year=year)
        values, lon_edges, lat_edges, tags = read_yearly(
            source, year, checkpoints, unet, processed)
        fig, axis = plt.subplots(figsize=(10, 5.5), subplot_kw={"projection": ccrs.Robinson()})
        fig.subplots_adjust(left=0.015, right=0.985, top=0.92, bottom=0.17)
        axis.set_global()
        axis.set_facecolor("0.92")
        cmap = flux_cmap()
        cmap.set_bad((0, 0, 0, 0))
        # Preserve native cells while bounding the memory used by projection.
        for row in range(0, len(values), 128):
            end = min(row + 128, len(values))
            image = axis.pcolormesh(
                lon_edges, lat_edges[row:end + 1], values[row:end],
                transform=ccrs.PlateCarree(), shading="flat", cmap=cmap,
                vmin=config["global_limits"][0], vmax=config["global_limits"][1],
                rasterized=True)
        axis.add_geometries(coastline, ccrs.PlateCarree(), facecolor="none",
                            edgecolor="0.25", linewidth=0.35)
        axis.set_title(f"{year} annual mean soil methane flux | {title}", fontsize=18, pad=12)
        color_axis = fig.add_axes([0.23, 0.085, 0.54, 0.025])
        bar = fig.colorbar(image, cax=color_axis, orientation="horizontal", extend="both")
        bar.set_label(FLUX_LABEL, fontsize=13)
        bar.ax.tick_params(labelsize=12)
        metadata = dict(year=year, units=UNITS, source=signature([source]),
                        source_metadata=tags, checkpoints=checkpoints,
                        color_limits=config["global_limits"],
                        temporal_aggregation="arithmetic mean of 12 monthly mean daily fluxes",
                        postprocessing_formula=tags["postprocessing_formula"])
        paths.extend(save_figure(fig, stem.format(year=year), config, metadata))
    return paths


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--years", type=int, nargs="+", required=True)
    parser.add_argument("--yearly-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--base-checkpoint", type=Path, required=True)
    parser.add_argument("--unet-checkpoint", type=Path, required=True)
    parser.add_argument("--font-dir", type=Path)
    args = parser.parse_args()
    config = load_config(output_dir=args.output_dir)
    configure_style(args.font_dir)
    checkpoints = {}
    for name in ("base", "unet"):
        path = getattr(args, f"{name}_checkpoint").resolve()
        checkpoints[f"{name}_checkpoint"] = str(path)
        checkpoints[f"{name}_checkpoint_sha256"] = hashlib.sha256(path.read_bytes()).hexdigest()
    coastline = list(shapereader.Reader(cached_coastline()).geometries())
    for year in sorted(set(args.years)):
        plot_year(year, args.yearly_dir, config, checkpoints, coastline)


if __name__ == "__main__":
    main()
