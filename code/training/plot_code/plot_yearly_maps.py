"""Draw annual PDFs with mandatory, calendar-integrated net uptake totals."""
import argparse
import calendar
import hashlib
import json
from pathlib import Path

import cartopy.crs as ccrs
from cartopy.io import shapereader
import matplotlib.pyplot as plt
import numpy as np
import rasterio

from common import (FLUX_LABEL, UNITS, cached_coastline, configure_style,
                    flux_cmap, load_config, signature)
from extrapolation_005deg import BUDGET_METHOD, GWL_FORMULA, ARIDITY_FORMULA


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
        formulas = (GWL_FORMULA, ARIDITY_FORMULA) if processed else ("none",)
        if tags.get("postprocessing_formula") not in formulas:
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


def annual_uptake(year, source, values, tags):
    """A complete annual budget is mandatory; never draw an unannotated map."""
    required = ('net_uptake_tg_ch4_year', 'budget_days', 'budget_valid_cells')
    if tags.get('budget_method') != BUDGET_METHOD or any(key not in tags for key in required):
        raise ValueError(f"Annual uptake is missing: {source}. Regenerate with extrapolate_monthly_product.pbs")
    total = float(tags['net_uptake_tg_ch4_year'])
    valid_cells = int(np.isfinite(values).sum())
    if (not np.isfinite(total) or not valid_cells or int(tags['budget_valid_cells']) != valid_cells
            or int(tags['budget_days']) != (366 if calendar.isleap(year) else 365)):
        raise ValueError(f'Annual uptake is invalid or has a different footprint: {source}')
    return total


def yearly_figure(values, lon_edges, lat_edges, title, coastline, limits,
                  cmap=None, color_label=FLUX_LABEL, extend="both"):
    """Use the same native-grid Robinson map for yearly products and mask comparisons."""
    fig, axis = plt.subplots(figsize=(10, 5.5), subplot_kw={"projection": ccrs.Robinson()})
    fig.subplots_adjust(left=0.015, right=0.985, top=0.86, bottom=0.17)
    axis.set_global()
    axis.set_facecolor("0.92")
    cmap = (cmap or flux_cmap()).copy()
    cmap.set_bad((0, 0, 0, 0))
    # Preserve native cells while bounding the memory used by projection.
    for row in range(0, len(values), 128):
        end = min(row + 128, len(values))
        image = axis.pcolormesh(
            lon_edges, lat_edges[row:end + 1], values[row:end],
            transform=ccrs.PlateCarree(), shading="flat", cmap=cmap,
            vmin=limits[0], vmax=limits[1], rasterized=True)
    axis.add_geometries(coastline, ccrs.PlateCarree(), facecolor="none",
                        edgecolor="0.25", linewidth=0.35)
    axis.set_title(title, fontsize=16, pad=12)
    color_axis = fig.add_axes([0.23, 0.085, 0.54, 0.025])
    bar = fig.colorbar(image, cax=color_axis, orientation="horizontal", extend=extend)
    bar.set_label(color_label, fontsize=13)
    bar.ax.tick_params(labelsize=12)
    return fig


def plot_year(year, yearly_dir, config, checkpoints, coastline):
    paths = []
    for filename, stem, title, unet, processed in MAPS:
        source = yearly_dir / filename.format(year=year)
        values, lon_edges, lat_edges, tags = read_yearly(
            source, year, checkpoints, unet, processed)
        total = annual_uptake(year, source, values, tags)
        if tags["postprocessing_formula"] == ARIDITY_FORMULA:
            title = "U-Net, upland + aridity adjusted"
        fig = yearly_figure(
            values, lon_edges, lat_edges,
            f"{year} annual mean soil methane flux | {title}\n"
            f"Annual net uptake: {total:.2f} Tg CH₄ yr⁻¹", coastline, config["global_limits"])
        metadata = dict(year=year, units=UNITS, source=signature([source]),
                        source_metadata=tags, checkpoints=checkpoints,
                        color_limits=config["global_limits"],
                        temporal_aggregation="arithmetic mean of 12 monthly mean daily fluxes",
                        postprocessing_formula=tags["postprocessing_formula"],
                        net_uptake_tg_ch4_year=total, budget_method=BUDGET_METHOD)
        output = config['output_dir'] / f'{stem.format(year=year)}.pdf'
        temporary = output.with_suffix('.part.pdf')
        fig.savefig(temporary, bbox_inches='tight', pad_inches=.05,
                    metadata={'Title': output.stem, 'Subject': json.dumps(metadata)})
        plt.close(fig)
        temporary.replace(output)
        for suffix in ('.json', '.png'):
            output.with_suffix(suffix).unlink(missing_ok=True)
        paths.append(output)
        print(f'Saved {output}; annual net uptake = {total:.9f} Tg CH4/yr', flush=True)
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
    config = load_config()
    config['output_dir'] = args.output_dir.resolve()
    config['output_dir'].mkdir(parents=True, exist_ok=True)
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
