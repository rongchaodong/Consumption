#!/usr/bin/env python3
"""Publication map and annual unique-site counts from processed chamber arrays.

Run from any directory, in the consumption environment::

    python plot_chamber_site_distribution.py

The default site key matches ChamberAllDataset's spatial split (four decimal
places). Use --site-key exact to retain every distinct original coordinate pair.
Neither mode filters or modifies the training arrays. Time feature 0 is decoded
using chamber.ipynb's one-based monthly index relative to January 1950.
"""

import argparse
import hashlib
import json
from pathlib import Path

import cartopy
import cartopy.crs as ccrs
from cartopy.io import shapereader
import matplotlib

matplotlib.use("Agg")
from matplotlib import font_manager
from matplotlib.colors import ListedColormap, LogNorm
from matplotlib.ft2font import FT2Font
from matplotlib.text import Text
from matplotlib.ticker import MaxNLocator, MultipleLocator
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
DEFAULT_DATA = ROOT / "data_processed/chamber/all"
DEFAULT_OUTPUT = HERE.parent / "figure"
DARK_COLOUR_LIGHTENING = 0
DARK_COLOUR_RANGE = 0.45


def configure_font(font_dir=None):
    """Require actual Times New Roman; never silently substitute another font."""
    directories = [Path.home() / ".local/share/fonts", Path.home() / ".fonts"]
    if font_dir is not None:
        directories.insert(0, font_dir)
    for directory in directories:
        if directory.is_dir():
            for path in sorted(directory.rglob("*.ttf")):
                if font_manager.FontProperties(fname=path).get_name() == "Times New Roman":
                    font_manager.fontManager.addfont(str(path))
    font_path = font_manager.findfont(
        font_manager.FontProperties(family="Times New Roman"),
        fallback_to_default=False,
    )
    plt.rcParams.update({
        "font.family": "Times New Roman",
        "font.serif": ["Times New Roman"],
        "font.size": 10,
        "axes.labelsize": 11,
        "axes.linewidth": 0.65,
        "axes.edgecolor": "0.3",
        "axes.unicode_minus": True,
        "xtick.labelsize": 9,
        "ytick.labelsize": 9,
        "xtick.direction": "in",
        "ytick.direction": "in",
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
        "svg.fonttype": "path",
        "text.usetex": False,
        "axes.formatter.use_mathtext": False,
        "savefig.facecolor": "white",
    })
    return font_path


def load_sites(data_dir, site_key):
    """Combine the original train/test data, retaining source-row provenance."""
    tables, files = [], []
    for split in ("train", "test"):
        xp, yp = (data_dir / f"{split}_data_{suffix}.npy" for suffix in ("x", "y"))
        x, y = np.load(xp, allow_pickle=False), np.load(yp, allow_pickle=False)
        if x.ndim != 3 or x.shape[1:] != (12, 18) or y.shape != x.shape[:2]:
            raise ValueError(f"Unexpected chamber array shapes: {xp}: {x.shape}, {yp}: {y.shape}")
        if not np.isfinite(x).all() or np.isinf(y).any():
            raise ValueError(f"Invalid input or infinite output values in {split} arrays")
        if not np.isfinite(y).any(axis=1).all():
            raise ValueError(f"{split} contains a site-year without any valid observations")
        time = x[:, :, 0]
        first = np.rint(time[:, 0]).astype(np.int64)
        expected = first[:, None] + np.arange(12)
        if not np.array_equal(time, expected) or np.any((first - 1) % 12):
            raise ValueError("Expected complete January–December sequences indexed from 1950")
        if not np.array_equal(x[:, :, 1:3], np.broadcast_to(x[:, :1, 1:3], x[:, :, 1:3].shape)):
            raise ValueError("Coordinates change within a site-year sequence")
        lat, lon = x[:, 0, 1], x[:, 0, 2]
        if np.any((lat < -90) | (lat > 90) | (lon < -180) | (lon > 180)):
            raise ValueError("Invalid station coordinates")
        if site_key == "training":
            keys = [f"{a:.4f}_{b:.4f}" for a, b in zip(lat, lon)]
        else:
            keys = [f"{float(a)!r}_{float(b)!r}" for a, b in zip(lat, lon)]
        tables.append(pd.DataFrame({
            "split": split, "source_row": np.arange(len(x)), "site_id": keys,
            "year": 1950 + (first - 1) // 12,
            "raw_latitude": lat, "raw_longitude": lon,
            "valid_months": np.isfinite(y).sum(axis=1),
        }))
        for path in (xp, yp):
            files.append({"path": str(path.resolve()), "sha256": hashlib.sha256(path.read_bytes()).hexdigest()})
    samples = pd.concat(tables, ignore_index=True)
    # Decode the canonical key itself so every station has exactly one location.
    coordinates = samples.site_id.str.split("_", expand=True).astype(float)
    samples["latitude"], samples["longitude"] = coordinates[0], coordinates[1]
    sites = samples.groupby("site_id", as_index=False, sort=True).agg(
        latitude=("latitude", "first"), longitude=("longitude", "first"),
        first_year=("year", "min"), last_year=("year", "max"),
        n_years=("year", "nunique"), n_source_sequences=("year", "size"),
    )
    site_years = samples[["site_id", "year", "latitude", "longitude"]].drop_duplicates()
    years = np.arange(samples.year.min(), samples.year.max() + 1)
    annual = pd.DataFrame({
        "year": years,
        "unique_sites": site_years.groupby("year").size().reindex(years, fill_value=0).to_numpy(),
        "source_sequences": samples.groupby("year").size().reindex(years, fill_value=0).to_numpy(),
        "valid_month_records": samples.groupby("year").valid_months.sum().reindex(years, fill_value=0).to_numpy(),
    })
    return samples, sites, site_years, annual, files


def spatial_counts(sites, grid_degrees):
    """Count each station once in fixed cells anchored at (-180, -90)."""
    data = sites.copy()
    data["longitude_bin"] = np.floor((data.longitude + 180) / grid_degrees).astype(int)
    data["latitude_bin"] = np.floor((data.latitude + 90) / grid_degrees).astype(int)
    # Include coordinates on the upper global boundaries in the final cell.
    data["longitude_bin"] = data.longitude_bin.clip(upper=round(360 / grid_degrees) - 1)
    data["latitude_bin"] = data.latitude_bin.clip(upper=round(180 / grid_degrees) - 1)
    counts = data.groupby(["latitude_bin", "longitude_bin"], as_index=False).agg(
        latitude=("latitude", "mean"), longitude=("longitude", "mean"),
        unique_sites=("site_id", "size"),
    )
    counts["west"] = counts.longitude_bin * grid_degrees - 180
    counts["south"] = counts.latitude_bin * grid_degrees - 90
    counts["east"] = counts.west + grid_degrees
    counts["north"] = counts.south + grid_degrees
    if counts.unique_sites.sum() != len(sites):
        raise ValueError("Spatial aggregation lost or duplicated stations")
    return counts


def cached_coastline(cartopy_dir=None):
    """Use a local Natural Earth file; avoid hidden network downloads."""
    relative = Path("shapefiles/natural_earth/physical/ne_110m_coastline.shp")
    directories = [Path(cartopy.config["data_dir"]), Path(cartopy.config["pre_existing_data_dir"]),
                   Path.home() / ".local/share/cartopy"]
    if cartopy_dir is not None:
        directories.insert(0, cartopy_dir)
    for directory in directories:
        path = directory / relative
        if path.is_file():
            return path
    raise FileNotFoundError("Cached Natural Earth 110m coastline missing; supply --cartopy-data-dir")


def verify_text_fonts(figure):
    """Check the font and glyph coverage of all labels, ticks and legend text."""
    figure.canvas.draw()
    paths, charmaps = set(), {}
    for label in figure.findobj(Text):
        if not label.get_visible() or not label.get_text():
            continue
        path = font_manager.findfont(label.get_fontproperties(), fallback_to_default=False)
        face = FT2Font(path)
        if face.family_name != "Times New Roman":
            raise ValueError(f"Non-Times New Roman text: {label.get_text()!r}: {path}")
        charmap = charmaps.setdefault(path, face.get_charmap())
        missing = [char for char in label.get_text() if not char.isspace() and ord(char) not in charmap]
        if missing:
            raise ValueError(f"Times New Roman is missing glyphs {missing!r}")
        paths.add(path)
    return sorted(paths)


def marker_areas(counts, minimum_area, size_scale):
    """Keep single-site cells visible and compress the wide count range."""
    return minimum_area + size_scale * np.sqrt(np.asarray(counts, dtype=float) - 1)


def site_colormap():
    """Original viridis, with a small white blend only in its darkest segment."""
    positions = np.linspace(0, 1, 256)
    colours = matplotlib.colormaps["viridis"](positions)
    blend = DARK_COLOUR_LIGHTENING * np.clip(1 - positions / DARK_COLOUR_RANGE, 0, 1)
    colours[:, :3] += blend[:, None] * (1 - colours[:, :3])
    return ListedColormap(colours, name="viridis_soft_low")


def draw_figure(annual, spatial, grid_degrees, coastline, minimum_area, size_scale, marker_alpha):
    """Two panels, with visible small circles and a shared size-legend mapping."""
    fig = plt.figure(figsize=(7.4, 5.55), facecolor="white")
    layout = fig.add_gridspec(
        2, 2, width_ratios=(1, 0.023), height_ratios=(3.1, 0.95),
        left=0.085, right=0.91, bottom=0.09, top=0.94, hspace=0.34, wspace=0.025,
    )
    projection = ccrs.PlateCarree()
    ax = fig.add_subplot(layout[0, 0], projection=projection)
    ax.set_extent([-180, 180, -90, 90], crs=projection)
    reader = shapereader.Reader(coastline)
    try:
        ax.add_geometries(list(reader.geometries()), crs=projection,
                          facecolor="none", edgecolor="0.68", linewidth=0.38, zorder=1)
    finally:
        reader.close()
    ax.set_xticks(np.arange(-150, 151, 50), crs=projection)
    ax.set_yticks(np.arange(-80, 81, 20), crs=projection)
    ax.set(xlabel="Longitude", ylabel="Latitude")
    ax.grid(color="0.89", linewidth=0.45, zorder=0)
    ax.tick_params(top=True, right=True, length=3, width=0.6)
    ax.set_title("(a)", loc="left", fontsize=12, pad=5)

    # Draw small cells last to keep their circles visible near dense regions.
    ordered = spatial.sort_values("unique_sites", ascending=False)
    # A few very dense cells otherwise push almost all circles to one dark hue.
    cmap = site_colormap()
    norm = LogNorm(vmin=1, vmax=max(2, int(spatial.unique_sites.max())))
    dots = ax.scatter(
        ordered.longitude, ordered.latitude, c=ordered.unique_sites,
        s=marker_areas(ordered.unique_sites, minimum_area, size_scale), cmap=cmap, norm=norm,
        edgecolors="#557588", linewidths=0.35, alpha=marker_alpha,
        transform=projection, zorder=3,
    )
    cax = fig.add_subplot(layout[0, 1])
    ticks = sorted({n for n in (1, 2, 5, 10, 20, 50, 100, 200, 500) if n <= norm.vmax}
                   | {int(norm.vmax)})
    colorbar = fig.colorbar(dots, cax=cax, ticks=ticks, format="%d")
    colorbar.set_label("Number of sites (log scale)", fontsize=10, labelpad=6)
    colorbar.minorticks_off()
    colorbar.ax.tick_params(labelsize=9, width=0.6, length=2.5)
    colorbar.outline.set_linewidth(0.6)

    examples = [n for n in (1, 10, 100) if n <= spatial.unique_sites.max()]
    handles = [ax.scatter([], [], s=marker_areas(n, minimum_area, size_scale),
                          color=cmap(norm(n)), edgecolors="#557588",
                          linewidths=0.35, alpha=marker_alpha)
               for n in examples]
    legend = ax.legend(
        handles, [str(n) for n in examples],
        title=f"Sites per {grid_degrees:g}° × {grid_degrees:g}° cell",
        loc="lower left", bbox_to_anchor=(0.014, 0.025),
        frameon=True, facecolor="white", edgecolor="none", framealpha=0.93,
        fontsize=8, title_fontsize=9, labelspacing=0.55, borderpad=0.65,
        handletextpad=0.8,
    )
    legend.set_zorder(5)

    bars = fig.add_subplot(layout[1, 0])
    bars.bar(annual.year, annual.unique_sites, width=0.9,
             color="#78a9cf", edgecolor="#344b5e", linewidth=0.55, zorder=3)
    bars.set(xlim=(annual.year.min() - 1, annual.year.max() + 1),
             ylim=(0, annual.unique_sites.max() * 1.13), xlabel="Year", ylabel="Number of sites")
    bars.set_title("(b)", loc="left", fontsize=12, pad=5)
    bars.xaxis.set_major_locator(MultipleLocator(5))
    bars.xaxis.set_minor_locator(MultipleLocator(1))
    bars.yaxis.set_major_locator(MaxNLocator(nbins=4, integer=True))
    bars.tick_params(top=True, right=True, length=3, width=0.6)
    bars.tick_params(axis="x", which="minor", length=1.6, top=True, width=0.5)
    bars.grid(axis="y", color="0.9", linewidth=0.45, zorder=0)
    return fig


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--data-dir", type=Path, default=DEFAULT_DATA)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--stem", default="chamber_site_distribution")
    parser.add_argument("--site-key", choices=("training", "exact"), default="training",
                        help="training: lat/lon formatted to four decimals; exact: original coordinate pairs")
    parser.add_argument("--grid-degrees", type=float, default=5,
                        help="Cell width and height in degrees (default: 5)")
    parser.add_argument("--min-marker-area", type=float, default=18,
                        help="Single-site circle area in points squared (default: 18); increase to enlarge small circles")
    parser.add_argument("--marker-size-scale", type=float, default=12,
                        help="Extra circle area per sqrt(count - 1), in points squared (default: 12)")
    parser.add_argument("--marker-alpha", type=float, default=0.62,
                        help="Circle opacity in (0, 1]; lower values reveal overlaps (default: 0.62)")
    parser.add_argument("--font-dir", type=Path, help="Directory containing actual Times New Roman TTF files")
    parser.add_argument("--cartopy-data-dir", type=Path, help="Local Cartopy data directory with Natural Earth coastlines")
    args = parser.parse_args()
    if not np.isfinite(args.grid_degrees) or not 0 < args.grid_degrees <= 180:
        parser.error("--grid-degrees must be finite, positive and <= 180")
    if not np.isclose(180 / args.grid_degrees, round(180 / args.grid_degrees), rtol=0, atol=1e-9):
        parser.error("--grid-degrees must divide 180 exactly (for example 1, 2, 2.5, 5, 10)")
    if not np.isfinite(args.min_marker_area) or args.min_marker_area <= 0:
        parser.error("--min-marker-area must be finite and positive")
    if not np.isfinite(args.marker_size_scale) or args.marker_size_scale <= 0:
        parser.error("--marker-size-scale must be finite and positive")
    if not np.isfinite(args.marker_alpha) or not 0 < args.marker_alpha <= 1:
        parser.error("--marker-alpha must be finite and in (0, 1]")
    if not args.stem or Path(args.stem).name != args.stem:
        parser.error("--stem must be a filename without directories")
    font_path = configure_font(args.font_dir)
    coastline = cached_coastline(args.cartopy_data_dir)
    samples, sites, site_years, annual, files = load_sites(args.data_dir, args.site_key)
    spatial = spatial_counts(sites, args.grid_degrees)
    if int(annual.unique_sites.sum()) != len(site_years):
        raise ValueError("Annual counts do not sum to unique site-years")
    fig = draw_figure(annual, spatial, args.grid_degrees, coastline,
                      args.min_marker_area, args.marker_size_scale, args.marker_alpha)
    font_files = verify_text_fonts(fig)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    path = args.output_dir / f"{args.stem}.pdf"
    fig.savefig(path, format="pdf", bbox_inches="tight", pad_inches=0.06)
    outputs = [str(path.resolve())]
    plt.close(fig)

    tables_dir = args.output_dir / f"{args.stem}_data"
    tables_dir.mkdir(parents=True, exist_ok=True)
    for name, table in (("stations", sites), ("site_years", site_years),
                        ("annual_counts", annual), ("spatial_counts", spatial), ("source_sequences", samples)):
        table.to_csv(tables_dir / f"{name}.csv", index=False)
    raw_count = len(samples[["raw_latitude", "raw_longitude"]].drop_duplicates())
    audit = {
        "source_files": files, "site_key": args.site_key,
        "site_key_definition": "f'{lat:.4f}_{lon:.4f}'" if args.site_key == "training" else "exact float64 latitude/longitude pairs",
        "unique_sites_plotted": len(sites), "unique_original_coordinate_pairs": raw_count,
        "source_sequences": len(samples), "unique_site_years": len(site_years),
        "source_sequences_per_split": {str(k): int(v) for k, v in samples.split.value_counts().items()},
        "valid_month_records": int(samples.valid_months.sum()),
        "year_range": [int(annual.year.min()), int(annual.year.max())],
        "time_decoding": "1950 + (January_serial_month - 1) // 12",
        "annual_count_definition": "Distinct site IDs per year across train + test, with at least one finite monthly label; missing years have count 0",
        "map_count_definition": "Each site counted once across all years in a fixed latitude/longitude cell; circle at mean coordinate of member sites",
        "grid_degrees": args.grid_degrees, "grid_origin_lon_lat": [-180, -90],
        "occupied_map_cells": len(spatial), "spatial_counts_sum": int(spatial.unique_sites.sum()),
        "maximum_sites_per_cell": int(spatial.unique_sites.max()),
        "marker_area_definition": "Area (points squared) = min_marker_area + marker_size_scale * sqrt(unique_sites - 1)",
        "min_marker_area": args.min_marker_area, "marker_size_scale": args.marker_size_scale,
        "marker_alpha": args.marker_alpha,
        "marker_edge_colour": "#557588", "marker_edge_width_points": 0.35,
        "colour_scale": {"normalization": "logarithmic", "minimum": 1,
                         "maximum": max(2, int(spatial.unique_sites.max())),
                         "palette": "viridis",
                         "dark_colour_adjustment": {
                             "maximum_white_blend": DARK_COLOUR_LIGHTENING,
                             "fade_to_zero_at_colormap_fraction": DARK_COLOUR_RANGE,
                         }},
        "bar_fill_colour": "#78a9cf", "bar_edge_colour": "#344b5e",
        "font_family": "Times New Roman", "font_files_verified": font_files,
        "coastline": str(coastline.resolve()), "figure_format": "vector PDF",
        "outputs": outputs,
        "notebook_comparison": {
            "cleaned_sites_recorded_in_chamber_ipynb": 964,
            "note": "964 is the notebook's earlier cleaning stage, before covariate/valid-label exclusions. The processed arrays have fewer sites. Four-decimal spatial-training IDs additionally merge nearby coordinate pairs. The figure reports its selected source and key, not 964.",
        },
    }
    (tables_dir / "audit.json").write_text(json.dumps(audit, indent=2) + "\n")
    key_note = ("Sites are identified by latitude and longitude rounded to four decimal places, matching the spatial training split."
                if args.site_key == "training" else "Sites are identified by distinct original latitude–longitude pairs.")
    caption = (
        f"Spatial and temporal coverage of chamber sites in the processed training and test datasets. "
        f"(a) Distribution of {len(sites):,} unique sites. Circles aggregate unique sites in "
        f"{args.grid_degrees:g}° × {args.grid_degrees:g}° cells and are positioned at the mean coordinates "
        f"of their member sites. Circle sizes increase with site count using a square-root scaling "
        f"and a minimum visible area. Colour represents the number of sites per cell on a logarithmic "
        f"scale; semi-transparent fills and thin outlines reveal overlapping circles. "
        f"(b) Number of unique sites with at least one valid monthly observation in each year "
        f"from {annual.year.min()} to {annual.year.max()}. Each site is counted once per year, "
        f"irrespective of the number of observed months. {key_note}\n"
    )
    (tables_dir / "caption.txt").write_text(caption)
    print(f"Sites: {len(sites)} ({args.site_key}); original coordinate pairs: {raw_count}")
    print(f"Source sequences: {len(samples)}; unique site-years: {len(site_years)}; valid month records: {samples.valid_months.sum()}")
    print(f"Years: {annual.year.min()}–{annual.year.max()}; occupied {args.grid_degrees:g}° cells: {len(spatial)}")
    print(f"Times New Roman: {font_path}")
    for path in outputs:
        print(f"Saved {path}")
    print(f"Audit and data: {tables_dir.resolve()}")


if __name__ == "__main__":
    main()
