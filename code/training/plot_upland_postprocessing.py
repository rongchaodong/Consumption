"""Review methane flux maps multiplied by the native-grid upland fraction."""

import argparse
import json
from pathlib import Path
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.collections import LineCollection
from matplotlib.colors import BoundaryNorm, ListedColormap
import netCDF4
import numpy as np
import rasterio


HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
RAW_DIR = HERE / "extrapolation_maps/static_ae_history"
OUTPUT_DIR = HERE / "extrapolation_maps/005deg_processed"
UPLAND_PATH = (
    ROOT / "Dataset/GWL_FCS30D/upland_005deg/"
    "GWL_FCS30D_upland_fraction_2000_2022_005deg.nc"
)
REGIONS = (
    ("Great Lakes", (-95, -75, 40, 51)),
    ("Sudd", (27, 34, 5, 12)),
    ("Yellow River region", (95, 122, 32, 42)),
    ("Sahara upland", (5, 15, 20, 30)),
)
FLUX_UNITS = r"CH$_4$ flux (mg m$^{-2}$ day$^{-1}$)"


def _coastlines():
    try:
        import cartopy
        from cartopy.io import shapereader
    except ImportError:
        return []
    relative = Path("shapefiles/natural_earth/physical/ne_110m_coastline.shp")
    candidates = [Path(cartopy.config["data_dir"]) / relative,
                  Path.home() / ".local/share/cartopy" / relative]
    source = next((path for path in candidates if path.exists()), None)
    if source is None:
        return []
    lines = []
    for geometry in shapereader.Reader(source).geometries():
        components = geometry.geoms if hasattr(geometry, "geoms") else [geometry]
        lines.extend(np.asarray(line.coords) for line in components)
    return lines


def _draw(axis, values, extent, title, cmap, limits, coastlines, *, norm=None):
    image = axis.imshow(
        values, origin="upper", extent=extent, interpolation="none", aspect="auto",
        cmap=cmap, norm=norm,
        **({} if norm is not None else {"vmin": limits[0], "vmax": limits[1]}),
    )
    if coastlines:
        axis.add_collection(LineCollection(coastlines, colors="0.3", linewidths=0.35))
    axis.set(xlim=extent[:2], ylim=extent[2:], title=title,
             xlabel="Longitude", ylabel="Latitude")
    axis.tick_params(labelsize=8)
    axis.grid(alpha=0.12, linewidth=0.4)
    return image


def plot_aridity_comparison(input_path, aridity_path, output_dir):
    """Compare one full year, integrating actual month lengths without new inference."""
    from extrapolation_005deg import uptake_budget, BUDGET_METHOD
    from upland_postprocessing import (GWL_FORMULA, aridity_metadata,
                                       assert_aridity_alignment, multiply_upland)
    from rasterio.windows import Window
    from matplotlib.backends.backend_pdf import PdfPages
    from cartopy.io import shapereader

    plot_code = str(HERE / "plot_code")
    if plot_code not in sys.path:
        sys.path.insert(0, plot_code)
    from common import FLUX_LABEL, configure_style, cached_coastline, flux_cmap, load_config
    from plot_yearly_maps import yearly_figure

    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    configure_style()
    limits = load_config()["global_limits"]
    regions = [("Sahara", (-15, 35, 15, 35)),
               ("Tibet and adjacent basins", (75, 105, 27, 40)),
               ("Atacama / South America", (-80, -60, -35, -10))]
    report = {"budget_method": BUDGET_METHOD, **aridity_metadata(aridity_path),
              "before_tg_year": 0., "common_before_tg_year": 0., "after_tg_year": 0.,
              "input_valid_cells": 0, "output_valid_cells": 0, "missing_ai_cells": 0,
              "regions": {name: dict(before_tg_year=0., after_tg_year=0.) for name, _ in regions}}
    with rasterio.open(input_path) as source, rasterio.open(aridity_path) as aridity:
        assert_aridity_alignment(source, aridity)
        if source.count != 12 or source.tags().get("postprocessing_formula") != GWL_FORMULA:
            raise ValueError("Annual comparison requires an existing GWL-only 12-month product")
        transform, bounds, year = source.transform, source.bounds, int(source.tags()["year"])
        before = np.full(source.shape, np.nan, np.float32)
        after = np.full(source.shape, np.nan, np.float32)
        for row in range(0, source.height, 128):
            window = Window(0, row, source.width, min(128, source.height - row))
            monthly = source.read(window=window, masked=True).filled(np.nan)
            fraction = aridity.read(1, window=window, masked=True).filled(np.nan)
            adjusted = multiply_upland(monthly, np.broadcast_to(fraction, monthly.shape))
            common = np.isfinite(monthly[0]) & np.isfinite(fraction)
            report["input_valid_cells"] += int(np.isfinite(monthly[0]).sum())
            report["output_valid_cells"] += int(common.sum())
            report["missing_ai_cells"] += int((np.isfinite(monthly[0]) & ~np.isfinite(fraction)).sum())
            local_transform = source.window_transform(window)
            report["before_tg_year"] += uptake_budget(monthly, local_transform, year)
            report["common_before_tg_year"] += uptake_budget(np.where(common[None], monthly, np.nan), local_transform, year)
            report["after_tg_year"] += uptake_budget(adjusted, local_transform, year)
            before[row:row+int(window.height)] = monthly.mean(axis=0)
            after[row:row+int(window.height)] = adjusted.mean(axis=0)
            for name, extent in regions:
                region_window = rasterio.windows.from_bounds(
                    extent[0], extent[2], extent[1], extent[3], transform=transform).round_offsets().round_lengths()
                start, stop = max(row, int(region_window.row_off)), min(row+int(window.height), int(region_window.row_off+region_window.height))
                col0, col1 = int(region_window.col_off), int(region_window.col_off+region_window.width)
                if start < stop:
                    section = np.s_[:, start-row:stop-row, col0:col1]
                    t = source.window_transform(Window(col0, start, col1-col0, stop-start))
                    report["regions"][name]["before_tg_year"] += uptake_budget(monthly[section], t, year)
                    report["regions"][name]["after_tg_year"] += uptake_budget(adjusted[section], t, year)
    report["year"] = year
    report["map_aggregation"] = "Arithmetic mean of 12 months; budgets use actual calendar days"
    reduction = report["before_tg_year"] - report["after_tg_year"]
    print(f"{year} annual net uptake: {report['before_tg_year']:.9f} -> {report['after_tg_year']:.9f} Tg CH4/yr; "
          f"reduction={reduction:.9f} ({100*reduction/report['before_tg_year']:.4f}%); "
          f"common-support before={report['common_before_tg_year']:.9f}; missing AI cells={report['missing_ai_cells']:,}", flush=True)
    for name, totals in report["regions"].items():
        print(f"{name}: {totals['before_tg_year']:.9f} -> {totals['after_tg_year']:.9f} Tg CH4/yr", flush=True)
    difference = after - before
    delta = max(float(np.nanmax(np.abs(difference))), 1e-4)
    coastline = list(shapereader.Reader(cached_coastline()).geometries())
    panels = [(before, "U-Net, upland adjusted", flux_cmap(), limits),
              (after, "U-Net, upland + aridity adjusted", flux_cmap(), limits),
              (difference, "Aridity adjustment (after minus before)", plt.get_cmap("RdBu_r"), (-delta, delta))]
    lon_edges = transform.c + np.arange(before.shape[1] + 1) * transform.a
    lat_edges = transform.f + np.arange(before.shape[0] + 1) * transform.e
    report["map_style"] = "plot_yearly_maps.yearly_figure; Robinson; common font, coastline and flux scale"
    output = output_dir / f"aridity_comparison_{year}_annual_global.pdf"
    temporary = output.with_suffix(".part.pdf")
    with PdfPages(temporary, metadata={"Title": f"{year} annual aridity comparison", "Subject": json.dumps(report)}) as pdf:
        for index, (values, title, cmap, color_limits) in enumerate(panels):
            total = [report["before_tg_year"], report["after_tg_year"], reduction][index]
            budget_label = "Annual net uptake" if index < 2 else "Annual net uptake reduction"
            fig = yearly_figure(
                values, lon_edges, lat_edges,
                f"{year} annual mean soil methane flux | {title}\n"
                f"{budget_label}: {total:.2f} Tg CH₄ yr⁻¹", coastline, color_limits, cmap,
                FLUX_LABEL if index < 2 else "Change in CH₄ flux (mg CH₄ m⁻² day⁻¹)")
            pdf.savefig(fig, bbox_inches="tight", pad_inches=.05)
            plt.close(fig)
            print(f"{year}: rendered annual comparison page {index + 1}/3 with yearly_maps style", flush=True)
    temporary.replace(output)
    output.with_suffix(".png").unlink(missing_ok=True)
    coastlines = _coastlines()
    fig, axes = plt.subplots(3, 3, figsize=(17, 11), constrained_layout=True)
    for axes_row, (name, extent) in zip(axes, regions):
        window = rasterio.windows.from_bounds(extent[0], extent[2], extent[1], extent[3],
                                               transform=transform).round_offsets().round_lengths()
        rows, cols = window.toslices()
        totals = report["regions"][name]
        titles = [f"GWL only | {totals['before_tg_year']:.3f} Tg/yr",
                  f"GWL x aridity | {totals['after_tg_year']:.3f} Tg/yr", "After - before"]
        for axis, (values, _, cmap, limits), title in zip(axes_row, panels, titles):
            image = _draw(axis, values[rows, cols], extent, f"{name}\n{title}", cmap, limits, coastlines)
            bar = fig.colorbar(image, ax=axis, orientation="horizontal", pad=.1, shrink=.85)
            bar.set_label(FLUX_UNITS, fontsize=8)
    fig.savefig(output_dir / f"aridity_comparison_{year}_annual_regions.png", dpi=160)
    plt.close(fig)
    return report


def _read(year, raw_dir, output_dir, upland_path):
    name = f"Global_CH4_Map_lstm_alphaearth_unet_{year}_005deg_ynorm.tif"
    with rasterio.open(Path(raw_dir) / name) as source:
        raw = source.read(1, masked=True).filled(np.nan)
        transform = source.transform
        crs = source.crs
        extent = [source.bounds.left, source.bounds.right,
                  source.bounds.bottom, source.bounds.top]
    with rasterio.open(Path(output_dir) / name) as source:
        if source.shape != raw.shape or source.transform != transform or source.crs != crs:
            raise ValueError("Raw and processed methane raster grids differ")
        processed = source.read(1, masked=True).filled(np.nan)
    if crs != rasterio.crs.CRS.from_epsg(4326) or transform.b or transform.d:
        raise ValueError("Review expects the geographic methane grid without rotation")
    with netCDF4.Dataset(upland_path) as dataset:
        years = dataset["year"][:]
        mask_year = int(np.clip(year, 2000, 2022))
        selected = np.flatnonzero(years == mask_year)
        if selected.size != 1:
            raise ValueError(f"Upland dataset does not contain exactly one entry for {mask_year}")
        lat = np.asarray(dataset["lat"][:])
        lon = np.asarray(dataset["lon"][:])
        upland = dataset["upland_fraction"][int(selected[0])].filled(np.nan)
    if upland.shape != raw.shape:
        raise ValueError("Upland and methane raster shapes differ")
    expected_lon = transform.c + (np.arange(raw.shape[1]) + 0.5) * transform.a
    expected_lat = transform.f + (np.arange(raw.shape[0]) + 0.5) * transform.e
    if not (np.array_equal(lat, expected_lat) and np.array_equal(lon, expected_lon)):
        raise ValueError("Upland and methane pixel centers differ")
    return raw, upland, processed, lat, lon, transform, extent, mask_year


def plot_review(year, raw_dir=RAW_DIR, output_dir=OUTPUT_DIR, upland_path=UPLAND_PATH):
    """Save global, native regional, and validity review PNGs for one processed year."""
    year = int(year)
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    raw, upland, processed, lat, lon, transform, extent, mask_year = _read(
        year, raw_dir, output_dir, upland_path,
    )
    common = np.isfinite(raw) & np.isfinite(upland) & np.isfinite(processed)
    difference = np.full(raw.shape, np.nan, dtype=np.float32)
    np.subtract(processed, raw, out=difference, where=common)
    finite_raw = raw[np.isfinite(raw)]
    finite_processed = processed[np.isfinite(processed)]
    if not len(finite_raw) or not len(finite_processed) or not common.any():
        raise ValueError("Review requires finite raw and processed methane predictions")
    flux_limits = (
        float(min(np.percentile(finite_raw, 1), np.percentile(finite_processed, 1), 0)),
        float(max(np.percentile(finite_raw, 99), np.percentile(finite_processed, 99), 0)),
    )
    if flux_limits[0] == flux_limits[1]:
        flux_limits = (flux_limits[0] - 1e-4, flux_limits[1] + 1e-4)
    delta_limit = max(float(np.percentile(np.abs(difference[common]), 99)), 1e-4)
    coastlines = _coastlines()
    flux_cmap = plt.get_cmap("YlGnBu_r").copy()
    fraction_cmap = plt.get_cmap("YlGn").copy()
    difference_cmap = plt.get_cmap("RdBu_r").copy()
    for cmap in (flux_cmap, fraction_cmap, difference_cmap):
        cmap.set_bad("#d3d3d3")
    panels = (
        (raw, "Raw U-Net prediction", flux_cmap, flux_limits, FLUX_UNITS),
        (upland, f"Upland fraction (GWL {mask_year})", fraction_cmap, (0, 1), "Upland fraction"),
        (processed, "U-Net × upland fraction", flux_cmap, flux_limits, FLUX_UNITS),
        (difference, "Processed − raw U-Net", difference_cmap,
         (-delta_limit, delta_limit), FLUX_UNITS),
    )
    global_path = output_dir / f"upland_postprocessing_{year}_global_overview.png"
    fig, axes = plt.subplots(2, 2, figsize=(18, 11))
    for axis, (values, title, cmap, limits, label) in zip(axes.ravel(), panels):
        image = _draw(axis, values, extent, title, cmap, limits, coastlines)
        bar = fig.colorbar(image, ax=axis, orientation="horizontal", pad=0.10, shrink=0.85,
                           extend="neither" if label == "Upland fraction" else "both")
        bar.set_label(label)
    fig.suptitle(f"{year} upland postprocessing | GLOBAL OVERVIEW of the native 0.05° grid",
                 fontsize=16)
    fig.text(0.5, 0.015,
             "Flux panels share limits; 1st/99th-percentile extremes saturate. "
             "Difference limits are symmetric about zero. Grey = invalid.\n"
             "Negative flux is uptake; a positive processed − raw change moves uptake toward zero. "
             "This overview cannot display every 0.05° cell.", ha="center", fontsize=10)
    fig.tight_layout(rect=(0, 0.06, 1, 0.95))
    fig.savefig(global_path, dpi=220)
    plt.close(fig)

    regional_path = output_dir / f"upland_postprocessing_{year}_regions_native_grid.png"
    fig, axes = plt.subplots(len(REGIONS), 4, figsize=(20, 15))
    for row, (name, (west, east, south, north)) in enumerate(REGIONS):
        rr = np.flatnonzero((lat >= south) & (lat <= north))
        cc = np.flatnonzero((lon >= west) & (lon <= east))
        if not rr.size or not cc.size:
            raise ValueError(f"Region {name} falls outside the methane grid")
        selection = np.s_[rr[0]:rr[-1] + 1, cc[0]:cc[-1] + 1]
        local_extent = [
            transform.c + cc[0] * transform.a,
            transform.c + (cc[-1] + 1) * transform.a,
            transform.f + (rr[-1] + 1) * transform.e,
            transform.f + rr[0] * transform.e,
        ]
        for column, (values, title, cmap, limits, _) in enumerate(panels):
            label = f"{name}\n{title}" if column == 0 else title
            image = _draw(axes[row, column], values[selection], local_extent,
                          label, cmap, limits, coastlines)
            if row == len(REGIONS) - 1:
                bar = fig.colorbar(image, ax=axes[row, column], orientation="horizontal",
                                   pad=0.13, shrink=0.95,
                                   extend="neither" if column == 1 else "both")
                bar.set_label("Upland fraction" if column == 1 else FLUX_UNITS, fontsize=9)
    fig.suptitle(f"{year} upland postprocessing | native 0.05° regional cells", fontsize=16)
    fig.text(0.5, 0.015,
             "All regional arrays are direct crops; interpolation='none'. "
             "Column color limits are shared across regions; raw and processed flux share limits.\n"
             "Grey = invalid. Positive processed − raw values reduce the magnitude of negative uptake. "
             "Yellow River is a geographic window, without a basin mask.", ha="center", fontsize=10)
    fig.tight_layout(rect=(0, 0.06, 1, 0.96))
    fig.savefig(regional_path, dpi=260)
    plt.close(fig)

    raw_valid = np.isfinite(raw)
    upland_valid = np.isfinite(upland)
    processed_valid = np.isfinite(processed)
    categories = np.zeros(raw.shape, dtype=np.uint8)
    categories[raw_valid & ~upland_valid] = 1
    categories[common] = 2
    inconsistent = processed_valid != (raw_valid & upland_valid)
    categories[inconsistent] = 3
    counts = {
        "raw_invalid_cells": int((~raw_valid).sum()),
        "raw_valid_upland_invalid_cells": int((raw_valid & ~upland_valid).sum()),
        "common_valid_cells": int(common.sum()),
        "unexpected_processed_validity_cells": int(inconsistent.sum()),
    }
    coverage_path = output_dir / f"upland_postprocessing_{year}_validity.png"
    category_cmap = ListedColormap(["#d3d3d3", "#d95f02", "#1b9e77", "#b300b3"])
    norm = BoundaryNorm(np.arange(-0.5, 4.5, 1), category_cmap.N)
    fig, axes = plt.subplots(2, 2, figsize=(17, 10))
    windows = [("Global overview", extent, np.s_[:, :])]
    for name, (west, east, south, north) in (REGIONS[0], REGIONS[2], ("High latitudes", (-180, 180, 60, 90))):
        rr = np.flatnonzero((lat >= south) & (lat <= north))
        cc = np.flatnonzero((lon >= west) & (lon <= east))
        selection = np.s_[rr[0]:rr[-1] + 1, cc[0]:cc[-1] + 1]
        local_extent = [transform.c + cc[0] * transform.a,
                        transform.c + (cc[-1] + 1) * transform.a,
                        transform.f + (rr[-1] + 1) * transform.e,
                        transform.f + rr[0] * transform.e]
        windows.append((name, local_extent, selection))
    for axis, (name, local_extent, selection) in zip(axes.ravel(), windows):
        image = _draw(axis, categories[selection], local_extent, name, category_cmap,
                      None, coastlines, norm=norm)
    fig.subplots_adjust(top=0.88, bottom=0.18, wspace=0.18, hspace=0.28)
    colorbar_axis = fig.add_axes([0.15, 0.07, 0.70, 0.035])
    bar = fig.colorbar(image, cax=colorbar_axis, orientation="horizontal", ticks=range(4))
    bar.ax.set_xticklabels(["Raw invalid", "Raw valid / upland invalid",
                           "Common valid", "Unexpected validity"], fontsize=9)
    fig.suptitle(f"{year} prediction validity after upland postprocessing\n"
                 f"Raw-valid cells lost to invalid upland: {counts['raw_valid_upland_invalid_cells']:,} "
                 f"| common-valid: {counts['common_valid_cells']:,} "
                 f"| unexpected: {counts['unexpected_processed_validity_cells']:,}", fontsize=13)
    fig.savefig(coverage_path, dpi=220)
    plt.close(fig)
    summary_path = output_dir / f"upland_postprocessing_{year}_plot_summary.json"
    summary = {
        "year": year, "upland_mask_year": mask_year,
        "native_grid_shape": list(raw.shape), **counts,
        "shared_flux_color_limits": list(flux_limits),
        "symmetric_difference_color_limits": [-delta_limit, delta_limit],
        "native_regional_interpolation": "none", "cached_coastline_drawn": bool(coastlines),
        "figures": [str(global_path), str(regional_path), str(coverage_path)],
    }
    summary_path.write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary, indent=2), flush=True)
    return summary


def plot_annual_processed(year, raw_dir=RAW_DIR, output_dir=OUTPUT_DIR):
    """Render processed flux PNGs using the corresponding original raw-map style."""
    import cartopy
    import cartopy.crs as ccrs
    from cartopy.io import shapereader

    year = int(year)
    raw_dir, output_dir = Path(raw_dir), Path(output_dir)
    report = json.loads((output_dir / f"upland_postprocessing_{year}.json").read_text())
    mask_year = int(report["upland_mask_year"])
    models = ["lstm", "lstm_alphaearth_unet"]
    legacy = f"Global_CH4_Map_lstm_alphaearth_v3_{year}_005deg_ynorm.tif"
    if (output_dir / legacy).is_file():
        models.append("lstm_alphaearth_v3")

    def read_flux(path):
        with rasterio.open(path) as source:
            if (source.crs != rasterio.crs.CRS.from_epsg(4326)
                    or source.transform.b or source.transform.d or source.transform.e >= 0):
                raise ValueError(f"Expected a north-up geographic methane grid: {path}")
            values = source.read(1, masked=True).filled(np.nan)
            grid = (source.shape, source.transform, source.crs)
            extent = (source.bounds.left, source.bounds.right,
                      source.bounds.bottom, source.bounds.top)
        return values, grid, extent

    base_name = f"Global_CH4_Map_lstm_{year}_005deg_ynorm.tif"
    base, expected_grid, extent = read_flux(raw_dir / base_name)
    limits = {}
    for model in models[1:]:
        name = f"Global_CH4_Map_{model}_{year}_005deg_ynorm.tif"
        raw, grid, _ = read_flux(raw_dir / name)
        if grid != expected_grid:
            raise ValueError(f"Raw methane grids differ: {name}")
        valid = np.isfinite(raw)
        common_values = np.concatenate([base[valid], raw[valid]])
        if not common_values.size or not np.isfinite(common_values).all():
            raise ValueError(f"Invalid raw-map color-scale support: {name}")
        limits[model] = tuple(float(value) for value in np.percentile(common_values, [2, 98]))
        del raw, valid, common_values
    limits["lstm"] = limits["lstm_alphaearth_unet"]
    del base

    geometries = {}
    for category, name in (("physical", "coastline"),
                           ("cultural", "admin_0_boundary_lines_land")):
        relative = Path(f"shapefiles/natural_earth/{category}/ne_110m_{name}.shp")
        candidates = [Path(cartopy.config["data_dir"]) / relative,
                      Path.home() / ".local/share/cartopy" / relative]
        source = next((path for path in candidates if path.is_file()), None)
        if source is None:
            raise FileNotFoundError(f"Missing cached 110m map feature: {relative}")
        geometries[name] = list(shapereader.Reader(source).geometries())
    labels = {
        "lstm": "normalized-Y Base LSTM",
        "lstm_alphaearth_unet": "Base + Residual U-Net",
        "lstm_alphaearth_v3": "Base + AlphaEarth v3 Residual",
    }
    projection = ccrs.PlateCarree()
    paths = []
    for model in models:
        name = f"Global_CH4_Map_{model}_{year}_005deg_ynorm.tif"
        values, grid, _ = read_flux(output_dir / name)
        if grid != expected_grid:
            raise ValueError(f"Processed methane grid differs from the raw grid: {name}")
        budget = float(report["products"][name]["processed"]["net_flux_tg_year"])
        fig = plt.figure(figsize=(14, 7))
        axis = fig.add_subplot(1, 1, 1, projection=ccrs.Robinson())
        axis.set_global()
        axis.add_geometries(geometries["coastline"], crs=projection, facecolor="none",
                            edgecolor="black", linewidth=0.5)
        axis.add_geometries(geometries["admin_0_boundary_lines_land"], crs=projection,
                            facecolor="none", edgecolor="black", linewidth=0.3, linestyle=":")
        image = axis.imshow(values, origin="upper", extent=extent, transform=projection,
                            cmap="Blues_r", vmin=limits[model][0], vmax=limits[model][1],
                            interpolation="nearest", regrid_shape=2000)
        bar = fig.colorbar(image, ax=axis, orientation="horizontal", pad=0.05, shrink=0.6)
        bar.set_label(FLUX_UNITS)
        axis.set_title(f"Global CH4 Flux - {year} | {labels[model]} | {budget:.2f} Tg CH4/yr\n"
                       f"Upland postprocessed (GWL {mask_year}) | native 0.05° grid overview")
        path = (output_dir / name).with_suffix(".png")
        partial = path.with_suffix(".part.png")
        fig.savefig(partial, dpi=300, bbox_inches="tight")
        plt.close(fig)
        partial.replace(path)
        paths.append(path)
        print(f"{year}: saved {path.name}; raw PNG color limits={limits[model]}; "
              f"processed budget={budget:.4f} Tg CH4/yr", flush=True)
        del values
    return paths


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--year", type=int, default=2020)
    parser.add_argument("--raw-dir", type=Path, default=RAW_DIR)
    parser.add_argument("--output-dir", type=Path, default=OUTPUT_DIR)
    parser.add_argument("--upland-path", type=Path, default=UPLAND_PATH)
    parser.add_argument("--aridity-monthly-source", type=Path,
                        help="Compare this GWL-only 12-band year with static aridity; no new inference")
    parser.add_argument("--aridity-fraction", type=Path,
                        default=ROOT / "Dataset/Global_Aridity_Index/aridity_fraction_AIge003_005deg.tif")
    parser.add_argument("--annual-years", type=int, nargs="+",
                        help="Render annual processed flux PNGs using the original raw-map style")
    parser.add_argument("--workers", type=int, default=1,
                        help="Number of processes for annual PNG rendering")
    args = parser.parse_args()
    if args.aridity_monthly_source:
        plot_aridity_comparison(args.aridity_monthly_source, args.aridity_fraction, args.output_dir)
        return
    if args.workers < 1:
        parser.error("--workers must be positive")
    if args.annual_years is not None:
        if args.workers == 1:
            for year in args.annual_years:
                plot_annual_processed(year, args.raw_dir, args.output_dir)
        else:
            from concurrent.futures import ProcessPoolExecutor
            from itertools import repeat

            with ProcessPoolExecutor(max_workers=args.workers) as executor:
                for _ in executor.map(plot_annual_processed, args.annual_years,
                                      repeat(args.raw_dir), repeat(args.output_dir)):
                    pass
    else:
        plot_review(args.year, args.raw_dir, args.output_dir, args.upland_path)


if __name__ == "__main__":
    main()
