"""Combine direct seed42 native 10 m AE predictions for the two selected cases."""
import sys

import cartopy.crs as ccrs
import matplotlib.pyplot as plt
from matplotlib.colors import FuncNorm, LinearSegmentedColormap
from matplotlib.lines import Line2D
from matplotlib.patches import Rectangle
from matplotlib.ticker import MaxNLocator
from cartopy.mpl.ticker import LongitudeFormatter, LatitudeFormatter
import numpy as np
import rasterio
from rasterio.transform import array_bounds
from rasterio.warp import reproject, transform_bounds, Resampling
from rasterio.windows import from_bounds, Window

from common import (ROOT, UNITS, FLUX_LABEL, flux_cmap,
                    add_sites, cached_basemap, read_chambers, signature, save_figure, write_json)
from plot_regional_comparison import paired_rmse


def shared_color_scale(limits, zero_fraction=0.08):
    """One physical scale within a case, with a short pale tail ending at zero.

    Preserve a linear detailed uptake interval; compress the interval above it
    into the rightmost part of the same scale. Intermediate fluxes remain
    mapped in order, and zero maps to pure white.
    """
    lower, upper = map(float, limits)
    if not lower < upper < 0 or not 0 < zero_fraction < 0.5:
        raise ValueError("Expected negative detailed color limits and a zero-tail fraction in (0, 0.5)")
    knot = 1 - zero_fraction

    def forward(values):
        values = np.ma.asarray(values)
        return np.ma.where(values <= upper, (values - lower) / (upper - lower) * knot,
                           knot + (values - upper) / (-upper) * zero_fraction)

    def inverse(values):
        values = np.ma.asarray(values)
        return np.ma.where(values <= knot, lower + values / knot * (upper - lower),
                           upper + (values - knot) / zero_fraction * (-upper))

    positions = np.r_[np.linspace(0, knot, 256), 1.]
    colors = np.vstack([flux_cmap()(np.linspace(0, 1, 256)), [1., 1., 1., 1.]])
    cmap = LinearSegmentedColormap.from_list("uptake_with_white_zero", list(zip(positions, colors)), N=1024)
    cmap.set_bad("0.92")
    return FuncNorm((forward, inverse), vmin=lower, vmax=0., clip=False), cmap


def class_fraction(classes, source_valid):
    """The approved GWL definition, including exclusion of class 188 and ocean."""
    sys.path.insert(0, str(ROOT / "code/preprocessing"))
    from gwl_upland_005deg import VALID_CODES, CLASSES
    unexpected = np.unique(classes[source_valid & ~np.isin(classes, list(CLASSES))])
    if unexpected.size:
        raise ValueError(f"Undefined source-valid GWL classes: {unexpected.tolist()}")
    valid = source_valid & np.isin(classes, VALID_CODES)
    fraction = np.where(valid, (classes == 0).astype(np.float32), np.nan)
    return fraction, valid.astype(np.float32)


def local_upland(config, year, shape, transform, crs, prefix):
    """Overlap-average the real 30 m classification onto the existing 10 m grid.

    This transfers a coarser land classification; it adds no 10 m wetland detail.
    Means condition on valid classes, just as in the native 0.05° GWL product.
    """
    sys.path.insert(0, str(ROOT / "code/preprocessing"))
    from gwl_upland_005deg import tile_bounds
    west, south, east, north = transform_bounds(crs, "EPSG:4326", *array_bounds(*shape, transform))
    # Select from filenames without opening hundreds of unrelated rasters.
    tiles = []
    for path in (config["gwl_tiles"] / str(year)).glob("*.tif"):
        _, left, bottom, right, top = tile_bounds(path.name)
        if left < east and right > west and bottom < north and top > south:
            tiles.append(path)
    if not tiles:
        raise FileNotFoundError(f"No GWL {year} tiles for {prefix}")
    # Both requested cases fit within E20N70. Do not silently mishandle a tile seam.
    if len(tiles) != 1:
        raise ValueError(f"{prefix} crosses {len(tiles)} GWL tiles; explicit seam-aware aggregation is required")
    source_path = tiles[0]
    _, left, bottom, right, top = tile_bounds(source_path.name)
    if not (left <= west < east <= right and bottom <= south < north <= top):
        raise ValueError(f"Incomplete nominal GWL footprint for {prefix}")
    with rasterio.open(source_path) as source:
        if source.crs.to_epsg() != 4326 or source.count != 1:
            raise ValueError(f"Unexpected GWL grid: {source_path}")
        window = from_bounds(west, south, east, north, source.transform)
        c0, r0 = max(0, int(np.floor(window.col_off)) - 2), max(0, int(np.floor(window.row_off)) - 2)
        c1 = min(source.width, int(np.ceil(window.col_off + window.width)) + 2)
        r1 = min(source.height, int(np.ceil(window.row_off + window.height)) + 2)
        window = Window(c0, r0, c1 - c0, r1 - r0)
        classes = source.read(1, window=window)
        source_valid = source.read_masks(1, window=window) > 0
        if source.nodata in [0, *range(180, 188)]:
            raise ValueError("GWL nodata conflicts with a retained valid class")
        fraction, coverage = class_fraction(classes, source_valid)
        target = np.full(shape, np.nan, dtype=np.float32)
        valid_fraction = np.full(shape, np.nan, dtype=np.float32)
        options = dict(src_transform=source.window_transform(window), src_crs=source.crs,
                       dst_transform=transform, dst_crs=crs, resampling=Resampling.average,
                       dst_nodata=np.nan, num_threads=2)
        reproject(fraction, target, src_nodata=np.nan, **options)
        reproject(coverage, valid_fraction, **options)
    finite = np.isfinite(target)
    if np.any((target[finite] < 0) | (target[finite] > 1)):
        raise ValueError("Local GWL fraction outside [0,1]")
    metadata = {"source": signature([source_path]), "year": year,
                "definition": "0 upland; 180–187 non-upland; source invalid, 188 and 255 excluded",
                "aggregation": "GDAL overlap average of valid 30 m classes into the native UTM 10 m pixels; no inferred finer wetland information",
                "valid_fraction_usage": "diagnostic only; never multiply into the flux",
                "native_window": list(window.flatten()), "known_source_pixels": int(coverage.sum()),
                "unknown188_source_pixels": int((classes == 188).sum()),
                "ocean255_source_pixels": int((classes == 255).sum()),
                "fraction_min": float(np.nanmin(target)), "fraction_max": float(np.nanmax(target)),
                "missing_target_pixels": int((~finite).sum())}
    # Store the derived masks to make the added postprocessing panel reproducible.
    for name, values in (("upland_fraction", target), ("valid_fraction", valid_fraction)):
        path = config["cache_dir"] / f"{prefix}_{name}.tif"
        with rasterio.open(path, "w", driver="GTiff", width=shape[1], height=shape[0], count=1,
                           dtype="float32", crs=crs, transform=transform, nodata=np.nan,
                           compress="deflate") as output:
            output.write(values, 1)
            output.update_tags(units="1", source=str(source_path), aggregation=metadata["aggregation"])
    write_json(config["cache_dir"] / f"{prefix}_upland.json", metadata)
    return target, metadata


def local_aridity(config, shape, transform, crs, prefix):
    """Transfer the existing 0.05° fraction without inventing finer AI detail."""
    from upland_postprocessing import aridity_metadata

    metadata = aridity_metadata(config["aridity_path"])
    fraction = np.full(shape, np.nan, dtype=np.float32)
    with rasterio.open(config["aridity_path"]) as source:
        reproject(rasterio.band(source, 1), fraction,
                  src_transform=source.transform, src_crs=source.crs, src_nodata=source.nodata,
                  dst_transform=transform, dst_crs=crs, dst_nodata=np.nan,
                  resampling=Resampling.nearest, num_threads=2)
    metadata["resampling"] = "Nearest 0.05 degree static fraction on the native 10 m grid; no finer aridity information"
    path = config["cache_dir"] / f"{prefix}_aridity_fraction.tif"
    with rasterio.open(path, "w", driver="GTiff", width=shape[1], height=shape[0], count=1,
                       dtype="float32", crs=crs, transform=transform, nodata=np.nan, compress="deflate") as output:
        output.write(fraction, 1)
        output.update_tags(**metadata, units="1")
    metadata["native_fraction_raster"] = str(path)
    return fraction, metadata


def load_case(config, slug, year):
    from plot_local_10m_unet import CASES
    from prepare_native_10m import prepare_case
    case = next(c for c in CASES if c["slug"] == slug and c["year"] == year)
    if config["month"] != 7:
        raise ValueError("Existing native 10 m rasters are July only; no month substitution")
    prefix = f"{slug}_{year}_july_native_10m"
    native_paths, inference_metadata = prepare_case(config, case)
    values, paths, reference = {}, [], None
    for name in ("base", "final"):
        path = native_paths[name]
        with rasterio.open(path) as source:
            grid = source.shape, source.transform, source.crs
            if reference is not None and grid != reference:
                raise ValueError("Native 10 m Base/final grids disagree")
            if source.res != (10, 10) or source.crs.to_epsg() is None:
                raise ValueError(f"Unexpected native grid: {path}")
            reference = grid
            values[name] = source.read(1, masked=True).filled(np.nan)
        paths.append(path)
    shape, transform, crs = reference
    metadata = {"case": slug, "year": year, "sources": signature(paths),
                "units": UNITS, "unit_evidence": "plot_local_10m_unet.predict_case converts normalized predictions with monthly y_mean/y_std before saving",
                "inference": inference_metadata}
    if not config["without_10m_postprocessing"]:
        try:
            fraction, gwl_metadata = local_upland(config, year, shape, transform, crs, prefix)
        except FileNotFoundError as error:
            metadata["postprocessing_unavailable"] = str(error)
            print(f"Omitting postprocessing: {error}", flush=True)
        else:
            from upland_postprocessing import multiply_upland
            aridity, aridity_metadata = local_aridity(config, shape, transform, crs, prefix)
            values["processed"] = multiply_upland(multiply_upland(values["final"], fraction), aridity)
            metadata["gwl"] = gwl_metadata
            metadata["aridity"] = aridity_metadata
            path = config["cache_dir"] / f"{prefix}_postprocessed.tif"
            with rasterio.open(path, "w", driver="GTiff", width=shape[1], height=shape[0], count=1,
                               dtype="float32", crs=crs, transform=transform, nodata=np.nan, compress="deflate") as out:
                out.write(values["processed"], 1)
                out.update_tags(**inference_metadata["identity"]["checkpoints"], units=UNITS,
                                **aridity_metadata,
                                sign_convention="negative denotes uptake",
                                raw_source=str(native_paths["final"]),
                                formula="seed42_native_10m_final * local_GWL_upland_fraction * static_aridity_fraction")
            metadata["postprocessed_raster"] = str(path)
    return case, values, transform, crs, metadata


def plot_figure(config):
    from plot_local_10m_unet import cell_bounds, sample_outputs
    cases = [load_case(config, "kilpisjarvi", 2018), load_case(config, "pallas", 2019)]
    chamber_seed = 42
    chamber_counts = {"kilpisjarvi": 3, "pallas": 4}
    rng = np.random.default_rng(chamber_seed)
    processed = all("processed" in item[1] for item in cases)
    columns = 4 if processed else 3
    zero_fraction = config.get("high_resolution_zero_bar_fraction", 0.08)
    fig, axes = plt.subplots(2, columns, figsize=(3.5 * columns, 9.6), subplot_kw={"projection": ccrs.PlateCarree()})
    fig.subplots_adjust(left=0.04, right=0.985, top=0.93, bottom=0.15, wspace=0.15, hspace=0.60)
    audit = {"units": UNITS, "color_limits": {},
             "color_scale_method": "Each case has its own colorbar. Within that row, Base, raw U-Net and postprocessed U-Net share the same physical normalization: a linear detailed uptake interval followed by a compressed pale interval ending at zero (pure white). Colorbar break marks this compression; no flux values are altered.",
             "compressed_bar_fraction": zero_fraction,
             "zero_color": "#ffffff", "colorbar_count": len(cases), "chamber_markers_shown": True,
             "chamber_sampling_seed": chamber_seed,
             "rmse_method": "Unweighted July RMSE at the displayed chamber sites, using the same finite observations and their native 10 m pixels for every displayed model.",
             "postprocessing_panel_included": processed, "cases": [],
             "basemap": "none" if config["without_basemap"] else "cached OpenStreetMap"}
    colorbars = []
    for i, (case, values, transform, crs, metadata) in enumerate(cases):
        samples = read_chambers(config, case["year"], config["month"])
        inside = [(r, c) in case["cells"] for r, c in zip(samples["row"], samples["col"])]
        samples = {key: value[inside] for key, value in samples.items()}
        metadata["n_chambers"] = len(samples["flux"])
        if not metadata["n_chambers"]:
            raise ValueError(f"No July chamber observations in the selected cells for {case['name']}, {case['year']}")
        count = chamber_counts[case["slug"]]
        selected = rng.choice(metadata["n_chambers"], size=count, replace=False)
        samples = {key: value[selected] for key, value in samples.items()}
        metadata["n_chambers_shown"] = count
        limits = config["high_resolution_limits"]
        if limits is None:
            raw = values["final"][np.isfinite(values["final"])]
            base = values["base"][np.isfinite(values["base"])]
            lower, upper = np.percentile(raw, [1, 99])
            lower, upper = min(lower, base.min()), max(upper, base.max())
            margin = max(0.03 * (upper - lower), 1e-6)
            limits = [float(lower - margin), float(upper + margin)]
        norm, cmap = shared_color_scale(limits, zero_fraction)
        audit["color_limits"][case["slug"]] = {
            "shared_detailed_interval": limits, "shared_full_interval": [limits[0], 0.],
            "compressed_interval": [limits[1], 0.]}
        left, bottom, right, top = array_bounds(*values["final"].shape, transform)
        west, south, east, north = transform_bounds(crs, "EPSG:4326", left, bottom, right, top)
        extent = (west - 0.008, east + 0.008, south - 0.008, north + 0.008)
        names = [None, "base", "final"] + (["processed"] if processed else [])
        titles = ["Local context", "LSTM", "U-Net, before postprocessing", "U-Net × post process"]
        predictions = sample_outputs({key: values[key] for key in names[1:]}, transform, crs,
                                     samples["longitude"], samples["latitude"])
        n_used, rmses = paired_rmse(samples["flux"], *predictions.values())
        rmse = dict(zip(predictions, rmses))
        metadata["rmse"] = {**rmse, "n_used": n_used, "units": UNITS}
        values_at_chambers = {"observed": samples["flux"], **predictions}
        metadata["values_at_chambers"] = {
            name: [float(value) if np.isfinite(value) else None for value in flux]
            for name, flux in values_at_chambers.items()
        }
        for j, (axis, key) in enumerate(zip(axes[i], names)):
            axis.set_extent(extent, crs=ccrs.PlateCarree())
            axis.set_facecolor("0.92")
            title = titles[j]
            if key is None:
                if not config["without_basemap"]:
                    cached_basemap(axis, config["high_resolution_basemap_cache"], 12)
            else:
                title += f"\nRMSE = {rmse[key]:.3f}"
                image = axis.imshow(values[key], origin="upper", extent=(left, right, bottom, top),
                                    transform=ccrs.epsg(crs.to_epsg()), interpolation="nearest",
                                    regrid_shape=max(values[key].shape),
                                    cmap=cmap, norm=norm, rasterized=True)
            for r, c in case["cells"]:
                x0, y0, x1, y1 = cell_bounds(r, c)
                axis.add_patch(Rectangle((x0, y0), x1-x0, y1-y0, fill=False, edgecolor="black",
                                         linewidth=0.65, transform=ccrs.PlateCarree(), zorder=6))
            add_sites(axis, samples, values_at_chambers["observed" if key is None else key])
            grid = axis.gridlines(draw_labels=True, linewidth=0.3, alpha=0.4, x_inline=False, y_inline=False)
            grid.top_labels = grid.right_labels = False
            grid.left_labels = j == 0
            grid.xlocator = MaxNLocator(3)
            grid.ylocator = MaxNLocator(4)
            grid.xformatter = LongitudeFormatter(number_format=".2f")
            grid.yformatter = LatitudeFormatter(number_format=".2f")
            grid.xlabel_style = grid.ylabel_style = {"size": 15}
            axis.set_title(title, fontsize=18)
        axes[i, 0].text(0, 1.15, f"({chr(97 + i)}) {case['name']}, July {case['year']}",
                        transform=axes[i, 0].transAxes, fontsize=18)
        audit["cases"].append(metadata)
        colorbars.append((i, image, limits))
    fig.canvas.draw()
    for i, image, limits in colorbars:
        first, last = axes[i, 1].get_position(), axes[i, -1].get_position()
        cax = fig.add_axes([first.x0, min(first.y0, last.y0) - 0.06,
                            last.x1 - first.x0, 0.018])
        bar = fig.colorbar(image, cax=cax, orientation="horizontal", extend="min")
        ticks = MaxNLocator(4).tick_values(*limits)
        ticks = ticks[(ticks > limits[0]) & (ticks < limits[1])]
        bar.set_ticks(np.r_[ticks, 0.], labels=[f"{v:.2f}" for v in ticks] + ["0"])
        bar.set_label(FLUX_LABEL, fontsize=18)
        bar.ax.tick_params(labelsize=15)
        # Break within this case's compressed tail. Zero is exactly white.
        cut = 1 - zero_fraction * 0.60
        bar.ax.add_patch(Rectangle((cut - 0.008, 0), 0.016, 1, transform=bar.ax.transAxes,
                                   facecolor="white", edgecolor="none", zorder=4))
        for y in (0., 1.):
            for dx in (-0.005, 0.005):
                bar.ax.plot([cut + dx - 0.004, cut + dx + 0.004], [y - 0.18, y + 0.18],
                            color="0.2", lw=0.8, transform=bar.ax.transAxes, clip_on=False, zorder=5)
    fig.legend(handles=[Line2D([], [], marker="o", linestyle="none", color="#c62828",
                               markersize=5, label="Chamber site")],
               loc="lower left", bbox_to_anchor=(0.04, 0.055), frameon=False, fontsize=15)
    # fig.text(0.5, 0.012, "Each case has its own colorbar; right end compressed to 0 (white). Outlines: 0.05° cells. GWL support: nominal 30 m.",
    #          ha="center", fontsize=9)
    return save_figure(fig, "high_resolution_10m_kilpisjarvi_2018_pallas_2019", config, audit)


if __name__ == "__main__":
    from plot_figures import single_main
    single_main("high-resolution")
