"""1990–2009 means on each model's native grid, with explicit unit/mask audit."""
import calendar
import csv
from contextlib import ExitStack
import json

import cartopy.crs as ccrs
from cartopy.io import shapereader
import matplotlib.pyplot as plt
import netCDF4
import numpy as np
import rasterio
from rasterio.windows import Window
from scipy.sparse import csr_matrix

from common import (ROOT, UNITS, FLUX_LABEL, signature, write_json, save_figure, nonlinear_flux_scale,
                    cached_coastline, product_metadata, postprocess_product, selected_checkpoints)

EARTH_RADIUS_M = 6371000.0


def weighted_mean(months, days, monthly_total=False, positive_uptake=False):
    """Strict complete-period support: never average a partly missing time series."""
    months = np.asarray(months, dtype=np.float64)
    days = np.asarray(days, dtype=np.float64)
    if months.shape[0] != len(days) or np.any(days <= 0) or np.isinf(months).any():
        raise ValueError("Invalid month/day input")
    weights = days.reshape((-1,) + (1,) * (months.ndim - 1))
    valid = np.isfinite(months).all(axis=0)
    # Monthly totals are divided by days BEFORE weighting, equivalent to sum / days.
    daily = months / weights if monthly_total else months
    result = (daily * weights).sum(axis=0) / days.sum()
    result = np.where(valid, result, np.nan)
    return -result if positive_uptake else result


def time_days(config):
    return np.asarray([calendar.monthrange(y, m)[1]
                       for y in range(config["years"][0], config["years"][1] + 1)
                       for m in range(1, 13)])


def statistics(values, limits=None):
    finite = values[np.isfinite(values)]
    result = {"shape": list(values.shape), "valid_cells": int(finite.size),
              "missing_cells": int(values.size - finite.size)}
    if finite.size:
        result.update(min=float(finite.min()), max=float(finite.max()))
        if limits:
            result.update(below_colorbar=int((finite < limits[0]).sum()),
                          above_colorbar=int((finite > limits[1]).sum()))
    return result


def mean_monthly_products(config):
    start, end = config["years"]
    sources, tags = [], []
    for year in range(start, end + 1):
        path, metadata = product_metadata(config, year)
        sources.append(path)
        tags.append(metadata)
    for key in ("base_checkpoint", "unet_checkpoint", "upland_fraction_source", "mask_year_policy",
                "postprocessing_formula", "aridity_fraction_source", "aridity_fraction_sha256"):
        if len({t.get(key) for t in tags}) != 1:
            raise ValueError(f"Monthly final products mix {key}")
    identity = {"algorithm": "day_weighted_native_complete_period_v1",
                "sources": signature(sources), "years": config["years"]}
    cache = config["cache_dir"] / f"our_mean_{start}_{end}.npz"
    sidecar = cache.with_suffix(".json")
    if cache.exists() and sidecar.exists() and json.loads(sidecar.read_text())["identity"] == identity:
        with np.load(cache) as saved:
            audit = json.loads(sidecar.read_text())["audit"]
            audit["statistics"] = statistics(saved["values"], config["global_limits"])
            return saved["values"], saved["lat"], saved["lon"], audit
    total_days = int(time_days(config).sum())
    partial = 0
    with ExitStack() as stack:
        stack.enter_context(rasterio.Env(GDAL_CACHEMAX=128 * 1024**2))
        rasters = [stack.enter_context(rasterio.open(p)) for p in sources]
        ref = rasters[0]
        if any(s.shape != ref.shape or s.transform != ref.transform or s.crs != ref.crs for s in rasters):
            raise ValueError("Product grids differ; resampling is prohibited")
        values = np.full(ref.shape, np.nan, dtype=np.float32)
        lat = ref.transform.f + (np.arange(ref.height) + 0.5) * ref.transform.e
        lon = ref.transform.c + (np.arange(ref.width) + 0.5) * ref.transform.a
        for row in range(0, ref.height, 128):
            window = Window(0, row, ref.width, min(128, ref.height - row))
            shape = (int(window.height), ref.width)
            total = np.zeros(shape, dtype=np.float64)
            count = np.zeros(shape, dtype=np.uint16)
            for year, source in zip(range(start, end + 1), rasters):
                monthly = source.read(window=window, masked=True).filled(np.nan)
                if np.isinf(monthly).any():
                    raise ValueError(f"Infinite flux in {source.name}")
                days = np.asarray([calendar.monthrange(year, m)[1] for m in range(1, 13)])
                finite_monthly = np.where(np.isfinite(monthly), monthly, 0).astype(np.float64)
                total += (finite_monthly * days[:, None, None]).sum(axis=0)
                count += np.isfinite(monthly).sum(axis=0).astype(np.uint16)
            complete = count == 12 * len(rasters)
            partial += int(((count > 0) & ~complete).sum())
            output = total / total_days
            output[~complete] = np.nan
            values[row:row + shape[0]] = output
            print(f"Final product mean: rows {row}–{row + shape[0]}", flush=True)
    audit = {"units": UNITS, "sign": "negative uptake; emissions retained", "days": total_days,
             "mask": "Native monthly final-product validity, including annual GWL upland fraction; strict complete-period support",
             "partial_time_cells_excluded": partial, "product_metadata": tags[0],
             "upland_mask_years": {str(y): t["upland_mask_year"] for y, t in zip(range(start, end + 1), tags)},
             "statistics": statistics(values, config["global_limits"])}
    temp = cache.with_suffix(".part.npz")
    np.savez_compressed(temp, values=values, lat=lat, lon=lon)
    temp.replace(cache)
    write_json(sidecar, {"identity": identity, "audit": audit})
    return values, lat, lon, audit


def mean_product(config):
    values, lat, lon, audit = mean_monthly_products(config)
    path, _ = product_metadata(config, config["years"][0])
    # A static multiplier commutes with the day-weighted mean. Keep the existing
    # GWL-only cache reusable and apply aridity to the displayed mean and budget.
    with rasterio.open(path) as source:
        values, tags = postprocess_product(values, source, config)
    audit = {**audit, "product_metadata": tags,
             "mask": "Annual GWL upland and static AI>=0.03 aridity fractions; strict complete-period support",
             "statistics": statistics(values, config["global_limits"])}
    return values, lat, lon, audit


def baseline_fractions(config, latitude, longitude):
    """Aggregate the joint 0.05-degree fractions over each full 0.5-degree cell."""
    from upland_postprocessing import aridity_metadata, assert_grid_alignment, clamp_mask_year

    start, end = config["years"]
    mask_years = {year: clamp_mask_year(year) for year in range(start, end + 1)}
    upland_path = config["upland_path"]
    aridity_path = config["aridity_path"]
    with netCDF4.Dataset(upland_path) as source, rasterio.open(aridity_path) as aridity_source:
        fine_lat, fine_lon = assert_grid_alignment(aridity_source, source)
        if (len(fine_lat) != 10 * len(latitude) or len(fine_lon) != 10 * len(longitude)
                or not np.allclose(fine_lat.reshape(-1, 10).mean(axis=1), latitude[::-1], rtol=0, atol=1e-10)
                or not np.allclose(fine_lon.reshape(-1, 10).mean(axis=1), longitude, rtol=0, atol=1e-10)):
            raise ValueError("Each native LSTM cell must align with a 10 by 10 block of fraction cells")

        group_shape = (len(latitude), 10, len(longitude), 10)
        aridity = aridity_source.read(1, masked=True).filled(np.nan)
        source.set_auto_mask(False)
        upland = source["upland_fraction"]
        years = list(source["year"][:])
        indices = {year: years.index(year) for year in dict.fromkeys(mask_years.values())}
        support = np.isfinite(aridity)
        for index in indices.values():
            support &= np.isfinite(upland[index])
        coarse_support = support.reshape(group_shape).any(axis=(1, 3))

        # The equal longitude widths cancel. The latitude weights cover the full cell.
        fine_edges = np.deg2rad(edges(fine_lat, latitude=True))
        row_areas = np.abs(np.diff(np.sin(fine_edges))).reshape(-1, 10)
        weights = row_areas / (10 * row_areas.sum(axis=1, keepdims=True))
        fractions = {}
        for year, index in indices.items():
            joint = np.multiply(upland[index], aridity, dtype=np.float64)
            joint[~support] = 0
            longitude_sum = joint.reshape(group_shape).sum(axis=3)
            aggregated = (longitude_sum * weights[:, :, None]).sum(axis=1)
            aggregated[~coarse_support] = np.nan
            fractions[year] = aggregated[::-1]

    audit = {"upland_fraction_applied": True, "upland_fraction_source": signature([upland_path]),
             "upland_mask_years": {str(year): value for year, value in mask_years.items()},
             "postprocessing_formula": "LSTM flux * spherical area mean of the 0.05-degree annual GWL and static aridity product",
             "mask": "Complete-period finite LSTM predictions and common fine-grid GWL and aridity support. Fine cells without coverage contribute no mass. The denominator is the full 0.5-degree cell area.",
             **aridity_metadata(aridity_path)}
    return {year: fractions[mask_year] for year, mask_year in mask_years.items()}, audit


def mean_baseline(config):
    from prepare_lstm_baseline import prepare_baseline
    identity = prepare_baseline(config)
    years = range(config["years"][0], config["years"][1] + 1)
    days = time_days(config).reshape(-1, 12)
    yearly, coordinates = [], None
    for year, year_days in zip(years, days, strict=True):
        with np.load(config["cache_dir"] / f"lstm_baseline_05deg_{year}.npz") as data:
            if coordinates is None:
                coordinates = data["lat"], data["lon"]
                fractions, processing = baseline_fractions(config, *coordinates)
                valid_months = np.zeros(fractions[year].shape, dtype=np.uint16)
            elif not all(np.array_equal(data[k], v) for k, v in zip(("lat", "lon"), coordinates)):
                raise ValueError("Baseline native coordinates change")
            flux = data["flux"]
            valid_months += np.isfinite(flux).sum(axis=0, dtype=np.uint16)
            yearly.append(weighted_mean(flux, year_days) * fractions[year])
    values = weighted_mean(np.stack(yearly), days.sum(axis=1))
    partial = (valid_months > 0) & (valid_months < days.size) & np.isfinite(fractions[years[0]])
    audit = {**identity, **processing, "partial_time_cells_excluded": int(partial.sum()),
             "statistics": statistics(values, config["global_limits"])}
    return values, *coordinates, audit


def mean_tem(config):
    with netCDF4.Dataset(config["tem_path"]) as source:
        var = source["ch4_oxidation"]
        if var.getncattr("unit") != "mg/m2/day" or var.getncattr("description") != "CH4 oxidation from soil sink":
            raise ValueError("Unrecognized TEM oxidation units/variable; inspect the source")
        years, months = source["year"][:], source["month"][:]
        if not np.array_equal(months, np.arange(1, 13)):
            raise ValueError("Incomplete TEM month coordinate")
        arrays = []
        for year in range(config["years"][0], config["years"][1] + 1):
            index = np.flatnonzero(years == year)
            if len(index) != 1:
                raise ValueError(f"TEM missing or duplicate year: {year}")
            arrays.append(np.ma.filled(var[:, int(index[0]), :, :], np.nan).transpose(0, 2, 1))
        data = np.concatenate(arrays)
        lat, lon = np.asarray(source["latitude"][:]), np.asarray(source["longitude"][:])
        attributes = var.__dict__
    coordinate_note = "Use supplied cell centers"
    if (np.array_equal(np.sort(lat), np.arange(-89.5, 90.5, 0.5))
            and np.array_equal(np.sort(lon), np.arange(-180., 180., 0.5))):
        # Matching the historical TEM and vegetation NC labels aligns their
        # valid masks. Both label the southwest corner of each 0.5° cell.
        inside = lat < 90.
        if not np.isnan(data[:, ~inside]).all():
            raise ValueError("The historical TEM row labeled 90°N must be missing")
        data = data[:, inside]
        lat, lon = lat[inside] + 0.25, lon + 0.25
        coordinate_note = ("Historical TEM labels match the southwest corners of the vegetation grid. "
                           "Add 0.25° to each axis for physical centers and omit the empty 90°N label.")
    finite = data[np.isfinite(data)]
    if not finite.size:
        raise ValueError("TEM oxidation has no finite data in the requested period")
    # Retain the rare small positive values in the native signed component.
    positive = finite[finite > 0]
    values = weighted_mean(data, time_days(config))
    audit = {"source": signature([config["tem_path"]]), "variable": "ch4_oxidation", "attributes": attributes,
             "units": UNITS, "sign": "native negative uptake; no sign change",
             "sign_evidence": "Existing TEM-MDM.ipynb uses the signed historical ch4_oxidation as its reference; source describes total flux as oxidation + emission",
             "positive_monthly_values_retained": int(positive.size),
             "positive_monthly_range": [float(positive.min()), float(positive.max())] if positive.size else [],
             "source_anomaly": "The soil-sink component contains rare positive monthly values; their origin is undocumented. Retained unchanged, not interpreted as additional uptake.",
             "mask": "Native oxidation NaNs retained; finite zeros retained. No external land/upland mask. Source does not document a separate land fraction or per-upland-area normalization.",
             "coordinate_note": coordinate_note,
             "partial_time_cells_excluded": int((np.isfinite(data).any(axis=0) & ~np.isfinite(data).all(axis=0)).sum()),
             "statistics": statistics(values, config["global_limits"])}
    return values, lat, lon, audit


def mean_memo(config):
    with netCDF4.Dataset(config["memo_path"]) as source:
        var = source["CH4uptake"]
        if var.units != "mgCH4/m2/month":
            raise ValueError("Unrecognized MeMo units; no assumed conversion")
        if (not np.array_equal(source["Time"][:], np.arange(1, 241))
                or "1990-2009" not in source.description or source["Time"].units != "months"):
            raise ValueError("MeMo chronology cannot be established from metadata")
        start, end = config["years"]
        if start < 1990 or end > 2009:
            raise ValueError("MeMo covers only 1990–2009")
        data = np.ma.filled(var[(start - 1990) * 12:(end - 1989) * 12], np.nan)
        valid = np.isfinite(data)
        if not valid.any() or np.isinf(data).any() or np.any(data < 0):
            raise ValueError("MeMo positive-uptake convention needs review")
        lat, lon = np.asarray(source["Lat"][:]), np.asarray(source["Lon"][:])
        attributes = var.__dict__
        # JSON cannot represent the NaN _FillValue; describe it literally.
        attributes["_FillValue"] = "NaN"
    # MeMo stores monthly totals, so each mean uses the days in its valid months.
    days = time_days(config)
    valid_days = (valid * days[:, None, None]).sum(axis=0)
    values = np.full(data.shape[1:], np.nan, dtype=np.float64)
    monthly_sum = -np.nansum(data, axis=0, dtype=np.float64)
    np.divide(monthly_sum, valid_days, out=values, where=valid_days > 0)
    # Annual budgets integrate the sum of simulated uptake across the calendar period.
    budget_flux = np.where(valid_days > 0, monthly_sum / days.sum(), np.nan)
    audit = {"source": signature([config["memo_path"]]), "variable": "CH4uptake", "attributes": attributes,
             "conversion": "Negative sum of valid monthly uptake totals divided by the actual days in those months",
             "budget_aggregation": "Integrate valid monthly uptake totals on the native grid and divide by the full number of years",
             "units": UNITS, "time_decoding": "Time=1..240; origin January 1990 from global description and existing MeMo.ipynb",
             "mask": "Native 1-degree cells with at least one valid month are displayed. Cells missing every month are masked.",
             "partial_time_cells_included": int(((valid_days > 0) & ~valid.all(axis=0)).sum()),
             "statistics": statistics(values, config["global_limits"])}
    return values, lat, lon, audit, budget_flux


def edges(centers, latitude=False):
    centers = np.asarray(centers)
    diff = np.diff(centers)
    if len(centers) < 2 or not np.allclose(diff, diff[0]) or diff[0] == 0:
        raise ValueError("Expected regularly spaced native coordinate centers")
    result = np.r_[centers[0] - diff[0] / 2, centers + diff[0] / 2]
    return np.clip(result, -90, 90) if latitude else result


def cell_areas(latitude, longitude):
    """Spherical native-cell areas from supplied centers; no common-grid resampling."""
    lat_edges = np.deg2rad(edges(latitude, latitude=True))
    lon_edges = np.deg2rad(edges(longitude))
    return EARTH_RADIUS_M**2 * np.abs(np.diff(np.sin(lat_edges)))[:, None] * np.abs(np.diff(lon_edges))[None, :]


def annual_budget(values, latitude, longitude, days, n_years):
    """Annualize the signed period-mean flux over finite native cells.

    The year length is the actual period days divided by the number of years.
    Positive net_uptake means removal from the atmosphere.
    """
    values = np.asarray(values, dtype=np.float64)
    area = cell_areas(latitude, longitude)
    if values.shape != area.shape or n_years <= 0:
        raise ValueError("Invalid native grid or period for methane budget")
    valid = np.isfinite(values)
    if not valid.any():
        raise ValueError("No valid cells for methane budget")
    signed = float(np.sum(values[valid] * area[valid], dtype=np.float64) * days / n_years * 1e-15)
    return {"signed_net_flux_tg_ch4_year": signed, "net_uptake_tg_ch4_year": -signed,
            "valid_area_m2": float(area[valid].sum()), "valid_cells": int(valid.sum()),
            "days_per_mean_year": days / n_years,
            "method": "Sum signed daily flux for the budget × native spherical cell area × actual period days / year count × 1e-15 mg-to-Tg",
            "support": "Each model's displayed finite cells on its native grid"}


def axis_overlap(native_centers, target_centers, latitude=False):
    """One axis of the spherical cell overlap, indexed by target and native cell."""
    native = np.deg2rad(edges(native_centers, latitude=latitude))
    target = np.deg2rad(edges(target_centers, latitude=latitude))
    if latitude:
        native, target = np.sin(native), np.sin(target)
    native_low = np.minimum(native[:-1], native[1:])
    native_high = np.maximum(native[:-1], native[1:])
    target_low = np.minimum(target[:-1], target[1:])[:, None]
    target_high = np.maximum(target[:-1], target[1:])[:, None]
    # Include cells that straddle the antimeridian.
    shifts = (0.,) if latitude else (-2 * np.pi, 0., 2 * np.pi)
    weights = csr_matrix((len(target_centers), len(native_centers)))
    for shift in shifts:
        lower = np.maximum(target_low, native_low + shift)
        upper = np.minimum(target_high, native_high + shift)
        weights += csr_matrix(np.maximum(upper - lower, 0.))
    return weights


def vegetation_cell_uptake(values, lat, lon, veg_lat, veg_lon, days, n_years):
    """Integrate native-cell mean flux over each vegetation cell in Tg CH4 yr-1."""
    lat_overlap = axis_overlap(lat, veg_lat, latitude=True)
    lon_overlap = axis_overlap(lon, veg_lon)
    # A model's cell-mean flux contributes in proportion to its overlap area.
    # Missing model cells contribute no mass, as in the global budget.
    lat_integral = lat_overlap @ np.where(np.isfinite(values), values, 0.)
    integral = (lon_overlap @ lat_integral.T).T
    return integral * (-EARTH_RADIUS_M**2 * days / n_years * 1e-15)


def write_vegetation_budgets(config, datasets):
    path = ROOT / "Dataset/driver/vegetation_type_11.nc"
    with netCDF4.Dataset(path) as source:
        vegetation = source["vegetation_type_11"][:].filled(np.nan)
        # Use the same physical 0.5° cell centers as the ERA5 driver cache.
        veg_lat = np.asarray(source["lat"][:]) + 0.25
        veg_lon = np.asarray(source["lon"][:]) + 0.25
    classes = {int(code): vegetation == code for code in np.unique(vegetation) if np.isfinite(code)}
    if np.isnan(vegetation).any():
        classes["Unclassified"] = np.isnan(vegetation)
    start, end = config["years"]
    days = int(time_days(config).sum())
    columns = []
    for name, (_, lat, lon, metadata, budget_flux) in datasets.items():
        uptake = vegetation_cell_uptake(budget_flux, lat, lon, veg_lat, veg_lon, days, end - start + 1)
        amounts = [uptake[mask].sum() for mask in classes.values()]
        total = metadata["annual_budget"]["net_uptake_tg_ch4_year"]
        if not np.isclose(sum(amounts), total, rtol=1e-10, atol=1e-9):
            raise ValueError(f"Vegetation budgets do not add up to the global budget for {name}")
        columns.append([*amounts, total])
    output = config["output_dir"] / f"global_uptake_by_vegetation_{start}_{end}.csv"
    temporary = output.with_suffix(".csv.part")
    with temporary.open("w", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(["vegetation_type_11", *datasets])
        for label, *amounts in zip([*classes, "Total"], *columns):
            writer.writerow([label, *(f"{value:.6f}" for value in amounts)])
    temporary.replace(output)
    return output


def load_comparison(config):
    datasets = {}
    audit = {"years": config["years"], "units": UNITS,
             "temporal_method": "Daily means use Gregorian month lengths. MeMo uses valid months per cell. The other products require complete-period support.",
             "color_limits": config["global_limits"], "native_grids_retained": True,
             "color_display": "Values beyond the color limits use the endpoint colors. Budgets integrate the signed fluxes.",
             "mask_caveat": "Our dataset and the LSTM baseline use GWL and aridity fractions. TEM and MeMo use their native coverage. Their files do not fully document land fractions.",
             "datasets": {}}
    audit["checkpoints"] = selected_checkpoints()
    days = int(time_days(config).sum())
    n_years = config["years"][1] - config["years"][0] + 1
    # Retain an audit even if a required source is missing; never invent a panel.
    for name, loader in [("Our dataset", mean_product), ("LSTM baseline", mean_baseline), ("TEM", mean_tem), ("MeMo", mean_memo)]:
        try:
            values, lat, lon, metadata, *budget = loader(config)
            budget_flux = budget[0] if budget else values
            metadata["annual_budget"] = annual_budget(budget_flux, lat, lon, days, n_years)
            datasets[name] = (values, lat, lon, metadata, budget_flux)
            audit["datasets"][name] = metadata
        except Exception as error:
            audit["datasets"][name] = {"error": str(error)}
    errors = [f"{name}: {item['error']}" for name, item in audit["datasets"].items() if "error" in item]
    if errors:
        write_json(config["output_dir"] / "global_comparison_audit.json", audit)
        raise RuntimeError("Global comparison incomplete: " + "; ".join(errors))
    return datasets, audit


def plot_figure(config):
    datasets, audit = load_comparison(config)
    cmap, norm, ticks = nonlinear_flux_scale(config["global_limits"])
    audit["color_normalization"] = {"type": "power", "gamma": norm.gamma, "ticks": ticks.tolist()}
    write_json(config["output_dir"] / "global_comparison_audit.json", audit)
    budget_path = config["output_dir"] / f"global_budgets_{config['years'][0]}_{config['years'][1]}.csv"
    with budget_path.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=["model", "net_uptake_tg_ch4_year", "signed_net_flux_tg_ch4_year", "valid_cells", "valid_area_m2"])
        writer.writeheader()
        for name, item in audit["datasets"].items():
            budget = item["annual_budget"]
            writer.writerow({"model": name, **{k: budget[k] for k in writer.fieldnames if k != "model"}})
    vegetation_path = write_vegetation_budgets(config, datasets)
    fig, axes = plt.subplots(2, 2, figsize=(12, 9), subplot_kw={"projection": ccrs.Robinson()})
    fig.subplots_adjust(left=0.015, right=0.985, top=0.94, bottom=0.16, wspace=0.04, hspace=0.12)
    coastline = list(shapereader.Reader(cached_coastline()).geometries())
    titles = ["Our dataset, 0.05°", "LSTM, 0.5°", "TEM, 0.5°", "MeMo, 1.0°"]
    # Wrapped cells require transparent missing values; the axes supply the same grey background.
    cmap.set_bad((0, 0, 0, 0))
    for index, (axis, dataset, title) in enumerate(zip(axes.flat, datasets.values(), titles)):
        values, lat, lon, metadata, _ = dataset
        axis.set_global()
        axis.set_facecolor("0.92")
        x, y = edges(lon), edges(lat, latitude=True)
        # Chunk native cells to bound projection memory. No computational regridding.
        for row in range(0, len(lat), 128):
            end = min(row + 128, len(lat))
            image = axis.pcolormesh(x, y[row:end + 1], values[row:end], transform=ccrs.PlateCarree(),
                                    shading="flat", cmap=cmap, norm=norm, rasterized=True)
        axis.add_geometries(coastline, ccrs.PlateCarree(), facecolor="none", edgecolor="0.25", linewidth=0.35)
        axis.set_title(f"({chr(97 + index)}) {title}", loc="left", pad=5, fontsize=16)
        budget = metadata["annual_budget"]["net_uptake_tg_ch4_year"]
        axis.text(0.035, 0.08, f"Net uptake: {budget:.2f} Tg CH₄ yr⁻¹", transform=axis.transAxes,
                  fontsize=14, zorder=10, bbox={"facecolor": "white", "alpha": 0.85, "edgecolor": "none", "pad": 2})
    color_axis = fig.add_axes([0.25, 0.085, 0.5, 0.022])
    bar = fig.colorbar(image, cax=color_axis, orientation="horizontal", extend="min", ticks=ticks)
    bar.set_label(FLUX_LABEL, fontsize=14)
    bar.ax.tick_params(labelsize=12)
    fig.suptitle(f"Mean soil methane flux, {config['years'][0]}–{config['years'][1]}", y=0.99, fontsize=18)
    # fig.text(0.5, 0.008, "Annual budgets integrate each model's displayed valid cells; land/upland masks differ.",
    #          ha="center", fontsize=9)
    stem = f"global_comparison_{config['years'][0]}_{config['years'][1]}"
    paths = save_figure(fig, stem, config, audit)
    write_json(config["output_dir"] / "global_comparison_audit.json", audit)
    return [*paths, vegetation_path]


if __name__ == "__main__":
    from plot_figures import single_main
    single_main("global")
