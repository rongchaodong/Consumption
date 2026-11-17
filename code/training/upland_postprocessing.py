"""Apply aligned annual upland fractions to saved methane flux predictions."""

import argparse
import calendar
import hashlib
import json
import time
from datetime import datetime, timezone
from pathlib import Path

import netCDF4
import numpy as np
import rasterio
from rasterio.windows import Window


ROOT = Path(__file__).resolve().parents[2]
RAW_DIR = Path(__file__).resolve().parent / "extrapolation_maps/static_ae_history"
PROCESSED_DIR = RAW_DIR.parent / "005deg_processed"
UPLAND_PATH = (ROOT / "Dataset/GWL_FCS30D/upland_005deg/"
               "GWL_FCS30D_upland_fraction_2000_2022_005deg.nc")
ARIDITY_PATH = ROOT / "Dataset/Global_Aridity_Index/aridity_fraction_AIge003_005deg.tif"
GWL_FORMULA = "monthly_physical_flux * annual_upland_fraction"
ARIDITY_FORMULA = GWL_FORMULA + " * static_aridity_fraction"


def assert_aridity_alignment(source, aridity):
    if (aridity.count != 1 or aridity.shape != source.shape
            or aridity.crs != source.crs or aridity.transform != source.transform
            or aridity.crs.to_epsg() != 4326
            or aridity.transform.a <= 0 or aridity.transform.e >= 0
            or aridity.transform.b or aridity.transform.d):
        raise ValueError("Aridity fraction must match the exact prediction grid; no resampling")


def aridity_metadata(path):
    with rasterio.open(path) as source:
        tags = source.tags()
        if tags.get("threshold_ai") != "0.03" or tags.get("climatology") != "1970-2000":
            raise ValueError("Expected the static 1970-2000 AI>=0.03 fraction mask")
    return dict(
        aridity_fraction_source=str(Path(path).resolve()),
        aridity_fraction_sha256=_checksum(path), aridity_threshold_ai="0.03",
        aridity_climatology="1970-2000; static for all prediction years",
        fraction_combination="Product of separately aggregated fractions; approximate spatial intersection",
    )


def apply_aridity_to_monthly(input_path, output_path, aridity_path=ARIDITY_PATH, month=None):
    """Append aridity to an existing GWL-adjusted product, without multiplying GWL again."""
    input_path, output_path = Path(input_path), Path(output_path)
    if month is not None and not 1 <= month <= 12:
        raise ValueError("Month must be 1..12")
    if output_path.resolve() in (input_path.resolve(), Path(aridity_path).resolve()):
        raise ValueError("Output must differ from both input products")
    if output_path.exists():
        raise FileExistsError(output_path)
    metadata = aridity_metadata(aridity_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    partial = output_path.with_suffix(".tif.part")
    before = common_before = after = 0.0
    missing = changed = valid_before = valid_after = 0
    try:
        with rasterio.open(input_path) as source, rasterio.open(aridity_path) as aridity:
            assert_aridity_alignment(source, aridity)
            tags = source.tags()
            if (source.count != 12 or tags.get("postprocessing_formula") != GWL_FORMULA
                    or tags.get("aridity_fraction_source", "none") != "none"):
                raise ValueError("Input must be a GWL-only 12-band monthly product; refusing duplicate masks")
            if source.dtypes != ("float32",) * 12:
                raise ValueError("Expected the existing float32 monthly flux format")
            year = int(tags["year"])
            months = [month] if month is not None else list(range(1, 13))
            profile = {**source.profile, "count": len(months)}
            with rasterio.open(partial, "w", **profile) as target:
                target.update_tags(**{**tags, **metadata,
                    "postprocessing_formula": ARIDITY_FORMULA,
                    "aridity_input_product": str(input_path.resolve()),
                    "band_order": f"{year}-{month:02d}" if month is not None else tags["band_order"],
                    "nan_policy": "Preserve input NoData; missing aridity support gives NoData"})
                for band, selected in enumerate(months, 1):
                    target.update_tags(band, **source.tags(selected))
                    if source.descriptions[selected - 1]:
                        target.set_band_description(band, source.descriptions[selected - 1])
                    if source.units[selected - 1]:
                        target.set_band_unit(band, source.units[selected - 1])
                for row in range(0, source.height, 128):
                    window = Window(0, row, source.width, min(128, source.height - row))
                    fraction = aridity.read(1, window=window, masked=True).filled(np.nan)
                    values = source.read(months, window=window, masked=True).filled(np.nan)
                    adjusted = multiply_upland(values, np.broadcast_to(fraction, values.shape))
                    common = np.isfinite(values) & np.isfinite(adjusted)
                    valid_before += int(np.isfinite(values).sum())
                    valid_after += int(np.isfinite(adjusted).sum())
                    missing += int((np.isfinite(values) & ~np.isfinite(adjusted)).sum())
                    changed += int((common & (values != adjusted)).sum())
                    lat = source.transform.f + (row + np.arange(int(window.height)) + .5) * source.transform.e
                    area = cell_areas(lat, source.transform)[None, :, None]
                    days = np.array([calendar.monthrange(year, m)[1] for m in months])[:, None, None]
                    before -= float(np.sum(np.where(np.isfinite(values), values, 0).astype(np.float64) * area * days)) * 1e-15
                    common_before -= float(np.sum(np.where(common, values, 0).astype(np.float64) * area * days)) * 1e-15
                    after -= float(np.sum(np.where(common, adjusted, 0).astype(np.float64) * area * days)) * 1e-15
                    if source.nodata is not None and np.isfinite(source.nodata):
                        adjusted[~np.isfinite(adjusted)] = source.nodata
                    target.write(adjusted, window=window)
                target.update_tags(
                    net_uptake_tg_ch4_period=after, input_net_uptake_tg_ch4_period=before,
                    common_input_net_uptake_tg_ch4_period=common_before,
                    budget_period=f"{year}-{month:02d}" if month is not None else str(year),
                    budget_method="Signed daily flux x actual month days x spherical cell area; R=6371000 m; mg to Tg=1e-15",
                    input_valid_values=valid_before, output_valid_values=valid_after,
                    missing_aridity_values=missing, changed_values=changed)
        # Read back the actual stored values before publishing the completed file.
        with rasterio.open(input_path) as source, rasterio.open(aridity_path) as aridity, rasterio.open(partial) as target:
            assert_aridity_alignment(target, aridity)
            for row in range(0, source.height, 128):
                window = Window(0, row, source.width, min(128, source.height - row))
                values = source.read(months, window=window, masked=True).filled(np.nan)
                fraction = aridity.read(1, window=window, masked=True).filled(np.nan)
                expected = multiply_upland(values, np.broadcast_to(fraction, values.shape))
                if not np.array_equal(target.read(window=window, masked=True).filled(np.nan), expected, equal_nan=True):
                    raise RuntimeError("Stored aridity product differs from direct multiplication")
        partial.replace(output_path)
    finally:
        partial.unlink(missing_ok=True)
    print(f"Saved {output_path}; valid values {valid_before:,}->{valid_after:,}, "
          f"changed={changed:,}, missing AI={missing:,}; net uptake {before:.9f}->{after:.9f} Tg CH4 "
          f"for {year}, months={months}; before on common support={common_before:.9f}", flush=True)
    return output_path


def clamp_mask_year(year):
    return min(2022, max(2000, int(year)))


def prediction_paths(raw_dir, year):
    raw_dir = Path(raw_dir)
    paths = [raw_dir / f"Global_CH4_Map_{model}_{year}_005deg_ynorm.tif"
             for model in ("lstm", "lstm_alphaearth_unet")]
    for path in paths:
        if not path.is_file():
            raise FileNotFoundError(f"Missing raw prediction: {path}")
    legacy = raw_dir / f"Global_CH4_Map_lstm_alphaearth_v3_{year}_005deg_ynorm.tif"
    if legacy.is_file():
        paths.append(legacy)
    return paths


def assert_grid_alignment(source, dataset):
    fraction = dataset["upland_fraction"]
    if (fraction.dimensions != ("year", "lat", "lon")
            or fraction.shape[1:] != source.shape or source.count != 1):
        raise ValueError("Methane and upland fraction shapes/dimensions differ")
    t = source.transform
    if (source.crs is None or source.crs.to_epsg() != 4326
            or t.b != 0 or t.d != 0 or t.a <= 0 or t.e >= 0
            or dataset["crs"].epsg_code != "EPSG:4326"):
        raise ValueError("Grid must be the same north-up EPSG:4326 grid")
    lat = t.f + (np.arange(source.height) + 0.5) * t.e
    lon = t.c + (np.arange(source.width) + 0.5) * t.a
    for axis, expected, start, step, size in [
        ("lat", lat, t.f, t.e, source.height),
        ("lon", lon, t.c, t.a, source.width),
    ]:
        if not np.array_equal(dataset[axis][:], expected):
            raise ValueError(f"Exact {axis} coordinates differ; resampling is prohibited")
        edges = start + np.arange(size + 1) * step
        bounds = np.column_stack((edges[:-1], edges[1:]))
        if not np.array_equal(dataset[axis + "_bounds"][:], bounds):
            raise ValueError(f"Exact {axis} cell boundaries differ")
    return lat, lon


def multiply_upland(raw, fraction):
    if raw.shape != fraction.shape:
        raise ValueError("Raw prediction and fraction shapes differ")
    finite = np.isfinite(fraction)
    if np.isinf(fraction).any() or np.any((fraction[finite] < 0) | (fraction[finite] > 1)):
        raise ValueError("Upland fraction must be NaN or within [0, 1]")
    result = np.multiply(raw, fraction, dtype=np.float32)
    if np.any(np.abs(result[np.isfinite(result)]) > np.abs(raw[np.isfinite(result)])):
        raise RuntimeError("Postprocessing increased absolute flux")
    return result


def cell_areas(lat, transform):
    half_lat = np.deg2rad(abs(transform.e)) / 2
    radians = np.deg2rad(lat)
    return 6371000.0 ** 2 * np.deg2rad(transform.a) * (
        np.sin(radians + half_lat) - np.sin(radians - half_lat))


def _checksum(path):
    digest = hashlib.sha256()
    with open(path, "rb") as stream:
        for block in iter(lambda: stream.read(8 * 1024**2), b""):
            digest.update(block)
    return digest.hexdigest()


def _stats():
    return dict(count=0, min=float("inf"), max=-float("inf"), sum=0.0,
                squares=0.0, negative_cells=0, positive_cells=0, zero_cells=0,
                net_flux_tg_year=0.0, uptake_tg_year=0.0, emission_tg_year=0.0)


def _accumulate(stats, values, area=None):
    finite = np.isfinite(values)
    v = values[finite].astype(np.float64)
    if not v.size:
        return
    stats["count"] += int(v.size)
    stats["min"] = min(stats["min"], float(v.min()))
    stats["max"] = max(stats["max"], float(v.max()))
    stats["sum"] += float(v.sum())
    stats["squares"] += float(np.square(v).sum())
    stats["negative_cells"] += int((v < 0).sum())
    stats["positive_cells"] += int((v > 0).sum())
    stats["zero_cells"] += int((v == 0).sum())
    if area is not None:
        weighted = np.where(finite, values, 0).astype(np.float64) * area[:, None]
        stats["net_flux_tg_year"] += float(weighted.sum()) * 365e-15
        stats["uptake_tg_year"] += float(-np.minimum(weighted, 0).sum()) * 365e-15
        stats["emission_tg_year"] += float(np.maximum(weighted, 0).sum()) * 365e-15


def _finish(stats):
    stats = stats.copy()
    n = stats["count"]
    stats["mean"] = stats.pop("sum") / n if n else None
    squares = stats.pop("squares")
    stats["std"] = max(0.0, squares / n - stats["mean"]**2)**0.5 if n else None
    if not n:
        stats["min"] = stats["max"] = None
    return stats


def _reduction(before, after):
    return 100 * (1 - after / before) if before else None


def preflight(years, upland_path=UPLAND_PATH, raw_dir=RAW_DIR, output_dir=PROCESSED_DIR):
    if Path(output_dir).resolve() == Path(raw_dir).resolve():
        raise ValueError("Processed output directory must differ from raw directory")
    with netCDF4.Dataset(upland_path) as dataset:
        dataset.set_auto_mask(False)
        available = dataset["year"][:]
        if not np.array_equal(available, np.arange(2000, 2023)):
            raise ValueError("Upland dataset must contain exactly annual masks 2000-2022")
        for year in years:
            for path in prediction_paths(raw_dir, year):
                if (Path(output_dir) / path.name).resolve() == path.resolve():
                    raise ValueError("Processed output resolves to a raw file")
                with rasterio.open(path) as source:
                    assert_grid_alignment(source, dataset)


def postprocess_year(year, upland_path=UPLAND_PATH, raw_dir=RAW_DIR,
                     output_dir=PROCESSED_DIR, review=False, plot_png=True):
    started = time.monotonic()
    preflight([year], upland_path, raw_dir, output_dir)
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    mask_year = clamp_mask_year(year)
    report = {
        "year": int(year), "upland_mask_year": mask_year,
        "started_utc": datetime.now(timezone.utc).isoformat(),
        "upland_fraction_source": str(Path(upland_path).resolve()),
        "formula": "processed_uptake = raw_uptake * upland_fraction",
        "year_policy": "year<2000:2000; 2000-2022:year; year>2022:2022; no interpolation",
        "nan_policy": "Preserve raw invalid pixels; NaN upland fraction gives NaN processed flux",
        "valid_fraction_usage": "Diagnostic only; not multiplied into methane flux",
        "flux_units": "mg CH4 m-2 day-1; negative denotes uptake",
        "budget_method": "spherical cell areas, radius 6371000 m, 365 days, mg to Tg",
        "products": {},
    }
    with netCDF4.Dataset(upland_path) as dataset:
        dataset.set_auto_mask(False)
        index = int(np.flatnonzero(dataset["year"][:] == mask_year)[0])
        for path in prediction_paths(raw_dir, year):
            before = _checksum(path)
            output_path = output_dir / path.name
            partial = output_path.with_suffix(".tif.partial")
            raw_stats, common_stats, processed_stats = _stats(), _stats(), _stats()
            fraction_stats, common_fraction_stats = _stats(), _stats()
            counts = dict(fraction_finite_cells=0, fraction_nan_cells=0,
                          fraction_lt1_cells=0, fraction_lt05_cells=0,
                          common_fraction_lt1_cells=0, common_fraction_lt05_cells=0,
                          raw_valid_without_fraction=0, raw_valid_without_source=0,
                          raw_valid_excluded_with_source=0, missing_source_north_of_80=0,
                          unknown_pixels_in_excluded_raw_cells=0,
                          absolute_flux_increase_cells=0, raw_invalid_became_valid_cells=0)
            missing_rows = {}
            with rasterio.open(path) as source:
                lat, lon = assert_grid_alignment(source, dataset)
                area = cell_areas(lat, source.transform)
                profile = source.profile.copy()
                profile.update(dtype="float32", nodata=np.nan, compress="deflate", predictor=3)
                with rasterio.open(partial, "w", **profile) as target:
                    target.update_tags(**source.tags())
                    target.update_tags(
                        raw_prediction=str(path.resolve()), raw_sha256=before,
                        upland_fraction_source=report["upland_fraction_source"],
                        upland_mask_year=str(mask_year),
                        postprocessing_formula="raw_uptake * upland_fraction",
                        nan_policy=report["nan_policy"], valid_fraction_usage="diagnostic only",
                        class_mapping=getattr(dataset, "class_mapping", ""),
                        units=report["flux_units"], reprojection="none",
                        grid_alignment="exact coordinates and cell bounds; no resampling")
                    target.set_band_description(1, "Upland-fraction-adjusted annual methane flux")
                    for row in range(0, source.height, 100):
                        stop = min(row + 100, source.height)
                        window = Window(0, row, source.width, stop - row)
                        raw = source.read(1, window=window, masked=True).filled(np.nan)
                        fraction = dataset["upland_fraction"][index, row:stop, :]
                        processed = multiply_upland(raw, fraction)
                        target.write(processed, 1, window=window)
                        finite_raw = np.isfinite(raw)
                        finite_fraction = np.isfinite(fraction)
                        common = finite_raw & finite_fraction
                        missing = finite_raw & ~finite_fraction
                        source_count = dataset["source_count"][index, row:stop, :]
                        unknown = dataset["unknown_count"][index, row:stop, :]
                        no_source = missing & (source_count == 0)
                        counts["fraction_finite_cells"] += int(finite_fraction.sum())
                        counts["fraction_nan_cells"] += int((~finite_fraction).sum())
                        counts["fraction_lt1_cells"] += int((fraction < 1).sum())
                        counts["fraction_lt05_cells"] += int((fraction < .5).sum())
                        counts["common_fraction_lt1_cells"] += int((common & (fraction < 1)).sum())
                        counts["common_fraction_lt05_cells"] += int((common & (fraction < .5)).sum())
                        counts["raw_valid_without_fraction"] += int(missing.sum())
                        counts["raw_valid_without_source"] += int(no_source.sum())
                        counts["raw_valid_excluded_with_source"] += int((missing & (source_count > 0)).sum())
                        counts["missing_source_north_of_80"] += int((no_source & (lat[row:stop, None] > 80)).sum())
                        counts["unknown_pixels_in_excluded_raw_cells"] += int(unknown[missing].sum(dtype=np.uint64))
                        counts["absolute_flux_increase_cells"] += int((np.abs(processed[common]) > np.abs(raw[common])).sum())
                        counts["raw_invalid_became_valid_cells"] += int((~finite_raw & np.isfinite(processed)).sum())
                        for local_row in np.flatnonzero(missing.any(axis=1)):
                            columns = np.flatnonzero(missing[local_row])
                            missing_rows[str(float(lat[row + local_row]))] = dict(
                                count=int(columns.size), lon_min=float(lon[columns[0]]),
                                lon_max=float(lon[columns[-1]]),
                                no_source_cells=int(no_source[local_row].sum()))
                        _accumulate(raw_stats, raw, area[row:stop])
                        _accumulate(common_stats, np.where(common, raw, np.nan), area[row:stop])
                        _accumulate(processed_stats, processed, area[row:stop])
                        _accumulate(fraction_stats, fraction)
                        _accumulate(common_fraction_stats, np.where(common, fraction, np.nan))
            with rasterio.open(path) as source, rasterio.open(partial) as target:
                assert_grid_alignment(target, dataset)
                for row in range(0, source.height, 100):
                    stop = min(row + 100, source.height)
                    window = Window(0, row, source.width, stop - row)
                    raw = source.read(1, window=window, masked=True).filled(np.nan)
                    fraction = dataset["upland_fraction"][index, row:stop, :]
                    expected = multiply_upland(raw, fraction)
                    if not np.array_equal(target.read(1, window=window), expected, equal_nan=True):
                        raise RuntimeError(f"Written product differs from direct multiplication: {path.name}")
            if _checksum(path) != before:
                raise RuntimeError(f"Raw file changed during processing: {path}")
            partial.replace(output_path)
            full, common, processed = map(_finish, (raw_stats, common_stats, processed_stats))
            report["products"][path.name] = {
                "output": str(output_path.resolve()), "output_bytes": output_path.stat().st_size,
                "raw_sha256": before, "raw_sha256_verified_unchanged": True,
                "raw_full": full, "raw_common_valid": common, "processed": processed,
                "upland_fraction_all_valid": _finish(fraction_stats),
                "upland_fraction_common_valid": _finish(common_fraction_stats),
                "counts": counts, "missing_fraction_by_latitude": missing_rows,
                "coverage_loss_percent_raw_cells": 100 * counts["raw_valid_without_fraction"] / full["count"] if full["count"] else None,
                "uptake_reduction_percent_common_valid": _reduction(common["uptake_tg_year"], processed["uptake_tg_year"]),
                "net_budget_magnitude_reduction_percent_common_valid": _reduction(abs(common["net_flux_tg_year"]), abs(processed["net_flux_tg_year"])),
                "uptake_in_cells_lacking_fraction_tg_year": full["uptake_tg_year"] - common["uptake_tg_year"],
                "checks": {"exact_grid": True, "exact_written_multiplication": True,
                           "no_absolute_flux_increase": counts["absolute_flux_increase_cells"] == 0,
                           "raw_invalid_preserved": counts["raw_invalid_became_valid_cells"] == 0},
            }
            reduction = report['products'][path.name]['uptake_reduction_percent_common_valid']
            reduction_text = f"{reduction:.4f}%" if reduction is not None else "undefined"
            print(f"{year}: {path.name}: common valid={common['count']:,}, "
                  f"uptake reduction={reduction_text}", flush=True)
    report["processing_seconds"] = time.monotonic() - started
    report["passed_numerical_checks"] = all(all(p["checks"].values()) for p in report["products"].values())
    (output_dir / f"upland_postprocessing_{year}.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    if plot_png:
        from plot_upland_postprocessing import plot_annual_processed
        plot_annual_processed(year, raw_dir, output_dir)
    if review:
        from plot_upland_postprocessing import plot_review
        plot_review(year, raw_dir, output_dir, upland_path)
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Append static aridity to an existing GWL-only monthly product")
    parser.add_argument("--input-monthly", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--aridity-fraction", type=Path, default=ARIDITY_PATH)
    parser.add_argument("--month", type=int, choices=range(1, 13), required=True,
                        help="Select one month for initial verification")
    args = parser.parse_args()
    apply_aridity_to_monthly(args.input_monthly, args.output, args.aridity_fraction, args.month)
