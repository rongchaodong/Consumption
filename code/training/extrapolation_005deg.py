"""Write upland-adjusted monthly methane flux on the native 0.05-degree grid."""

import argparse
import calendar
from contextlib import ExitStack
import hashlib
import json
from pathlib import Path
from types import SimpleNamespace

import netCDF4
import numpy as np
import rasterio
from rasterio.windows import Window
import torch

from alpha_earth import Base_LSTM
from config import Config, DRIVER_NAMES, BASE_CHECKPOINT, UNET_CHECKPOINT
from train_residual_downscaler import (
    ResidualUNetDownscaler, base_lstm_for_tiles, sample_driver_tile,
)
from upland_postprocessing import (
    UPLAND_PATH, ARIDITY_PATH, GWL_FORMULA, ARIDITY_FORMULA, aridity_metadata,
    assert_aridity_alignment, assert_grid_alignment, clamp_mask_year, multiply_upland,
)


ROOT = Path(__file__).resolve().parents[2]
HERE = Path(__file__).resolve().parent
RAW_DIR = HERE / "extrapolation_maps/static_ae_history"
PRODUCT_DIR = Path("/glade/work/rdong/uptake/product/new_data")
YEARLY_DIR = HERE / "figure/new_data/cache/yearly"
AE_DIR = ROOT / "Dataset/AlphaEarthEmbedding"
STATIC_AE = AE_DIR / "AlphaEarth_64D_2017_2025_0p05deg_temporal_mean.tif"
FLUX_UNITS = "mg CH4 m-2 day-1"
PRODUCT_PREFIXES = {"base": "05deg_base", "unet": "005deg_residual"}
BUDGET_METHOD = "Signed monthly daily flux x actual month days x native spherical cell area; R=6371000 m; mg to Tg=1e-15"


def uptake_budget(monthly, transform, year):
    """Annual net uptake in Tg CH4; retain emissions and the native finite mask."""
    monthly = np.asarray(monthly, dtype=np.float64)
    support = np.isfinite(monthly).all(axis=0)
    if (monthly.shape[0] != 12 or np.isinf(monthly).any()
            or not np.array_equal(np.isfinite(monthly), np.broadcast_to(support, monthly.shape))):
        raise ValueError("Annual uptake requires 12 months on one common finite footprint")
    latitude_edges = transform.f + np.arange(monthly.shape[1] + 1) * transform.e
    row_area = (6371000.0**2 * np.abs(np.diff(np.sin(np.deg2rad(latitude_edges))))
                * np.deg2rad(abs(transform.a)))
    days = np.array([calendar.monthrange(year, m)[1] for m in range(1, 13)])
    annual_flux = np.where(support, monthly, 0) * days[:, None, None]
    return -float(np.sum(annual_flux * row_area[None, :, None], dtype=np.float64) * 1e-15)


def budget_tags(year, total, valid_cells):
    return dict(net_uptake_tg_ch4_year=float(total), budget_method=BUDGET_METHOD,
                budget_days=366 if calendar.isleap(year) else 365,
                budget_valid_cells=int(valid_cells))


def alphaearth_path(year):
    if year < 2017:
        return STATIC_AE
    return AE_DIR / f"AlphaEarth_64D_{year}_0p05deg_mean.vrt"


def save_geotiff(path, values, crs, transform):
    """Save a single-band map; also used by the local 10 m plotting script."""
    with rasterio.open(
        path, "w", driver="GTiff", width=values.shape[1], height=values.shape[0],
        count=1, dtype="float32", crs=crs, transform=transform, nodata=np.nan,
        tiled=True, blockxsize=256, blockysize=256, compress="deflate",
        predictor=3, BIGTIFF="IF_SAFER",
    ) as output:
        output.write(values, 1)


def plot_map(values, title, path, vmin, vmax):
    import cartopy.crs as ccrs
    import cartopy.feature as cfeature
    import matplotlib.pyplot as plt

    figure = plt.figure(figsize=(14, 7))
    axis = plt.axes(projection=ccrs.Robinson())
    axis.set_global()
    axis.coastlines(resolution="110m", linewidth=0.5)
    axis.add_feature(cfeature.BORDERS, linewidth=0.3, linestyle=":")
    image = axis.imshow(
        values, origin="upper", extent=(-180, 180, -90, 90),
        transform=ccrs.PlateCarree(), cmap="Blues_r", vmin=vmin, vmax=vmax,
        interpolation="nearest", regrid_shape=2000,
    )
    colorbar = figure.colorbar(image, ax=axis, orientation="horizontal", pad=0.05, shrink=0.6)
    colorbar.set_label(r"CH$_4$ Flux (mg m$^{-2}$ day$^{-1}$)")
    axis.set_title(title)
    figure.savefig(path, dpi=300, bbox_inches="tight")
    plt.close(figure)


def product_paths(output_dir, year):
    return {name: Path(output_dir) / f"{prefix}_{year}.tif"
            for name, prefix in PRODUCT_PREFIXES.items()}


def global_product_grid(source):
    """Use the original global window, excluding AE's extra southern/eastern edge."""
    if (source.count != 64 or source.height not in (3600, 3601)
            or source.width not in (7200, 7201)):
        raise ValueError("Expected the native 64-band global 0.05-degree AlphaEarth grid")
    return SimpleNamespace(height=3600, width=7200, shape=(3600, 7200), count=1,
                           crs=source.crs, transform=source.transform)


def open_monthly_product(stack, path, source, year, model, upland_path, ae_path,
                         base_checkpoint=None, unet_checkpoint=None, processed=True,
                         checkpoint_hashes=None, aridity_tags=None):
    target = stack.enter_context(rasterio.open(
        path, "w", driver="GTiff", height=source.height, width=source.width,
        count=12, dtype="float32", crs=source.crs, transform=source.transform,
        nodata=np.nan, tiled=True, blockxsize=256, blockysize=256,
        compress="deflate", predictor=3, BIGTIFF="IF_SAFER",
    ))
    label = "Base LSTM" if model == "base" else "Base LSTM + residual U-Net (final flux)"
    target.update_tags(
        year=str(year), temporal_resolution="monthly", band_order="January to December",
        units=FLUX_UNITS, sign_convention="negative denotes uptake; positive denotes emission",
        model=label, base_checkpoint=str(Path(base_checkpoint or BASE_CHECKPOINT).resolve()),
        unet_checkpoint=str(Path(unet_checkpoint or UNET_CHECKPOINT).resolve()) if model == "unet" else "none",
        alphaearth_source=str(Path(ae_path).resolve()),
        upland_fraction_source=str(Path(upland_path).resolve()) if processed else "none",
        upland_mask_year=str(clamp_mask_year(year)) if processed else "none",
        postprocessing_formula="monthly_physical_flux * annual_upland_fraction" if processed else "none",
        mask_year_policy="year<2000:2000; 2000-2022:year; year>2022:2022" if processed else "none",
        nan_policy="Preserve invalid predictions; invalid upland fraction gives NaN" if processed else "Preserve invalid predictions",
        grid_alignment="exact coordinates and cell bounds; no resampling",
        temporal_aggregation="none; each band is a monthly mean daily flux",
        AREA_OR_POINT="Area",
    )
    if processed and aridity_tags:
        target.update_tags(**aridity_tags, postprocessing_formula=ARIDITY_FORMULA,
                           nan_policy="Preserve invalid predictions; invalid upland or aridity fraction gives NaN")
    if checkpoint_hashes:
        target.update_tags(base_checkpoint_sha256=checkpoint_hashes["base"])
        if model == "unet":
            target.update_tags(unet_checkpoint_sha256=checkpoint_hashes["unet"])
    for month in range(1, 13):
        target.set_band_description(month, f"{year}-{month:02d} {label} methane flux")
        target.set_band_unit(month, FLUX_UNITS)
        target.update_tags(
            month, month=str(month), time=f"{year}-{month:02d}-01",
            period_start=f"{year}-{month:02d}-01",
            period_end=f"{year}-{month:02d}-{calendar.monthrange(year, month)[1]}",
            units=FLUX_UNITS,
        )
    return target


def process_monthly_tile(values, fraction, valid, aridity_fraction=None):
    """Apply GWL once, then optionally the static aridity fraction, in physical units."""
    if values.shape != (12, *valid.shape) or fraction.shape != valid.shape:
        raise ValueError("Monthly flux, fraction, and validity shapes differ")
    values = np.asarray(values, dtype=np.float32).copy()
    values[:, ~valid] = np.nan
    result = multiply_upland(values, np.broadcast_to(fraction, values.shape))
    support = valid & np.isfinite(fraction)
    if aridity_fraction is not None:
        if aridity_fraction.shape != valid.shape:
            raise ValueError("Aridity fraction and prediction shapes differ")
        result = multiply_upland(result, np.broadcast_to(aridity_fraction, values.shape))
        support &= np.isfinite(aridity_fraction)
    if not np.isfinite(result[:, support]).all():
        raise ValueError("Non-finite model prediction at a valid product pixel")
    return result


def validate_monthly_product(path, year, expected_shape=None, expected_valid=None):
    """Read every stored block before publishing a completed product."""
    valid_cells = 0
    with rasterio.open(path) as source:
        if (source.count != 12 or source.dtypes != ("float32",) * 12
                or source.crs.to_epsg() != 4326 or not np.isnan(source.nodata)
                or source.res != (0.05, 0.05)):
            raise ValueError(f"Invalid monthly product format: {path}")
        if expected_shape is not None and source.shape != expected_shape:
            raise ValueError(f"Unexpected product shape: {path}")
        if (source.tags().get("year") != str(year)
                or source.tags().get("units") != FLUX_UNITS):
            raise ValueError(f"Missing product metadata: {path}")
        for month in range(1, 13):
            if source.tags(month).get("time") != f"{year}-{month:02d}-01":
                raise ValueError(f"Incorrect band chronology: {path}")
        for _, window in source.block_windows(1):
            values = source.read(window=window)
            finite = np.isfinite(values)
            if np.isinf(values).any() or not np.array_equal(
                    finite, np.broadcast_to(finite[0], finite.shape)):
                raise ValueError(f"Inconsistent monthly validity: {path}, {window}")
            valid_cells += int(finite[0].sum())
    if expected_valid is not None and valid_cells != expected_valid:
        raise ValueError(f"Stored support differs: {valid_cells} != {expected_valid}: {path}")
    print(f"Verified {path.name}: 12 months, {valid_cells:,} valid cells/month", flush=True)
    return valid_cells


def verify_same_predictions(previous, regenerated):
    """Check an explicitly requested reproducibility run before publishing it."""
    maximum = 0.0
    with rasterio.open(previous) as old, rasterio.open(regenerated) as new:
        if (old.shape, old.count, old.crs, old.transform) != (new.shape, new.count, new.crs, new.transform):
            raise ValueError(f"Regenerated product grid differs: {previous}")
        for key in ('base_checkpoint_sha256', 'unet_checkpoint_sha256', 'postprocessing_formula',
                    'aridity_fraction_sha256'):
            if old.tags().get(key) != new.tags().get(key):
                raise ValueError(f"Reproducibility check requires matching model sources: {previous}: {key}")
        for _, window in new.block_windows(1):
            before, after = old.read(window=window), new.read(window=window)
            np.testing.assert_allclose(after, before, rtol=1e-5, atol=2e-6, equal_nan=True)
            finite = np.isfinite(before)
            if finite.any():
                maximum = max(maximum, float(np.max(np.abs(after[finite] - before[finite]))))
    print(f"Reproducibility verified {previous.name}: max pixel difference={maximum:.9g}", flush=True)
    return maximum


def write_yearly_products(year, paths, output_dir, plots=True):
    """Keep equal-month map values; ALWAYS integrate monthly uptake with actual days."""
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    maps, totals = {}, {}
    for name, path in paths.items():
        with rasterio.open(path) as source:
            values = np.full(source.shape, np.nan, dtype=np.float32)
            total = 0.0
            for row in range(0, source.height, 128):
                window = Window(0, row, source.width, min(128, source.height - row))
                monthly = source.read(window=window)
                values[row:row + int(window.height)] = monthly.mean(axis=0)
                total += uptake_budget(monthly, source.window_transform(window), year)
            crs, transform, tags = source.crs, source.transform, source.tags()
        maps[name] = values
        totals[name] = total
        target_path = output_dir / f"{PRODUCT_PREFIXES[name]}_{year}_yearly.tif"
        save_geotiff(target_path, values, crs, transform)
        with rasterio.open(target_path, "r+") as target:
            target.update_tags(**{**tags, "year": str(year), "units": FLUX_UNITS,
                               "temporal_resolution": "annual", "band_order": "annual mean",
                               "temporal_aggregation": "arithmetic mean of 12 monthly bands",
                               "monthly_source": str(path.resolve()),
                               **budget_tags(year, total, np.isfinite(values).sum())})
    if not plots:
        return
    finite_values = np.concatenate([a[np.isfinite(a)] for a in maps.values()])
    vmin, vmax = np.percentile(finite_values, [2, 98])
    for name, values in maps.items():
        plot_map(values, f"Global CH4 Flux - {year} | {name}\nAnnual net uptake: {totals[name]:.2f} Tg CH₄ yr⁻¹",
                 output_dir / f"{PRODUCT_PREFIXES[name]}_{year}_yearly.pdf", vmin, vmax)
    print(f"Yearly TIFFs and annotated PDFs saved in {output_dir}", flush=True)


def tile_starts(size, tile_size, stride=None):
    starts = list(range(0, size - tile_size + 1, stride or tile_size))
    if starts[-1] + tile_size < size:
        starts.append(size - tile_size)
    return starts


def run_unet(year, output_dir=PRODUCT_DIR, upland_path=UPLAND_PATH,
             yearly=False, yearly_output_dir=YEARLY_DIR, skip_existing=False, data_dir=None,
             base_checkpoint=None, unet_checkpoint=None, unprocessed_base=False,
             no_yearly_plots=False, overwrite=False, verify_existing=False, aridity_path=None):
    base_checkpoint = Path(base_checkpoint or BASE_CHECKPOINT).resolve()
    unet_checkpoint = Path(unet_checkpoint or UNET_CHECKPOINT).resolve()
    output_dir = Path(output_dir)
    paths = product_paths(output_dir, year)
    aridity_tags = aridity_metadata(aridity_path) if aridity_path is not None else None
    existing = [path for path in paths.values() if path.exists()]
    if existing and not overwrite:
        if not skip_existing or len(existing) != len(paths):
            raise FileExistsError(f"Products already exist for {year}: {existing}")
        for name, path in paths.items():
            with rasterio.open(path) as source:
                tags = source.tags()
            expected = {"base_checkpoint": str(base_checkpoint)}
            if name == "unet":
                expected["unet_checkpoint"] = str(unet_checkpoint)
            expected["postprocessing_formula"] = (
                "none" if name == "base" and unprocessed_base
                else ARIDITY_FORMULA if aridity_tags else GWL_FORMULA)
            if aridity_tags and not (name == "base" and unprocessed_base):
                expected.update(aridity_tags)
            if any(tags.get(key) != value for key, value in expected.items()):
                raise ValueError(
                    f"Existing product uses different checkpoints or postprocessing: {path}. "
                    "Use a new --output-dir for the new configuration."
                )
            for model in ("base", "unet") if name == "unet" else ("base",):
                checkpoint = base_checkpoint if model == "base" else unet_checkpoint
                digest = hashlib.sha256(checkpoint.read_bytes()).hexdigest()
                recorded = tags.get(f"{model}_checkpoint_sha256")
                if recorded is not None and recorded != digest:
                    raise ValueError(f"Existing product uses different checkpoint contents: {path}")
            validate_monthly_product(path, year, expected_shape=(3600, 7200))
        if yearly:
            raw_yearly = Path(yearly_output_dir) / f"005deg_residual_{year}_raw_yearly.tif"
            if not raw_yearly.exists():
                raise FileNotFoundError(f"Raw annual U-Net output is missing: {raw_yearly}")
            write_yearly_products(year, paths, yearly_output_dir, plots=not no_yearly_plots)
        return paths

    config = Config()
    torch.set_num_threads(8)
    print(f"Year {year}; device={config.device}; monthly products={output_dir}", flush=True)
    data_dir = Path(data_dir) if data_dir is not None else ROOT / "data_processed/residual_005deg_era5"
    coarse = np.load(data_dir / f"coarse_drivers_{year}.npy", mmap_mode="r")
    ae_path = alphaearth_path(year)
    with np.load(data_dir / "normalization_all.npz") as stats:
        x_mean, x_std = [stats[key].astype(np.float32) for key in ("x_mean", "x_std")]
        y_mean, y_std = [stats[key].astype(np.float32) for key in ("y_mean", "y_std")]
        names = stats["driver_names"]
    if (coarse.shape != (360, 720, 12, config.input_size)
            or x_mean.shape != (config.input_size,) or x_std.shape != (config.input_size,)
            or y_mean.shape != (12,) or y_std.shape != (12,)):
        raise ValueError(
            "Expected 15-driver cache. Rebuild from Consumption/: "
            f"python code/preprocessing/build_residual_005deg_data.py --output-dir {data_dir}"
        )
    np.testing.assert_array_equal(names, DRIVER_NAMES)
    with np.load(base_checkpoint.with_suffix(".normalization.npz")) as snapshot:
        for key, values in zip(("x_mean", "x_std", "y_mean", "y_std"),
                               (x_mean, x_std, y_mean, y_std)):
            np.testing.assert_array_equal(snapshot[key], values)
    checkpoint_hashes = {"base": hashlib.sha256(base_checkpoint.read_bytes()).hexdigest(),
                         "unet": hashlib.sha256(unet_checkpoint.read_bytes()).hexdigest()}
    metadata = json.loads(unet_checkpoint.with_suffix(".json").read_text())
    if metadata["base_checkpoint_sha256"] != checkpoint_hashes["base"]:
        raise ValueError("U-Net was trained with a different Base checkpoint")

    base_model = Base_LSTM(config).to(config.device)
    base_model.load_state_dict(torch.load(base_checkpoint, map_location=config.device, weights_only=True))
    unet = ResidualUNetDownscaler(
        config.input_size, config.alphaearth_channels, config.residual_hidden, config.residual_depth,
    ).to(config.device)
    unet.load_state_dict(torch.load(unet_checkpoint, map_location=config.device, weights_only=True))
    base_model.eval()
    unet.eval()

    output_dir.mkdir(parents=True, exist_ok=True)
    staging_dir = output_dir.parent / f".{output_dir.name}_staging"
    staging_dir.mkdir(parents=True, exist_ok=True)
    staged = {name: staging_dir / path.name for name, path in paths.items()}
    mask_year = clamp_mask_year(year)
    raw_valid_cells = 0
    raw_total = 0.0
    product_valid_cells = {name: 0 for name in paths}
    with ExitStack() as stack:
        stack.enter_context(rasterio.Env(GDAL_CACHEMAX=256 * 1024**2))
        source = stack.enter_context(rasterio.open(ae_path))
        upland = stack.enter_context(netCDF4.Dataset(upland_path))
        upland.set_auto_mask(False)
        grid = global_product_grid(source)
        height, width, tile_size = grid.height, grid.width, 256
        assert_grid_alignment(grid, upland)
        aridity = None
        if aridity_path is not None:
            aridity = stack.enter_context(rasterio.open(aridity_path))
            assert_aridity_alignment(grid, aridity)
        mask_index = int(np.flatnonzero(upland["year"][:] == mask_year)[0])
        targets = {name: open_monthly_product(
                       stack, path, grid, year, name, upland_path, ae_path,
                       base_checkpoint, unet_checkpoint,
                       processed=not (name == "base" and unprocessed_base),
                       checkpoint_hashes=checkpoint_hashes, aridity_tags=aridity_tags)
                   for name, path in staged.items()}
        raw_yearly = None
        if yearly:
            Path(yearly_output_dir).mkdir(parents=True, exist_ok=True)
            raw_yearly_path = Path(yearly_output_dir) / f"005deg_residual_{year}_raw_yearly.tif"
            raw_yearly_staged = raw_yearly_path.with_suffix(".tif.partial")
            # GDAL cannot overwrite a truncated TIFF left by a failed write.
            raw_yearly_staged.unlink(missing_ok=True)
            profile = {**targets["unet"].profile, "count": 1}
            raw_yearly = stack.enter_context(rasterio.open(raw_yearly_staged, "w", **profile))
            raw_yearly.update_tags(**{**{k: v for k, v in targets["unet"].tags().items()
                                       if not k.startswith("aridity_") and k != "fraction_combination"},
                "postprocessing_formula": "none",
                "upland_fraction_source": "none", "upland_mask_year": "none",
                "mask_year_policy": "none",
                "nan_policy": "Preserve invalid predictions", "temporal_resolution": "annual",
                "band_order": "annual mean",
                "temporal_aggregation": "arithmetic mean of 12 monthly bands"})
        y_mean_t = torch.from_numpy(y_mean).to(config.device)[:, None, None]
        y_std_t = torch.from_numpy(y_std).to(config.device)[:, None, None]
        # ERA5 ownership follows training's 250-pixel stride and retains whole parents.
        stride = tile_size // 10 * 10
        row_starts, col_starts = tile_starts(height, tile_size, stride), tile_starts(width, tile_size, stride)
        stack.enter_context(torch.inference_mode())
        for row_index, row0 in enumerate(row_starts):
            row_write0 = row_index * stride
            row_write1 = min((row_index + 1) * stride, height)
            local_row0 = row_write0 - row0
            rows = np.arange(row0, row0 + tile_size)
            lat = 90.0 - (rows + 0.5) * 0.05
            for col_index, col0 in enumerate(col_starts):
                col_write0 = col_index * stride
                col_write1 = min((col_index + 1) * stride, width)
                local_col0 = col_write0 - col0
                cols = np.arange(col0, col0 + tile_size)
                lon = -180.0 + (cols + 0.5) * 0.05
                drivers, _ = sample_driver_tile(coarse, lat, lon)
                alphaearth = source.read(
                    window=Window(col0, row0, tile_size, tile_size), masked=True,
                ).filled(np.nan).astype(np.float32)
                valid = np.isfinite(drivers).all(axis=(2, 3)) & np.isfinite(alphaearth).all(axis=0)
                local = np.s_[local_row0:row_write1 - row0, local_col0:col_write1 - col0]
                fraction = upland["upland_fraction"][
                    mask_index, row0:row0 + tile_size, col0:col0 + tile_size]
                aridity_fraction = (aridity.read(1, window=Window(col0, row0, tile_size, tile_size),
                                                masked=True).filled(np.nan)
                                    if aridity is not None else None)
                raw_valid_cells += int(valid[local].sum())
                support = valid[local] & np.isfinite(fraction[local])
                if aridity_fraction is not None:
                    support &= np.isfinite(aridity_fraction[local])
                if not valid[local].any():
                    continue
                drivers = (drivers - x_mean) / x_std
                drivers[~np.isfinite(drivers)] = 0
                drivers[~valid] = 0
                alphaearth[:, ~valid] = 0
                drivers_t = torch.from_numpy(drivers.transpose(2, 3, 0, 1).copy())[None].to(config.device)
                alphaearth_t = torch.from_numpy(alphaearth)[None].to(config.device)
                valid_t = torch.from_numpy(valid).to(config.device)
                base = base_lstm_for_tiles(base_model, drivers_t)
                base_2d = base.reshape(12, 1, tile_size, tile_size)
                base_2d = base_2d.masked_fill(~valid_t[None, None], 0)
                final, _residual, _gate = unet(
                    base_2d, drivers_t.reshape(12, config.input_size, tile_size, tile_size),
                    alphaearth_t.expand(12, -1, -1, -1),
                )
                monthly = {
                    "base": (base_2d[:, 0] * y_std_t + y_mean_t).cpu().numpy(),
                    "unet": (final[:, 0] * y_std_t + y_mean_t).cpu().numpy(),
                }
                window = Window(col_write0, row_write0,
                                col_write1 - col_write0, row_write1 - row_write0)
                if yearly:
                    raw = monthly["unet"].copy()
                    raw[:, ~valid] = np.nan
                    raw_local = raw[(slice(None), *local)]
                    raw_total += uptake_budget(raw_local, rasterio.windows.transform(window, grid.transform), year)
                for name, values in monthly.items():
                    processed = name != "base" or not unprocessed_base
                    adjusted = process_monthly_tile(
                        values, fraction if processed else np.ones_like(fraction), valid,
                        aridity_fraction if processed else None)
                    targets[name].write(adjusted[(slice(None), *local)], window=window)
                    product_valid_cells[name] += int((support if processed else valid[local]).sum())
                if raw_yearly is not None:
                    raw = monthly["unet"]
                    raw[:, ~valid] = np.nan
                    raw_yearly.write(raw.mean(axis=0)[local], 1, window=window)
            print(f"{year}: row tile {row_index + 1}/{len(row_starts)}; "
                  f"raw={raw_valid_cells:,}; processed={product_valid_cells['unet']:,} cells/month", flush=True)

    if yearly:
        with rasterio.open(raw_yearly_staged, "r+") as source:
            source.update_tags(**budget_tags(year, raw_total, raw_valid_cells))
    for name, path in staged.items():
        validate_monthly_product(path, year, expected_shape=(height, width), expected_valid=product_valid_cells[name])
    if verify_existing:
        for name, path in staged.items():
            verify_same_predictions(paths[name], path)
    for name, path in staged.items():
        path.replace(paths[name])
    print(f"Completed {year}: " + ", ".join(str(path) for path in paths.values()), flush=True)
    if yearly:
        raw_yearly_staged.replace(raw_yearly_path)
        write_yearly_products(year, paths, yearly_output_dir, plots=not no_yearly_plots)
    return paths


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--years", type=int, nargs="+", default=list(range(1979, 2026)))
    parser.add_argument("--output-dir", type=Path, default=PRODUCT_DIR,
                        help="Directory containing only the completed monthly GeoTIFFs")
    parser.add_argument("--data-dir", type=Path, default=ROOT / "data_processed/residual_005deg_era5")
    parser.add_argument("--base-checkpoint", type=Path, default=BASE_CHECKPOINT)
    parser.add_argument("--unet-checkpoint", type=Path, default=UNET_CHECKPOINT)
    parser.add_argument("--unprocessed-base", action="store_true", help="Keep Base monthly products in raw physical units")
    parser.add_argument("--upland-fraction", type=Path, default=UPLAND_PATH)
    parser.add_argument("--use-aridity-mask", action="store_true",
                        help="Append the static AI>=0.03 fraction to GWL-adjusted flux; default: GWL only")
    parser.add_argument("--aridity-fraction", type=Path, default=ARIDITY_PATH)
    parser.add_argument("--yearly", action="store_true",
                        help="Also derive annual TIFFs and PDFs with mandatory annual uptake")
    parser.add_argument("--yearly-output-dir", type=Path, default=YEARLY_DIR)
    parser.add_argument("--no-yearly-plots", action="store_true", help="Write annual TIFFs without legacy previews")
    existing = parser.add_mutually_exclusive_group()
    existing.add_argument("--skip-existing", action="store_true",
                          help="Validate and skip years whose two monthly TIFFs already exist")
    existing.add_argument("--overwrite", action="store_true",
                          help="Recompute products and replace existing files after successful validation")
    parser.add_argument("--verify-existing", action="store_true",
                        help="Compare regenerated monthly pixels with existing products before replacing them")
    # Retain the explicit legacy annual postprocessing entry point for existing PBS scripts.
    parser.add_argument("--use-upland-mask", action="store_true", help=argparse.SUPPRESS)
    parser.add_argument("--postprocess-existing", action="store_true", help=argparse.SUPPRESS)
    parser.add_argument("--processed-output-dir", type=Path, help=argparse.SUPPRESS)
    parser.add_argument("--review-upland", action="store_true", help=argparse.SUPPRESS)
    args = parser.parse_args()
    if args.postprocess_existing:
        if args.use_aridity_mask:
            parser.error("Legacy annual postprocessing is GWL-only; use upland_postprocessing.py for existing monthly products")
        from upland_postprocessing import PROCESSED_DIR, preflight, postprocess_year
        output_dir = args.processed_output_dir or PROCESSED_DIR
        preflight(args.years, args.upland_fraction, RAW_DIR, output_dir)
        for year in args.years:
            postprocess_year(year, args.upland_fraction, RAW_DIR, output_dir, review=args.review_upland)
        return
    if args.review_upland or args.processed_output_dir is not None:
        parser.error("--review-upland and --processed-output-dir require --postprocess-existing")
    for year in args.years:
        run_unet(year, args.output_dir, args.upland_fraction,
                 args.yearly, args.yearly_output_dir, args.skip_existing, args.data_dir,
                 args.base_checkpoint, args.unet_checkpoint, args.unprocessed_base,
                 args.no_yearly_plots, args.overwrite, args.verify_existing,
                 args.aridity_fraction if args.use_aridity_mask else None)


if __name__ == "__main__":
    main()
