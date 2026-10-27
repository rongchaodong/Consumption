"""Write upland-adjusted monthly methane flux on the native 0.05-degree grid."""

import argparse
import calendar
from contextlib import ExitStack
from pathlib import Path
from types import SimpleNamespace

import netCDF4
import numpy as np
import rasterio
from rasterio.windows import Window
import torch

from alpha_earth import Base_LSTM
from config import Config, BASE_CHECKPOINT, UNET_CHECKPOINT
from train_residual_downscaler import ResidualUNetDownscaler, base_lstm_for_tiles
from upland_postprocessing import (
    UPLAND_PATH, assert_grid_alignment, clamp_mask_year, multiply_upland,
)


ROOT = Path(__file__).resolve().parents[2]
HERE = Path(__file__).resolve().parent
RAW_DIR = HERE / "extrapolation_maps/static_ae_history"
PRODUCT_DIR = Path("/glade/work/rdong/uptake/product")
YEARLY_DIR = HERE / "extrapolation_maps/yearly_product"
AE_DIR = ROOT / "Dataset/AlphaEarthEmbedding"
STATIC_AE = AE_DIR / "AlphaEarth_64D_2017_2025_0p05deg_temporal_mean.tif"
FLUX_UNITS = "mg CH4 m-2 day-1"
PRODUCT_PREFIXES = {"base": "05deg_base", "unet": "005deg_residual"}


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


def open_monthly_product(stack, path, source, year, model, upland_path, ae_path):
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
        model=label, base_checkpoint=str(BASE_CHECKPOINT.resolve()),
        unet_checkpoint=str(UNET_CHECKPOINT.resolve()) if model == "unet" else "none",
        alphaearth_source=str(Path(ae_path).resolve()),
        upland_fraction_source=str(Path(upland_path).resolve()),
        upland_mask_year=str(clamp_mask_year(year)),
        postprocessing_formula="monthly_physical_flux * annual_upland_fraction",
        mask_year_policy="year<2000:2000; 2000-2022:year; year>2022:2022",
        nan_policy="Preserve invalid predictions; invalid upland fraction gives NaN",
        grid_alignment="exact coordinates and cell bounds; no resampling",
        temporal_aggregation="none; each band is a monthly mean daily flux",
        AREA_OR_POINT="Area",
    )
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


def process_monthly_tile(values, fraction, valid):
    """Apply the same annual upland fraction to all 12 physical-unit months."""
    if values.shape != (12, *valid.shape) or fraction.shape != valid.shape:
        raise ValueError("Monthly flux, fraction, and validity shapes differ")
    values = np.asarray(values, dtype=np.float32).copy()
    values[:, ~valid] = np.nan
    result = multiply_upland(values, np.broadcast_to(fraction, values.shape))
    support = valid & np.isfinite(fraction)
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


def write_yearly_products(year, paths, output_dir):
    """Optionally derive equal-month annual TIFFs and PNGs from monthly products."""
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    maps = {}
    for name, path in paths.items():
        with rasterio.open(path) as source:
            values = np.full(source.shape, np.nan, dtype=np.float32)
            for row in range(0, source.height, 128):
                window = Window(0, row, source.width, min(128, source.height - row))
                values[row:row + int(window.height)] = source.read(window=window).mean(axis=0)
            crs, transform = source.crs, source.transform
        maps[name] = values
        target_path = output_dir / f"{PRODUCT_PREFIXES[name]}_{year}_yearly.tif"
        save_geotiff(target_path, values, crs, transform)
        with rasterio.open(target_path, "r+") as target:
            target.update_tags(year=str(year), units=FLUX_UNITS,
                               temporal_aggregation="arithmetic mean of 12 monthly bands",
                               monthly_source=str(path.resolve()))
    finite_values = np.concatenate([a[np.isfinite(a)] for a in maps.values()])
    vmin, vmax = np.percentile(finite_values, [2, 98])
    for name, values in maps.items():
        plot_map(values, f"Global CH4 Flux - {year} | {name} | Upland adjusted annual mean",
                 output_dir / f"{PRODUCT_PREFIXES[name]}_{year}_yearly.png", vmin, vmax)
    print(f"Yearly TIFFs and PNGs saved in {output_dir}", flush=True)


def tile_starts(size, tile_size):
    starts = list(range(0, size - tile_size + 1, tile_size))
    if starts[-1] + tile_size < size:
        starts.append(size - tile_size)
    return starts


def run_unet(year, output_dir=PRODUCT_DIR, upland_path=UPLAND_PATH,
             yearly=False, yearly_output_dir=YEARLY_DIR, skip_existing=False):
    output_dir = Path(output_dir)
    paths = product_paths(output_dir, year)
    existing = [path for path in paths.values() if path.exists()]
    if existing:
        if not skip_existing or len(existing) != len(paths):
            raise FileExistsError(f"Products already exist for {year}: {existing}")
        for name, path in paths.items():
            with rasterio.open(path) as source:
                tags = source.tags()
            expected = {"base_checkpoint": str(BASE_CHECKPOINT.resolve())}
            if name == "unet":
                expected["unet_checkpoint"] = str(UNET_CHECKPOINT.resolve())
            if any(tags.get(key) != value for key, value in expected.items()):
                raise ValueError(
                    f"Existing product uses different checkpoints: {path}. "
                    "Use a new --output-dir for the new model pair."
                )
            validate_monthly_product(path, year, expected_shape=(3600, 7200))
        if yearly:
            write_yearly_products(year, paths, yearly_output_dir)
        return paths

    config = Config()
    torch.set_num_threads(8)
    print(f"Year {year}; device={config.device}; monthly products={output_dir}", flush=True)
    data_dir = ROOT / "data_processed/residual_005deg"
    coarse = np.load(data_dir / f"coarse_drivers_{year}.npy", mmap_mode="r")
    soil = np.load(data_dir / f"soil_moisture_{year}.npy", mmap_mode="r")
    ae_path = alphaearth_path(year)
    with np.load(data_dir / "normalization_all.npz") as stats:
        x_mean, x_std = [stats[key].astype(np.float32) for key in ("x_mean", "x_std")]
        y_mean, y_std = [stats[key].astype(np.float32) for key in ("y_mean", "y_std")]
    if (coarse.shape != (360, 720, 12, 16) or soil.shape != (12, 721, 1440)
            or y_mean.shape != (12,) or y_std.shape != (12,)):
        raise ValueError("Unexpected monthly driver or normalization dimensions")

    base_model = Base_LSTM(config).to(config.device)
    base_model.load_state_dict(torch.load(BASE_CHECKPOINT, map_location=config.device, weights_only=True))
    unet = ResidualUNetDownscaler(
        config.input_size, config.alphaearth_channels, config.residual_hidden, config.residual_depth,
    ).to(config.device)
    unet.load_state_dict(torch.load(UNET_CHECKPOINT, map_location=config.device, weights_only=True))
    base_model.eval()
    unet.eval()

    output_dir.mkdir(parents=True, exist_ok=True)
    staging_dir = output_dir.parent / f".{output_dir.name}_staging"
    staging_dir.mkdir(parents=True, exist_ok=True)
    staged = {name: staging_dir / path.name for name, path in paths.items()}
    mask_year = clamp_mask_year(year)
    raw_valid_cells = product_valid_cells = 0
    with ExitStack() as stack:
        stack.enter_context(rasterio.Env(GDAL_CACHEMAX=256 * 1024**2))
        source = stack.enter_context(rasterio.open(ae_path))
        upland = stack.enter_context(netCDF4.Dataset(upland_path))
        upland.set_auto_mask(False)
        grid = global_product_grid(source)
        height, width, tile_size = grid.height, grid.width, 256
        assert_grid_alignment(grid, upland)
        mask_index = int(np.flatnonzero(upland["year"][:] == mask_year)[0])
        targets = {name: open_monthly_product(stack, path, grid, year, name, upland_path, ae_path)
                   for name, path in staged.items()}
        y_mean_t = torch.from_numpy(y_mean).to(config.device)[:, None, None]
        y_std_t = torch.from_numpy(y_std).to(config.device)[:, None, None]
        row_starts, col_starts = tile_starts(height, tile_size), tile_starts(width, tile_size)
        stack.enter_context(torch.inference_mode())
        for row_index, row0 in enumerate(row_starts):
            row_write0 = max(row0, row_starts[row_index - 1] + tile_size) if row_index else row0
            local_row0 = row_write0 - row0
            rows = np.arange(row0, row0 + tile_size)
            lat = 90.0 - (rows + 0.5) * 0.05
            rows_05 = np.rint((lat + 90.0) * 2.0).astype(int).clip(0, 359)
            rows_025 = np.rint((90.0 - lat) / 0.25).astype(int).clip(0, 720)
            for col_index, col0 in enumerate(col_starts):
                col_write0 = max(col0, col_starts[col_index - 1] + tile_size) if col_index else col0
                local_col0 = col_write0 - col0
                cols = np.arange(col0, col0 + tile_size)
                lon = -180.0 + (cols + 0.5) * 0.05
                cols_05 = np.rint((lon + 180.0) * 2.0).astype(int).clip(0, 719)
                cols_025 = np.rint(np.mod(lon, 360.0) / 0.25).astype(int) % 1440
                drivers = np.empty((tile_size, tile_size, 12, 17), dtype=np.float32)
                drivers[..., :16] = coarse[rows_05[:, None], cols_05[None, :]]
                drivers[..., 16] = soil[:, rows_025[:, None], cols_025[None, :]].transpose(1, 2, 0)
                alphaearth = source.read(
                    window=Window(col0, row0, tile_size, tile_size), masked=True,
                ).filled(np.nan).astype(np.float32)
                valid = np.isfinite(drivers).all(axis=(2, 3)) & np.isfinite(alphaearth).all(axis=0)
                local = np.s_[local_row0:, local_col0:]
                fraction = upland["upland_fraction"][
                    mask_index, row0:row0 + tile_size, col0:col0 + tile_size]
                raw_valid_cells += int(valid[local].sum())
                support = valid[local] & np.isfinite(fraction[local])
                if not support.any():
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
                    base_2d, drivers_t.reshape(12, 17, tile_size, tile_size),
                    alphaearth_t.expand(12, -1, -1, -1),
                )
                monthly = {
                    "base": (base_2d[:, 0] * y_std_t + y_mean_t).cpu().numpy(),
                    "unet": (final[:, 0] * y_std_t + y_mean_t).cpu().numpy(),
                }
                window = Window(col_write0, row_write0,
                                tile_size - local_col0, tile_size - local_row0)
                for name, values in monthly.items():
                    adjusted = process_monthly_tile(values, fraction, valid)
                    targets[name].write(adjusted[:, local_row0:, local_col0:], window=window)
                product_valid_cells += int(support.sum())
            print(f"{year}: row tile {row_index + 1}/{len(row_starts)}; "
                  f"raw={raw_valid_cells:,}; processed={product_valid_cells:,} cells/month", flush=True)

    for path in staged.values():
        validate_monthly_product(path, year, expected_shape=(height, width), expected_valid=product_valid_cells)
    for name, path in staged.items():
        path.replace(paths[name])
    print(f"Completed {year}: " + ", ".join(str(path) for path in paths.values()), flush=True)
    if yearly:
        write_yearly_products(year, paths, yearly_output_dir)
    return paths


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--years", type=int, nargs="+", default=list(range(1979, 2026)))
    parser.add_argument("--output-dir", type=Path, default=PRODUCT_DIR,
                        help="Directory containing only the completed monthly GeoTIFFs")
    parser.add_argument("--upland-fraction", type=Path, default=UPLAND_PATH)
    parser.add_argument("--yearly", action="store_true",
                        help="Also derive annual mean TIFFs and PNGs from the monthly products")
    parser.add_argument("--yearly-output-dir", type=Path, default=YEARLY_DIR)
    parser.add_argument("--skip-existing", action="store_true",
                        help="Validate and skip years whose two monthly TIFFs already exist")
    # Retain the explicit legacy annual postprocessing entry point for existing PBS scripts.
    parser.add_argument("--use-upland-mask", action="store_true", help=argparse.SUPPRESS)
    parser.add_argument("--postprocess-existing", action="store_true", help=argparse.SUPPRESS)
    parser.add_argument("--processed-output-dir", type=Path, help=argparse.SUPPRESS)
    parser.add_argument("--review-upland", action="store_true", help=argparse.SUPPRESS)
    args = parser.parse_args()
    if args.postprocess_existing:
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
                 args.yearly, args.yearly_output_dir, args.skip_existing)


if __name__ == "__main__":
    main()
