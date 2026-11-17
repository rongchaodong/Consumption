"""Download annual Global-AI v3.1 and aggregate its native binary mask by area."""

import argparse
import io
from pathlib import Path
import struct
import sys
import tempfile
import zipfile
import zlib

import numpy as np
import rasterio
from rasterio.windows import Window
import requests

from gwl_upland_005deg import grid


ROOT = Path(__file__).resolve().parents[2]
DATA = Path("/glade/work/rdong/Global_Aridity_Index_v3_1")
SOURCE = "https://doi.org/10.6084/m9.figshare.7504448.v7"
FILE_ID = 56300327
DOWNLOAD = f"https://ndownloader.figshare.com/files/{FILE_ID}"
AI_NAME = "ai_v31_yr.tif"
MASK_NAME = "aridity_fraction_AIge003_005deg.tif"
VALIDITY_NAME = "worldclim21_valid_30s.tif"
WORLDCLIM = "https://geodata.ucdavis.edu/climate/worldclim/2_1/base/wc2.1_30s_elev.zip"
RAW_THRESHOLD = 300  # AI = raw / 10000; equality is retained.


def byte_range(session, start, end, *, stream=False):
    response = session.get(
        DOWNLOAD, headers={"Range": f"bytes={start}-{end}", "Accept-Encoding": "identity"},
        stream=stream, timeout=(30, 120))
    response.raise_for_status()
    if (response.status_code != 206
            or not response.headers.get("Content-Range", "").startswith(f"bytes {start}-{end}/")):
        response.close()
        raise RuntimeError("Figshare did not honor the byte range; refusing a full archive download")
    return response


def download_ai(directory=DATA):
    """Read the ZIP directory, then stream only the annual AI member; verify CRC32."""
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / AI_NAME
    with requests.Session() as session:
        response = session.get("https://api.figshare.com/v2/articles/7504448", timeout=(30, 60))
        response.raise_for_status()
        entry = next(f for f in response.json()["files"] if f["id"] == FILE_ID)
        print(f"Figshare annual archive: {entry['name']}, {entry['size']:,} bytes", flush=True)
        start = max(0, entry["size"] - 65536)
        with byte_range(session, start, entry["size"] - 1) as response:
            tail = response.content
        with zipfile.ZipFile(io.BytesIO(tail)) as archive:
            member = next(f for f in archive.infolist() if Path(f.filename).name == AI_NAME)
            offset = member.header_offset + start
        print(f"Select {member.filename}: {member.compress_size:,} compressed bytes; "
              f"CRC32={member.CRC:08x}", flush=True)
        if path.exists():
            crc = 0
            with path.open("rb") as source:
                for block in iter(lambda: source.read(4 * 1024**2), b""):
                    crc = zlib.crc32(block, crc)
            if path.stat().st_size != member.file_size or crc != member.CRC:
                raise ValueError(f"Existing AI differs from published ZIP member: {path}")
            print(f"Verified existing {path}", flush=True)
            return path
        with byte_range(session, offset, offset + 29) as response:
            header = struct.unpack("<4s5H3I2H", response.content)
        if header[0] != b"PK\x03\x04" or member.compress_type != zipfile.ZIP_DEFLATED:
            raise ValueError("Unexpected annual AI ZIP header/compression")
        offset += 30 + header[-2] + header[-1]
        partial = path.with_suffix(".tif.part")
        crc = size = compressed = 0
        decompressor = zlib.decompressobj(-15)
        try:
            with byte_range(session, offset, offset + member.compress_size - 1, stream=True) as response, partial.open("wb") as target:
                for block in response.iter_content(4 * 1024**2):
                    compressed += len(block)
                    values = decompressor.decompress(block)
                    target.write(values)
                    crc = zlib.crc32(values, crc)
                    size += len(values)
                values = decompressor.flush()
                target.write(values)
                crc = zlib.crc32(values, crc)
                size += len(values)
            if (compressed != member.compress_size or size != member.file_size
                    or crc != member.CRC or not decompressor.eof):
                raise ValueError("Annual AI size/CRC32 verification failed")
            partial.replace(path)
        finally:
            partial.unlink(missing_ok=True)
    print(f"Downloaded and CRC32 verified {path}: {size:,} bytes", flush=True)
    return path


def area_average(values, valid, transform, factor):
    """Spherical area average over valid source pixels; no valid area gives NaN."""
    height, width = values.shape
    if valid.shape != values.shape or height % factor or width % factor:
        raise ValueError("Native blocks must contain whole target cells")
    edges = transform.f + np.arange(height + 1) * transform.e
    weights = np.abs(np.diff(np.sin(np.deg2rad(edges))))
    grouped_weights = weights.reshape(height // factor, factor, 1, 1)
    shape = (height // factor, factor, width // factor, factor)
    valid_area = (valid.reshape(shape) * grouped_weights).sum(axis=(1, 3))
    retained_area = (np.where(valid, values, 0).reshape(shape)
                     * grouped_weights).sum(axis=(1, 3))
    fraction = np.full(valid_area.shape, np.nan, dtype=np.float32)
    np.divide(retained_area, valid_area, out=fraction, where=valid_area > 0)
    return fraction


def aggregate_binary(raw, valid, transform, factor=6):
    """Threshold native AI before averaging; raw=300 belongs to the retained area."""
    return area_average(raw >= RAW_THRESHOLD, valid, transform, factor)


def download_validity(directory=DATA):
    """Recover WorldClim's valid footprint: v3.1's unsigned export lost its NoData tag.

    Elevation is an original AI input. Use its mask only, retaining true land AI=0;
    never reinterpret uint16=65535 (saturated humid AI) as missing.
    """
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / VALIDITY_NAME
    if path.exists():
        return path
    with tempfile.TemporaryDirectory(prefix="worldclim_validity_", dir=directory) as temporary:
        archive = Path(temporary) / "elev.zip"
        with requests.get(WORLDCLIM, stream=True, timeout=(30, 120)) as response, archive.open("wb") as target:
            response.raise_for_status()
            for block in response.iter_content(4 * 1024**2):
                target.write(block)
        with zipfile.ZipFile(archive) as zipped:
            member = next(f for f in zipped.infolist() if f.filename.endswith(".tif"))
            # ZipFile verifies the extracted source CRC before its temporary removal.
            zipped.extract(member, temporary)
        with rasterio.open(Path(temporary) / member.filename) as source:
            print(f"WorldClim validity source: {source.shape}, {source.bounds}, NoData={source.nodata}", flush=True)
            if source.nodata is None:
                raise ValueError("WorldClim validity source must declare NoData")
            profile = {**source.profile, "dtype": "uint8", "nodata": 0,
                       "compress": "deflate", "NBITS": 1}
            temporary_mask = Path(temporary) / "validity.tif"
            with rasterio.open(temporary_mask, "w", **profile) as target:
                for row in range(0, source.height, 128):
                    window = Window(0, row, source.width, min(128, source.height - row))
                    target.write((source.read_masks(1, window=window) > 0).astype(np.uint8), 1, window=window)
                target.update_tags(source=WORLDCLIM, source_crc32=f"{member.CRC:08x}",
                                   purpose="Original WorldClim valid footprint only; no elevation values retained",
                                   valid_value="1", invalid_value="0")
        temporary_mask.replace(path)
    print(f"Saved original-input validity footprint: {path}", flush=True)
    return path


def build_mask(ai_path, reference, output, chunk_rows=32, validity_path=None):
    """Use the existing product transform verbatim; never warp a fractional mask."""
    g = grid(reference)
    output = Path(output)
    if output.resolve() in (Path(ai_path).resolve(), Path(reference).resolve()):
        raise ValueError("Mask output must differ from both inputs")
    if output.exists():
        raise FileExistsError(output)
    transform = rasterio.Affine(*g["transform"][:6])
    if (g["height"], g["width"], transform) != (
            3600, 7200, rasterio.transform.from_origin(-180, 90, .05, .05)):
        raise ValueError("Reference must use the existing global 3600x7200 0.05-degree grid")
    counts = dict(native_valid=0, native_nodata=0, native_hyper_arid=0,
                  native_at_threshold=0, coarse_valid=0, coarse_zero=0,
                  coarse_one=0, coarse_mixed=0, coarse_partial_support=0)
    raw_min, raw_max = np.inf, -np.inf
    output.parent.mkdir(parents=True, exist_ok=True)
    partial = output.with_suffix(".tif.part")
    try:
        with rasterio.open(ai_path) as source, rasterio.open(validity_path or Path(ai_path).parent / VALIDITY_NAME) as footprint:
            t = source.transform
            if (source.count != 1 or source.crs.to_epsg() != 4326
                    or t.b or t.d or not np.allclose([t.a, t.e], [1/120, -1/120], rtol=0, atol=1e-12)):
                raise ValueError("AI must be a north-up EPSG:4326 30 arc-second raster")
            if (source.crs != footprint.crs or source.width != footprint.width
                    or footprint.height < source.height
                    or not np.allclose(tuple(t), tuple(footprint.transform), rtol=0, atol=1e-12)):
                raise ValueError("Original-input validity footprint must match native AI coordinates")
            col_offset = (t.c - transform.c) / transform.a
            row_offset = (t.f - transform.f) / transform.e
            if (not np.allclose([col_offset, row_offset], np.rint([col_offset, row_offset]), rtol=0, atol=1e-8)
                    or source.height % 6 or source.width % 6):
                raise ValueError("AI and target cell boundaries are not aligned by 6x6")
            col_offset, row_offset = int(round(col_offset)), int(round(row_offset))
            if (col_offset < 0 or row_offset < 0 or col_offset + source.width//6 > g["width"]
                    or row_offset + source.height//6 > g["height"]):
                raise ValueError("AI extent lies outside the product grid")
            print(f"Native AI: shape={source.shape}, bounds={source.bounds}, "
                  f"NoData={source.nodata}, dtype={source.dtypes}", flush=True)
            with rasterio.open(
                    partial, "w", driver="GTiff", height=g["height"], width=g["width"],
                    count=1, dtype="float32", crs=g["crs"], transform=transform, nodata=np.nan,
                    tiled=True, blockxsize=256, blockysize=256, compress="deflate", predictor=3) as target:
                # Outside the AI extent is unknown, including the uncovered southern latitudes.
                for row in range(0, g["height"], chunk_rows):
                    h = min(chunk_rows, g["height"] - row)
                    target.write(np.full((h, g["width"]), np.nan, np.float32), 1,
                                 window=Window(0, row, g["width"], h))
                for row in range(0, source.height, chunk_rows * 6):
                    window = Window(0, row, source.width, min(chunk_rows * 6, source.height - row))
                    data = source.read(1, window=window, masked=True)
                    raw = data.data
                    valid = (~np.ma.getmaskarray(data) & np.isfinite(raw)
                             & (footprint.read(1, window=window) == 1))
                    if np.any((~valid) & (raw != 0) & ~np.ma.getmaskarray(data)):
                        raise ValueError("Nonzero AI outside the original-input valid footprint")
                    counts["native_valid"] += int(valid.sum())
                    counts["native_nodata"] += int((~valid).sum())
                    counts["native_hyper_arid"] += int((valid & (raw < RAW_THRESHOLD)).sum())
                    counts["native_at_threshold"] += int((valid & (raw == RAW_THRESHOLD)).sum())
                    if valid.any():
                        raw_min = min(raw_min, int(raw[valid].min()))
                        raw_max = max(raw_max, int(raw[valid].max()))
                    fraction = aggregate_binary(raw, valid, source.window_transform(window))
                    support = valid.reshape(raw.shape[0]//6, 6, raw.shape[1]//6, 6).sum(axis=(1, 3))
                    counts["coarse_partial_support"] += int(((support > 0) & (support < 36)).sum())
                    counts["coarse_valid"] += int(np.isfinite(fraction).sum())
                    counts["coarse_zero"] += int((fraction == 0).sum())
                    counts["coarse_one"] += int((fraction == 1).sum())
                    counts["coarse_mixed"] += int(((fraction > 0) & (fraction < 1)).sum())
                    target.write(fraction, 1, window=Window(
                        col_offset, row_offset + row//6, source.width//6, raw.shape[0]//6))
                target.set_band_description(1, "Non-hyper-arid fraction of valid AI area (AI >= 0.03)")
                target.set_band_unit(1, "1")
                target.update_tags(
                    source=SOURCE, source_download=DOWNLOAD,
                    source_file=str(Path(ai_path).resolve()), source_version="3.1",
                    climatology="1970-2000", temporal_resolution="static",
                    ai_scale_factor="0.0001", threshold_ai="0.03", threshold_raw=str(RAW_THRESHOLD),
                    retained_rule="raw >= 300; threshold native pixels before aggregation",
                    aggregation="6x6 exact spherical area weights: sin(lat_north)-sin(lat_south)",
                    denominator="valid AI area only; NoData excluded; no valid AI area gives NaN",
                    source_nodata=str(source.nodata), source_raw_min=str(raw_min), source_raw_max=str(raw_max),
                    source_validity=str(Path(footprint.name).resolve()),
                    source_validity_policy="WorldClim 2.1 elevation input mask restores lost ocean NoData; land raw=0 is valid; 65535 is valid saturated AI",
                    reference_grid=g["reference"], grid_alignment="exact reference transform; no reprojection",
                    units="1", AREA_OR_POINT="Area", **counts)
        partial.replace(output)
    finally:
        partial.unlink(missing_ok=True)
    print(f"AI range={raw_min/10000:g}..{raw_max/10000:g}; counts={counts}", flush=True)
    print(f"Saved {output}; coarse NoData={g['height']*g['width']-counts['coarse_valid']:,}", flush=True)
    return output


def plot_fraction(mask_path, output_dir):
    """Draw the fraction with the existing yearly-map projection and layout."""
    import matplotlib.pyplot as plt
    from cartopy.io import shapereader

    sys.path.insert(0, str(ROOT / "code/training/plot_code"))
    from common import cached_coastline, configure_style
    from plot_yearly_maps import yearly_figure

    configure_style()
    with rasterio.open(mask_path) as source:
        fraction = source.read(1, masked=True).filled(np.nan)
        t = source.transform
        lon_edges = t.c + np.arange(source.width + 1) * t.a
        lat_edges = t.f + np.arange(source.height + 1) * t.e
    coastline = list(shapereader.Reader(cached_coastline()).geometries())
    fig = yearly_figure(
        fraction, lon_edges, lat_edges,
        "Non-hyper-arid area fraction (AI ≥ 0.03)\n1970–2000 climatology | 0.05°",
        coastline, (0, 1), cmap=plt.get_cmap("YlGn"),
        color_label="Retained fraction of valid AI area", extend="neither")
    output = Path(output_dir) / "aridity_fraction_global.png"
    output.parent.mkdir(parents=True, exist_ok=True)
    temporary = output.with_suffix(".part.png")
    fig.savefig(temporary, dpi=180, bbox_inches="tight", pad_inches=.05)
    plt.close(fig)
    temporary.replace(output)
    print(f"Saved {output} with yearly_maps style", flush=True)
    return output


def plot_masks(ai_path, mask_path, output_dir):
    """Scientific review figures; downsampling is for display only."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.colors import SymLogNorm

    sys.path.insert(0, str(ROOT / "code/training"))
    from plot_upland_postprocessing import _coastlines, _draw

    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    coastlines = _coastlines()
    norm = SymLogNorm(linthresh=.03, vmin=0, vmax=10)
    with (rasterio.open(ai_path) as ai, rasterio.open(mask_path) as mask,
          rasterio.open(mask.tags()["source_validity"]) as footprint):
        values = np.full((ai.height//12, ai.width//12), np.nan, np.float32)
        for row in range(0, ai.height, 192):
            window = Window(0, row, ai.width, min(192, ai.height - row))
            data = ai.read(1, window=window, masked=True)
            valid = ~np.ma.getmaskarray(data) & (footprint.read(1, window=window) == 1)
            values[row//12:(row+int(window.height))//12] = area_average(
                data.data, valid, ai.window_transform(window), 12) / 10000
        fig, axis = plt.subplots(figsize=(15, 6.5), constrained_layout=True)
        extent = [ai.bounds.left, ai.bounds.right, ai.bounds.bottom, ai.bounds.top]
        image = _draw(axis, values, extent,
                      "Global annual Aridity Index | v3.1, 1970-2000 climatology",
                      "BrBG", (0, 10), coastlines, norm=norm)
        bar = fig.colorbar(image, ax=axis, orientation="horizontal", pad=.10, shrink=.75)
        bar.set_label("AI = precipitation / ET0")
        bar.set_ticks([0, .03, .2, .5, 1, 2, 10], labels=["0", "0.03", "0.2", "0.5", "1", "2", "10"])
        fig.savefig(output_dir / "annual_aridity_index_global.png", dpi=180)
        plt.close(fig)
        plot_fraction(mask_path, output_dir)
        regions = [("Sahara", (-15, 35, 15, 35)),
                   ("Tibetan Plateau", (75, 105, 27, 40)),
                   ("Atacama / South America", (-80, -60, -35, -10))]
        fig, axes = plt.subplots(3, 2, figsize=(13, 12), constrained_layout=True)
        for axes_row, (name, extent) in zip(axes, regions):
            bounds = (extent[0], extent[2], extent[1], extent[3])
            ai_window = rasterio.windows.from_bounds(*bounds, transform=ai.transform).round_offsets().round_lengths()
            data = ai.read(1, window=ai_window, masked=True)
            valid = ~np.ma.getmaskarray(data) & (footprint.read(1, window=ai_window) == 1)
            region_ai = area_average(data.data, valid, ai.window_transform(ai_window), 6) / 10000
            window = rasterio.windows.from_bounds(*bounds, transform=mask.transform).round_offsets().round_lengths()
            region_fraction = mask.read(1, window=window, masked=True).filled(np.nan)
            region_ai[~np.isfinite(region_fraction)] = np.nan
            for axis, data, title, cmap, limits, color_norm in (
                (axes_row[0], region_ai, f"{name} | annual AI", "BrBG", (0, 10), norm),
                (axes_row[1], region_fraction, f"{name} | retained fraction", "YlGn", (0, 1), None),
            ):
                image = _draw(axis, data, extent, title, cmap, limits, coastlines, norm=color_norm)
                fig.colorbar(image, ax=axis, orientation="horizontal", pad=.10, shrink=.85)
            finite = np.isfinite(region_fraction)
            print(f"{name}: valid={finite.sum():,}, zero={(region_fraction == 0).sum():,}, "
                  f"mixed={((region_fraction > 0) & (region_fraction < 1)).sum():,}", flush=True)
        fig.savefig(output_dir / "aridity_regions.png", dpi=180)
        plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=DATA)
    parser.add_argument("--download", action="store_true")
    parser.add_argument("--reference", type=Path, help="Existing 0.05-degree methane GeoTIFF")
    parser.add_argument("--build", action="store_true")
    parser.add_argument("--plot-dir", type=Path)
    args = parser.parse_args()
    ai_path, mask_path = args.data_dir / AI_NAME, args.data_dir / MASK_NAME
    if args.download:
        download_ai(args.data_dir)
        download_validity(args.data_dir)
    if args.build:
        if args.reference is None:
            parser.error("--build requires --reference")
        build_mask(ai_path, args.reference, mask_path)
    if args.plot_dir:
        plot_masks(ai_path, mask_path, args.plot_dir)


if __name__ == "__main__":
    main()
