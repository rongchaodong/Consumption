"""Export spatially aggregated AlphaEarth embeddings on a 0.05-degree grid.

This script requests ``reduceResolution(ee.Reducer.mean())``.
AlphaEarth embeddings are documented as linearly composable, so mean aggregation
is a natural first representation for the residual condition. A global 0.05°
cell contains too many 10-m pixels for Earth Engine's per-output-pixel limit;
therefore ``bestEffort=True`` uses a source pyramid and the export is an
approximation to a direct native-10-m mean. Validate it on a small ROI before a
global task.

The default canonical transform is::

    [0.05, 0, -180.0, 0, -0.05, 90.0]

which yields a 7200 x 3600 edge-aligned global grid with centers at
(-179.975, 89.975), etc. This is *not* center-aligned with the repository's
legacy TEM 0.5-degree coordinates (lon starts -180, lat includes 90). Choose a
single convention and coordinate-regrid Base/drivers before applying a 10x10
coarse-consistency pool; equal array shapes alone do not guarantee alignment.

Example (submit one Drive export task)::

    python download_alphaearth_005deg.py --year 2020 \
        --project YOUR_EE_PROJECT --folder Climate_Data_Exports --wait

The global 64-band float32 product is about 6.6 GB uncompressed, so Earth Engine
is asked to split it into Cloud-Optimized GeoTIFF files. Test a small ``--bounds``
ROI before launching the global export.

Attribution required by the source dataset:
"The AlphaEarth Foundations Satellite Embedding dataset is produced by Google
and Google DeepMind."
"""

from __future__ import annotations

import argparse
import datetime as dt
import time
from typing import Iterable, Sequence

import ee


DATASET_ID = "GOOGLE/SATELLITE_EMBEDDING/V1/ANNUAL"
BANDS = [f"A{index:02d}" for index in range(64)]
ATTRIBUTION = (
    "The AlphaEarth Foundations Satellite Embedding dataset is produced by "
    "Google and Google DeepMind."
)


def initialize_earth_engine(project: str, *, authenticate: bool = False) -> None:
    if authenticate:
        ee.Authenticate(auth_mode="notebook")
    ee.Initialize(project=project)


def list_available_years() -> list[int]:
    """Query and return years actually present in the Earth Engine collection."""

    timestamps = ee.ImageCollection(DATASET_ID).aggregate_array("system:time_start").getInfo()
    return sorted(
        {
            dt.datetime.fromtimestamp(timestamp / 1000, tz=dt.timezone.utc).year
            for timestamp in timestamps
        }
    )


def grid_transform(
    resolution_deg: float,
    *,
    bounds: Sequence[float] = (-180.0, -90.0, 180.0, 90.0),
    convention: str = "canonical",
) -> list[float]:
    """Return an EPSG:4326 affine transform for a requested output grid.

    Args:
        resolution_deg: Positive pixel size in degrees.
        bounds: ``(west, south, east, north)``.
        convention: ``canonical`` places pixel edges on west/north bounds.
            ``legacy_centers`` shifts the origin by half a pixel so the first
            center is exactly at west/north, mirroring the old TEM convention;
            this can create an extra boundary row/column for global exports.
    """

    if resolution_deg <= 0:
        raise ValueError("resolution_deg must be positive")
    if len(bounds) != 4:
        raise ValueError("bounds must be west south east north")
    west, south, east, north = map(float, bounds)
    if not west < east or not south < north:
        raise ValueError(f"Invalid bounds: {bounds}")
    if convention == "canonical":
        x_origin, y_origin = west, north
    elif convention == "legacy_centers":
        x_origin = west - resolution_deg / 2.0
        y_origin = north + resolution_deg / 2.0
    else:
        raise ValueError("convention must be canonical or legacy_centers")
    return [resolution_deg, 0.0, x_origin, 0.0, -resolution_deg, y_origin]


def build_aggregated_embedding(
    year: int,
    *,
    resolution_deg: float = 0.05,
    bounds: Sequence[float] = (-180.0, -90.0, 180.0, 90.0),
    grid_convention: str = "canonical",
    max_input_pixels: int = 512,
) -> tuple[ee.Image, list[float], ee.Geometry]:
    start = ee.Date.fromYMD(int(year), 1, 1)
    end = start.advance(1, "year")
    annual = ee.ImageCollection(DATASET_ID).filterDate(start, end).select(BANDS)
    count = int(annual.size().getInfo())
    if count == 0:
        raise ValueError(
            f"No AlphaEarth images found for {year}. Available years: {list_available_years()}"
        )

    transform = grid_transform(
        resolution_deg,
        bounds=bounds,
        convention=grid_convention,
    )
    fine_projection = ee.Projection("EPSG:4326").atScale(10)
    target_projection = ee.Projection("EPSG:4326", transform)

    mosaic = annual.mosaic().setDefaultProjection(fine_projection)
    aggregated = (
        mosaic.reduceResolution(
            reducer=ee.Reducer.mean(),
            bestEffort=True,
            maxPixels=int(max_input_pixels),
        )
        .reproject(target_projection)
        .toFloat()
        .set(
            {
                "source_dataset": DATASET_ID,
                "source_year": int(year),
                "aggregation": "mean_reduceResolution_bestEffort_pyramid",
                "resolution_degrees": float(resolution_deg),
                "grid_convention": grid_convention,
                "attribution": ATTRIBUTION,
            }
        )
    )
    region = ee.Geometry.Rectangle(list(map(float, bounds)), proj="EPSG:4326", geodesic=False)
    return aggregated, transform, region


def export_to_drive(
    year: int,
    *,
    folder: str,
    resolution_deg: float = 0.05,
    bounds: Sequence[float] = (-180.0, -90.0, 180.0, 90.0),
    grid_convention: str = "canonical",
    file_dimensions: int = 2048,
    shard_size: int = 256,
    max_pixels: float = 1e13,
    no_data: float = -9999.0,
) -> ee.batch.Task:
    """Submit a tiled, float32 Cloud-Optimized GeoTIFF export to Google Drive."""

    if file_dimensions % shard_size:
        raise ValueError("file_dimensions must be a multiple of shard_size")
    image, transform, region = build_aggregated_embedding(
        year,
        resolution_deg=resolution_deg,
        bounds=bounds,
        grid_convention=grid_convention,
    )
    resolution_tag = str(resolution_deg).replace(".", "p")
    description = f"AlphaEarth_64D_{year}_{resolution_tag}deg_mean"
    # Explicitly fill masked pixels with the same GeoTIFF nodata sentinel. Using
    # sameFootprint=True avoids expanding an individual image beyond the mosaic
    # footprint merely for the fill operation.
    export_image = image.unmask(float(no_data), sameFootprint=True)
    task = ee.batch.Export.image.toDrive(
        image=export_image,
        description=description,
        fileNamePrefix=description,
        folder=folder,
        region=region,
        crs="EPSG:4326",
        crsTransform=transform,
        maxPixels=max_pixels,
        fileFormat="GeoTIFF",
        fileDimensions=int(file_dimensions),
        shardSize=int(shard_size),
        skipEmptyTiles=True,
        formatOptions={"cloudOptimized": True, "noData": float(no_data)},
    )
    task.start()
    return task


def wait_for_task(task: ee.batch.Task, *, poll_seconds: int = 30) -> dict:
    """Poll an Earth Engine export task until it completes or fails."""

    while task.active():
        status = task.status()
        print(f"Earth Engine task {task.id}: {status.get('state', 'UNKNOWN')}")
        time.sleep(max(1, int(poll_seconds)))
    status = task.status()
    if status.get("state") != "COMPLETED":
        raise RuntimeError(
            f"Earth Engine export failed ({status.get('state')}): "
            f"{status.get('error_message', 'no error message')}"
        )
    return status


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Mean-aggregate annual 10-m AlphaEarth embeddings to a degree grid")
    parser.add_argument("--project", default='vital-effort-488617-c2', help="Google Cloud project enabled for Earth Engine")
    action = parser.add_mutually_exclusive_group(required=True)
    action.add_argument("--year", type=int, help="Annual embedding year to export")
    action.add_argument("--list-years", action="store_true", help="Query available collection years")
    parser.add_argument("--folder", default="Climate_Data_Exports", help="Google Drive folder")
    parser.add_argument("--resolution-deg", type=float, default=0.05)
    parser.add_argument(
        "--bounds",
        type=float,
        nargs=4,
        metavar=("WEST", "SOUTH", "EAST", "NORTH"),
        default=(-180.0, -90.0, 180.0, 90.0),
        help="Export ROI; test a small ROI before a global task",
    )
    parser.add_argument(
        "--grid-convention",
        choices=("canonical", "legacy_centers"),
        default="canonical",
    )
    parser.add_argument("--file_dimensions", type=int, default=2048)
    parser.add_argument("--shard_size", type=int, default=256)
    parser.add_argument("--authenticate", default=True, action="store_true", help="Run ee.Authenticate before Initialize")
    parser.add_argument("--wait", action="store_true", help="Wait and fail if the submitted task fails")
    parser.add_argument("--poll_seconds", type=int, default=30)
    return parser


def main(argv: Iterable[str] | None = None) -> None:
    args = build_parser().parse_args(argv)
    initialize_earth_engine(args.project, authenticate=args.authenticate)
    if args.list_years:
        print("Available AlphaEarth years:", list_available_years())
        return

    task = export_to_drive(
        args.year,
        folder=args.folder,
        resolution_deg=args.resolution_deg,
        bounds=args.bounds,
        grid_convention=args.grid_convention,
        file_dimensions=args.file_dimensions,
        shard_size=args.shard_size,
    )
    print(f"Submitted Earth Engine task: {task.id}")
    if args.wait:
        wait_for_task(task, poll_seconds=args.poll_seconds)
        print("Export completed.")


if __name__ == "__main__":
    main()
