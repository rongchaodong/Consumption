"""Export native 10 m AlphaEarth rasters for the selected chamber case cells."""

import argparse

import ee

from download_alphaearth_005deg import (
    BANDS,
    DATASET_ID,
    initialize_earth_engine,
    wait_for_task,
)


PROJECT = "vital-effort-488617-c2"
FOLDER = "AlphaEarth_10m_Chamber_Cases"
NO_DATA = -9999.0
MAX_ATTEMPTS = 3
POLL_SECONDS = 60

# name, year, canonical 0.05-degree row, column, July chamber count
CELLS = [
    ("Kilpisjarvi", 2018, 418, 4015, 5),
    ("Kilpisjarvi", 2018, 418, 4016, 83),
    ("Kilpisjarvi", 2018, 419, 4016, 4),
    ("Pallas", 2019, 439, 4083, 12),
    ("Pallas", 2019, 440, 4083, 54),
    ("Pallas", 2019, 440, 4084, 114),
    ("Pallas", 2020, 438, 4082, 25),
    ("Pallas", 2020, 439, 4082, 4),
    ("Pallas", 2020, 440, 4082, 25),
    ("Norway", 2021, 599, 3813, 2),
    ("Norway", 2021, 600, 3813, 1),
    ("Norway", 2021, 600, 3814, 1),
    ("Norway", 2022, 599, 3813, 2),
    ("Norway", 2022, 600, 3813, 1),
    ("Norway", 2022, 600, 3814, 1),
]


def cell_bounds(row, col):
    west = -180.0 + col * 0.05
    north = 90.0 - row * 0.05
    return tuple(round(value, 10) for value in (west, north - 0.05, west + 0.05, north))


def description(name, year, row, col):
    return f"AlphaEarth_64D_{year}_10m_{name}_r{row:04d}_c{col:04d}"


def submit_cell(name, year, row, col, folder):
    bounds = cell_bounds(row, col)
    region = ee.Geometry.Rectangle(bounds, proj="EPSG:4326", geodesic=False)
    images = (
        ee.ImageCollection(DATASET_ID)
        .filterDate(f"{year}-01-01", f"{year + 1}-01-01")
        .filterBounds(region)
        .select(BANDS)
    )

    first = ee.Image(images.first())
    projection = first.select(0).projection()
    projection_info = projection.getInfo()
    image = (
        images.mosaic()
        .setDefaultProjection(projection)
        .clip(region)
        .toFloat()
        .unmask(NO_DATA, sameFootprint=False)
    )
    task_name = description(name, year, row, col)
    task = ee.batch.Export.image.toDrive(
        image=image,
        description=task_name,
        fileNamePrefix=task_name,
        folder=folder,
        region=region,
        crs=projection_info["crs"],
        crsTransform=projection_info["transform"],
        maxPixels=1e8,
        fileFormat="GeoTIFF",
        skipEmptyTiles=True,
        formatOptions={"cloudOptimized": True, "noData": NO_DATA},
    )
    task.start()
    return task, bounds, projection_info["crs"]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--project", default=PROJECT)
    parser.add_argument("--folder", default=FOLDER)
    parser.add_argument("--authenticate", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()

    for name, year, row, col, count in CELLS:
        print(
            f"{description(name, year, row, col)}  "
            f"bounds={cell_bounds(row, col)}  chambers={count}"
        )
    print(f"Total: {len(CELLS)} grid-year exports")
    if args.dry_run:
        return

    initialize_earth_engine(args.project, authenticate=args.authenticate)
    for name, year, row, col, _ in CELLS:
        for attempt in range(1, MAX_ATTEMPTS + 1):
            task, bounds, crs = submit_cell(name, year, row, col, args.folder)
            print(
                f"Submitted {task.id} ({attempt}/{MAX_ATTEMPTS}): "
                f"bounds={bounds}, native_crs={crs}"
            )
            try:
                wait_for_task(task, poll_seconds=POLL_SECONDS)
            except RuntimeError as error:
                print(error)
                if attempt == MAX_ATTEMPTS:
                    raise
            else:
                print(f"Completed {description(name, year, row, col)}")
                break
    print("All exports completed.")


if __name__ == "__main__":
    main()
