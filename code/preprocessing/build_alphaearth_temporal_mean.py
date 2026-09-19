"""Build a static 2017-2025 mean of the annual 0.05-degree AlphaEarth rasters."""

from contextlib import ExitStack
from pathlib import Path

import numpy as np
import rasterio
from rasterio.windows import Window


ROOT = Path(__file__).resolve().parents[2]
AE_DIR = ROOT / "Dataset/AlphaEarthEmbedding"
YEARS = range(2017, 2026)
OUTPUT = AE_DIR / "AlphaEarth_64D_2017_2025_0p05deg_temporal_mean.tif"
NODATA = -9999.0
BLOCK_SIZE = 256


def main():
    paths = [AE_DIR / f"AlphaEarth_64D_{year}_0p05deg_mean.vrt" for year in YEARS]
    with ExitStack() as stack:
        sources = [stack.enter_context(rasterio.open(path)) for path in paths]
        reference = sources[0]
        metadata = (reference.count, reference.height, reference.width,
                    reference.crs, reference.transform)
        for source in sources[1:]:
            if (source.count, source.height, source.width,
                    source.crs, source.transform) != metadata:
                raise ValueError("Annual AlphaEarth rasters are not aligned")

        profile = {
            "driver": "GTiff",
            "width": reference.width,
            "height": reference.height,
            "count": reference.count,
            "dtype": "float32",
            "crs": reference.crs,
            "transform": reference.transform,
            "nodata": NODATA,
            "tiled": True,
            "blockxsize": BLOCK_SIZE,
            "blockysize": BLOCK_SIZE,
            "compress": "deflate",
            "predictor": 3,
            "BIGTIFF": "YES",
        }
        year_count_histogram = np.zeros(len(sources) + 1, dtype=np.int64)
        with rasterio.open(OUTPUT, "w", **profile) as destination:
            destination.descriptions = reference.descriptions
            for row0 in range(0, reference.height, BLOCK_SIZE):
                height = min(BLOCK_SIZE, reference.height - row0)
                for col0 in range(0, reference.width, BLOCK_SIZE):
                    width = min(BLOCK_SIZE, reference.width - col0)
                    window = Window(col0, row0, width, height)
                    total = np.zeros((reference.count, height, width), dtype=np.float64)
                    count = np.zeros((height, width), dtype=np.uint8)

                    for source in sources:
                        values = source.read(window=window, masked=True)
                        valid = ~np.ma.getmaskarray(values).any(axis=0)
                        total[:, valid] += values.data[:, valid]
                        count[valid] += 1

                    mean = np.full(total.shape, NODATA, dtype=np.float32)
                    np.divide(total, count[None], out=mean, where=count[None] > 0)
                    destination.write(mean, window=window)
                    year_count_histogram += np.bincount(
                        count.ravel(), minlength=len(sources) + 1
                    )
                print(f"Finished rows {row0}:{row0 + height}")

    print(f"Saved {OUTPUT}")
    print("Valid-year counts per pixel:", year_count_histogram.tolist())


if __name__ == "__main__":
    main()
