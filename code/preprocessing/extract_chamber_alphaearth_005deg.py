"""Extract the 2020 0.05-degree AlphaEarth vector for each chamber site."""

from pathlib import Path

import numpy as np
import pandas as pd
import rasterio


ROOT = Path(__file__).resolve().parents[2]
VRT = ROOT / "Dataset/AlphaEarthEmbedding/AlphaEarth_64D_2020_0p05deg_mean.vrt"
OUTPUT = ROOT / "Dataset/driver/AlphaEarth_Annual_1x1_005deg_2020.csv"
DATA_DIR = ROOT / "data_processed/chamber/all"
BANDS = [f"A{i:02d}" for i in range(64)]


def main():
    x = np.concatenate(
        [
            np.load(DATA_DIR / "train_data_x.npy"),
            np.load(DATA_DIR / "test_data_x.npy"),
        ]
    )

    sites = {}
    for lat, lon in x[:, 0, 1:3]:
        site = f"{lat:.4f}_{lon:.4f}"
        sites.setdefault(site, (float(lat), float(lon)))

    site_names = sorted(sites)
    points = [(sites[site][1], sites[site][0]) for site in site_names]
    with rasterio.open(VRT) as src:
        embeddings = np.stack(list(src.sample(points))).astype(np.float32)

    output = pd.DataFrame(embeddings, columns=BANDS)
    output.insert(0, "Year", 2020)
    output.insert(0, "ColIdx", 0)
    output.insert(0, "RowIdx", 0)
    output.insert(0, "Site", site_names)
    output.to_csv(OUTPUT, index=False)
    print(f"Saved {len(output)} chamber sites to {OUTPUT}")


if __name__ == "__main__":
    main()
