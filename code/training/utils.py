from collections import defaultdict
from matplotlib.colors import Normalize
import matplotlib.pyplot as plt
import numpy as np
import torch

from dataset import ChamberAllDataset


def _parse_site_key(site_key: str) -> tuple[float, float]:
    lat_str, lon_str = site_key.split("_")
    return float(lat_str), float(lon_str)


def build_site_mean_values(dataset: ChamberAllDataset) -> dict[str, float]:
    """Aggregate all yearly samples into one mean value per site."""
    site_values = defaultdict(list)

    for (site_key, _year), y_tensor in zip(dataset.samples, dataset.y_data):
        sample_mean = torch.nanmean(y_tensor).item()
        if not np.isfinite(sample_mean):
            continue
        site_values[site_key].append(sample_mean)

    return {
        site_key: float(np.mean(values))
        for site_key, values in site_values.items()
        if len(values) > 0
    }


def plot_site_means(site_mean_values: dict[str, float], save_path: str = "site_mean_world_map.png") -> None:
    if not site_mean_values:
        raise ValueError("No valid site means were found to plot.")

    lats, lons, values = [], [], []
    for site_key, value in site_mean_values.items():
        lat, lon = _parse_site_key(site_key)
        lats.append(lat)
        lons.append(lon)
        values.append(value)
        # print(f"Site: {site_key}, Lat: {lat}, Lon: {lon}, Mean Value: {value}")

    values_arr = np.asarray(values, dtype=float)
    vmin = float(np.nanmin(values_arr))
    vmax = float(np.nanmax(values_arr))
    print(f"Value range for color mapping: min={vmin}, max={vmax}")
    if np.isclose(vmin, vmax):
        vmin -= 1e-6
        vmax += 1e-6
    norm = Normalize(vmin=vmin, vmax=vmax)
    alpha_arr = 0.2 + 0.8 * (1 - norm(values_arr))
    fig = plt.figure(figsize=(14, 8))
    scatter = None

    try:
        import cartopy.crs as ccrs
        import cartopy.feature as cfeature

        ax = fig.add_subplot(1, 1, 1, projection=ccrs.PlateCarree())
        ax.add_feature(cfeature.COASTLINE, linewidth=0.8, edgecolor="dimgray")
        ax.add_feature(cfeature.BORDERS, linewidth=0.5, linestyle=":", edgecolor="gray")
        ax.add_feature(cfeature.LAND, facecolor="whitesmoke")
        ax.add_feature(cfeature.OCEAN, facecolor="aliceblue")
        ax.set_global()

        scatter = ax.scatter(
            lons,
            lats,
            c=values_arr,
            cmap="viridis",
            s=10,
            alpha=None,
            edgecolors="black",
            linewidth=0.4,
            vmin=vmin,
            vmax=vmax,
            transform=ccrs.PlateCarree(),
            zorder=5,
        )
        scatter.set_alpha(None)
        scatter.set_facecolor(
            plt.cm.viridis(norm(values_arr))  # shape (N, 4) 的 RGBA
        )

        # 把 alpha 写进 RGBA 的第4通道
        colors = plt.cm.viridis(norm(values_arr))  # (N, 4)
        colors[:, 3] = alpha_arr                   # 替换 alpha 通道
        scatter.set_facecolor(colors)

    except ImportError:
        print("Cartopy is not installed. Plotting without map features.")
        exit(1)

    cbar = plt.colorbar(scatter, ax=ax, orientation="horizontal", pad=0.05, shrink=0.72)
    cbar.set_label("Mean target value per site", fontsize=12)

    ax.set_title("World map of site-level mean values", fontsize=15, pad=14)
    plt.tight_layout()
    plt.savefig(save_path, dpi=300, bbox_inches="tight")
    plt.show()


if __name__ == "__main__":
    chamber_dataset = ChamberAllDataset(config=None, mode="train", task_type="all")
    site_mean_values = build_site_mean_values(chamber_dataset)
    plot_site_means(site_mean_values, save_path="chamber_site_mean_world_map.png")