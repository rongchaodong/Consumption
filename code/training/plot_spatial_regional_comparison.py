"""Map station-wise U-Net minus LSTM errors from spatial five-fold OOF predictions."""

import argparse
from pathlib import Path

import cartopy
import cartopy.crs as ccrs
from cartopy.io import shapereader
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import Normalize, SymLogNorm
import numpy as np
import pandas as pd
from shapely.geometry import Point


HERE = Path(__file__).resolve().parent
PREDICTIONS = HERE.parent / "model_save/residual_unet/spatial_new_data/oof_predictions.csv"
REGIONS = {
    "Europe": (-15, 45, 34, 72),
    "Japan": (123, 146, 24, 46),
    "China": (73, 135, 18, 54),
    "North America": (-170, -50, 15, 75),
}
TOLERANCE = 1e-6


def scores(data):
    """Physical-unit RMSE and R² = 1 - SSE/SST, pooling available monthly observations."""
    observed = data.observed.to_numpy(dtype=float)
    sst = np.sum((observed - observed.mean()) ** 2)
    result = {}
    for model in ("base", "unet"):
        sse = np.sum((data[model].to_numpy(dtype=float) - observed) ** 2)
        result[f"{model}_rmse"] = np.sqrt(sse / len(data))
        result[f"{model}_r2"] = 1 - sse / sst if len(data) >= 2 and sst > 0 else np.nan
    result["delta_rmse"] = result["unet_rmse"] - result["base_rmse"]
    result["delta_r2"] = result["unet_r2"] - result["base_r2"]
    return result


def station_metrics(data):
    records = []
    for site, group in data.groupby("site", sort=True):
        records.append({
            "site": site, "latitude": group.latitude.mean(), "longitude": group.longitude.mean(),
            "fold": int(group.fold.iloc[0]), "n": len(group), "n_years": group.year.nunique(),
            "first_year": int(group.year.min()), "last_year": int(group.year.max()),
            **scores(group),
        })
    return pd.DataFrame(records)


def country_shapes():
    original = cartopy.config["data_dir"]
    cartopy.config["data_dir"] = HERE / "extrapolation_maps/spatial_regional_comparison/cartopy_cache"
    try:
        path = shapereader.natural_earth("50m", "cultural", "admin_0_countries")
    finally:
        cartopy.config["data_dir"] = original
    return {record.attributes["ADMIN"]: record.geometry
            for record in shapereader.Reader(path).records()}


def select_region(stations, extent, geometry=None):
    west, east, south, north = extent
    selected = stations[stations.longitude.between(west, east) & stations.latitude.between(south, north)]
    if geometry is not None:
        # Allow half a 0.05° pixel for coastline/generalization uncertainty.
        land = geometry.buffer(0.025)
        selected = selected[[land.covers(Point(lon, lat))
                             for lon, lat in zip(selected.longitude, selected.latitude)]]
    return selected


def change_counts(values, lower_is_better):
    finite = np.isfinite(values)
    gain = -values[finite] if lower_is_better else values[finite]
    return {
        "improved": int((gain > TOLERANCE).sum()),
        "worse": int((gain < -TOLERANCE).sum()),
        "unchanged": int((np.abs(gain) <= TOLERANCE).sum()),
        "undefined": int((~finite).sum()),
    }


def plot_region(name, extent, stations, pooled, limits, output, shapes):
    projection = ccrs.PlateCarree()
    fig, axes = plt.subplots(1, 2, figsize=(13, 6), subplot_kw={"projection": projection})
    for axis, metric, cmap, label, direction in zip(
        axes, ("rmse", "r2"), ("RdBu_r", "RdBu"), ("RMSE", "R²"), ("lower", "higher"),
    ):
        axis.set_extent(extent, crs=projection)
        axis.set_facecolor("#eaf1f5")
        axis.add_geometries(shapes.values(), crs=projection, facecolor="#f5f3ee",
                            edgecolor="0.5", linewidth=0.4)
        grid = axis.gridlines(draw_labels=True, linewidth=0.3, alpha=0.5)
        grid.top_labels = grid.right_labels = False
        grid.xlabel_style = grid.ylabel_style = {"size": 8}
        values = stations[f"delta_{metric}"]
        valid = np.isfinite(values)
        counts = change_counts(values, lower_is_better=metric == "rmse")
        norm = (Normalize(-limits[metric], limits[metric]) if metric == "rmse"
                else SymLogNorm(linthresh=0.1, vmin=-limits[metric], vmax=limits[metric], base=10))
        image = axis.scatter(
            stations.loc[valid, "longitude"], stations.loc[valid, "latitude"], c=values[valid],
            s=24, cmap=cmap, norm=norm,
            edgecolors="0.25", linewidths=0.25, transform=projection, zorder=4,
        )
        title = (f"Δ{label} = U-Net − LSTM ({direction} is better)\n"
                 f"Improved: {counts['improved']}   Worse: {counts['worse']}   "
                 f"Unchanged: {counts['unchanged']}")
        if counts["undefined"]:
            title += f"\n{counts['undefined']} stations with undefined R² omitted"
        axis.set_title(title, fontsize=10)
        bar = fig.colorbar(image, ax=axis, orientation="horizontal", pad=0.08, shrink=0.9, extend="both")
        bar.set_label("ΔRMSE (mg m⁻² day⁻¹)" if metric == "rmse" else "ΔR²")
        if metric == "r2":
            ticks = [x for x in (-10, -1, -0.1, 0, 0.1, 1, 10) if abs(x) <= limits[metric]]
            bar.set_ticks(ticks, labels=[str(x) for x in ticks])
    fig.suptitle(f"{name} region — spatial five-fold held-out stations\n"
                 f"{len(stations)} stations, {pooled['n_observations']} chamber-month observations", fontsize=14)
    fig.text(0.5, 0.12,
             f"Regional pooled test scores: LSTM RMSE={pooled['base_rmse']:.4f}, R²={pooled['base_r2']:.4f}"
             f"   |   U-Net RMSE={pooled['unet_rmse']:.4f}, R²={pooled['unet_r2']:.4f}",
             ha="center", fontsize=10)
    fig.text(0.5, 0.02,
             "Blue = improvement; red = deterioration. Locations are not jittered; clustered stations may overlap.\n"
             "Japan/China: Natural Earth land masks; Europe/N. America: geographic windows.\n"
             "Shared limits: 95th percentile of |Δ|, extremes saturated; ΔR² uses symlog colors (linear within ±0.1).\n"
             "Undefined R² stations are omitted from the R² panel only; small-sample R² can be unstable.",
             ha="center", fontsize=8)
    fig.subplots_adjust(top=0.78, bottom=0.24, wspace=0.2)
    slug = name.lower().replace(" ", "_")
    fig.savefig(output / f"{slug}_spatial_station_deltas.png", dpi=220, bbox_inches="tight")
    fig.savefig(output / f"{slug}_spatial_station_deltas.pdf", bbox_inches="tight")
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--predictions", type=Path, default=PREDICTIONS)
    parser.add_argument("--output-dir", type=Path, default=HERE / "extrapolation_maps/spatial_regional_comparison")
    args = parser.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    data = pd.read_csv(args.predictions, float_precision="round_trip")
    data["site"] = [f"{lat:.4f}_{lon:.4f}" for lat, lon in zip(data.latitude, data.longitude)]
    assert not data.duplicated(["year", "site_year_index", "month"]).any()
    assert data.groupby("site").fold.nunique().max() == 1
    for fold, group in data.groupby("fold"):
        split = pd.read_csv(args.predictions.parent / f"fold_{fold}/sites.csv")
        assert set(group.site) <= set(split.loc[split.split == "test", "site"])
        assert not set(group.site) & set(split.loc[split.split == "train", "site"])
    used = data.used & np.isfinite(data[["observed", "base", "unet"]]).all(axis=1)
    print(f"Verified OOF predictions; using {used.sum()}/{len(data)} observations", flush=True)
    data = data[used]
    stations = station_metrics(data)
    stations.to_csv(args.output_dir / "station_metrics.csv", index=False)
    shapes = country_shapes()
    regions = {name: select_region(stations, extent, shapes.get(name))
               for name, extent in REGIONS.items()}
    displayed = pd.concat(regions.values()).drop_duplicates("site")
    limits = {metric: max(float(displayed[f"delta_{metric}"].abs().quantile(0.95)), 1e-6)
              for metric in ("rmse", "r2")}
    summaries = []
    for name, extent in REGIONS.items():
        selected = regions[name]
        observations = data[data.site.isin(selected.site)]
        summary = {"region": name, "west": extent[0], "east": extent[1],
                   "south": extent[2], "north": extent[3], "n_stations": len(selected),
                   "n_observations": len(observations), **scores(observations)}
        for metric in ("rmse", "r2"):
            counts = change_counts(selected[f"delta_{metric}"], lower_is_better=metric == "rmse")
            summary.update({f"{metric}_{key}": value for key, value in counts.items()})
            summary[f"median_station_delta_{metric}"] = selected[f"delta_{metric}"].median()
            summary[f"color_limit_{metric}"] = limits[metric]
        summaries.append(summary)
        selected.to_csv(args.output_dir / f"{name.lower().replace(' ', '_')}_station_metrics.csv", index=False)
        plot_region(name, extent, selected, summary, limits, args.output_dir, shapes)
        print(f"Plotted {name}: {len(selected)} stations", flush=True)
    result = pd.DataFrame(summaries)
    result.to_csv(args.output_dir / "regional_summary.csv", index=False)
    print(result.to_string(index=False), flush=True)
    print(f"Saved figures and metrics in {args.output_dir}", flush=True)


if __name__ == "__main__":
    main()
