#!/usr/bin/env python3
"""Compare ABCFLUX and other chamber locations retained in train + test.

Run from any directory with the consumption environment::

    python -B plot_abcflux_chamber_sites.py

Use the saved chamber/all train/test X/Y arrays produced by chamber.ipynb as the
authoritative selection, retaining only months with finite Y. This includes its
monthly weighted-flux bounds [-10, 10], removed site-years and missing-driver
exclusions without rerunning preprocessing. Match exact latitude/longitude,
year and month to the combined CSV for dataset_no (10 = ABCFLUX). Multiple
sources contributing to one retained monthly label keep both source identities.

Write two maps (PNG + vector PDF): before 2018, and 2018 onward (including 2018).
The unsuffixed output is the pre-2018 map. Each exact coordinate pair is plotted
once per source, without rounding or jitter. ABCFLUX is emphasized; regional and
local insets reveal nearby sampling plots. The local inset uses the most occupied
1-degree cell only to choose its zoom; global points and counts are unaggregated.
Only the combined CSV is needed for source identification; ABCFluxv2.ter.aq.csv
is not used. All inputs remain read-only.
"""

import argparse
from pathlib import Path
import sys

import matplotlib
matplotlib.use("Agg")
import cartopy.crs as ccrs
from cartopy.io import shapereader
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Rectangle
from matplotlib.ticker import MaxNLocator
import numpy as np
import pandas as pd


HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
sys.path.insert(0, str(HERE.parent / "plot_code"))
from plot_chamber_site_distribution import cached_coastline, configure_font

COMBINED = ROOT / "Dataset/combined_chamber_data_Sep_12_2025_Youmi_Oh.csv"
DATA_DIR = ROOT / "data_processed/chamber/all"
COORDINATES = ["latitude", "longitude"]
MONTH_KEYS = COORDINATES + ["year", "month"]
ABC_COLOR, OTHER_COLOR = "#0072B2", "#D55E00"


def load_training_months(data_dir):
    tables = []
    for split in ("train", "test"):
        x = np.load(data_dir / f"{split}_data_x.npy", allow_pickle=False)
        y = np.load(data_dir / f"{split}_data_y.npy", allow_pickle=False)
        if x.ndim != 3 or x.shape[1:] != (12, 20) or y.shape != x.shape[:2]:
            raise ValueError(f"Unexpected {split} shapes: X={x.shape}, Y={y.shape}")
        first = x[:, 0, 0].astype(np.int64)
        # chamber.ipynb: January 1950 = 1; each X sequence spans Jan--Dec.
        if (not np.array_equal(x[:, :, 0], first[:, None] + np.arange(12))
                or np.any((first - 1) % 12)):
            raise ValueError(f"Unexpected time encoding in {split} X")
        if not np.isfinite(x).all() or not np.isfinite(y).any(axis=1).all():
            raise ValueError(f"Invalid inputs or empty observation sequences in {split}")
        sequence, month = np.where(np.isfinite(y))
        tables.append(pd.DataFrame({
            "latitude": x[sequence, 0, 1], "longitude": x[sequence, 0, 2],
            "year": 1950 + (first[sequence] - 1) // 12,
            "month": month + 1, "flux": y[sequence, month], "split": split,
        }))
    return pd.concat(tables, ignore_index=True)


def load_observations(combined_path, data_dir):
    retained = load_training_months(data_dir)
    combined = pd.read_csv(combined_path, usecols=[
        "dataset_no", "wetland", "lat", "lon",
        "FCH4_sample_year", "FCH4_sample_month",
    ]).rename(columns={
        "lat": "latitude", "lon": "longitude",
        "FCH4_sample_year": "year", "FCH4_sample_month": "month",
    })
    sources = combined.loc[combined.wetland.eq("no"), MONTH_KEYS + ["dataset_no"]].drop_duplicates()
    # Match MONTHS, not just site-years: an excluded month's source must not
    # appear merely because another month survives at that site in that year.
    observations = retained.merge(sources, on=MONTH_KEYS, how="left", validate="one_to_many")
    if observations.dataset_no.isna().any():
        raise ValueError("Some retained train/test months have no source in the combined CSV")
    return observations, retained


def year_span(observations):
    if observations.empty:
        return "no observations"
    first, last = int(observations.year.min()), int(observations.year.max())
    return str(first) if first == last else f"{first}–{last}"


def unique_sites(observations):
    return observations[COORDINATES].drop_duplicates().sort_values(COORDINATES)


def densest_abc_cell(sites):
    cells = np.floor(sites[COORDINATES])
    latitude, longitude = cells.value_counts().idxmax()
    return sites.loc[cells.latitude.eq(latitude) & cells.longitude.eq(longitude)]


def draw_sites(axis, abc, other, shared):
    crs = ccrs.PlateCarree()
    # Draw the smaller secondary-source dots first so ABCFLUX stays visible.
    axis.scatter(other.longitude, other.latitude, s=34, color=OTHER_COLOR, alpha=0.7,
                 edgecolors="white", linewidths=0.35, transform=crs, zorder=3)
    axis.scatter(abc.longitude, abc.latitude, s=100, color=ABC_COLOR,
                 edgecolors="white", linewidths=0.6, transform=crs, zorder=4)
    # A distinct shape separates exact shared coordinates from nearby sites
    # whose circular markers happen to overlap at the map's display scale.
    axis.scatter(shared.longitude, shared.latitude, s=230, marker="*", color=ABC_COLOR,
                 edgecolors=OTHER_COLOR, linewidths=1.5, transform=crs, zorder=5)


def draw_figure(abc_rows, other_rows, start_year, end_year):
    abc, other = unique_sites(abc_rows), unique_sites(other_rows)
    shared = abc.merge(other, on=COORDINATES)
    configure_font()
    coastline = cached_coastline()
    reader = shapereader.Reader(coastline)
    coast = list(reader.geometries())
    reader.close()

    fig = plt.figure(figsize=(18, 10.5), facecolor="white")
    crs = ccrs.PlateCarree()
    ax = fig.add_axes([0.045, 0.12, 0.93, 0.78], projection=crs)
    ax.set_global()
    inset = ax.inset_axes([0.018, 0.075, 0.26, 0.27], projection=crs)
    inset.set_extent([-5, 40, 50, 72], crs=crs)
    for axis in (ax, inset):
        axis.set_facecolor("#FAFAF8")
        axis.add_geometries(coast, crs=crs, facecolor="none",
                            edgecolor="0.55", linewidth=0.6, zorder=1)
        grid = axis.gridlines(draw_labels=True, color="0.86", linewidth=0.45,
                              xlocs=range(-180, 181, 60) if axis is ax else range(0, 41, 10),
                              ylocs=range(-60, 91, 30) if axis is ax else range(50, 73, 10))
        grid.top_labels = grid.right_labels = False
        grid.xlabel_style = grid.ylabel_style = {"size": 11 if axis is ax else 9}
        draw_sites(axis, abc, other, shared)
    ax.add_patch(Rectangle((-5, 50), 45, 22, facecolor="none", edgecolor="0.35",
                           linewidth=0.9, linestyle="--", transform=crs, zorder=2))
    inset.set_title("Northern Europe (zoom)", fontsize=12, pad=5)

    if len(abc) > 1:
        dense = densest_abc_cell(abc)
        local = ax.inset_axes([0.585, 0.115, 0.235, 0.265])
        local.set_facecolor("#FAFAF8")
        local.scatter(dense.longitude, dense.latitude, s=18, color=ABC_COLOR,
                      edgecolors="white", linewidths=0.2, zorder=3)
        local.margins(0.12)
        local.grid(color="0.86", linewidth=0.45)
        local.xaxis.set_major_locator(MaxNLocator(nbins=3))
        local.yaxis.set_major_locator(MaxNLocator(nbins=3))
        local.ticklabel_format(useOffset=False, style="plain")
        local.tick_params(labelsize=9)
        local.set_xlabel("Longitude (°)", fontsize=10, labelpad=2)
        local.set_ylabel("Latitude (°)", fontsize=10, labelpad=2)
        lon, lat = dense.longitude.mean(), dense.latitude.mean()
        local.set_title(f"ABCFLUX local detail (n = {len(dense)})\n"
                        f"Near {lat:.2f}° latitude, {lon:.2f}° longitude", fontsize=11, pad=5)
        ax.annotate(f"Local detail: {len(dense)} coordinates", (lon, lat),
                    xycoords=crs._as_mpl_transform(ax), xytext=(lon + 12, min(lat + 12, 83)),
                    textcoords=crs._as_mpl_transform(ax), fontsize=11, color=ABC_COLOR,
                    arrowprops={"arrowstyle": "-", "color": ABC_COLOR, "linewidth": 0.9},
                    bbox={"facecolor": "white", "edgecolor": "none", "alpha": 0.85, "pad": 2},
                    zorder=6)

    blue = Line2D([], [], marker="o", linestyle="none", markersize=10,
                  markerfacecolor=ABC_COLOR, markeredgecolor="white")
    orange = Line2D([], [], marker="o", linestyle="none", markersize=6, alpha=0.7,
                    markerfacecolor=OTHER_COLOR, markeredgecolor="white")
    star = Line2D([], [], marker="*", linestyle="none", markersize=15,
                  markerfacecolor=ABC_COLOR, markeredgecolor=OTHER_COLOR, markeredgewidth=1.2)
    handles, labels = [blue], [f"ABCFLUX: {year_span(abc_rows)} (n = {len(abc)})"]
    if len(other):
        handles.append(orange)
        labels.append(f"Other sources: {year_span(other_rows)} (n = {len(other)})")
    if len(shared):
        handles.append(star)
        labels.append(f"Exact shared coordinates (n = {len(shared)})")
    fig.suptitle(f"Processed chamber sites: train + test ({start_year}–{end_year})",
                 fontsize=20, y=0.98)
    fig.legend(
        handles, labels,
        loc="upper center",
        bbox_to_anchor=(0.51, 0.945), ncol=len(handles), fontsize=13,
        frameon=True, fancybox=False, edgecolor="0.8", columnspacing=2.2,
    )
    note = ("Processed train + test observations. n = unique coordinate pairs, including nearby chamber plots; "
            "overlapping symbols represent multiple locations.")
    if other_rows.empty:
        note += "\nAll retained locations in this window are from ABCFLUX."
    elif other_rows.year.max() < end_year:
        note += f"\nOther sources contain no retained observations after {int(other_rows.year.max())}."
    fig.text(0.51, 0.055, note, ha="center", va="center", fontsize=12, linespacing=1.5)
    return fig, abc, other, shared


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--combined-csv", type=Path, default=COMBINED)
    parser.add_argument("--data-dir", type=Path, default=DATA_DIR)
    parser.add_argument("--start-year", type=int, help="Default: first retained train/test year")
    parser.add_argument("--end-year", type=int, help="Default: last retained train/test year")
    parser.add_argument("--output-dir", type=Path, default=HERE)
    args = parser.parse_args()
    observations, retained = load_observations(args.combined_csv, args.data_dir)
    start_year = int(retained.year.min()) if args.start_year is None else args.start_year
    end_year = int(retained.year.max()) if args.end_year is None else args.end_year
    site_years = retained[COORDINATES + ["year"]].drop_duplicates()
    print(f"Saved train + test: {len(site_years)} site-years, "
          f"{len(unique_sites(retained))} locations, {len(retained)} observed months")
    args.output_dir.mkdir(parents=True, exist_ok=True)
    periods = [(start_year, min(2017, end_year), ""),
               (max(start_year, 2018), end_year, "_since_2018")]
    for first_year, last_year, suffix in periods:
        selected = observations.loc[observations.year.between(first_year, last_year)]
        if selected.empty:
            print(f"No retained observations for {first_year}–{last_year}; skipping map")
            continue
        abc_rows = selected.loc[selected.dataset_no.eq(10)]
        other_rows = selected.loc[selected.dataset_no.ne(10)]
        fig, abc, other, shared = draw_figure(abc_rows, other_rows, first_year, last_year)
        print(f"{first_year}–{last_year}: ABCFLUX={len(abc)}, other={len(other)}, "
              f"exact shared={len(shared)}, union={len(unique_sites(selected))}")
        for extension in ("png", "pdf"):
            output = args.output_dir / f"abcflux_chamber_site_comparison{suffix}.{extension}"
            fig.savefig(output, dpi=300, bbox_inches="tight", pad_inches=0.12)
            print(f"Saved {output}")
        plt.close(fig)


if __name__ == "__main__":
    main()
