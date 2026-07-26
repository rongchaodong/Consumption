import argparse
import csv
import os
import sys
from pathlib import Path

os.environ.setdefault("MPLCONFIGDIR", os.path.join(os.environ.get("TMPDIR", "/tmp"), "matplotlib"))

import matplotlib
matplotlib.use("Agg")
from matplotlib import font_manager
import matplotlib.pyplot as plt
import numpy as np
import torch
from tqdm import tqdm

import cartopy.crs as ccrs
import cartopy.feature as cfeature
from scipy.ndimage import gaussian_filter


SCRIPT_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = SCRIPT_DIR.parent
REPO_ROOT = PROJECT_ROOT.parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from dataset import MethaneTNPDataGenerator  # noqa: E402
from PseudoTokenTNP import PseudoTokenTNP  # noqa: E402

TIMES_NEW_ROMAN_FILES = (
    Path.home() / ".local" / "share" / "fonts" / "times.ttf",
    Path.home() / ".local" / "share" / "fonts" / "timesbd.ttf",
    Path.home() / ".local" / "share" / "fonts" / "timesi.ttf",
    Path.home() / ".local" / "share" / "fonts" / "timesbi.ttf",
)


def register_times_new_roman():
    family_name = "Times New Roman"
    for font_path in TIMES_NEW_ROMAN_FILES:
        if font_path.exists():
            font_manager.fontManager.addfont(str(font_path))
            family_name = font_manager.FontProperties(fname=str(font_path)).get_name()
    return family_name


TIMES_NEW_ROMAN = register_times_new_roman()
plt.rcParams.update({
    "font.family": "serif",
    "font.weight": "bold",
    "axes.labelweight": "bold",
    "axes.titleweight": "bold",
    "font.serif": [TIMES_NEW_ROMAN],
    "mathtext.fontset": "stix",
    "axes.unicode_minus": False,
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
})


DEFAULT_CHECKPOINT = PROJECT_ROOT / "checkpoints" / "TNP_all_base_grid32x64_topk50_q10_target_rep1_6685253_1_.desched1" / "TNP_model_all_with_vars_temporal.pt"
DEFAULT_OUTPUT_DIR = PROJECT_ROOT / "figures" / "extrapolation"
DEFAULT_CHAMBER_DIR = REPO_ROOT / "data_processed" / "chamber" / "all"
DEFAULT_TEM_DIR = REPO_ROOT / "data_processed" / "TEM" / "full"
DEFAULT_SPATIAL_DIR = REPO_ROOT / "data_processed" / "spatial_0.5deg"


DRIVER_NAMES = [
    "clelev",
    "Clay",
    "Sand",
    "Silt",
    "cltveg",
    "Ph",
    "Bd",
    "vegetation_type_11",
    "climatetype",
    "SOC",
    "ch4_concentration",
    "ko2_concentration",
    "precipitation",
    "solar_radiation",
    "temperature",
    "vapor_pressure",
    "soil_moisture",
]

STATIC_DRIVER_NAMES = frozenset(DRIVER_NAMES[:10])
DYNAMIC_DRIVER_NAMES = tuple(name for name in DRIVER_NAMES if name not in STATIC_DRIVER_NAMES)
VEGETATION_TYPE_DRIVER = "vegetation_type_11"
NUM_VEGETATION_TYPES = 12


def parse_grid_size(grid_size: str):
    normalized = grid_size.strip().lower()
    if normalized == "full":
        return None
    if "x" in normalized:
        parts = normalized.split("x")
    elif "," in normalized:
        parts = normalized.split(",")
    else:
        raise ValueError(f"Invalid grid size '{grid_size}'. Use HxW, H,W, or full.")
    if len(parts) != 2:
        raise ValueError(f"Invalid grid size '{grid_size}'. Use HxW, H,W, or full.")
    h, w = (int(part) for part in parts)
    if h <= 0 or w <= 0:
        raise ValueError(f"Grid size must be positive, got '{grid_size}'.")
    return (h, w)


def time_feature_value(year, month):
    return (year - 1950) * 12 + month + 1


def font_sizes(base_size):
    return {
        "title": base_size + 1,
        "label": base_size,
        "tick": max(base_size - 1, 1),
        "legend": max(base_size - 1, 1),
        "annotation": max(base_size - 3, 1),
    }


def build_model(args, device):
    d_x = 17 if args.driver_only else (20 if args.with_env else 3)
    if d_x < 17:
        raise ValueError("Spatial extrapolation with the current inputs requires --with_env.")

    model = PseudoTokenTNP(
        d_x=d_x,
        d_y=1,
        d_model=args.d_model,
        use_temporal=args.use_temporal,
        driver_aware_search=args.driver,
        top_k=args.topk,
        top_k_neighbor=args.neighbor_k,
        q10_constraint=args.q10,
        target_q10_contraint=args.q10_target,
        enable_ode=args.temporal_update == "ode",
        grid_shape=parse_grid_size(args.grid_size),
        use_spatiotemporal_embedding=not args.driver_only,
    ).to(device)

    checkpoint_path = Path(args.checkpoint).expanduser().resolve()
    if not checkpoint_path.exists():
        raise FileNotFoundError(
            f"Checkpoint not found: {checkpoint_path}\n"
            "Train the all-data model first, for example:\n"
            "python training.py --model TNP --task all --with_env --use_temporal"
        )
    state_dict = torch.load(checkpoint_path, map_location=device, weights_only=True)
    model.load_state_dict(state_dict)
    model.eval()
    return model, d_x, checkpoint_path


def selected_tem_input_vars(args, d_x):
    if args.driver_only:
        return slice(3, 20)
    return slice(0, d_x)


def build_all_data_generator(args, d_x):
    return MethaneTNPDataGenerator(
        samples_per_epoch=1,
        batch_size=1,
        chamber_dir=str(Path(args.chamber_dir).expanduser()),
        tem_dir=str(Path(args.tem_dir).expanduser()),
        tem_input_vars=selected_tem_input_vars(args, d_x),
        temporal_task="all",
        year_range=(args.start_year, args.end_year + 1),
    )


def make_context_cache(gen, use_temporal, device):
    valid_mask = (~np.isnan(gen.chamber_x).any(axis=2)) & (~np.isnan(gen.chamber_y))
    chamber_x_for_time = getattr(gen, "chamber_x_raw", gen.chamber_x)
    cache = {}

    def get_context(year, month):
        key = (year, month) if use_temporal else ("all_years", month)
        if key in cache:
            return cache[key]

        if use_temporal:
            mask = valid_mask[:, month] & np.isclose(chamber_x_for_time[:, month, 0], time_feature_value(year, month))
        else:
            mask = valid_mask[:, month]

        if np.any(mask):
            mask_t = torch.as_tensor(mask, dtype=torch.bool)
            xc_off = gen.chamber_x_normed[mask_t, month, :].unsqueeze(0).to(device)
            yc_off = gen.chamber_y_normed[mask_t, month].unsqueeze(-1).unsqueeze(0).to(device)
        else:
            d_x = gen.chamber_x_normed.shape[-1]
            xc_off = torch.zeros(1, 0, d_x, dtype=torch.float32, device=device)
            yc_off = torch.zeros(1, 0, 1, dtype=torch.float32, device=device)

        cache[key] = (xc_off, yc_off)
        return cache[key]

    return get_context


def make_tem_cache(gen, device):
    cache = {}

    def get_tem(year, month):
        key = (year, month)
        if key in cache:
            return cache[key]
        year_idx = year - gen.year_start
        xc_grid = gen.tem_x_normed[year_idx, :, :, month, :].unsqueeze(0).to(device)
        yc_grid = gen.tem_y_normed[year_idx, :, :, month].unsqueeze(-1).unsqueeze(0).to(device)
        cache[key] = (xc_grid, yc_grid)
        return cache[key]

    return get_tem


def normalize_targets(raw_x, gen):
    clean_x = np.nan_to_num(raw_x, nan=0.0, posinf=0.0, neginf=0.0)
    normed = (clean_x - gen.chamber_x_mean) / gen.chamber_x_std
    return torch.as_tensor(normed, dtype=torch.float32)


def predict_month(model, gen, spatial_x, input_vars, year, month, get_context, get_tem, device, use_temporal, h=None, z_current=None):
    xc_grid, yc_grid = get_tem(year, month)
    xc_off, yc_off = get_context(year, month)
    xt = normalize_targets(spatial_x[:, month, input_vars], gen).unsqueeze(0).to(device)

    with torch.inference_mode():
        if use_temporal:
            dist, _, _, h, z_current, _ = model.forward_single_month(
                xc_grid=xc_grid,
                yc_grid=yc_grid,
                xc_off=xc_off,
                yc_off=yc_off,
                xt=xt,
                h_prev=h,
                z_prev=z_current,
            )
        else:
            dist, _, _ = model(xc_grid, yc_grid, xc_off, yc_off, xt)

    pred_norm = dist.loc.squeeze(0).squeeze(-1).detach().cpu().numpy()
    pred = pred_norm * gen.chamber_y_std + gen.chamber_y_mean
    return pred.astype(np.float32), h, z_current


def cell_area_m2(lat):
    radius_m = 6371000.0
    d_lat = np.deg2rad(0.5)
    d_lon = np.deg2rad(0.5)
    lat_rad = np.deg2rad(lat)
    return (radius_m ** 2) * d_lon * (
        np.sin(lat_rad + d_lat / 2.0) - np.sin(lat_rad - d_lat / 2.0)
    )


def annual_budget_from_flux(mean_flux, lat):
    annual_grid_tg = mean_flux * cell_area_m2(lat) * 365.0 * 1e-15
    return {
        "uptake_Tg_CH4_yr": float(np.nansum(annual_grid_tg[annual_grid_tg < 0])),
        "emission_Tg_CH4_yr": float(np.nansum(annual_grid_tg[annual_grid_tg > 0])),
        "annual_grid_Tg_CH4_yr": annual_grid_tg,
    }


def tem_annual_budget(gen, year):
    year_idx = year - gen.year_start
    if year_idx < 0 or year_idx >= gen.n_years:
        raise ValueError(f"TEM year {year} is outside {gen.year_start}-{gen.year_end - 1}.")

    lat_grid = np.broadcast_to(np.asarray(gen.unique_lats)[:, None], gen.grid_mask.shape)
    tem_monthly_flux = np.asarray(gen.tem_y[year_idx])[gen.grid_mask]
    tem_lat = lat_grid[gen.grid_mask]
    tem_mean_flux = np.nanmean(tem_monthly_flux, axis=1)
    budget = annual_budget_from_flux(tem_mean_flux, tem_lat)
    budget["mean_flux_mg_m2_day"] = float(np.nanmean(tem_mean_flux))
    return budget


def vegetation_type_budget(spatial_x, annual_grid_tg):
    vegetation_feature_idx = 3 + DRIVER_NAMES.index(VEGETATION_TYPE_DRIVER)
    vegetation_values = spatial_x[:, 0, vegetation_feature_idx].astype(float)
    annual_grid_tg = np.asarray(annual_grid_tg, dtype=float).reshape(-1)

    if vegetation_values.shape[0] != annual_grid_tg.shape[0]:
        raise ValueError(
            "Vegetation type and CH4 budget arrays must have the same number of grid points: "
            f"{vegetation_values.shape[0]} vs {annual_grid_tg.shape[0]}"
        )

    finite_mask = np.isfinite(vegetation_values) & np.isfinite(annual_grid_tg)
    vegetation_codes = np.full(vegetation_values.shape, np.nan, dtype=float)
    vegetation_codes[finite_mask] = np.rint(vegetation_values[finite_mask])

    observed_codes = vegetation_codes[finite_mask].astype(int)
    if observed_codes.size == 0:
        return []

    if observed_codes.min() >= 1 and observed_codes.max() <= NUM_VEGETATION_TYPES:
        vegetation_types = np.arange(1, NUM_VEGETATION_TYPES + 1)
    else:
        vegetation_types = np.arange(NUM_VEGETATION_TYPES)

    rows = []
    for vegetation_type in vegetation_types:
        type_mask = finite_mask & (vegetation_codes == vegetation_type)
        type_values = annual_grid_tg[type_mask]
        rows.append({
            "vegetation_type": int(vegetation_type),
            "grid_count": int(type_mask.sum()),
            "uptake_Tg_CH4_yr": float(np.nansum(type_values[type_values < 0])),
            "emission_Tg_CH4_yr": float(np.nansum(type_values[type_values > 0])),
        })
    return rows


def plot_vegetation_type_budget_rows(rows, year, output_dir, font_size):
    sizes = font_sizes(font_size)
    output_dir.mkdir(parents=True, exist_ok=True)
    vegetation_types = [str(row["vegetation_type"]) for row in rows]
    uptake_totals = np.array([row["uptake_Tg_CH4_yr"] for row in rows], dtype=float)
    emission_totals = np.array([row["emission_Tg_CH4_yr"] for row in rows], dtype=float)
    grid_counts = np.array([row["grid_count"] for row in rows], dtype=int)
    uptake_magnitudes = np.abs(uptake_totals)
    uptake_dominant = uptake_magnitudes >= emission_totals
    plot_totals = np.where(uptake_dominant, uptake_magnitudes, emission_totals)
    colors = np.where(uptake_dominant, "#4C78A8", "#F58518")

    fig, ax = plt.subplots(figsize=(8, 4))
    ax.bar(vegetation_types, plot_totals, color=colors)
    ax.set_xlabel("Vegetation type", fontsize=sizes["label"])
    ax.set_ylabel("Absolute Methane budget", fontsize=sizes["label"])
    # ax.set_title(f"Global CH4 Budget by Vegetation Type - {year}", fontsize=sizes["title"], pad=10)
    ax.tick_params(axis="both", labelsize=sizes["tick"])
    ax.grid(axis="y", linestyle=":", linewidth=0.7, alpha=0.7)

    for idx, count in enumerate(grid_counts):
        if count == 0:
            ax.text(idx, 0, "0 grids", ha="center", va="bottom", fontsize=sizes["annotation"], rotation=90)

    legend_handles = []
    legend_labels = []
    nonzero = plot_totals > 1e-12
    if np.any(uptake_dominant & nonzero):
        legend_handles.append(plt.Rectangle((0, 0), 1, 1, color="#4C78A8"))
        legend_labels.append("Uptake")
    if np.any(~uptake_dominant & nonzero):
        legend_handles.append(plt.Rectangle((0, 0), 1, 1, color="#F58518"))
        legend_labels.append("Emission")
    if legend_handles:
        ax.legend(legend_handles, legend_labels, frameon=False, fontsize=sizes["legend"])
    fig.tight_layout()

    pdf_path = output_dir / f"vegetation_type_ch4_budget_tnp_{year}.pdf"
    fig.savefig(pdf_path, dpi=300, bbox_inches="tight", pad_inches=0.02)
    plt.close(fig)
    return pdf_path


def plot_vegetation_type_ch4_bars(spatial_x, annual_grid_tg, year, output_dir, font_size):
    output_dir.mkdir(parents=True, exist_ok=True)
    rows = vegetation_type_budget(spatial_x, annual_grid_tg)
    if not rows:
        print(f"Skipping vegetation type CH4 bar chart for {year}: no finite vegetation values.")
        return None, None

    csv_path = output_dir / f"vegetation_type_ch4_budget_tnp_{year}.csv"
    with csv_path.open("w", newline="") as csvfile:
        fieldnames = [
            "vegetation_type",
            "grid_count",
            "uptake_Tg_CH4_yr",
            "emission_Tg_CH4_yr",
        ]
        writer = csv.DictWriter(csvfile, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)

    pdf_path = plot_vegetation_type_budget_rows(rows, year, output_dir, font_size)
    return pdf_path, csv_path


def build_regular_map(values, lat, lon, resolution=0.5):
    lat_centers = np.arange(np.nanmin(lat), np.nanmax(lat) + resolution / 2.0, resolution)
    lon_centers = np.arange(np.nanmin(lon), np.nanmax(lon) + resolution / 2.0, resolution)
    grid = np.full((lat_centers.size, lon_centers.size), np.nan, dtype=float)

    lat_idx = np.round((lat - lat_centers[0]) / resolution).astype(int)
    lon_idx = np.round((lon - lon_centers[0]) / resolution).astype(int)
    valid = (
        (lat_idx >= 0)
        & (lat_idx < lat_centers.size)
        & (lon_idx >= 0)
        & (lon_idx < lon_centers.size)
        & np.isfinite(values)
    )
    grid[lat_idx[valid], lon_idx[valid]] = values[valid]
    return grid, lat_centers, lon_centers


def smooth_regular_grid(grid, sigma):
    if sigma <= 0:
        return grid

    finite_mask = np.isfinite(grid)
    if not np.any(finite_mask):
        return grid

    values = np.where(finite_mask, grid, 0.0)
    weights = finite_mask.astype(float)
    smooth_values = gaussian_filter(values, sigma=sigma, mode="nearest")
    smooth_weights = gaussian_filter(weights, sigma=sigma, mode="nearest")

    smoothed = np.full_like(grid, np.nan, dtype=float)
    valid = smooth_weights > 1e-6
    smoothed[valid] = smooth_values[valid] / smooth_weights[valid]
    smoothed[~finite_mask] = np.nan
    return smoothed


def plot_flux_map(mean_flux, lat, lon, year, budget, output_path, smooth_sigma=0.0, font_size=11.0):
    sizes = font_sizes(font_size)
    grid, lat_centers, lon_centers = build_regular_map(mean_flux, lat, lon)
    grid = smooth_regular_grid(grid, smooth_sigma)

    finite = grid[np.isfinite(grid)]
    if finite.size == 0:
        print(f"Skipping map for {year}: no finite predictions.")
        return None

    vmin, vmax = np.nanpercentile(finite, [2, 98])
    if np.isclose(vmin, vmax):
        vmin, vmax = None, None

    fig = plt.figure(figsize=(12, 6))
    ax = plt.axes(projection=ccrs.Robinson())
    ax.coastlines(resolution="110m", linewidth=0.5)
    ax.add_feature(cfeature.BORDERS, linewidth=0.3, linestyle=":")

    mesh = ax.pcolormesh(
        lon_centers,
        lat_centers,
        grid,
        transform=ccrs.PlateCarree(),
        cmap="Blues_r",
        vmin=vmin,
        vmax=vmax,
        shading="nearest",
        edgecolors="none",
        linewidth=0.0,
        antialiased=False,
        rasterized=True,
        snap=True,
    )

    cbar = plt.colorbar(mesh, ax=ax, orientation="horizontal", pad=0.05, shrink=0.68, aspect=40)
    cbar.set_label("CH4 flux (mg m-2 day-1)", fontsize=sizes["label"])
    cbar.ax.tick_params(labelsize=sizes["tick"])
    ax.set_title(
        f"Global CH4 Flux Estimation - {year}\n"
        f"Uptake: {budget['uptake_Tg_CH4_yr']:.2f}; "
        f"Emission: {budget['emission_Tg_CH4_yr']:.2f} Tg CH4 yr-1",
        fontsize=sizes["title"],
        pad=10,
    )
    fig.savefig(output_path, dpi=300, bbox_inches="tight", pad_inches=0.02)
    plt.close(fig)
    return output_path


def parse_map_years(value, start_year, end_year):
    normalized = value.strip().lower()
    if normalized == "all":
        return set(range(start_year, end_year + 1))
    if normalized in ("none", ""):
        return set()
    years = set()
    for item in normalized.split(","):
        year = int(item.strip())
        if year < start_year or year > end_year:
            raise ValueError(f"Map year {year} is outside {start_year}-{end_year}.")
        years.add(year)
    return years


def write_budget_csv(rows, output_dir, start_year, end_year):
    path = output_dir / f"yearly_budget_{start_year}_{end_year}.csv"
    with path.open("w", newline="") as csvfile:
        fieldnames = [
            "year",
            "tnp_uptake_Tg_CH4_yr",
            "tnp_emission_Tg_CH4_yr",
            "tem_uptake_Tg_CH4_yr",
            "tem_emission_Tg_CH4_yr",
            "tnp_mean_flux_mg_m2_day",
            "tnp_min_flux_mg_m2_day",
            "tnp_max_flux_mg_m2_day",
            "tem_mean_flux_mg_m2_day",
        ]
        writer = csv.DictWriter(csvfile, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            writer.writerow(row)
    return path


def plot_budget_trend(rows, output_dir, start_year, end_year, font_size):
    sizes = font_sizes(font_size)
    years = np.array([row["year"] for row in rows])
    tnp_uptake = np.array([row["tnp_uptake_Tg_CH4_yr"] for row in rows])
    tem_uptake = np.array([row["tem_uptake_Tg_CH4_yr"] for row in rows])

    fig, ax = plt.subplots(figsize=(8, 4))
    ax.plot(years, tnp_uptake, marker="o", markersize=3.5, linewidth=2.1, color="#4C78A8", label="BRIDGE-CH4 estimation")
    ax.plot(years, tem_uptake, marker="s", markersize=3.2, linewidth=1.8, linestyle="--", color="#4C78A8", alpha=0.8, label="TEM estimation")
    ax.set_xlabel("Year", fontsize=sizes["label"])
    ax.set_ylabel("CH4 budget (Tg CH4 yr-1)", fontsize=sizes["label"])
    ax.set_title(f"Annual CH4 Uptake ({start_year}-{end_year})", fontsize=sizes["title"])
    ax.tick_params(axis="both", labelsize=sizes["tick"])
    ax.grid(True, linestyle=":", linewidth=0.7, alpha=0.7)
    ax.legend(fontsize=sizes["legend"])
    fig.tight_layout()

    path = output_dir / f"yearly_budget_trend_{start_year}_{end_year}.pdf"
    fig.savefig(path, dpi=300, bbox_inches="tight", pad_inches=0.02)
    plt.close(fig)
    return path


def annual_driver_trend_rows(spatial_x, lat, year):
    areas = cell_area_m2(np.asarray(lat, dtype=float))
    rows = []
    for driver_idx, driver_name in enumerate(DRIVER_NAMES):
        if driver_name in STATIC_DRIVER_NAMES:
            continue

        monthly_values = np.asarray(spatial_x[:, :, 3 + driver_idx], dtype=float)
        annual_grid_mean = np.nanmean(monthly_values, axis=1)
        valid = np.isfinite(annual_grid_mean) & np.isfinite(areas)
        if not np.any(valid):
            continue
        integrated_total = float(np.sum(annual_grid_mean[valid] * areas[valid]))
        valid_area = float(np.sum(areas[valid]))
        rows.append({
            "year": int(year),
            "feature_index": driver_idx,
            "feature": driver_name,
            "area_integrated_total_native_m2": integrated_total,
            "area_weighted_mean_native": integrated_total / valid_area,
            "valid_area_m2": valid_area,
            "valid_grid_count": int(np.sum(valid)),
        })
    return rows


def write_driver_trend_csv(rows, output_dir, start_year, end_year):
    path = output_dir / f"dynamic_input_area_weighted_trends_{start_year}_{end_year}.csv"
    fieldnames = [
        "year",
        "feature_index",
        "feature",
        "area_integrated_total_native_m2",
        "area_weighted_mean_native",
        "valid_area_m2",
        "valid_grid_count",
    ]
    with path.open("w", newline="") as csvfile:
        writer = csv.DictWriter(csvfile, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)
    return path


def plot_driver_trends(rows, output_dir, start_year, end_year, font_size):
    sizes = font_sizes(font_size)
    output_dir.mkdir(parents=True, exist_ok=True)
    paths = []
    for feature in DYNAMIC_DRIVER_NAMES:
        feature_rows = sorted((row for row in rows if row["feature"] == feature), key=lambda row: row["year"])
        if not feature_rows:
            continue
        years = np.array([row["year"] for row in feature_rows])
        totals = np.array([row["area_integrated_total_native_m2"] for row in feature_rows])

        fig, ax = plt.subplots(figsize=(8, 4))
        ax.plot(years, totals, marker="o", markersize=3.8, linewidth=2.1, color="#4C78A8")
        ax.set_xlabel("Year", fontsize=sizes["label"])
        ax.set_ylabel("Area-integrated annual mean\n(native units × m²)", fontsize=sizes["label"])
        ax.set_title(f"Annual Trend of {feature} ({start_year}-{end_year})", fontsize=sizes["title"])
        ax.tick_params(axis="both", labelsize=sizes["tick"])
        ax.ticklabel_format(axis="y", style="sci", scilimits=(-3, 4), useMathText=True)
        ax.grid(True, linestyle=":", linewidth=0.7, alpha=0.7)
        ax.spines[["top", "right"]].set_visible(False)
        fig.tight_layout()

        path = output_dir / f"annual_trend_{feature}_{start_year}_{end_year}.pdf"
        fig.savefig(path, dpi=300, bbox_inches="tight", pad_inches=0.02)
        plt.close(fig)
        paths.append(path)
    return paths


def run(args):
    output_dir = Path(args.output_dir).expanduser().resolve()
    maps_dir = output_dir / "maps"
    arrays_dir = output_dir / "arrays"
    vegetation_dir = output_dir / "vegetation_type"
    input_trends_dir = output_dir / "input_trends"
    output_dir.mkdir(parents=True, exist_ok=True)
    maps_dir.mkdir(parents=True, exist_ok=True)
    vegetation_dir.mkdir(parents=True, exist_ok=True)
    input_trends_dir.mkdir(parents=True, exist_ok=True)
    if args.save_arrays:
        arrays_dir.mkdir(parents=True, exist_ok=True)

    device = torch.device(args.device if args.device else ("cuda" if torch.cuda.is_available() else "cpu"))
    model, d_x, checkpoint_path = build_model(args, device)
    gen = build_all_data_generator(args, d_x)
    input_vars = selected_tem_input_vars(args, d_x)
    get_context = make_context_cache(gen, args.use_temporal, device)
    get_tem = make_tem_cache(gen, device)

    spatial_dir = Path(args.spatial_dir).expanduser().resolve()
    map_years = parse_map_years(args.map_years, args.start_year, args.end_year)
    vegetation_years = parse_map_years(args.vegetation_years, args.start_year, args.end_year)
    budget_rows = []
    driver_trend_rows = []

    print(f"Loaded checkpoint: {checkpoint_path}")
    print(f"Output directory: {output_dir}")
    print(f"Running spatial extrapolation for {args.start_year}-{args.end_year}")

    for year in tqdm(range(args.start_year, args.end_year + 1), desc="Years"):
        spatial_path = spatial_dir / f"input_{year}.npy"
        if not spatial_path.exists():
            raise FileNotFoundError(f"Missing spatial input: {spatial_path}")
        spatial_x = np.load(spatial_path)
        lat = spatial_x[:, 0, 1].astype(float)
        lon = spatial_x[:, 0, 2].astype(float)

        monthly_preds = []
        h = None
        z_current = None
        for month in range(12):
            pred, h, z_current = predict_month(
                model=model,
                gen=gen,
                spatial_x=spatial_x,
                input_vars=input_vars,
                year=year,
                month=month,
                get_context=get_context,
                get_tem=get_tem,
                device=device,
                use_temporal=args.use_temporal,
                h=h,
                z_current=z_current,
            )
            monthly_preds.append(pred)

        monthly_preds = np.stack(monthly_preds, axis=0)
        mean_flux = np.nanmean(monthly_preds, axis=0)
        budget = annual_budget_from_flux(mean_flux, lat)
        tem_budget = tem_annual_budget(gen, year)
        driver_trend_rows.extend(annual_driver_trend_rows(spatial_x, lat, year))

        row = {
            "year": year,
            "tnp_uptake_Tg_CH4_yr": budget["uptake_Tg_CH4_yr"],
            "tnp_emission_Tg_CH4_yr": budget["emission_Tg_CH4_yr"],
            "tem_uptake_Tg_CH4_yr": tem_budget["uptake_Tg_CH4_yr"],
            "tem_emission_Tg_CH4_yr": tem_budget["emission_Tg_CH4_yr"],
            "tnp_mean_flux_mg_m2_day": float(np.nanmean(mean_flux)),
            "tnp_min_flux_mg_m2_day": float(np.nanmin(mean_flux)),
            "tnp_max_flux_mg_m2_day": float(np.nanmax(mean_flux)),
            "tem_mean_flux_mg_m2_day": tem_budget["mean_flux_mg_m2_day"],
        }
        budget_rows.append(row)

        if year in map_years:
            map_path = maps_dir / f"global_ch4_flux_tnp_{year}.pdf"
            plot_flux_map(
                mean_flux,
                lat,
                lon,
                year,
                budget,
                map_path,
                smooth_sigma=args.plot_smooth_sigma,
                font_size=args.font_size,
            )

        if year in vegetation_years:
            plot_vegetation_type_ch4_bars(
                spatial_x,
                budget["annual_grid_Tg_CH4_yr"],
                year,
                vegetation_dir,
                args.font_size,
            )

        if args.save_arrays:
            np.savez_compressed(
                arrays_dir / f"spatial_extrapolation_{year}.npz",
                mean_flux_mg_m2_day=mean_flux,
                monthly_flux_mg_m2_day=monthly_preds,
                annual_grid_Tg_CH4_yr=budget["annual_grid_Tg_CH4_yr"],
                lat=lat,
                lon=lon,
            )

        print(
            f"{year}: TNP uptake={row['tnp_uptake_Tg_CH4_yr']:.2f}, "
            f"TNP emission={row['tnp_emission_Tg_CH4_yr']:.2f}, "
            f"TEM uptake={row['tem_uptake_Tg_CH4_yr']:.2f}, "
            f"TEM emission={row['tem_emission_Tg_CH4_yr']:.2f} Tg CH4 yr-1"
        )

    csv_path = write_budget_csv(budget_rows, output_dir, args.start_year, args.end_year)
    trend_path = plot_budget_trend(budget_rows, output_dir, args.start_year, args.end_year, args.font_size)
    driver_csv_path = write_driver_trend_csv(driver_trend_rows, output_dir, args.start_year, args.end_year)
    driver_figure_paths = plot_driver_trends(
        driver_trend_rows,
        input_trends_dir,
        args.start_year,
        args.end_year,
        args.font_size,
    )
    obsolete_net_path = output_dir / f"yearly_net_budget_trend_{args.start_year}_{args.end_year}.pdf"
    obsolete_net_path.unlink(missing_ok=True)
    print(f"Saved yearly budget CSV: {csv_path}")
    print(f"Saved budget trend figure: {trend_path}")
    print(f"Saved dynamic input trend CSV: {driver_csv_path}")
    print(f"Saved {len(driver_figure_paths)} dynamic input trend figures to: {input_trends_dir}")
    print(f"Skipped static inputs: {', '.join(sorted(STATIC_DRIVER_NAMES))}")


def build_parser():
    parser = argparse.ArgumentParser(description="Spatial extrapolation with an all-data PseudoTokenTNP checkpoint.")
    parser.add_argument("--checkpoint", type=str, default=str(DEFAULT_CHECKPOINT))
    parser.add_argument("--output_dir", type=str, default=str(DEFAULT_OUTPUT_DIR))
    parser.add_argument("--chamber_dir", type=str, default=str(DEFAULT_CHAMBER_DIR))
    parser.add_argument("--tem_dir", type=str, default=str(DEFAULT_TEM_DIR))
    parser.add_argument("--spatial_dir", type=str, default=str(DEFAULT_SPATIAL_DIR))
    parser.add_argument("--start_year", type=int, default=1979)
    parser.add_argument("--end_year", type=int, default=2025)
    parser.add_argument("--map_years", type=str, default="all", help="'all', 'none', or comma-separated years.")
    parser.add_argument("--vegetation_years", type=str, default="all", help="'all', 'none', or comma-separated years.")
    parser.add_argument(
        "--plot_smooth_sigma",
        type=float,
        default=0.0,
        help="Gaussian smoothing sigma in 0.5-degree grid cells for map PDFs only. Use 0 to disable.",
    )
    parser.add_argument("--save_arrays", action="store_true")
    parser.add_argument("--device", type=str, default=None)
    parser.add_argument("--font_size", type=float, default=18.0, help="Base font size for PDF figures.")

    parser.add_argument("--with_env", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--driver_only", action="store_true", help="Use only the 17 environmental drivers as model inputs.", default=True)
    parser.add_argument("--use_temporal", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--driver", action="store_true")
    parser.add_argument("--q10", "--q10_grid", dest="q10", action="store_true")
    parser.add_argument("--q10_target", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--topk", type=int, default=50)
    parser.add_argument("--neighbor_k", type=int, default=4)
    parser.add_argument("--grid_size", type=str, default="32x64")
    parser.add_argument("--temporal_update", choices=("ode", "gru"), default="ode")
    parser.add_argument("--d_model", type=int, default=128)
    return parser


if __name__ == "__main__":
    run(build_parser().parse_args())
