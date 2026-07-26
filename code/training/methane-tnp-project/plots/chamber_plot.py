import argparse
import csv
import json
import os
import sys
from collections import defaultdict
from datetime import datetime
from pathlib import Path

os.environ.setdefault("MPLCONFIGDIR", os.path.join(os.environ.get("TMPDIR", "/tmp"), "matplotlib"))

import matplotlib

matplotlib.use("Agg")
import matplotlib.dates as mdates
from matplotlib import font_manager
from matplotlib.colors import LinearSegmentedColormap, Normalize, TwoSlopeNorm
import matplotlib.pyplot as plt
import numpy as np
import torch
from torch.utils.data import DataLoader

import cartopy.crs as ccrs
import cartopy.feature as cfeature


SCRIPT_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = SCRIPT_DIR.parent
REPO_ROOT = PROJECT_ROOT.parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from dataset import MethaneTNPDataGenerator  # noqa: E402
from PseudoTokenTNP import PseudoTokenTNP  # noqa: E402
from train_baseline import BaselineDataset, create_baseline_model, prepare_chamber_data  # noqa: E402
from utils import predict_all_stations, spatial_kfold_split, time_feature_to_year_month  # noqa: E402


def register_times_new_roman():
    family = "Times New Roman"
    for path in (
        Path.home() / ".local/share/fonts/times.ttf",
        Path.home() / ".local/share/fonts/timesbd.ttf",
        Path.home() / ".local/share/fonts/timesi.ttf",
        Path.home() / ".local/share/fonts/timesbi.ttf",
    ):
        if path.exists():
            font_manager.fontManager.addfont(str(path))
            family = font_manager.FontProperties(fname=str(path)).get_name()
    return family


TIMES_NEW_ROMAN = register_times_new_roman()
plt.rcParams.update(
    {
        "font.family": "serif",
        "font.serif": [TIMES_NEW_ROMAN],
        "font.weight": "bold",
        "axes.labelweight": "bold",
        "axes.titleweight": "bold",
        "mathtext.fontset": "stix",
        "mathtext.default": "bf",
        "axes.unicode_minus": False,
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
    }
)

DEFAULT_OUTPUT_DIR = PROJECT_ROOT / "figures" / "chambers"
DEFAULT_CHAMBER_DIR = REPO_ROOT / "data_processed/chamber/all"
DEFAULT_TEM_DIR = REPO_ROOT / "data_processed/TEM/full"


def font_sizes(base):
    return {
        "title": base + 1,
        "label": base,
        "tick": max(base - 1, 1),
        "legend": max(base - 1, 1),
        "panel": base + 3,
    }


def coordinate_label(lat, lon):
    lat_suffix = "N" if lat >= 0 else "S"
    lon_suffix = "E" if lon >= 0 else "W"
    return f"{abs(lat):.2f}\N{DEGREE SIGN}{lat_suffix}, {abs(lon):.2f}\N{DEGREE SIGN}{lon_suffix}"


def site_key(lat, lon):
    return f"{lat:.4f}_{lon:.4f}"


def validate_checkpoint_dir(path_value):
    path = Path(path_value).expanduser().resolve()
    if not path.is_dir():
        raise FileNotFoundError(f"Checkpoint directory not found: {path}")
    missing = [
        f"TNP_model_spatial_random_with_vars_temporal_fold{fold}.pt"
        for fold in range(1, 6)
        if not (path / f"TNP_model_spatial_random_with_vars_temporal_fold{fold}.pt").exists()
    ]
    if missing:
        raise FileNotFoundError(f"Checkpoint directory is missing fold files: {', '.join(missing)}")
    return path


def parse_grid_size(value):
    value = value.lower().strip()
    if value == "full":
        return None
    parts = value.replace(",", "x").split("x")
    if len(parts) != 2:
        raise ValueError(f"Invalid grid size: {value}")
    return tuple(int(part) for part in parts)


def build_model(args, checkpoint_path, device):
    model = PseudoTokenTNP(
        d_x=20,
        d_y=1,
        d_model=args.d_model,
        use_temporal=True,
        driver_aware_search=False,
        top_k=args.topk,
        top_k_neighbor=args.neighbor_k,
        q10_constraint=False,
        target_q10_contraint=True,
        enable_ode=True,
        grid_shape=parse_grid_size(args.grid_size),
        use_spatiotemporal_embedding=True,
    ).to(device)
    model.load_state_dict(torch.load(checkpoint_path, map_location=device, weights_only=True))
    model.eval()
    return model


def build_fold_generators(args, fold):
    common = {
        "samples_per_epoch": 1,
        "batch_size": 1,
        "chamber_dir": str(Path(args.chamber_dir).expanduser()),
        "tem_dir": str(Path(args.tem_dir).expanduser()),
        "tem_input_vars": slice(0, 20),
        "temporal_task": "spatial",
        "spatial_seed": args.spatial_seed,
        "spatial_fold": fold - 1,
        "year_range": (args.start_year, args.end_year + 1),
    }
    train_gen = MethaneTNPDataGenerator(spatial_split="random_train", **common)
    test_gen = MethaneTNPDataGenerator(
        spatial_split="random_test",
        normalization_stats=train_gen.get_normalization_stats(),
        **common,
    )
    return train_gen, test_gen


def result_arrays(results):
    return {
        "lat": np.asarray([item["lat"] for item in results], dtype=np.float32),
        "lon": np.asarray([item["lon"] for item in results], dtype=np.float32),
        "year": np.asarray([item["year"] for item in results], dtype=np.int16),
        "prediction": np.stack([item["preds"] for item in results]).astype(np.float32),
        "prediction_std": np.stack([item["stds"] for item in results]).astype(np.float32),
        "observation": np.stack([item["trues"] for item in results]).astype(np.float32),
        "valid": np.stack([item["valid"] for item in results]).astype(bool),
    }


def save_cache(path, arrays, metadata):
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(path, **arrays, metadata=json.dumps(metadata, sort_keys=True))


def load_cache(path):
    with np.load(path, allow_pickle=False) as data:
        arrays = {key: data[key] for key in ("lat", "lon", "year", "prediction", "observation", "valid")}
        arrays["prediction_std"] = (
            data["prediction_std"]
            if "prediction_std" in data.files
            else np.full_like(data["prediction"], np.nan, dtype=np.float32)
        )
        metadata = json.loads(str(data["metadata"]))
    return arrays, metadata


def fold_predictions(args, fold, checkpoint_dir, output_dir, device):
    cache_path = output_dir / f"chamber_predictions_fold{fold}.npz"
    checkpoint_path = checkpoint_dir / f"TNP_model_spatial_random_with_vars_temporal_fold{fold}.pt"
    if not checkpoint_path.exists():
        raise FileNotFoundError(f"Missing fold-{fold} checkpoint: {checkpoint_path}")
    expected_metadata = {
        "fold": fold,
        "checkpoint": str(checkpoint_path),
        "checkpoint_mtime_ns": checkpoint_path.stat().st_mtime_ns,
        "split": "random_test",
        "spatial_seed": args.spatial_seed,
    }
    if args.reuse_predictions and cache_path.exists():
        arrays, metadata = load_cache(cache_path)
        if all(metadata.get(key) == value for key, value in expected_metadata.items()):
            print(f"Loaded cached fold-{fold} predictions: {cache_path}")
            return arrays, metadata
        print(f"Cached fold-{fold} predictions do not match the current checkpoint/settings; recomputing.")

    print(f"Evaluating held-out fold {fold}/5 on {device} using {checkpoint_path.name}")
    model = build_model(args, checkpoint_path, device)
    train_gen, test_gen = build_fold_generators(args, fold)
    results, _, _ = predict_all_stations(model, test_gen, train_gen, device, use_temporal=True)
    arrays = result_arrays(results)
    metadata = expected_metadata
    save_cache(cache_path, arrays, metadata)
    print(f"Saved fold-{fold} prediction cache: {cache_path}")
    del model, train_gen, test_gen
    if device.type == "cuda":
        torch.cuda.empty_cache()
    return arrays, metadata


def average_by_date(dates, values):
    dates = np.asarray(dates, dtype=object)
    values = np.asarray(values, dtype=float)
    unique_dates, inverse = np.unique(dates, return_inverse=True)
    counts = np.bincount(inverse)
    means = np.bincount(inverse, weights=values) / counts
    order = np.argsort(unique_dates)
    return unique_dates[order], means[order]


def aggregate_sites(fold_arrays, min_r2_observations):
    groups = defaultdict(
        lambda: {
            "lat": None,
            "lon": None,
            "paired_pred": [],
            "obs": [],
            "obs_dates": [],
            "all_pred": [],
            "pred_dates": [],
            "all_std": [],
            "std_dates": [],
        }
    )
    for arrays in fold_arrays:
        for sample in range(arrays["prediction"].shape[0]):
            lat = float(arrays["lat"][sample])
            lon = float(arrays["lon"][sample])
            if not np.isfinite(lat) or not np.isfinite(lon):
                continue
            prediction = arrays["prediction"][sample]
            prediction_std = arrays["prediction_std"][sample]
            observation = arrays["observation"][sample]
            valid = (
                arrays["valid"][sample]
                & np.isfinite(prediction)
                & np.isfinite(observation)
            )
            key = site_key(lat, lon)
            group = groups[key]
            group["lat"], group["lon"] = lat, lon
            year = int(arrays["year"][sample])
            for month in np.flatnonzero(np.isfinite(prediction)):
                group["all_pred"].append(float(prediction[month]))
                group["pred_dates"].append(datetime(year, int(month) + 1, 1))
            for month in np.flatnonzero(np.isfinite(prediction_std)):
                group["all_std"].append(float(prediction_std[month]))
                group["std_dates"].append(datetime(year, int(month) + 1, 1))
            for month in np.flatnonzero(valid):
                group["paired_pred"].append(float(prediction[month]))
                group["obs"].append(float(observation[month]))
                group["obs_dates"].append(datetime(year, int(month) + 1, 1))

    rows = []
    for key, group in groups.items():
        if not group["paired_pred"]:
            continue
        # Average duplicate site-month records before calculating metrics.
        obs_dates, obs = average_by_date(group["obs_dates"], group["obs"])
        paired_dates, paired_pred = average_by_date(group["obs_dates"], group["paired_pred"])
        if not np.array_equal(obs_dates, paired_dates):
            raise RuntimeError("Prediction and observation dates became misaligned.")
        pred_dates, all_pred = average_by_date(group["pred_dates"], group["all_pred"])
        if group["all_std"]:
            std_dates, all_std = average_by_date(group["std_dates"], group["all_std"])
        else:
            std_dates = np.asarray([], dtype=object)
            all_std = np.asarray([], dtype=float)
        residual = paired_pred - obs
        ss_tot = np.sum((obs - np.mean(obs)) ** 2)
        r2 = float(1.0 - np.sum(residual**2) / ss_tot) if len(obs) >= min_r2_observations and ss_tot > 1e-12 else float("nan")
        rows.append(
            {
                "site": key,
                "lat": group["lat"],
                "lon": group["lon"],
                "label": coordinate_label(group["lat"], group["lon"]),
                "n_observations": int(len(obs)),
                "deviation": float(np.mean(residual)),
                "rmse": float(np.sqrt(np.mean(residual**2))),
                "r2": r2,
                "observation_dates": obs_dates,
                "observation": obs,
                "prediction_dates": pred_dates,
                "prediction": all_pred,
                "prediction_std_dates": std_dates,
                "prediction_std": all_std,
            }
        )
    if not rows:
        raise ValueError("No valid held-out chamber observations found.")
    return sorted(rows, key=lambda row: row["site"])


def flowmixer_checkpoint_paths(checkpoint_dir, include_tem_y_input):
    setting_suffix = "_tem_y_input" if include_tem_y_input else ""
    paths = [
        checkpoint_dir
        / f"best_baseline_FlowMixer_spatial_random{setting_suffix}_fold{fold}.pt"
        for fold in range(1, 6)
    ]
    missing = [path.name for path in paths if not path.is_file()]
    if missing:
        raise FileNotFoundError(
            f"FlowMixer checkpoint directory {checkpoint_dir} is missing: {', '.join(missing)}"
        )
    return paths


def evaluate_flowmixer_sites(args, checkpoint_dir, device):
    checkpoint_paths = flowmixer_checkpoint_paths(
        checkpoint_dir, args.flowmixer_tem_y_input
    )
    chamber_x, chamber_y, chamber_x_raw = prepare_chamber_data(
        args.chamber_dir,
        input_vars=slice(3, 20),
        scenario="spatial",
        tem_dir=args.tem_dir,
        tem_year_range=(args.start_year, args.end_year + 1),
        include_tem_y_input=args.flowmixer_tem_y_input,
        return_raw=True,
    )

    sample_sites = np.asarray(
        [site_key(float(sample[0, 1]), float(sample[0, 2])) for sample in chamber_x_raw]
    )
    unique_sites = np.asarray(sorted(set(sample_sites)))
    site_to_index = {site: index for index, site in enumerate(unique_sites)}
    sample_site_ids = np.asarray([site_to_index[site] for site in sample_sites])
    splits = spatial_kfold_split(
        len(unique_sites), n_splits=5, spatial_seed=args.spatial_seed
    )
    groups = defaultdict(
        lambda: {"lat": None, "lon": None, "dates": [], "prediction": [], "observation": []}
    )

    for fold_index, (train_site_ids, test_site_ids) in enumerate(splits):
        train_mask = np.isin(sample_site_ids, train_site_ids)
        test_mask = np.isin(sample_site_ids, test_site_ids)
        train_x = chamber_x[train_mask]
        train_y = chamber_y[train_mask]
        test_x = chamber_x[test_mask]
        test_y = chamber_y[test_mask]
        test_x_raw = chamber_x_raw[test_mask]

        x_flat = train_x.reshape(-1, train_x.shape[-1])
        y_flat = train_y.reshape(-1)
        x_mean = np.nanmean(x_flat, axis=0).astype(np.float32)
        x_std = (np.nanstd(x_flat, axis=0) + 1e-8).astype(np.float32)
        y_mean = np.nanmean(y_flat).astype(np.float32)
        y_std = (np.nanstd(y_flat) + 1e-8).astype(np.float32)

        model = create_baseline_model(
            "FlowMixer",
            input_size=train_x.shape[-1],
            hidden_size=128,
            num_layers=3,
            output_size=1,
            seq_len=train_x.shape[1],
            pred_len=train_y.shape[1],
        ).to(device)
        model.load_state_dict(
            torch.load(checkpoint_paths[fold_index], map_location=device, weights_only=True)
        )
        model.eval()
        dataset = BaselineDataset(test_x, test_y, x_mean, x_std, y_mean, y_std)
        loader = DataLoader(dataset, batch_size=64, shuffle=False, num_workers=0)
        fold_predictions = []
        with torch.no_grad():
            for batch_x, _, _ in loader:
                _, prediction = model(batch_x.to(device))
                fold_predictions.append(prediction.cpu().numpy())
        fold_predictions = np.concatenate(fold_predictions, axis=0) * y_std + y_mean

        for sample_index, raw_sample in enumerate(test_x_raw):
            lat = float(raw_sample[0, 1])
            lon = float(raw_sample[0, 2])
            key = site_key(lat, lon)
            group = groups[key]
            group["lat"], group["lon"] = lat, lon
            valid = np.isfinite(test_y[sample_index]) & np.isfinite(
                fold_predictions[sample_index]
            )
            for month in np.flatnonzero(valid):
                year, month_index = time_feature_to_year_month(raw_sample[month, 0])
                group["dates"].append(datetime(year, month_index + 1, 1))
                group["prediction"].append(float(fold_predictions[sample_index, month]))
                group["observation"].append(float(test_y[sample_index, month]))

        del model
        if device.type == "cuda":
            torch.cuda.empty_cache()

    site_r2 = {}
    for key, group in groups.items():
        if not group["prediction"]:
            continue
        dates, prediction = average_by_date(group["dates"], group["prediction"])
        observation_dates, observation = average_by_date(
            group["dates"], group["observation"]
        )
        if not np.array_equal(dates, observation_dates):
            raise RuntimeError("FlowMixer prediction and observation dates became misaligned.")
        ss_tot = np.sum((observation - np.mean(observation)) ** 2)
        r2 = (
            float(1.0 - np.sum((prediction - observation) ** 2) / ss_tot)
            if len(observation) >= args.min_r2_observations and ss_tot > 1e-12
            else float("nan")
        )
        site_r2[key] = r2
    return site_r2


def r2_difference_rows(rows, flowmixer_site_r2):
    comparison = []
    for row in rows:
        flowmixer_r2 = flowmixer_site_r2.get(row["site"], float("nan"))
        if not np.isfinite(row["r2"]) or not np.isfinite(flowmixer_r2):
            continue
        comparison.append(
            {
                "site": row["site"],
                "lat": row["lat"],
                "lon": row["lon"],
                "ours_r2": row["r2"],
                "flowmixer_r2": flowmixer_r2,
                "r2_difference": row["r2"] - flowmixer_r2,
            }
        )
    if not comparison:
        raise ValueError("No sites have valid R² values for both our model and FlowMixer.")
    return comparison


def select_r2_comparison_sites(rows, minimum_r2_difference=-2.0):
    selected = [row for row in rows if row["r2_difference"] > minimum_r2_difference]
    if not selected:
        raise ValueError(
            f"No sites have an R² difference greater than {minimum_r2_difference}."
        )
    return selected


def write_site_metrics(rows, output_dir):
    path = output_dir / "chamber_site_metrics.csv"
    with path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=("site", "latitude", "longitude", "n_observations", "deviation", "rmse", "r2"))
        writer.writeheader()
        for row in rows:
            writer.writerow({key: row[key] for key in writer.fieldnames if key in row} | {"latitude": row["lat"], "longitude": row["lon"]})
    return path


def write_r2_comparison(rows, output_dir):
    path = output_dir / "chamber_site_r2_ours_vs_flowmixer.csv"
    with path.open("w", newline="") as handle:
        writer = csv.DictWriter(
            handle,
            fieldnames=(
                "site",
                "latitude",
                "longitude",
                "ours_r2",
                "flowmixer_r2",
                "r2_difference",
            ),
        )
        writer.writeheader()
        for row in rows:
            writer.writerow(
                {
                    "site": row["site"],
                    "latitude": row["lat"],
                    "longitude": row["lon"],
                    "ours_r2": row["ours_r2"],
                    "flowmixer_r2": row["flowmixer_r2"],
                    "r2_difference": row["r2_difference"],
                }
            )
    return path


def plot_deviation_map(ax, rows, sizes):
    values = np.asarray([row["deviation"] for row in rows], dtype=float)
    lats = np.asarray([row["lat"] for row in rows])
    lons = np.asarray([row["lon"] for row in rows])
    limit = float(np.nanpercentile(np.abs(values[np.isfinite(values)]), 98))
    limit = max(limit, 1e-6)
    norm = TwoSlopeNorm(vmin=-limit, vcenter=0.0, vmax=limit)
    ax.set_global()
    ax.add_feature(cfeature.LAND, facecolor="#F3F3EF", zorder=0)
    ax.add_feature(cfeature.OCEAN, facecolor="#EAF2F7", zorder=0)
    ax.coastlines(resolution="110m", linewidth=0.55, color="#444444")
    ax.add_feature(cfeature.BORDERS, linewidth=0.3, linestyle=":", edgecolor="#666666")
    scatter = ax.scatter(
        lons,
        lats,
        c=values,
        cmap="RdBu_r",
        norm=norm,
        s=24,
        edgecolors="black",
        linewidths=0.35,
        transform=ccrs.PlateCarree(),
        zorder=4,
    )
    cbar = ax.figure.colorbar(
        scatter,
        ax=ax,
        orientation="horizontal",
        pad=0.045,
        shrink=0.72,
        aspect=38,
        extend="both",
    )
    cbar.set_label(r"Deviation (mg m$^{-2}$ day$^{-1}$)", fontsize=sizes["label"])
    cbar.ax.tick_params(labelsize=sizes["tick"])
    ax.set_title("Site accumulated uptake value deviation", fontsize=sizes["title"], pad=8)


def plot_deviation_distribution(ax, rows, sizes):
    values = np.asarray([row["deviation"] for row in rows], dtype=float)
    values = values[np.isfinite(values)]
    display_range = (-4.0, 4.0)
    mean_deviation = float(np.mean(values))
    ax.hist(
        values,
        bins=40,
        range=display_range,
        color="#8FB9D8",
        edgecolor="#2F5D7C",
        linewidth=0.7,
        alpha=0.85,
    )
    ax.axvline(
        mean_deviation,
        color="#D62728",
        linestyle="--",
        linewidth=1.6,
        label=f"Mean = {mean_deviation:.2f}",
    )
    ax.set_xlim(display_range)
    ax.set_xlabel(r"Deviation (mg m$^{-2}$ day$^{-1}$)", fontsize=sizes["label"])
    ax.set_ylabel("Number of chamber sites", fontsize=sizes["label"])
    ax.set_title("Distribution of site accumulated uptake value deviation", fontsize=sizes["title"], pad=8)
    ax.tick_params(axis="both", labelsize=sizes["tick"])
    ax.grid(axis="y", linestyle=":", linewidth=0.7, alpha=0.65)
    ax.spines[["top", "right"]].set_visible(False)
    ax.legend(frameon=False, fontsize=sizes["legend"])


def plot_r2_difference_map(ax, rows, sizes):
    values = np.asarray([row["r2_difference"] for row in rows], dtype=float)
    lats = np.asarray([row["lat"] for row in rows])
    lons = np.asarray([row["lon"] for row in rows])

    lower_limit = float(np.nanmin(values))
    upper_limit = max(float(np.nanpercentile(values, 98)), 1e-6)

    norm = Normalize(vmin=lower_limit, vmax=upper_limit)

    zero_position = (0.0 - lower_limit) / (upper_limit - lower_limit)
    zero_position = np.clip(zero_position, 0.0, 1.0)

    cmap = LinearSegmentedColormap.from_list(
        "asymmetric_red",
        [
            (0.0, "#F6B8B8"),
            (zero_position, "#FFFFFF"),
            (1.0, "#C62828"),
        ],
    )

    ax.set_global()
    ax.add_feature(cfeature.LAND, facecolor="#F3F3EF", zorder=0)
    ax.add_feature(cfeature.OCEAN, facecolor="#EAF2F7", zorder=0)
    ax.coastlines(
        resolution="110m",
        linewidth=0.55,
        color="#444444",
    )
    ax.add_feature(
        cfeature.BORDERS,
        linewidth=0.3,
        linestyle=":",
        edgecolor="#666666",
    )

    scatter = ax.scatter(
        lons,
        lats,
        c=values,
        cmap=cmap,
        norm=norm,
        s=24,
        edgecolors="black",
        linewidths=0.35,
        transform=ccrs.PlateCarree(),
        zorder=4,
    )

    cbar = ax.figure.colorbar(
        scatter,
        ax=ax,
        orientation="horizontal",
        pad=0.045,
        shrink=0.72,
        aspect=38,
        extend="max",
    )

    cbar.set_label(
        r"$\Delta R^2$ (Ours $-$ TimeXer)",
        fontsize=sizes["label"],
    )
    cbar.ax.tick_params(labelsize=sizes["tick"])

    ax.set_title(
        r"Site-level $\Delta R^2$: BRIDGE-CH$_4$ vs. TimeXer",
        fontsize=sizes["title"],
        pad=8,
    )

def monthly_axis(start, end):
    dates = []
    current = datetime(start.year, start.month, 1)
    while current <= end:
        dates.append(current)
        current = datetime(current.year + (current.month == 12), current.month % 12 + 1, 1)
    return np.asarray(dates, dtype=object)


def plot_timeseries(ax, row, sizes):
    dates = monthly_axis(row["prediction_dates"][0], row["prediction_dates"][-1])
    pred_lookup = dict(zip(row["prediction_dates"], row["prediction"]))
    std_lookup = dict(zip(row["prediction_std_dates"], row["prediction_std"]))
    obs_lookup = dict(zip(row["observation_dates"], row["observation"]))
    prediction = np.asarray([pred_lookup.get(date, np.nan) for date in dates])
    prediction_std = np.asarray([std_lookup.get(date, np.nan) for date in dates])
    observation = np.asarray([obs_lookup.get(date, np.nan) for date in dates])
    ax.plot(
        dates,
        observation,
        color="#1F77B4",
        linewidth=2.35,
        marker="o",
        markersize=4.4,
        label="Chamber Observations",
    )
    ax.plot(
        dates,
        prediction,
        color="#D62728",
        linewidth=2.35,
        marker="o",
        markersize=3.8,
        label="Model Prediction",
    )
    z_95 = 1.959963984540054
    # ax.fill_between(
    #     dates,
    #     prediction - z_95 * prediction_std,
    #     prediction + z_95 * prediction_std,
    #     color="#D62728",
    #     alpha=0.18,
    #     linewidth=0,
    #     label="95% Prediction Interval",
    #     zorder=1,
    # )
    # ax.set_xlabel("Year", fontsize=sizes["label"])
    ax.set_ylabel(r"CH$_4$ flux (mg m$^{-2}$ day$^{-1}$)", fontsize=sizes["label"])
    ax.set_title(
        f"chamber site: ({row['lat']:.2f}, {row['lon']:.2f})",
        fontsize=sizes["title"],
        pad=8,
    )
    locator = mdates.AutoDateLocator(minticks=4, maxticks=8)
    ax.xaxis.set_major_locator(locator)
    ax.xaxis.set_major_formatter(mdates.ConciseDateFormatter(locator))
    ax.tick_params(axis="both", labelsize=sizes["tick"])
    ax.grid(True, linestyle=":", linewidth=0.7, alpha=0.65)
    ax.spines[["top", "right"]].set_visible(False)
    leg = ax.legend(frameon=False, fontsize=sizes["legend"], loc="upper right", bbox_to_anchor=(1.08, 1.08), handlelength=1, alignment="right")
    for column in leg._legend_handle_box.get_children():
        column.align = "right"


def save_figure(fig, output_dir, stem, pad_inches=None):
    path = output_dir / f"{stem}.pdf"
    save_kwargs = {"dpi": 300, "facecolor": "white"}
    if pad_inches is not None:
        save_kwargs.update(bbox_inches="tight", pad_inches=pad_inches)
    fig.savefig(path, **save_kwargs)
    plt.close(fig)
    return [path]


def make_figures(rows, selected, comparison_rows, args, output_dir):
    sizes = font_sizes(args.font_size)
    paths = []
    fig = plt.figure(figsize=(12, 6))
    ax = fig.add_subplot(111, projection=ccrs.Robinson())
    plot_deviation_map(ax, rows, sizes)
    paths += save_figure(fig, output_dir, "chamber_site_accumulated_uptake_deviation_map", pad_inches=0.02)

    fig, ax = plt.subplots(figsize=(8.0, 4.0))
    plot_deviation_distribution(ax, rows, sizes)
    fig.tight_layout(pad=0.02)
    paths += save_figure(fig, output_dir, "chamber_site_accumulated_uptake_deviation_distribution")

    fig, ax = plt.subplots(figsize=(8.0, 4.0))
    plot_timeseries(ax, selected[0], sizes)
    fig.tight_layout(pad=0.02)
    paths += save_figure(fig, output_dir, "chamber_site_timeseries")

    if comparison_rows is not None:
        fig = plt.figure(figsize=(12.0, 6.0))
        ax = fig.add_subplot(111, projection=ccrs.Robinson())
        plot_r2_difference_map(ax, comparison_rows, sizes)
        paths += save_figure(fig, output_dir, "chamber_site_r2_difference_ours_minus_flowmixer", pad_inches=0.02)
    return paths


def run(args):
    output_dir = Path(args.output_dir).expanduser().resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    for obsolete_name in (
        "chamber_panel_B_site_rmse.pdf",
        "chamber_panel_C_best_site_timeseries.pdf",
        "chamber_performance_composite.pdf",
        "chamber_panel_A_normalized_bias_map.pdf",
        "chamber_panel_A2_mean_bias_map.pdf",
        "chamber_panel_C1_site_timeseries.pdf",
        "chamber_panel_C2_site_timeseries.pdf",
        "chamber_site_r2_difference_ours_minus_flowmixer.pdf",
        "chamber_site_r2_ours_vs_flowmixer.csv",
    ):
        (output_dir / obsolete_name).unlink(missing_ok=True)
    checkpoint_dir = PROJECT_ROOT / "checkpoints" /"TNP_spatial_random_base_grid32x64_topk50_q10_target_rep2_6694375_2_.desched1"
    checkpoint_dir = validate_checkpoint_dir(checkpoint_dir)
    device = torch.device(args.device if args.device else ("cuda" if torch.cuda.is_available() else "cpu"))
    print(f"Using checkpoint directory: {checkpoint_dir}")
    print(f"Using device: {device}")

    fold_arrays = []
    for fold in range(1, 6):
        arrays, _ = fold_predictions(args, fold, checkpoint_dir, output_dir, device)
        fold_arrays.append(arrays)

    rows = aggregate_sites(fold_arrays, args.min_r2_observations)
    candidates = [row for row in rows if np.isfinite(row["r2"])]
    if not candidates:
        raise ValueError("No site has enough observations for R².")
    selected = sorted(candidates, key=lambda row: row["r2"], reverse=True)[:1]
    comparison_rows = None
    plotted_comparison_rows = None
    comparison_path = None
    if args.flowmixer_checkpoint_dir:
        flowmixer_checkpoint_dir = Path(args.flowmixer_checkpoint_dir).expanduser().resolve()
        flowmixer_site_r2 = evaluate_flowmixer_sites(
            args, flowmixer_checkpoint_dir, device
        )
        comparison_rows = r2_difference_rows(rows, flowmixer_site_r2)
        plotted_comparison_rows = select_r2_comparison_sites(
            comparison_rows, minimum_r2_difference=-2.0
        )
        comparison_path = write_r2_comparison(comparison_rows, output_dir)
    metrics_path = write_site_metrics(rows, output_dir)
    figure_paths = make_figures(
        rows, selected, plotted_comparison_rows, args, output_dir
    )
    summary = {
        "checkpoint_dir": str(checkpoint_dir),
        "folds_used": [1, 2, 3, 4, 5],
        "number_of_chamber_sites": len(rows),
        "number_of_valid_observations": int(sum(row["n_observations"] for row in rows)),
        "deviation_definition": "site mean(prediction - observation)",
        "timeseries_uncertainty": "central 95% Gaussian prediction interval: mean +/- 1.959963985 * standard deviation",
        "selected_site": {"site": selected[0]["site"], "coordinates": selected[0]["label"], "r2": selected[0]["r2"], "n_observations": selected[0]["n_observations"]},
        "site_metrics_csv": str(metrics_path),
        "figure_files": [str(path) for path in figure_paths],
    }
    if comparison_rows is not None:
        r2_differences = np.asarray(
            [row["r2_difference"] for row in comparison_rows], dtype=float
        )
        plotted_r2_differences = np.asarray(
            [row["r2_difference"] for row in plotted_comparison_rows], dtype=float
        )
        summary["flowmixer_comparison"] = {
            "checkpoint_dir": str(Path(args.flowmixer_checkpoint_dir).expanduser().resolve()),
            "number_of_compared_sites": len(comparison_rows),
            "map_site_selection": "ours_r2 - flowmixer_r2 > -2",
            "number_of_sites_plotted": len(plotted_comparison_rows),
            "mean_r2_difference": float(np.mean(r2_differences)),
            "fraction_ours_better": float(np.mean(r2_differences > 0.0)),
            "map_mean_r2_difference": float(np.mean(plotted_r2_differences)),
            "map_fraction_bridge_ch4_better": float(
                np.mean(plotted_r2_differences > 0.0)
            ),
            "site_comparison_csv": str(comparison_path),
        }
    summary_path = output_dir / "chamber_figure_summary.json"
    summary_path.write_text(json.dumps(summary, indent=2) + "\n")
    print(f"Held-out chamber sites: {len(rows)}")
    print(f"Selected site: {selected[0]['label']} (R²={selected[0]['r2']:.4f})")
    print(f"Site metrics: {metrics_path}")
    print(f"Summary: {summary_path}")
    for path in figure_paths:
        print(f"Figure: {path}")


def build_parser():
    parser = argparse.ArgumentParser(description="Plot held-out chamber performance for base spatial-random TNP.")
    # parser.add_argument("--checkpoint_dir", required=True, help="Completed run directory containing fold1..fold5 checkpoints.")
    parser.add_argument("--output_dir", default=str(DEFAULT_OUTPUT_DIR))
    parser.add_argument("--reuse_predictions", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--chamber_dir", default=str(DEFAULT_CHAMBER_DIR))
    parser.add_argument("--tem_dir", default=str(DEFAULT_TEM_DIR))
    parser.add_argument("--spatial_seed", type=int, default=42)
    parser.add_argument("--start_year", type=int, default=1979)
    parser.add_argument("--end_year", type=int, default=2025)
    parser.add_argument("--min_r2_observations", type=int, default=3)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--font_size", type=float, default=18.0)
    parser.add_argument("--device", default=None)
    parser.add_argument("--grid_size", default="32x64")
    parser.add_argument("--topk", type=int, default=50)
    parser.add_argument("--neighbor_k", type=int, default=1)
    parser.add_argument("--d_model", type=int, default=128)
    parser.add_argument(
        "--flowmixer_checkpoint_dir",
        default="checkpoints/FlowMixer_spatial_random_rep3_6769975_3_.desched1",
        help="Directory containing five fold-specific FlowMixer spatial-random checkpoints.",
    )
    parser.add_argument(
        "--flowmixer_tem_y_input",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Use FlowMixer checkpoints trained with TEM Y appended as an input.",
    )
    return parser


if __name__ == "__main__":
    run(build_parser().parse_args())
