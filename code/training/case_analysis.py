import argparse
import csv
import os
from collections import defaultdict

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import torch
from torch.utils.data import DataLoader, Subset

from alpha_earth import LSTM_AlphaEarth_v2, Base_LSTM
from config import Config
from dataset import ChamberAllDataset, HalfDegreeExtrapolation, time_feature_to_year_month


SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
os.chdir(SCRIPT_DIR)

config = Config()

driver_names = [
    'clelev', 'Clay', 'Sand', 'Silt', 'cltveg', 'Ph', 'Bd',
    'vegetation_type_11', 'climatetype', 'SOC', 'ch4_concentration',
    'ko2_concentration', 'precipitation', 'solar_radiation',
    'temperature', 'vapor_pressure', 'soil_moisture'
]

regions = {
    'boreal': lambda lat: lat > 60.0,
    'temperate': lambda lat: 30.0 <= lat <= 60.0,
    'tropical': lambda lat: -30.0 <= lat <= 30.0,
}

case_driver_names = ['soil_moisture', 'temperature', 'Sand', 'Silt', 'Clay']
model_styles = {
    'alpha': {
        'color': '#0072B2',
        'marker': 'o',
        'label': 'LSTM + AlphaEarth',
    },
    'lstm': {
        'color': '#D55E00',
        'marker': '^',
        'label': 'LSTM',
    },
}
driver_markers = {
    'soil_moisture': 'o',
    'temperature': 's',
    'Sand': '^',
    'Silt': 'D',
    'Clay': 'P',
}
driver_linestyles = {
    'soil_moisture': '-',
    'temperature': '--',
    'Sand': '-.',
    'Silt': ':',
    'Clay': '-',
}


def build_model(model_str, cfg):
    if model_str == 'lstm':
        model = Base_LSTM(cfg).to(cfg.device)
        path = '../model_save/lstm/chamber_all_baseline_ynorm.pth'
    elif model_str == 'lstm_alphaearth':
        model = LSTM_AlphaEarth_v2(cfg, use_spatial_attn=False).to(cfg.device)
        path = '../model_save/alpha/chamber_all_norm_allneg.pth'
    else:
        raise ValueError("model_str must be 'lstm' or 'lstm_alphaearth'")

    model.load_state_dict(torch.load(path, weights_only=True, map_location=cfg.device))
    model.eval()
    return model


def tensor_to_numpy(value):
    if isinstance(value, torch.Tensor):
        return value.detach().cpu().numpy()
    return np.asarray(value)


def denormalize_y(y_norm, dataset):
    y_mean = tensor_to_numpy(dataset.y_mean).squeeze()
    y_std = tensor_to_numpy(dataset.y_std).squeeze()
    return y_norm * y_std + y_mean


def predict_chamber_dataset(model, model_str, dataset, batch_size):
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=False)
    predictions = []

    with torch.no_grad():
        for batch_x, pixel_embs, all_years_embs, flag, _ in loader:
            batch_x = batch_x.to(config.device)
            if model_str == 'lstm':
                _, pred = model(batch_x)
            else:
                pixel_embs = pixel_embs.to(config.device)
                all_years_embs = all_years_embs.to(config.device)
                flag = flag.to(config.device)
                _, pred = model(batch_x, pixel_embs, all_years_embs, flag)

            pred = pred.detach().cpu().numpy()
            predictions.append(pred.reshape(pred.shape[0], -1))

    pred_norm = np.concatenate(predictions, axis=0)
    return denormalize_y(pred_norm, dataset)


def r2_score_np(y_true, y_pred):
    mask = np.isfinite(y_true) & np.isfinite(y_pred)
    if mask.sum() < 2:
        return np.nan

    y_true = y_true[mask]
    y_pred = y_pred[mask]
    ss_tot = np.sum((y_true - np.mean(y_true)) ** 2)
    if np.isclose(ss_tot, 0.0):
        return np.nan

    ss_res = np.sum((y_true - y_pred) ** 2)
    return 1.0 - ss_res / ss_tot


def site_key_to_lat_lon(site_key):
    lat, lon = site_key.split('_')
    return float(lat), float(lon)


def month_indices_from_sample(x_sample):
    return [time_feature_to_year_month(v)[1] for v in x_sample[:, 0]]


def compute_site_metrics(dataset, predictions_raw, min_obs):
    y_raw = tensor_to_numpy(dataset.y_data).reshape(len(dataset), -1)
    x_raw = tensor_to_numpy(dataset.x_data)

    site_values = defaultdict(lambda: {'obs': [], 'pred': [], 'months': []})
    for sample_idx, (site_key, _) in enumerate(dataset.samples):
        site_values[site_key]['obs'].append(y_raw[sample_idx])
        site_values[site_key]['pred'].append(predictions_raw[sample_idx])
        site_values[site_key]['months'].extend(month_indices_from_sample(x_raw[sample_idx]))

    site_metrics = []
    for site_key, values in site_values.items():
        obs = np.concatenate([np.asarray(v).reshape(-1) for v in values['obs']])
        pred = np.concatenate([np.asarray(v).reshape(-1) for v in values['pred']])
        mask = np.isfinite(obs) & np.isfinite(pred)
        if mask.sum() < min_obs:
            continue

        lat, lon = site_key_to_lat_lon(site_key)
        site_metrics.append({
            'site': site_key,
            'lat': lat,
            'lon': lon,
            'r2': r2_score_np(obs, pred),
            'n_obs': int(mask.sum()),
        })

    return [m for m in site_metrics if np.isfinite(m['r2'])]


def select_best_worst_cases(site_metrics):
    selected = []
    for region_name, in_region in regions.items():
        region_sites = [m for m in site_metrics if in_region(m['lat'])]
        if not region_sites:
            print(f"No valid sites found for region: {region_name}")
            continue

        best = max(region_sites, key=lambda item: item['r2']).copy()
        worst = min(region_sites, key=lambda item: item['r2']).copy()
        best['case_type'] = 'best'
        worst['case_type'] = 'worst'
        best['region'] = region_name
        worst['region'] = region_name
        selected.extend([best, worst])

    return selected


def monthly_obs_summary(dataset, site_key):
    y_raw = tensor_to_numpy(dataset.y_data).reshape(len(dataset), -1)
    x_raw = tensor_to_numpy(dataset.x_data)
    by_month = [[] for _ in range(12)]

    for sample_idx, (sample_site, _) in enumerate(dataset.samples):
        if sample_site != site_key:
            continue

        months = month_indices_from_sample(x_raw[sample_idx])
        obs = y_raw[sample_idx].reshape(-1)
        for month_idx, value in zip(months, obs):
            if np.isfinite(value):
                by_month[month_idx].append(value)

    means = np.full(12, np.nan)
    ses = np.full(12, np.nan)
    counts = np.zeros(12, dtype=int)
    for month_idx, values in enumerate(by_month):
        if not values:
            continue

        arr = np.asarray(values, dtype=float)
        counts[month_idx] = len(arr)
        means[month_idx] = np.nanmean(arr)
        if len(arr) > 1:
            ses[month_idx] = np.nanstd(arr, ddof=1) / np.sqrt(len(arr))
        else:
            ses[month_idx] = 0.0

    return means, ses, counts


def monthly_site_prediction_summary(dataset, predictions_raw, site_key):
    x_raw = tensor_to_numpy(dataset.x_data)
    by_month = [[] for _ in range(12)]

    for sample_idx, (sample_site, _) in enumerate(dataset.samples):
        if sample_site != site_key:
            continue

        months = month_indices_from_sample(x_raw[sample_idx])
        pred = predictions_raw[sample_idx].reshape(-1)
        for month_idx, value in zip(months, pred):
            if np.isfinite(value):
                by_month[month_idx].append(value)

    means = np.full(12, np.nan)
    counts = np.zeros(12, dtype=int)
    for month_idx, values in enumerate(by_month):
        if not values:
            continue
        arr = np.asarray(values, dtype=float)
        means[month_idx] = np.nanmean(arr)
        counts[month_idx] = len(arr)

    return means, counts


def monthly_site_driver_summary(dataset, site_key):
    x_raw = tensor_to_numpy(dataset.x_data)
    by_month = [[] for _ in range(12)]

    for sample_idx, (sample_site, _) in enumerate(dataset.samples):
        if sample_site != site_key:
            continue

        months = month_indices_from_sample(x_raw[sample_idx])
        driver_rows = x_raw[sample_idx, :, 3:3 + len(driver_names)]
        for month_idx, values in zip(months, driver_rows):
            values = np.asarray(values, dtype=float)
            if np.isfinite(values).any():
                by_month[month_idx].append(values)

    means = np.full((12, len(driver_names)), np.nan)
    counts = np.zeros(12, dtype=int)
    for month_idx, rows in enumerate(by_month):
        if not rows:
            continue
        arr = np.asarray(rows, dtype=float)
        means[month_idx] = np.nanmean(arr, axis=0)
        counts[month_idx] = len(arr)

    return means, counts


def nearest_half_degree_index(extrapolation_dataset, lat, lon):
    grid_lats = tensor_to_numpy(extrapolation_dataset.x_data[:, 0, 1])
    grid_lons = tensor_to_numpy(extrapolation_dataset.x_data[:, 0, 2])

    target_lat = -89.5 + np.round((lat - (-89.5)) / 0.5) * 0.5
    target_lon = -180.0 + np.round((lon - (-180.0)) / 0.5) * 0.5
    target_lat = np.clip(target_lat, -89.5, 90.0)
    target_lon = np.clip(target_lon, -180.0, 179.5)

    exact = np.where(
        np.isclose(grid_lats, target_lat, atol=1e-6)
        & np.isclose(grid_lons, target_lon, atol=1e-6)
    )[0]
    if exact.size:
        return int(exact[0]), float(target_lat), float(target_lon)

    distances = (grid_lats - lat) ** 2 + (grid_lons - lon) ** 2
    idx = int(np.nanargmin(distances))
    return idx, float(grid_lats[idx]), float(grid_lons[idx])


def predict_selected_grids(model, model_str, extrapolation_dataset, grid_indices, batch_size):
    ordered_indices = list(grid_indices)
    subset = Subset(extrapolation_dataset, ordered_indices)
    loader = DataLoader(subset, batch_size=batch_size, shuffle=False)
    predictions = []

    with torch.no_grad():
        for batch_x, pixel_embs, all_years_embs, flag in loader:
            batch_x = batch_x.to(config.device)
            if model_str == 'lstm':
                _, pred = model(batch_x)
            else:
                pixel_embs = pixel_embs.to(config.device)
                all_years_embs = all_years_embs.to(config.device)
                flag = flag.to(config.device)
                _, pred = model(batch_x, pixel_embs, all_years_embs, flag)

            pred = pred.detach().cpu().numpy()
            predictions.append(pred.reshape(pred.shape[0], -1))

    pred_norm = np.concatenate(predictions, axis=0)
    pred_raw = denormalize_y(pred_norm, extrapolation_dataset)
    return {grid_idx: pred_raw[i] for i, grid_idx in enumerate(ordered_indices)}


def driver_name_to_index(name):
    normalized = name.lower().replace(' ', '_')
    normalized_lookup = {
        driver_name.lower().replace(' ', '_'): idx
        for idx, driver_name in enumerate(driver_names)
    }
    return normalized_lookup[normalized]


def scaled_driver_series(values):
    values = np.asarray(values, dtype=float)
    finite = values[np.isfinite(values)]
    if finite.size == 0:
        return np.full_like(values, np.nan, dtype=float)

    std = np.nanstd(finite)
    if np.isclose(std, 0.0):
        return np.zeros_like(values, dtype=float)

    return (values - np.nanmean(finite)) / std


def plot_case(
    case,
    alpha_grid_prediction,
    lstm_grid_prediction,
    alpha_site_prediction,
    lstm_site_prediction,
    obs_mean,
    obs_se,
    obs_count,
    driver_values,
    output_dir,
):
    months = np.arange(1, 13)
    fig, axes = plt.subplots(
        2,
        1,
        figsize=(10, 7),
        sharex=True,
        gridspec_kw={'height_ratios': [3.0, 1.5]},
    )
    ax_y, ax_driver = axes

    ax_y.plot(
        months,
        alpha_grid_prediction,
        marker=model_styles['alpha']['marker'],
        linewidth=2,
        linestyle='-',
        color=model_styles['alpha']['color'],
        label=f"{model_styles['alpha']['label']} grid prediction (2020)",
    )
    ax_y.plot(
        months,
        alpha_site_prediction,
        marker=model_styles['alpha']['marker'],
        markerfacecolor='white',
        linewidth=1.8,
        linestyle='--',
        color=model_styles['alpha']['color'],
        label=f"{model_styles['alpha']['label']} site prediction monthly mean",
    )
    ax_y.plot(
        months,
        lstm_grid_prediction,
        marker=model_styles['lstm']['marker'],
        linewidth=2,
        linestyle='-',
        color=model_styles['lstm']['color'],
        label=f"{model_styles['lstm']['label']} grid prediction (2020)",
    )
    ax_y.plot(
        months,
        lstm_site_prediction,
        marker=model_styles['lstm']['marker'],
        markerfacecolor='white',
        linewidth=1.8,
        linestyle='--',
        color=model_styles['lstm']['color'],
        label=f"{model_styles['lstm']['label']} site prediction monthly mean",
    )
    ax_y.errorbar(
        months,
        obs_mean,
        yerr=obs_se,
        fmt='D',
        markersize=5,
        color='black',
        ecolor='gray',
        elinewidth=1,
        capsize=3,
        label='Historical site obs monthly mean +/- SE',
    )
    ax_y.axhline(0, color='0.35', linewidth=0.8, linestyle='--')
    ax_y.set_ylabel(r'CH$_4$ flux (mg m$^{-2}$ day$^{-1}$)')
    ax_y.grid(True, linestyle='--', alpha=0.35)
    ax_y.legend(loc='best', fontsize=9)

    title = (
        f"{case['region'].title()} {case['case_type'].title()} Case | "
        f"site {case['site']} -> grid ({case['grid_lat']:.1f}, {case['grid_lon']:.1f})\n"
        f"site R2={case['r2']:.3f}, observed points={case['n_obs']}"
    )
    ax_y.set_title(title, fontsize=12)

    driver_series = []
    static_driver_names = []
    for driver_name in case_driver_names:
        idx = driver_name_to_index(driver_name)
        raw_values = driver_values[:, idx]
        scaled_values = scaled_driver_series(raw_values)
        if np.nanstd(raw_values) < 1e-12:
            static_driver_names.append(driver_name)
        driver_series.append((driver_name, raw_values, scaled_values))

    static_offsets = {}
    if static_driver_names:
        offsets = np.linspace(-0.18, 0.18, len(static_driver_names))
        static_offsets = dict(zip(static_driver_names, offsets))

    for driver_name, raw_values, scaled_values in driver_series:
        if driver_name in static_offsets:
            scaled_values = scaled_values + static_offsets[driver_name]
            label = f"{driver_name} static (mean={np.nanmean(raw_values):.3g})"
        else:
            label = f"{driver_name} (mean={np.nanmean(raw_values):.3g})"

        ax_driver.plot(
            months,
            scaled_values,
            marker=driver_markers[driver_name],
            linestyle=driver_linestyles[driver_name],
            linewidth=1.3,
            markersize=5,
            label=label,
        )

    ax_driver.set_xlabel('Month in 2020')
    ax_driver.set_ylabel('Selected drivers\nz-score')
    ax_driver.set_xticks(months)
    ax_driver.grid(True, linestyle='--', alpha=0.35)
    ax_driver.legend(loc='upper center', bbox_to_anchor=(0.5, -0.28), ncol=3, fontsize=8)
    if static_driver_names:
        ax_driver.text(
            0.01,
            0.97,
            'Static drivers are slightly offset so overlapping Sand/Silt/Clay lines are visible.',
            transform=ax_driver.transAxes,
            ha='left',
            va='top',
            fontsize=8,
            color='0.25',
        )

    for month, count in zip(months, obs_count):
        if count > 0:
            ax_y.text(month, obs_mean[month - 1], f'n={count}', fontsize=7, ha='center', va='bottom')

    fig.tight_layout()
    safe_site = case['site'].replace('-', 'm').replace('.', 'p')
    save_path = os.path.join(
        output_dir,
        f"{case['region']}_{case['case_type']}_{safe_site}_timeseries.png",
    )
    fig.savefig(save_path, dpi=300, bbox_inches='tight')
    plt.close(fig)
    return save_path


def write_selected_cases(cases, output_dir):
    save_path = os.path.join(output_dir, 'selected_cases.csv')
    fields = [
        'region', 'case_type', 'site', 'lat', 'lon', 'r2', 'n_obs',
        'grid_idx', 'grid_lat', 'grid_lon', 'plot_path'
    ]
    with open(save_path, 'w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        for case in cases:
            writer.writerow({field: case.get(field, '') for field in fields})
    return save_path


def write_monthly_case_data(cases, output_dir):
    save_path = os.path.join(output_dir, 'case_monthly_timeseries.csv')
    fields = [
        'region', 'case_type', 'site', 'grid_lat', 'grid_lon', 'month',
        'grid_ch4_prediction_2020', 'alpha_grid_ch4_prediction_2020',
        'lstm_grid_ch4_prediction_2020',
        'alpha_site_ch4_prediction_monthly_mean',
        'lstm_site_ch4_prediction_monthly_mean',
        'site_obs_monthly_mean', 'site_obs_se', 'site_obs_count',
        'site_driver_count'
    ]
    fields += [f'site_driver_{name}' for name in driver_names]
    fields += [f'grid_driver_{name}' for name in driver_names]
    fields += [f'driver_diff_grid_minus_site_{name}' for name in driver_names]

    with open(save_path, 'w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        for case in cases:
            for month_idx in range(12):
                row = {
                    'region': case['region'],
                    'case_type': case['case_type'],
                    'site': case['site'],
                    'grid_lat': case['grid_lat'],
                    'grid_lon': case['grid_lon'],
                    'month': month_idx + 1,
                    'grid_ch4_prediction_2020': case['grid_prediction'][month_idx],
                    'alpha_grid_ch4_prediction_2020': case['grid_prediction'][month_idx],
                    'lstm_grid_ch4_prediction_2020': case['lstm_grid_prediction'][month_idx],
                    'alpha_site_ch4_prediction_monthly_mean': case['alpha_site_prediction'][month_idx],
                    'lstm_site_ch4_prediction_monthly_mean': case['lstm_site_prediction'][month_idx],
                    'site_obs_monthly_mean': case['obs_mean'][month_idx],
                    'site_obs_se': case['obs_se'][month_idx],
                    'site_obs_count': int(case['obs_count'][month_idx]),
                    'site_driver_count': int(case['site_driver_count'][month_idx]),
                }
                for driver_name in driver_names:
                    idx = driver_name_to_index(driver_name)
                    site_value = case['site_driver_values'][month_idx, idx]
                    grid_value = case['driver_values'][month_idx, idx]
                    row[f'site_driver_{driver_name}'] = site_value
                    row[f'grid_driver_{driver_name}'] = grid_value
                    row[f'driver_diff_grid_minus_site_{driver_name}'] = grid_value - site_value
                writer.writerow(row)

    return save_path


def run_case_analysis(model_str, year, output_dir, batch_size, min_obs):
    os.makedirs(output_dir, exist_ok=True)

    print("Loading AlphaEarth and LSTM models.")
    alpha_model = build_model('lstm_alphaearth', config)
    lstm_model = build_model('lstm', config)

    print("Loading ChamberAllDataset task_type='all' for site-level performance.")
    chamber_dataset = ChamberAllDataset(config, mode='train', task_type='all')
    print("Predicting chamber site time series for both models.")
    alpha_chamber_predictions = predict_chamber_dataset(
        alpha_model,
        'lstm_alphaearth',
        chamber_dataset,
        batch_size,
    )
    lstm_chamber_predictions = predict_chamber_dataset(
        lstm_model,
        'lstm',
        chamber_dataset,
        batch_size,
    )
    selection_chamber_predictions = (
        alpha_chamber_predictions
        if model_str == 'lstm_alphaearth'
        else lstm_chamber_predictions
    )
    site_metrics = compute_site_metrics(chamber_dataset, selection_chamber_predictions, min_obs=min_obs)
    selected_cases = select_best_worst_cases(site_metrics)

    if not selected_cases:
        raise RuntimeError("No valid best/worst cases were selected. Try lowering --min_obs.")

    print(f"Selected {len(selected_cases)} cases:")
    for case in selected_cases:
        print(
            f"  {case['region']:10s} {case['case_type']:5s} "
            f"site={case['site']} R2={case['r2']:.3f} n={case['n_obs']}"
        )

    print(f"Loading {year} half-degree extrapolation data.")
    extrapolation_dataset = HalfDegreeExtrapolation(config, year=year)
    extrapolation_dataset.x_mean = chamber_dataset.mean_vals
    extrapolation_dataset.x_std = chamber_dataset.std_vals
    extrapolation_dataset.y_mean = chamber_dataset.y_mean
    extrapolation_dataset.y_std = chamber_dataset.y_std
    grid_lats = tensor_to_numpy(extrapolation_dataset.x_data[:, 0, 1])
    grid_lons = tensor_to_numpy(extrapolation_dataset.x_data[:, 0, 2])
    print(
        f"Half-degree grid range: "
        f"lat [{np.nanmin(grid_lats):.1f}, {np.nanmax(grid_lats):.1f}], "
        f"lon [{np.nanmin(grid_lons):.1f}, {np.nanmax(grid_lons):.1f}]"
    )

    grid_indices = []
    for case in selected_cases:
        grid_idx, grid_lat, grid_lon = nearest_half_degree_index(
            extrapolation_dataset,
            case['lat'],
            case['lon'],
        )
        case['grid_idx'] = grid_idx
        case['grid_lat'] = grid_lat
        case['grid_lon'] = grid_lon
        grid_indices.append(grid_idx)

    unique_grid_indices = list(dict.fromkeys(grid_indices))
    alpha_grid_predictions = predict_selected_grids(
        alpha_model,
        'lstm_alphaearth',
        extrapolation_dataset,
        unique_grid_indices,
        batch_size,
    )
    lstm_grid_predictions = predict_selected_grids(
        lstm_model,
        'lstm',
        extrapolation_dataset,
        unique_grid_indices,
        batch_size,
    )

    for case in selected_cases:
        obs_mean, obs_se, obs_count = monthly_obs_summary(chamber_dataset, case['site'])
        alpha_site_prediction, alpha_site_prediction_count = monthly_site_prediction_summary(
            chamber_dataset,
            alpha_chamber_predictions,
            case['site'],
        )
        lstm_site_prediction, lstm_site_prediction_count = monthly_site_prediction_summary(
            chamber_dataset,
            lstm_chamber_predictions,
            case['site'],
        )
        site_driver_values, site_driver_count = monthly_site_driver_summary(chamber_dataset, case['site'])
        driver_values = tensor_to_numpy(extrapolation_dataset.x_data[case['grid_idx'], :, 3:20])

        case['obs_mean'] = obs_mean
        case['obs_se'] = obs_se
        case['obs_count'] = obs_count
        case['alpha_site_prediction'] = alpha_site_prediction
        case['lstm_site_prediction'] = lstm_site_prediction
        case['alpha_site_prediction_count'] = alpha_site_prediction_count
        case['lstm_site_prediction_count'] = lstm_site_prediction_count
        case['site_driver_values'] = site_driver_values
        case['site_driver_count'] = site_driver_count
        case['driver_values'] = driver_values
        case['grid_prediction'] = alpha_grid_predictions[case['grid_idx']]
        case['lstm_grid_prediction'] = lstm_grid_predictions[case['grid_idx']]
        case['plot_path'] = plot_case(
            case,
            case['grid_prediction'],
            case['lstm_grid_prediction'],
            case['alpha_site_prediction'],
            case['lstm_site_prediction'],
            obs_mean,
            obs_se,
            obs_count,
            driver_values,
            output_dir,
        )
        print(f"Saved plot: {case['plot_path']}")

    selected_path = write_selected_cases(selected_cases, output_dir)
    monthly_path = write_monthly_case_data(selected_cases, output_dir)
    print(f"Saved selected case table: {selected_path}")
    print(f"Saved monthly case data: {monthly_path}")


def parse_args():
    parser = argparse.ArgumentParser(
        description='Select best/worst chamber sites by R2 and plot 2020 upscaled grid time series.'
    )
    parser.add_argument('--model', default='lstm_alphaearth', choices=['lstm', 'lstm_alphaearth'])
    parser.add_argument('--year', default=2020, type=int)
    parser.add_argument('--output_dir', default='case_analysis_plots')
    parser.add_argument('--batch_size', default=128, type=int)
    parser.add_argument('--min_obs', default=6, type=int, help='Minimum finite monthly observations per site.')
    return parser.parse_args()


if __name__ == '__main__':
    args = parse_args()
    run_case_analysis(
        model_str=args.model,
        year=args.year,
        output_dir=args.output_dir,
        batch_size=args.batch_size,
        min_obs=args.min_obs,
    )
