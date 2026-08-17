from alpha_earth import LSTM_AlphaEarth_v2, LSTM_AlphaEarth_v3, Base_LSTM
import torch
import torch.nn as nn
from dataset import ChamberAllDataset, HalfDegreeExtrapolation
from config import Config
import csv
import os
import numpy as np
import matplotlib.pyplot as plt
import cartopy.crs as ccrs
import cartopy.feature as cfeature

driver_names = [
    'clelev', 'Clay', 'Sand', 'Silt', 'cltveg', 'Ph', 'Bd',
    'vegetation_type_11', 'climatetype', 'SOC', 'ch4_concentration',
    'ko2_concentration', 'precipitation', 'solar_radiation',
    'temperature', 'vapor_pressure', 'soil_moisture'
]

VEGETATION_TYPE_DRIVER = 'vegetation_type_11'
NUM_VEGETATION_TYPES = 12


def build_half_degree_map(values, lat, lon):
    global_map = np.full((360, 720), np.nan)
    lat_indices = np.round((lat - (-89.5)) / 0.5).astype(int)
    lon_indices = np.round((lon - (-180.0)) / 0.5).astype(int)

    valid = (
        (lat_indices >= 0)
        & (lat_indices < global_map.shape[0])
        & (lon_indices >= 0)
        & (lon_indices < global_map.shape[1])
    )
    global_map[lat_indices[valid], lon_indices[valid]] = values[valid]
    return global_map


def plot_half_degree_map(values, lat, lon, title, colorbar_label, save_path, cmap='viridis'):
    plot_values = np.asarray(values, dtype=float).copy()
    plot_values[~np.isfinite(plot_values)] = np.nan
    finite_values = plot_values[np.isfinite(plot_values)]
    if finite_values.size == 0:
        print(f"Skip {title}: no finite values to plot.")
        return None

    global_map = build_half_degree_map(plot_values, lat, lon)
    vmin, vmax = np.nanpercentile(finite_values, [2, 98])
    if np.isclose(vmin, vmax):
        vmin, vmax = None, None

    lon_centers = np.arange(-180.0, 180.0, 0.5)
    lat_centers = np.arange(-89.5, 90.5, 0.5)

    fig = plt.figure(figsize=(14, 7))
    ax = plt.axes(projection=ccrs.Robinson())
    ax.coastlines(resolution='110m', linewidth=0.5)
    ax.add_feature(cfeature.BORDERS, linewidth=0.3, linestyle=':')

    mesh = ax.pcolormesh(
        lon_centers,
        lat_centers,
        global_map,
        transform=ccrs.PlateCarree(),
        cmap=cmap,
        vmin=vmin,
        vmax=vmax,
        shading='nearest',
    )

    cbar = plt.colorbar(mesh, ax=ax, orientation='horizontal', pad=0.05, shrink=0.6, aspect=40)
    cbar.set_label(colorbar_label, fontsize=12)
    plt.title(title, fontsize=14, pad=10)
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    plt.close(fig)
    return global_map


def plot_driver_annual_mean_maps(extrapolation_dataset, output_dir='drivers_plots'):
    os.makedirs(output_dir, exist_ok=True)

    x_data = extrapolation_dataset.x_data
    lat = x_data[:, 0, 1].numpy()
    lon = x_data[:, 0, 2].numpy()
    driver_values = x_data[:, :, 3:3 + len(driver_names)].numpy()

    if driver_values.shape[-1] != len(driver_names):
        raise ValueError(f"Expected {len(driver_names)} drivers, got {driver_values.shape[-1]}")

    annual_driver_means = np.nanmean(driver_values, axis=1)
    driver_maps = {}

    for feature_idx, feature_name in enumerate(driver_names):
        annual_mean = annual_driver_means[:, feature_idx]
        safe_name = feature_name.replace(' ', '_').replace('/', '_')
        save_path = os.path.join(
            output_dir,
            f'annual_mean_{feature_idx + 1:02d}_{safe_name}_{extrapolation_dataset.year}.png'
        )
        driver_maps[feature_name] = plot_half_degree_map(
            annual_mean,
            lat,
            lon,
            title=f'Annual Mean Map of {feature_name} - {extrapolation_dataset.year}',
            colorbar_label=f'Annual mean {feature_name}',
            save_path=save_path,
            cmap='viridis',
        )
        print(f"Driver map saved to: {save_path}")

    return driver_maps


def plot_vegetation_type_ch4_bars(
    extrapolation_dataset,
    annual_emission_Tg,
    model_str,
    output_dir='vegetation_type_plots',
):
    os.makedirs(output_dir, exist_ok=True)

    vegetation_feature_idx = 3 + driver_names.index(VEGETATION_TYPE_DRIVER)
    vegetation_values = extrapolation_dataset.x_data[:, 0, vegetation_feature_idx].numpy()
    annual_emission_Tg = np.asarray(annual_emission_Tg, dtype=float).reshape(-1)

    if vegetation_values.shape[0] != annual_emission_Tg.shape[0]:
        raise ValueError(
            "Vegetation type and CH4 budget arrays must have the same number of grid points: "
            f"{vegetation_values.shape[0]} vs {annual_emission_Tg.shape[0]}"
        )

    finite_mask = np.isfinite(vegetation_values) & np.isfinite(annual_emission_Tg)
    vegetation_codes = np.full(vegetation_values.shape, np.nan, dtype=float)
    vegetation_codes[finite_mask] = np.rint(vegetation_values[finite_mask])

    observed_codes = vegetation_codes[finite_mask].astype(int)
    if observed_codes.size == 0:
        print("Skip vegetation type CH4 bar chart: no finite vegetation type values.")
        return None, None

    if observed_codes.min() >= 1 and observed_codes.max() <= NUM_VEGETATION_TYPES:
        vegetation_types = np.arange(1, NUM_VEGETATION_TYPES + 1)
    else:
        vegetation_types = np.arange(NUM_VEGETATION_TYPES)

    rows = []
    net_totals = []
    grid_counts = []

    for vegetation_type in vegetation_types:
        type_mask = finite_mask & (vegetation_codes == vegetation_type)
        type_values = annual_emission_Tg[type_mask]
        net_total = np.sum(type_values)
        gross_sink = np.sum(type_values[type_values < 0])
        gross_source = np.sum(type_values[type_values > 0])

        rows.append({
            'vegetation_type': int(vegetation_type),
            'grid_count': int(type_mask.sum()),
            'net_Tg_CH4_yr': net_total,
            'gross_sink_Tg_CH4_yr': gross_sink,
            'gross_source_Tg_CH4_yr': gross_source,
        })
        net_totals.append(net_total)
        grid_counts.append(int(type_mask.sum()))

    csv_path = os.path.join(
        output_dir,
        f'vegetation_type_ch4_budget_{model_str}_{extrapolation_dataset.year}.csv',
    )
    with open(csv_path, 'w', newline='') as csvfile:
        fieldnames = [
            'vegetation_type',
            'grid_count',
            'net_Tg_CH4_yr',
            'gross_sink_Tg_CH4_yr',
            'gross_source_Tg_CH4_yr',
        ]
        writer = csv.DictWriter(csvfile, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            writer.writerow(row)

    net_totals = np.asarray(net_totals)
    plot_totals = np.abs(net_totals)
    labels = [str(int(vegetation_type)) for vegetation_type in vegetation_types]
    colors = np.where(net_totals < 0, '#4C78A8', '#F58518')

    fig, ax = plt.subplots(figsize=(11, 6))
    ax.bar(labels, plot_totals, color=colors)
    ax.set_xlabel('Vegetation type', fontsize=12)
    ax.set_ylabel(r'$-\mathrm{Net\ CH_4}$ budget (Tg $\mathrm{CH_4}$ yr$^{-1}$)', fontsize=12)
    ax.set_title(
        f'Global CH4 Budget by Vegetation Type - {extrapolation_dataset.year}\n'
        f'Model: {model_str.upper()} | Bar height shows uptake magnitude',
        fontsize=14,
        pad=10,
    )
    ax.grid(axis='y', linestyle=':', linewidth=0.6, alpha=0.7)

    for idx, (total, count) in enumerate(zip(plot_totals, grid_counts)):
        if count == 0:
            ax.text(idx, 0, '0 grids', ha='center', va='bottom', fontsize=8, rotation=90)

    fig.tight_layout()
    save_path = os.path.join(
        output_dir,
        f'vegetation_type_ch4_budget_{model_str}_{extrapolation_dataset.year}.png',
    )
    fig.savefig(save_path, dpi=300, bbox_inches='tight')
    plt.close(fig)

    print(f"Vegetation type CH4 bar chart saved to: {save_path}")
    print(f"Vegetation type CH4 summary saved to: {csv_path}")
    return save_path, csv_path


def extrapolation(model_str, config):
    base_model = None
    if model_str == 'lstm':
        model_builder = lambda: Base_LSTM(config)
        path_template = '../model_save/lstm/chamber_all_baseline.pth'
    elif model_str == 'lstm_alphaearth':
        model_builder = lambda: LSTM_AlphaEarth_v2(config, use_spatial_attn=False)
        path_template = '../model_save/alpha/chamber_all_norm_allneg.pth'
    elif model_str == 'lstm_alphaearth_v3':
        model_builder = lambda: LSTM_AlphaEarth_v3(config, use_spatial_attn=False)
        path_template = '../model_save/alpha/chamber_all_base_alpha_005deg_residual.pth'
        base_model = Base_LSTM(config).to(config.device)
        base_model.load_state_dict(torch.load(
            '../model_save/lstm/chamber_all_baseline.pth',
            map_location=config.device,
            weights_only=True,
        ))
        base_model.eval()
    else:
        raise ValueError("model_str must be 'lstm', 'lstm_alphaearth', or 'lstm_alphaearth_v3'")
    
    model = model_builder().to(config.device)
    path = path_template
    model.load_state_dict(torch.load(path, map_location=config.device, weights_only=True))

    train_dataset = ChamberAllDataset(config, mode='train', task_type='all')
    extrapolation_dataset = HalfDegreeExtrapolation(config, year=2020)
    extrapolation_dataset.x_mean = train_dataset.mean_vals
    extrapolation_dataset.x_std = train_dataset.std_vals
    # plot_driver_annual_mean_maps(extrapolation_dataset, output_dir='drivers_plots')
    # exit()
    extrapolation_loader = torch.utils.data.DataLoader(extrapolation_dataset, batch_size=128, shuffle=False)

    model.eval()
    all_preds = []
    all_deltas = []

    with torch.no_grad():
        for idx, (batch_x, pixel_emb, all_years_embs, flag) in enumerate(extrapolation_loader):
                if model_str == 'lstm':
                    batch_x = batch_x.to(config.device)
                    _, prediction = model(batch_x)
                    prediction = prediction.cpu().numpy()
                    prediction = (prediction * train_dataset.y_std) + train_dataset.y_mean
                elif model_str == 'lstm_alphaearth_v3':
                    batch_x = batch_x.to(config.device)
                    pixel_emb = pixel_emb.to(config.device)
                    _, base_prediction = base_model(batch_x)
                    _, delta = model(base_prediction, pixel_emb)
                    prediction = base_prediction + delta
                    prediction = prediction.cpu().numpy()
                    all_deltas.append(delta.cpu().numpy() * train_dataset.y_std)
                    prediction = (prediction * train_dataset.y_std) + train_dataset.y_mean
                else:
                    batch_x = batch_x.to(config.device)
                    pixel_emb = pixel_emb.to(config.device)
                    all_years_embs = all_years_embs.to(config.device)
                    flag = flag.to(config.device)
                    _, prediction = model(batch_x, pixel_emb, all_years_embs, flag)
                    prediction = prediction.cpu().numpy()
                    prediction = (prediction * train_dataset.y_std) + train_dataset.y_mean
                all_preds.append(prediction)
    all_preds = np.concatenate(all_preds, axis=0)

    if all_deltas:
        delta = np.concatenate(all_deltas, axis=0)
        annual_delta = delta.mean(axis=1)
        print(
            "V3 annual residual |delta| "
            f"mean={np.mean(np.abs(annual_delta)):.6f}, "
            f"p95={np.quantile(np.abs(annual_delta), 0.95):.6f}, "
            f"max={np.max(np.abs(annual_delta)):.6f} mg m-2 day-1"
        )

    lat = extrapolation_dataset.x_data[:, 0, 1].numpy()
    lon = extrapolation_dataset.x_data[:, 0, 2].numpy()
    print(f"预测结果形状: {all_preds.shape}, 纬度形状: {lat.shape}, 经度形状: {lon.shape}")

    if all_preds.ndim > 1 and all_preds.shape[1] > 1:
        mean_flux = all_preds.mean(axis=1)
    else:
        mean_flux = all_preds.reshape(-1) 
    
    print(f"平均预测值范围: {mean_flux.min():.4f} - {mean_flux.max():.4f}")
    # 提取正负格点的通量
    neg_fluxes = mean_flux[mean_flux < 0]
    pos_fluxes = mean_flux[mean_flux >= 0]

    print(f"--- 空间外推统计诊断 ---")
    print(f"负值格点平均强度: {neg_fluxes.mean():.4f} mg m-2 day-1")
    print(f"正值格点平均强度: {pos_fluxes.mean():.4f} mg m-2 day-1")

    # 查看未加权的纯数学算术平均值
    print(f"全网格未加权均值: {mean_flux.mean():.4f} mg m-2 day-1")
    print(f"负值格点数量: {sum(mean_flux <= 0)}")
    print(f"正值格点数量: {sum(mean_flux > 0)}")

    # ==========================================
    # 2. 面积加权计算 Global Estimation (Tg CH4/yr)
    # ==========================================
    R = 6371000.0  # 地球半径 (米)
    d_lat = 0.5 * np.pi / 180.0
    d_lon = 0.5 * np.pi / 180.0
    lat_rad = lat * np.pi / 180.0

    # 计算每个 0.5 度网格的实际面积 (平方米)
    # 严谨的球面梯形面积公式
    area_m2 = (R ** 2) * d_lon * (np.sin(lat_rad + d_lat / 2) - np.sin(lat_rad - d_lat / 2))

    # 单位换算: Flux (mg m-2 day-1) * Area (m2) * 365 (days) * 1e-15 (mg -> Tg)
    annual_emission_Tg = mean_flux * area_m2 * 365 * 1e-15
    global_estimation = np.sum(annual_emission_Tg)
    if model_str == 'lstm_alphaearth':
        plot_vegetation_type_ch4_bars(
            extrapolation_dataset,
            annual_emission_Tg,
            model_str,
        )

    print(f"格点数量: {len(mean_flux)}")
    print(f"Global CH4 Estimation ({extrapolation_dataset.year}): {global_estimation:.2f} Tg CH4/yr")
    pure_sink_Tg = np.sum(annual_emission_Tg[annual_emission_Tg < 0])
    pure_source_Tg = np.sum(annual_emission_Tg[annual_emission_Tg > 0])

    print(f"模型预测的全球纯土壤吸收 (Gross Sink): {pure_sink_Tg:.2f} Tg CH4/yr")
    print(f"模型误判/产生的全球空间排放 (Gross Source): {pure_source_Tg:.2f} Tg CH4/yr")
    print(f"净全局预算 (Net Budget): {pure_sink_Tg + pure_source_Tg:.2f} Tg CH4/yr")

    # exit()
    # ==========================================
    # 3. 空间重构与绘制全球地图
    # ==========================================
    # 创建 360 x 720 的 NaN 空地图底板
    global_map = np.full((360, 720), np.nan)

    # 之前打印的 TEM 坐标标准：Lat [-89.5, 90.0], Lon [-180.0, 179.5]
    # 我们利用这个起点，将 Lat/Lon 映射为矩阵中的行列索引
    # +89.5 将纬度从 -89.5 映射到 0，然后除以 0.5 得到索引
    lat_indices = np.round((lat - (-89.5)) / 0.5).astype(int)
    lon_indices = np.round((lon - (-180.0)) / 0.5).astype(int)

    # 将一维结果填入二维地图 (注意纬度翻转，矩阵的 0 行通常是北纬 90 度，所以画图时要设置 origin='lower')
    global_map[lat_indices, lon_indices] = mean_flux

    # 画图
    fig = plt.figure(figsize=(14, 7))
    # 使用 Robinson 投影（科学地图中非常通用的全球投影）
    ax = plt.axes(projection=ccrs.Robinson())
    
    # 叠加海岸线和国界
    ax.coastlines(resolution='110m', linewidth=0.5)
    ax.add_feature(cfeature.BORDERS, linewidth=0.3, linestyle=':')

    lon_centers = np.arange(-180.0, 180.0, 0.5)
    lat_centers = np.arange(-89.5, 90.5, 0.5)

    # 将经纬度矩阵画在地图上，设置颜色映射和值域
    # vmin 和 vmax 你可以根据实际预测分布调整 (比如 vmax=50 避免极值拉爆 colorbar)
    mesh = ax.pcolormesh(
        lon_centers,
        lat_centers, 
        global_map, 
        transform=ccrs.PlateCarree(),
        cmap='Blues_r', 
        vmin=np.nanpercentile(mean_flux, 2),   # 截断最低 2% 的极端值
        vmax=np.nanpercentile(mean_flux, 98),  # 截断最高 2% 的极端值
        shading='nearest',
    )

    cbar = plt.colorbar(mesh, ax=ax, orientation='horizontal', pad=0.05, shrink=0.6, aspect=40)
    cbar.set_label(r'$\mathrm{CH_4\ Flux\ (mg\ m^{-2}\ day^{-1})}$', fontsize=12)
    
    plt.title(f'Global CH4 Flux Estimation - {extrapolation_dataset.year}\n'
              f'Model: {model_str.upper()} | Total Budget: {global_estimation:.2f} Tg CH4/yr', 
              fontsize=14, pad=10)
    
    output_dir = 'extrapolation_maps'
    os.makedirs(output_dir, exist_ok=True)
    save_path = os.path.join(
        output_dir,
        f'Global_CH4_Map_{model_str}_{extrapolation_dataset.year}.png',
    )
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    print(f"世界地图已保存至: {save_path}")
    plt.show()
    plt.close(fig)

    return global_estimation, global_map

# extrapolation('lstm_alphaearth', Config())
config = Config()
base_budget, base_map = extrapolation('lstm', config)
residual_budget, residual_map = extrapolation('lstm_alphaearth_v3', config)

difference = residual_map - base_map
valid = np.isfinite(difference)
print(
    "V3 - Base annual map difference: "
    f"mean={np.mean(difference[valid]):.6f}, "
    f"max_abs={np.max(np.abs(difference[valid])):.6f} mg m-2 day-1; "
    f"budget difference={residual_budget - base_budget:.4f} Tg CH4/yr"
)
