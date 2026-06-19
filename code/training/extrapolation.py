from alpha_earth import LSTM_AlphaEarth_v2, Base_LSTM
import torch
import torch.nn as nn
from dataset import ChamberAllDataset, HalfDegreeExtrapolation
from config import Config
import numpy as np
import matplotlib.pyplot as plt
import cartopy.crs as ccrs
import cartopy.feature as cfeature

def extrapolation(model_str, config):
    if model_str == 'lstm':
        model_builder = lambda: Base_LSTM(config)
        path_template = '../model_save/lstm/chamber_all_baseline.pth'
    elif model_str == 'lstm_alphaearth':
        model_builder = lambda: LSTM_AlphaEarth_v2(config, use_spatial_attn=False)
        path_template = '../model_save/alpha/chamber_all_norm_allneg.pth'
    else:
        raise ValueError("model_str must be 'lstm' or 'lstm_alphaearth'")
    
    model = model_builder().to(config.device)
    path = path_template
    model.load_state_dict(torch.load(path, weights_only=True))

    train_dataset = ChamberAllDataset(config, mode='train', task_type='all')
    extrapolation_dataset = HalfDegreeExtrapolation(config, year=2020)
    extrapolation_dataset.x_mean = train_dataset.mean_vals
    extrapolation_dataset.x_std = train_dataset.std_vals
    extrapolation_loader = torch.utils.data.DataLoader(extrapolation_dataset, batch_size=128, shuffle=False)

    model.eval()
    all_preds = []

    with torch.no_grad():
        for idx, (batch_x, pixel_emb, all_years_embs, flag) in enumerate(extrapolation_loader):
                if model_str == 'lstm':
                    batch_x = batch_x.to(config.device)
                    _, prediction = model(batch_x)
                    prediction = prediction.cpu().numpy()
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
    
    save_path = f'Global_CH4_Map_{model_str}_{extrapolation_dataset.year}_norm_allneg.png'
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    print(f"世界地图已保存至: {save_path}")
    plt.show()

    return global_estimation, global_map


# extrapolation('lstm_alphaearth', Config())
extrapolation('lstm', Config())