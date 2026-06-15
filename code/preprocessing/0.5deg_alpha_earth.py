import xarray as xr
import time
import math
import pandas as pd
import ee
import rioxarray
import numpy as np
from scipy.spatial import cKDTree

def download_alpha_earth_embedding(year):
    ee.Authenticate()
    ee.Initialize(project='vital-effort-488617-c2')


    year = 2020
    aef_collection = ee.ImageCollection("GOOGLE/SATELLITE_EMBEDDING/V1/ANNUAL")
    aef_image = aef_collection.filter(ee.Filter.calendarRange(year, year, 'year')).mosaic()

    crs_transform_05 = [0.5, 0, -180.25, 0, -0.5, 90.25]
    resampled_image = aef_image.resample('bilinear')

    task = ee.batch.Export.image.toDrive(
        image=resampled_image,
        description=f'AlphaEarth_64D_Embedding_{year}_05deg_Bilinear',
        folder='Climate_Data_Exports',
        crs='EPSG:4326',
        crsTransform=crs_transform_05, 
        region=ee.Geometry.BBox(-180, -90, 180, 90),
        maxPixels=1e13
    )


    task.start()
    print(f"导出任务已提交！请稍后检查你的 Google Drive。")

    while task.active():
        print(f"state: {task.status()['state']}...")
        time.sleep(30)

    if task.status()['state'] == 'COMPLETED':
        print("Download done!")
    else:
        print("Error:", task.status().get('error_message', 'no detailed info'))


def process_downloaded_embedding(year=2020):

    print("正在加载 TEM 数据集...")
    tem = xr.open_dataset('../../Dataset/TEM_ch4_wetland_soilsink_1950_2020_mgm2day.nc4', engine="netcdf4")
    tem = tem.sortby('latitude') 

    std = tem['ch4_oxidation'].sel(year=2020) 

    land_mask = std.isel(month=0).notnull()
    print("landmask shape:", land_mask.shape)

    print(f"TEM 标准坐标范围: Lat [{float(tem.latitude.min())} 至 {float(tem.latitude.max())}], "
        f"Lon [{float(tem.longitude.min())} 至 {float(tem.longitude.max())}]")
    print(f"Mask 中的有效陆地格点数量: {int(land_mask.sum())} (预期目标: 62483)")


    print("\n正在读取 GeoTIFF Embedding 数据...")
    tiff_path = f'../../Dataset/AlphaEarth_64D_Embedding_{year}_05deg_Bilinear.tif'
    embedding = rioxarray.open_rasterio(tiff_path)

    embedding = embedding.rename({'x': 'longitude', 'y': 'latitude'})

    embedding = embedding.sortby('latitude').sortby('longitude')

    embedding_aligned = embedding.reindex_like(land_mask)

    embedding_masked = embedding_aligned.where(land_mask, np.nan)

    # 将维度调整为你的模型直接可用的格式：(latitude, longitude, band)
    # 即从 (64, 360, 720) 转换为 (360, 720, 64)
    final_array = embedding_masked.transpose('latitude', 'longitude', 'band').values

    print("\n========== 对齐结果验证 ==========")
    print(f"生成的 numpy 数组形状: {final_array.shape}")  # 预期: (360, 720, 64)

    # 验证任意一个 band（如第 0 维）上的有效点数量，看是否与你的 62483 完美匹配
    valid_cells_count = np.sum(~np.isnan(final_array[:, :, 0]))
    print(f"对齐 Mask 后，有效格点数量: {valid_cells_count}")

    if valid_cells_count == 62483:
        print("验证成功：有效格点数量与标准完全一致！")
    else:
        print(f"提示：有效格点数 ({valid_cells_count}) 与预期 (62483) 存在极小差异，请检查 Mask 基准定义。")

    land_mask_aligned = land_mask.transpose('latitude', 'longitude')
    missing_mask = land_mask_aligned.values & np.isnan(final_array[:, :, 0])
    y_idx, x_idx = np.where(missing_mask)

    for y, x in zip(y_idx, x_idx):
        lat = float(tem.latitude.values[y])
        lon = float(tem.longitude.values[x])
        print(f"Lat: {lat}, Lon: {lon}")

    valid_mask = ~np.isnan(final_array[:, :, 0])
    valid_y, valid_x = np.where(valid_mask)
    valid_features = final_array[valid_y, valid_x, :]  # 形状: (62477, 64)

    tree = cKDTree(list(zip(valid_y, valid_x)))

    distances, nearest_indices = tree.query(list(zip(y_idx, x_idx)))

    final_array[y_idx, x_idx, :] = valid_features[nearest_indices, :]

    final_valid_count = np.sum(~np.isnan(final_array[:, :, 0]))
    print(f"\n========== 终极修复验证 ==========")
    print(f'final shape: {final_array.shape}')
    print(f"填补后有效格点数量: {final_valid_count} (预期目标: 62483)")
    # 保存为 npy 文件
    save_path = f'../../Dataset/driver/AlphaEarth_Embedding_0.5deg_{year}.npy'
    np.save(save_path, final_array)
    print(f"文件已成功保存至: {save_path}")


# download_alpha_earth_embedding(2020)
process_downloaded_embedding(2020)
