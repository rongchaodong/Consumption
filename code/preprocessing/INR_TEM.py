import numpy as np
import pandas as pd
import xarray as xr

# static features
stat_dict = {}
stat_features = ['clelev', 'clay', 'sand', 'silt','cltveg', 'phh2o', 'topsoil_bulk_density', 'vegetation_type_11', 'climatetype', 'toc']
stat_files = ['clelev.nc', 'clfaotxt-clay.nc', 'clfaotxt-sand.nc', 'clfaotxt-silt.nc','cltveg.nc', 'phh2o.nc', 'topsoil_bulk_density.nc', 'vegetation_type_11.nc', 'climatetype.nc', 'toc.nc']
for i, feat in enumerate(stat_features):
    filename = f'..\..\Dataset\driver\{stat_files[i]}' 
    print(filename)
    feature = xr.open_dataset(filename)
    feature = feature[feat].values
    stat_dict[feat] = feature

# non-spatial features
ch4_dict, co2_dict = {}, {}
with open('..\..\Dataset\driver\ch4-1979-2025.txt', 'r') as f:
    for line in f:
        year, ch4 = line.split()
        ch4_dict[int(year)] = float(ch4)
with open('..\..\Dataset\driver\kco21979-2025.txt', 'r') as f:
    for line in f:
        year, co2 = line.split()
        co2_dict[int(year)] = float(co2)


tem = xr.open_dataset('../../Dataset/TEM_ch4_wetland_soilsink_1950_2020_mgm2day.nc4', engine="netcdf4")
tem = tem.sortby('latitude')
print(f"TEM original shape: {tem['ch4_oxidation'].shape}")  # (360, 720, 12, 71)


tem_data = tem['ch4_oxidation'].transpose('latitude', 'longitude', 'year', 'month')
print(f"TEM transposed shape: {tem_data.shape}")  # (360, 720, 71, 12)

lats = tem['latitude'].values
lons = tem['longitude'].values
lon_grid, lat_grid = np.meshgrid(lons, lats) # shape: (360, 720)

print(f"Latitude range: {lats.min()} to {lats.max()}, Longitude range: {lons.min()} to {lons.max()}")

lat_norm = (lat_grid - lat_grid.min()) / (lat_grid.max() - lat_grid.min()) * 2.0 - 1.0
lon_norm = (lon_grid - lon_grid.min()) / (lon_grid.max() - lon_grid.min()) * 2.0 - 1.0

lat_norm_flat = lat_norm.flatten()
lon_norm_flat = lon_norm.flatten()

years_tem = tem['year'].values.astype(int)  # 1950-2020
months_tem = tem['month'].values.astype(int)  # 1-12

tem_by_year = {}
for year in range(1950, 2021):
    year_idx = list(years_tem).index(year)
    year_data = tem_data[:, :, year_idx, :].values # (360, 720, 12)
    tem_by_year[year] = year_data
    # print(f"  Year {year}: shape {year_data.shape}")


mask_tem = np.full((360*720), False, dtype=bool)

for year, year_data in tem_by_year.items():
    flat_data = year_data.reshape(360*720, 12)
    year_mask = np.isnan(flat_data).any(axis=1)
    zero_mask = (flat_data == 0).all(axis=1)
    year_mask = year_mask | zero_mask
    mask_tem = mask_tem | year_mask

print(f"Total valid grids across all years: {np.sum(~mask_tem)}/{360*720}")

import os


input_vars = ['monthly_ecmwf_PREC', 'monthly_ecmwf_SOLR', 'monthly_ecmwf_TAIR', 'monthly_ecmwf_VAPR', 'monthly_LAI', 'monthly_NPP', 'monthly_soil'] 
input_vars_names = ['PREC', 'SOLR', 'TAIR', 'VAPR', 'LAI', 'NPP', 'soil'] 

output_dir = '../../data_processed/TEM/INR_Training'
os.makedirs(output_dir, exist_ok=True)

year_min, year_max = 1979, 2020
month_min, month_max = 1, 12

for year in range(1979, 2021):
    year_data = tem_by_year[year]
    X_data = []
    
    for feat in stat_features:
        feature = stat_dict[feat]  # shape: (360*720,)
        if len(feature.shape) == 1 and feature.shape[0] == 360*720:
            feature_monthly = np.repeat(feature[:, np.newaxis], 12, axis=1)  # shape: (360*720, 12)
        else: # shape: (360, 720,)
            feature = feature.flatten()[:360*720] 
            feature_monthly = np.repeat(feature[:, np.newaxis], 12, axis=1)
        X_data.append(feature_monthly)
    
    if year in ch4_dict:
        ch4_feature = np.full((360*720, 12), ch4_dict[year])
        X_data.append(ch4_feature)
    else:
        print(f"Warning: CH4 data not found for year {year}")
        continue
        
    if year in co2_dict:
        co2_feature = np.full((360*720, 12), co2_dict[year])
        X_data.append(co2_feature)
    else:
        print(f"Warning: CO2 data not found for year {year}")
        continue

    for i, var in enumerate(input_vars):
        if year > 2018:
            if 'monthly_ecmwf' in var:
                var = var.replace('monthly_ecmwf', 'monthly_ERA5') 
            elif 'LAI' in var or 'NPP' in var:
                var = var.replace('monthly', 'monthly_ERA5') 
            filename = f'..\..\Dataset\driver\{var}_{year}.nc'
        else:
            filename = f'..\..\Dataset\driver\{var}_{year}.nc'
        if os.path.exists(filename):
            var_data = xr.open_dataset(filename)
            var_data = var_data[input_vars_names[i]].values
            # var_data = np.nan_to_num(var_data, nan=0.0)
            
            var_data = var_data.reshape(360*720, 12)
            X_data.append(var_data)
        else:
            print(f"Warning: Input variable file not found: {filename}")
            exit(1)
    
    y_data = year_data.reshape(360*720, 12)
    X_data.append(y_data)
    X_stacked = np.stack(X_data, axis=-1) # shape: (360*720, 12, n_features)
    
    
    
    X_valid = X_stacked[~mask_tem]
    
    lat_valid = lat_norm_flat[~mask_tem]
    lon_valid = lon_norm_flat[~mask_tem]
    # print(f"  After mask - Input: {X_valid.shape}, Output: {y_valid.shape}")
    
    valid_input_mask = ~np.isnan(X_valid).any(axis=(1,2))
    # print(f"  Valid input mask sum: {np.sum(valid_input_mask)}")
    
    X_final = X_valid[valid_input_mask]
    lat_final = lat_valid[valid_input_mask]
    lon_final = lon_valid[valid_input_mask]
    # print(f"  After NaN filter - Input: {X_final.shape}, Output: {y_final.shape}")
    
    N_final = X_final.shape[0]
    norm_yr = (year - year_min) / (year_max - year_min) * 2.0 - 1.0
    
    X_inr_list = []
    Y_inr_list = []

    for m in range(12):
        norm_m = (m + 1 - month_min) / (month_max - month_min) * 2.0 - 1.0
        
        # shape: (N_final, 4)
        m_coords = np.stack([
            lat_final, 
            lon_final, 
            np.full(N_final, norm_yr), 
            np.full(N_final, norm_m)
        ], axis=-1)
        
        X_inr_list.append(m_coords)
        Y_inr_list.append(X_final[:, m, :])

    X_INR = np.concatenate(X_inr_list, axis=0) # shape: (N_final * 12, 4)
    Y_INR = np.concatenate(Y_inr_list, axis=0) # shape: (N_final * 12, num_features)
    
    print(f"{year}: INR X {X_INR.shape}, INR Features Y {Y_INR.shape}")
    
    input_file = os.path.join(output_dir, f'input_{year}.npy')
    output_file = os.path.join(output_dir, f'output_{year}.npy')

    np.save(input_file, X_INR)
    np.save(output_file, Y_INR)