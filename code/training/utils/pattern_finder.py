import numpy as np
import pandas as pd
import xarray as xr
import matplotlib.pyplot as plt
import re


chamber_data = pd.read_csv('..\..\Dataset\combined_chamber_data_Sep_12_2025_Youmi_Oh.csv')
chamber_data = chamber_data[['site_unique_id', 'wetland', 'lat', 'lon', 'FCH4_sample_year', 'FCH4_sample_month', 'FCH4_sample_day', 'FCH4_daily_mean', 'air_temp', 'FCH4_daily_n_spa', 'FCH4_daily_sd', 'FCH4_daily_n_tem']]
print(f"Original data shape: {chamber_data.shape}")
print(f"nan in sample day: {(chamber_data['FCH4_sample_day']==-9999).sum()}")
chamber_data = chamber_data[chamber_data['wetland'] == 'no'].copy()
print(f"After removing wetland data shape: {chamber_data.shape}")
chamber_data = chamber_data.drop(columns=['wetland'])
chamber_data = chamber_data[chamber_data['FCH4_sample_year'] != -9999].copy()
print(f"After removing invalid year data shape: {chamber_data.shape}")
chamber_data = chamber_data[chamber_data['FCH4_sample_month'] != -9999].copy()
print(f"After removing invalid month data shape: {chamber_data.shape}")
# chamber_data = chamber_data[chamber_data['FCH4_sample_day'] != -9999].copy()

print(f"nan in FCH4_daily_mean before: {chamber_data['FCH4_daily_mean'].isna().sum()}")

chamber_data['weight'] = chamber_data.apply(lambda row: (row['FCH4_daily_n_spa'] / np.sqrt(row['FCH4_daily_sd'])) if row['FCH4_daily_n_spa'] > 1 and row['FCH4_daily_sd'] > 0 else 1.0, axis=1)

chamber_data['weight'] = chamber_data.apply(lambda row: (row['FCH4_daily_n_tem'] / np.sqrt(row['FCH4_daily_sd'])) if row['FCH4_daily_n_tem'] > 1 and row['FCH4_daily_sd'] > 0 else 1.0, axis=1)

print("check nan in weight: ", chamber_data['weight'].isna().sum())

chamber_data.loc[chamber_data['air_temp'] == -9999, 'air_temp'] = np.nan
print(f"temp feature has {chamber_data['air_temp'].isna().sum()} nan values.")
print(f"nan in FCH4_daily_mean after: {chamber_data['FCH4_daily_mean'].isna().sum()}")
print(f"Filtered data shape: {chamber_data.shape}")

site_id = chamber_data['lat'].astype(str) + '_' + chamber_data['lon'].astype(str)
chamber_data['site_id'] = site_id
print("Chamber has", np.unique(site_id).shape, "consumption sites.")

print(f"nan in sample day: {(chamber_data['FCH4_sample_day']==-9999).sum()}")
time_stamp = pd.to_datetime(
    chamber_data[['FCH4_sample_year', 'FCH4_sample_month', 'FCH4_sample_day']].rename(
        columns={
            'FCH4_sample_year': 'year',
            'FCH4_sample_month': 'month',
            'FCH4_sample_day': 'day'
        }
    )
)
chamber_data['time_stamp'] = time_stamp
# chamber_data = chamber_data.drop(columns=['FCH4_sample_day'])

print(f"final data shape: {chamber_data.shape}")

print("we still have ", chamber_data['site_id'].nunique(), " sites")

chamber_data['FCH4_weighted'] = chamber_data['FCH4_daily_mean'] * chamber_data['weight']

monthly_data = chamber_data.groupby(['site_id', 'FCH4_sample_year', 'FCH4_sample_month']).agg({
    'lat': 'first', 
    'lon': 'first',
    'site_unique_id': 'first',
    'FCH4_weighted': 'sum',
    'weight': 'sum',
    'air_temp': 'mean'
}).reset_index()

monthly_data['FCH4_daily_mean'] = monthly_data['FCH4_weighted'] / monthly_data['weight']

print("check nan in monthly FCH4_daily_mean: ", monthly_data['FCH4_daily_mean'].isna().sum())

# monthly_data.loc[monthly_data['FCH4_daily_mean'] > 10, 'FCH4_daily_mean'] = np.nan
# monthly_data.loc[monthly_data['FCH4_daily_mean'] < -10, 'FCH4_daily_mean'] = np.nan

print("check nan in monthly FCH4_daily_mean: ", monthly_data['FCH4_daily_mean'].isna().sum())
    
print(f"Monthly data shape: {monthly_data.shape}")

chamber_data = monthly_data.copy()
grouped = chamber_data.groupby(['site_id', 'FCH4_sample_year'])

definite_errors = []
needs_manual_check = []

for (site, year), group in grouped:
    
    lat, lon = site.split('_')
    lat, lon = float(lat), float(lon)
    
    label = np.full((12,), np.nan)

    label[group['FCH4_sample_month'].values.astype(int) - 1] = group['FCH4_daily_mean'].values
    
    mask_str = "".join((~np.isnan(label)).astype(int).astype(str))
    # print(mask_str)
    # exit()
    
    blocks = re.findall(r'(?<!1)11(?!1)', mask_str)
    
    block_count = len(blocks)
    
    if block_count >= 2:
        definite_errors.append({
            'site_id': site, 
            'year': year, 
            'pattern': mask_str, 
            # 'data': label
        })
    elif block_count > 0:
        needs_manual_check.append({
            'site_id': site, 
            'year': year.astype(int), 
            'pattern': mask_str, 
            # 'data': label
        })

print(len(definite_errors), "definite errors found.")
# print(definite_errors)
# print(needs_manual_check)

for error in definite_errors:
    print(f"Site {error['site_id']} in {error['year']} has pattern {error['pattern']}")
    