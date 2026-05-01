import torch
import numpy as np
import matplotlib.pyplot as plt
import matplotlib as mpl
from INR import FourierFeatureMLP, SIREN

# Set style for better visualization
mpl.style.use('seaborn-v0_8-whitegrid')

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
model_path = 'best_inr_fourier_mlp.pth' # path to your saved model

LAT_MIN_TRAIN, LAT_MAX_TRAIN = -89.5, 90.0
LON_MIN_TRAIN, LON_MAX_TRAIN = -180.0, 179.5
YEAR_MIN_TRAIN, YEAR_MAX_TRAIN = 1979, 2020 
MONTH_MIN, MONTH_MAX = 1, 12

TARGET_MEAN = np.array([76.80396785, 6.46939766]) 
TARGET_STD = np.array([88.56434064, 17.13051749])


target_names = ['PREC', 'TAIR'] 

model = FourierFeatureMLP(
    in_features=4,        
    hidden_features=256, 
    hidden_layers=4, 
    out_features=len(target_names), 
).to(device)

# model = SIREN(in_features=4, hidden_features=256).to(device)


model.load_state_dict(torch.load(model_path, map_location=device, weights_only=True))


model.eval() 

query_year = 1979
query_month = 1 # July

print(f"Generating visualization map for {query_year}/{query_month}...")

# Create high-resolution plotting grid (e.g. 0.5 degree resolution)
plot_lats = np.linspace(LAT_MIN_TRAIN, LAT_MAX_TRAIN, 360)
plot_lons = np.linspace(LON_MIN_TRAIN, LON_MAX_TRAIN, 720)
lon_grid, lat_grid = np.meshgrid(plot_lons, plot_lats)
H, W = lat_grid.shape

# Flatten for network input
flat_lats = lat_grid.flatten()
flat_lons = lon_grid.flatten()
N_points = len(flat_lats)

# --- Normalize coordinates to [-1, 1] ---
norm_lat = (flat_lats - LAT_MIN_TRAIN) / (LAT_MAX_TRAIN - LAT_MIN_TRAIN) * 2 - 1
norm_lon = (flat_lons - LON_MIN_TRAIN) / (LON_MAX_TRAIN - LON_MIN_TRAIN) * 2 - 1
norm_year = np.full(N_points, (query_year - YEAR_MIN_TRAIN) / (YEAR_MAX_TRAIN - YEAR_MIN_TRAIN) * 2 - 1)
norm_month = np.full(N_points, (query_month - MONTH_MIN) / (MONTH_MAX - MONTH_MIN) * 2 - 1)

# Stack into (N_points, 4) input tensor
input_coords = np.stack([norm_lat, norm_lon, norm_year, norm_month], axis=-1)
input_tensor = torch.tensor(input_coords, dtype=torch.float32).to(device)

with torch.no_grad():
    # The INR model is a "function" that takes coordinates and directly outputs physical quantities
    # predictions shape: (N_points, num_features)
    predictions_tensor = model(input_tensor)
    predictions_np = predictions_tensor.cpu().numpy()

# --- Target inverse normalization (Inverse Transform) ---
if TARGET_MEAN is not None and TARGET_STD is not None:
    print("Performing target inverse normalization...")
    # real_y = y_norm * std + mean
    predictions_np = predictions_np * TARGET_STD + TARGET_MEAN
else:
    print("No target normalization parameters detected, displaying raw model output.")

# Reshape back to grid shape (H, W, num_features)
predicted_grids = predictions_np.reshape(H, W, -1)

import xarray as xr
tem = xr.open_dataset('../../Dataset/TEM_ch4_wetland_soilsink_1950_2020_mgm2day.nc4', engine="netcdf4")
tem = tem.sortby('latitude')
print(f"TEM original shape: {tem['ch4_oxidation'].shape}")  # (360, 720, 12, 71)


tem_data = tem['ch4_oxidation'].transpose('latitude', 'longitude', 'year', 'month')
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
predicted_grids[mask_tem.reshape(360, 720)] = np.nan

num_targets = len(target_names)
fig, axes = plt.subplots(nrows=num_targets, ncols=1, figsize=(10, 5 * num_targets), dpi=120)
if num_targets == 1: axes = [axes] # ensure axes is a list

for i, ax in enumerate(axes):
    feature_grid = predicted_grids[:, :, i]
    
    # Choose appropriate colormap: 'coolwarm' or 'magma' for temperature, 'viridis' or 'Blues' for precipitation
    cmap = 'coolwarm' if 'TAIR' in target_names[i] or 'Temp' in target_names[i] else 'viridis'
    
    # Use pcolormesh to plot heatmap
    # Note: pcolormesh requires grid boundaries, using a simple approximation here
    im = ax.pcolormesh(lon_grid, lat_grid, feature_grid, cmap=cmap, shading='auto')
    
    ax.set_title(f"INR Prediction: {target_names[i]} - {query_year}/{query_month}")
    ax.set_xlabel("Longitude")
    ax.set_ylabel("Latitude")
    ax.axis('scaled') # ensure correct map aspect ratio
    
    # Add colorbar
    cbar = fig.colorbar(im, ax=ax, orientation='vertical', fraction=0.025, pad=0.04)
    cbar.set_label(target_names[i])

plt.tight_layout()
plt.savefig(f"inr_visualization_{query_year}_{query_month}.png", dpi=120)
print("Visualization complete!")