# export ERA5 soil moisture to monthly_soil_{year}.nc on Sand grid
from pathlib import Path
import numpy as np
import xarray as xr

start_year = 1979
end_year = 2025

lat_name = "latitude"
lon_name = "longitude"
time_name = "valid_time"

ori_data_path = f"../../Dataset/driver/ERA5_monthly_SM_layer1_{start_year}_{end_year}_0.5deg.nc"
std_ref_path = f"../../Dataset/driver/monthly_ecmwf_PREC_1979.nc"
out_dir = Path("../../Dataset/driver")
out_prefix = "monthly_ERA5_soil"

std_ref = xr.open_dataset(std_ref_path)
std_var = list(std_ref.data_vars)[0]

time_dim_std = "month" if "month" in std_ref[std_var].dims else "time"
land_mask = std_ref[std_var].notnull().any(dim=time_dim_std)
print(f"Standard grid valid points: {int(land_mask.sum().item())}")

ori_data = xr.open_dataset(ori_data_path)
da = ori_data["swvl1"]
da = da.rename({lat_name: "latitude", lon_name: "longitude", time_name: "time"})

da = da.reindex_like(land_mask, method="nearest")

month_index = np.arange(1, 13)

def year_to_cube(da_year):
    da_m = da_year.groupby("time.month").mean("time").reindex(month=month_index)
    da_m = da_m.transpose("latitude", "longitude", "month")
    return da_m


da = da.where(land_mask)
out_dir.mkdir(parents=True, exist_ok=True)

for year in range(start_year, end_year + 1):
    da_year = year_to_cube(da.sel(time=str(year)))

    soil_vals = da_year.values.astype(np.float32)
    soil_vals = np.where(np.isfinite(soil_vals), soil_vals, np.nan)

    ds_out = xr.Dataset(
        data_vars={"SM": (("latitude", "longitude", "month"), soil_vals)},
        coords={"latitude": land_mask.latitude, "longitude": land_mask.longitude, "month": month_index},
    )
    ds_out["SM"].attrs["units"] = ori_data["swvl1"].attrs.get("units", "")
    ds_out["SM"].attrs["long_name"] = "soil moisture"

    valid_pts_month1 = int(ds_out["SM"].isel(month=0).notnull().sum().item())
    valid_pts_total = int(ds_out["SM"].notnull().sum().item())
    print(f"Valid points verification | Jan: {valid_pts_month1} (Expected: 62483)")
    print(f"Valid points verification | Total: {valid_pts_total} (Expected: {62483 * 12})")


    out_path = out_dir / f"{out_prefix}_{year}.nc"
    ds_out.to_netcdf(out_path, encoding={"SM": {"_FillValue": np.nan, "zlib": True}})
    print(f"Saved {out_path}")