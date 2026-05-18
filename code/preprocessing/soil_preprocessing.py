import numpy as np
import rasterio
from rasterio.warp import reproject, Resampling
from rasterio.transform import from_bounds
import rasterio.crs
from netCDF4 import Dataset

TARGET = dict(
    n_lat=360, n_lon=720,
    lats=np.linspace(-90.0, 89.5, 360),
    lons=np.linspace(-180.0, 179.5, 720),
    transform=from_bounds(-180.25, -90.25, 179.75, 89.75, 720, 360),
    crs=rasterio.crs.CRS.from_epsg(4326),
)


def regrid_tif(tif_path, out_path, var_name, units='', long_name='',
               nodata_val=0, resampling=Resampling.bilinear):
    with rasterio.open(tif_path) as src:
        data = src.read(1).astype(np.float32)
        src_transform = src.transform
        src_crs = src.crs
        if src.nodata is not None:
            nodata_val = src.nodata

    FILL = -9999.0
    src_filled = np.where(data == nodata_val, FILL, data)

    dst = np.full((TARGET['n_lat'], TARGET['n_lon']), np.nan, dtype=np.float32)
    reproject(
        source=src_filled, destination=dst,
        src_transform=src_transform, src_crs=src_crs, src_nodata=FILL,
        dst_transform=TARGET['transform'], dst_crs=TARGET['crs'], dst_nodata=np.nan,
        resampling=resampling,
    )

    dst = np.flipud(dst)

    with Dataset(out_path, 'w') as nc:
        nc.createDimension('lat', TARGET['n_lat'])
        nc.createDimension('lon', TARGET['n_lon'])
 
        v_lat = nc.createVariable('lat', 'f4', ('lat',))
        v_lat.units = 'degrees_north'
        v_lat.long_name = 'latitude'
        v_lat[:] = TARGET['lats']
 
        v_lon = nc.createVariable('lon', 'f4', ('lon',))
        v_lon.units = 'degrees_east'
        v_lon.long_name = 'longitude'
        v_lon[:] = TARGET['lons']
 
        v = nc.createVariable(var_name, 'f4', ('lat', 'lon'),
                              fill_value=-9999.0, zlib=True)
        v.units = units
        v.long_name = long_name
        v[:] = np.where(np.isfinite(dst), dst, -9999.0)

    valid = dst[np.isfinite(dst)]
    print(f"{out_path.split('/')[-1]} valid: {len(valid)}/{dst.size}  |  min/max: {valid.min():.2f}~{valid.max():.2f}")
    return dst


if __name__ == '__main__':
    files = [
        ('../../Dataset/driver/SOC_50km.tif',  '../../Dataset/driver/SOC.nc',  'SOC',  'dg/kg', 'Soil Organic Carbon 0-5cm mean'),
        ('../../Dataset/driver/Clay_50km.tif', '../../Dataset/driver/Clay.nc', 'Clay', 'g/kg',  'Clay content 0-5cm mean'),
        ('../../Dataset/driver/Ph_50km.tif',   '../../Dataset/driver/Ph.nc',   'Ph',   'pH*10', 'Soil pH 0-5cm mean'),
        ('../../Dataset/driver/Sand_50km.tif', '../../Dataset/driver/Sand.nc', 'Sand', 'g/kg',  'Sand content 0-5cm mean'),
        ('../../Dataset/driver/Silt_50km.tif', '../../Dataset/driver/Silt.nc', 'Silt', 'g/kg',  'Silt content 0-5cm mean'),
        ('../../Dataset/driver/Bd_50km.tif',   '../../Dataset/driver/Bd.nc',   'Bd',   'cg/cm3','Bulk density 0-5cm mean'),
    ]

    for tif_path, out_path, var_name, units, long_name in files:
        regrid_tif(tif_path, out_path, var_name, units, long_name)
