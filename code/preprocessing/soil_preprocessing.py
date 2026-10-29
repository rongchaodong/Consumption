import numpy as np
from pathlib import Path
import rasterio
from rasterio.warp import reproject, Resampling
from rasterio.transform import from_bounds
import rasterio.crs
from netCDF4 import Dataset

TARGET = dict(
    n_lat=360, n_lon=720,
    lats=np.linspace(-89.75, 89.75, 360),
    lons=np.linspace(-179.75, 179.75, 720),
    transform=from_bounds(-180, -90, 180, 90, 720, 360),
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

    out_path = Path(out_path)
    temporary = out_path.with_suffix('.nc.part')
    with Dataset(temporary, 'w') as nc:
        nc.grid_convention = 'cell_center'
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

    temporary.replace(out_path)
    valid = dst[np.isfinite(dst)]
    print(f"{out_path.name} valid: {len(valid)}/{dst.size}  |  min/max: {valid.min():.2f}~{valid.max():.2f}")
    return dst


if __name__ == '__main__':
    driver_dir = Path(__file__).resolve().parents[2] / 'Dataset/driver'
    # soil features are in 0.449° resolution originally
    files = [
        ('SOC', 'dg/kg', 'Soil Organic Carbon 0-5cm mean'),
        ('Clay', 'g/kg', 'Clay content 0-5cm mean'),
        ('Ph', 'pH*10', 'Soil pH 0-5cm mean'),
        ('Sand', 'g/kg', 'Sand content 0-5cm mean'),
        ('Silt', 'g/kg', 'Silt content 0-5cm mean'),
        ('Bd', 'cg/cm3', 'Bulk density 0-5cm mean'),
    ]

    for var_name, units, long_name in files:
        regrid_tif(driver_dir / f'{var_name}_50km.tif', driver_dir / f'{var_name}.nc',
                   var_name, units, long_name)
