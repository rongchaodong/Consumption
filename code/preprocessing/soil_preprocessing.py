import numpy as np
import rasterio
from rasterio.warp import reproject, Resampling
from rasterio.transform import from_bounds
import rasterio.crs

TARGET = dict(
    n_lat=360, n_lon=720,
    transform=from_bounds(-180.25, -90.25, 179.75, 89.75, 720, 360),
    crs=rasterio.crs.CRS.from_epsg(4326),
)


def regrid_tif(tif_path, out_path, nodata_val=0, resampling=Resampling.bilinear):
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

    np.save(out_path, dst)
    valid = dst[np.isfinite(dst)]
    print(f"{out_path.split('/')[-1]} valid: {len(valid)}/{dst.size}  |  min/max: {valid.min():.2f}~{valid.max():.2f}")
    return dst


if __name__ == '__main__':
    files = [
        ('../../Dataset/driver/SOC_50km.tif',  '../../Dataset/driver/SOC.npy'),
        ('../../Dataset/driver/Clay_50km.tif',  '../../Dataset/driver/Clay.npy'),
        ('../../Dataset/driver/Ph_50km.tif',  '../../Dataset/driver/Ph.npy'),
        ('../../Dataset/driver/Sand_50km.tif',  '../../Dataset/driver/Sand.npy'),
        ('../../Dataset/driver/Silt_50km.tif',  '../../Dataset/driver/Silt.npy'),
        ('../../Dataset/driver/Bd_50km.tif',  '../../Dataset/driver/Bd.npy'),
    ]

    for tif_path, out_path in files:
        regrid_tif(tif_path, out_path)
