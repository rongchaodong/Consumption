"""Render native-grid 2020 views without changing the fraction dataset."""

import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import netCDF4
import numpy as np
import rasterio

from gwl_upland_005deg import DATA, REFERENCE, grid, atomic_json


def crop(values,g,bounds):
    west,south,east,north=bounds
    rr=np.flatnonzero((g['lat']>=south)&(g['lat']<=north))
    cc=np.flatnonzero((g['lon']>=west)&(g['lon']<=east))
    a=values[rr[0]:rr[-1]+1,cc[0]:cc[-1]+1]
    extent=[g['lon_edges'][cc[0]],g['lon_edges'][cc[-1]+1],g['lat_edges'][rr[-1]+1],g['lat_edges'][rr[0]]]
    return a,extent


def finish_axes(ax,extent):
    ax.set_xlim(extent[0],extent[1]);ax.set_ylim(extent[2],extent[3])
    ax.set_xlabel('Longitude');ax.set_ylabel('Latitude')
    ax.set_aspect(1/np.cos(np.deg2rad((extent[2]+extent[3])/2)))
    ax.tick_params(labelsize=9)


def main():
    out=DATA/'upland_005deg'
    with netCDF4.Dataset(out/'GWL_FCS30D_upland_fraction_2020_005deg.nc') as f:
        f.set_auto_mask(False)
        upland=f['upland_fraction'][0]
        coverage=f['valid_fraction'][0]
        mapping=f.class_mapping
    g=grid(REFERENCE)
    green=plt.get_cmap('YlGn').copy();green.set_bad('#d3d3d3')
    blue=plt.get_cmap('Blues').copy();blue.set_bad('#d3d3d3')
    native=out/'GWL_FCS30D_upland_fraction_2020_nativegrid.png'
    plt.imsave(native,upland,cmap=green,vmin=0,vmax=1,origin='upper')

    bounds=[96,32,120,43]
    values,extent=crop(upland,g,bounds)
    fig,axes=plt.subplots(1,2,figsize=(18,6.5))
    for ax,a,cmap,vmin,vmax,title,label in [
        (axes[0],values,green,0,1,'Upland fraction, native 0.05 degree grid','Upland fraction among valid source pixels'),
        (axes[1],1-values,blue,0,.30,'Non-upland fraction, enhanced display','1 - upland fraction (color saturates at 0.30)')]:
        im=ax.imshow(a,origin='upper',extent=extent,cmap=cmap,vmin=vmin,vmax=vmax,interpolation='nearest')
        finish_axes(ax,extent);ax.set_title(title)
        fig.colorbar(im,ax=ax,orientation='horizontal',pad=.13,shrink=.9,label=label)
    fig.suptitle('Yellow River region, 2020 | rectangular view; no catchment boundary mask')
    fig.text(.5,.012,'Each native cell is rendered separately. Enhanced colors change the display only; ocean255 and unknown188 remain excluded.',ha='center',fontsize=9)
    fig.tight_layout(rect=(0,.055,1,.94))
    regional=out/'GWL_FCS30D_upland_fraction_2020_yellow_river_region.png'
    fig.savefig(regional,dpi=220);plt.close(fig)

    zooms=[('Great bend and middle reaches',[104,34,113.5,42]),('Lower reaches and delta',[110,33.5,120,39.5])]
    fig,axes=plt.subplots(1,2,figsize=(16,8))
    for ax,(title,b) in zip(axes,zooms):
        a,ex=crop(upland,g,b)
        im=ax.imshow(1-a,origin='upper',extent=ex,cmap=blue,vmin=0,vmax=.30,interpolation='nearest')
        finish_axes(ax,ex);ax.set_title(title)
    fig.suptitle('Yellow River region: native 0.05 degree close-ups, 2020')
    fig.subplots_adjust(top=.91,bottom=.24,wspace=.18)
    color_axis=fig.add_axes([.18,.095,.64,.035])
    fig.colorbar(im,cax=color_axis,orientation='horizontal',label='Non-upland fraction among valid pixels | colors saturate above 0.30')
    closeup=out/'GWL_FCS30D_non_upland_fraction_2020_yellow_river_closeups.png'
    fig.savefig(closeup,dpi=220);plt.close(fig)

    tif=out/'GWL_FCS30D_fractions_2020_005deg.tif'
    with rasterio.open(REFERENCE) as ref:
        with rasterio.open(tif,'w',driver='GTiff',height=ref.height,width=ref.width,count=2,
                           dtype='float32',crs=ref.crs,transform=ref.transform,nodata=np.nan,
                           tiled=True,blockxsize=256,blockysize=256,compress='deflate',predictor=3,
                           BIGTIFF='IF_SAFER') as dst:
            dst.write(upland,1);dst.write(coverage,2)
            dst.set_band_description(1,'upland_fraction');dst.set_band_description(2,'valid_fraction')
            dst.update_tags(source='https://zenodo.org/records/10068479',class_mapping=mapping,
                            aggregation='Native pixel-center counts on existing methane grid; no reprojection or resampling')
    with rasterio.open(tif) as check,rasterio.open(REFERENCE) as ref:
        assert check.shape==ref.shape and check.transform==ref.transform and check.crs==ref.crs
        for r in range(0,check.height,100):
            win=rasterio.windows.Window(0,r,check.width,min(100,check.height-r))
            assert np.array_equal(check.read(1,window=win),upland[r:r+100],equal_nan=True)
            assert np.array_equal(check.read(2,window=win),coverage[r:r+100],equal_nan=True)
    finite=np.isfinite(values)
    report={'region_bounds':bounds,'native_region_shape':list(values.shape),'grid_resolution_degrees':.05,
            'display_enhancement':'Non-upland=1-upland; display scale0-.30 saturates larger values. No data modification.',
            'regional_fraction_min':float(np.min(values[finite])),'regional_fraction_max':float(np.max(values[finite])),
            'regional_non_upland_fraction_quantiles':np.quantile(1-values[finite],[.5,.9,.95,.99]).tolist(),
            'geotiff_exact_data_match':True,'native_png_shape':[g['height'],g['width']],
            'files':[str(p) for p in (native,regional,closeup,tif)]}
    atomic_json(out/'yellow_river_plot_diagnostics_2020.json',report)
    print(json.dumps(report,indent=2),flush=True)


if __name__=='__main__':main()
