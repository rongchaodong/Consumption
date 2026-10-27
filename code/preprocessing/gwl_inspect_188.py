"""Compare confirmed class-188 patches with public satellite imagery."""

from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
import json
import math
from pathlib import Path
import time

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap, BoundaryNorm
import numpy as np
import rasterio
from rasterio.windows import from_bounds
import requests

from gwl_upland_005deg import DATA, atomic_json


DIRECTORY=DATA/'metadata/188_visual_inspection'
SERVICE='https://services.arcgisonline.com/ArcGIS/rest/services/World_Imagery/MapServer'


def fetch(spot):
    lat,lon=spot['lat'],spot['lon']
    dy=.009; dx=dy/math.cos(math.radians(lat))
    bbox=[lon-dx,lat-dy,lon+dx,lat+dy]
    params={'bbox':','.join(map(str,bbox)),'bboxSR':4326,'imageSR':4326,'size':'1000,500','format':'jpg','f':'json'}
    meta_path=DIRECTORY/f"{spot['id']}_imagery.json"
    path=DIRECTORY/f"{spot['id']}_imagery.jpg"
    if path.exists() and meta_path.exists():
        return spot,json.loads(meta_path.read_text()),str(path)
    for attempt in range(3):
        try:
            r=requests.get(SERVICE+'/export',params=params,timeout=60); r.raise_for_status()
            meta=r.json()
            if 'error' in meta: raise RuntimeError(meta['error'])
            data=requests.get(meta['href'],timeout=60); data.raise_for_status()
            path.write_bytes(data.content)
            meta.update({'service':SERVICE,'request_url':r.url,'retrieved_utc':datetime.now(timezone.utc).isoformat(),
                         'imagery_vintage':'Not fixed to 2020; public imagery mosaic','attribution':'Esri World Imagery and imagery providers'})
            atomic_json(meta_path,meta)
            return spot,meta,str(path)
        except Exception:
            if attempt==2: raise
            time.sleep(3)


def main():
    DIRECTORY.mkdir(parents=True,exist_ok=True)
    spots=json.loads((DATA/'metadata/188_check_locations.json').read_text())
    with ThreadPoolExecutor(max_workers=3) as pool:
        items=list(pool.map(fetch,spots))
    colors=['#d9d9d9','#1f78b4','#006d2c','#a1d99b','#fdbf6f','#cab2d6','#33a02c','#b2df8a','#ffff99','#ff00ff','#000080']
    codes=[0,180,181,182,183,184,185,186,187,188,255]
    cmap=ListedColormap(colors); norm=BoundaryNorm(np.arange(-.5,len(codes)+.5),cmap.N)
    fig,axes=plt.subplots(len(items),3,figsize=(16,4*len(items)))
    for axs,(spot,meta,path) in zip(axes,items):
        extent=meta['extent']; west,south,east,north=[extent[k] for k in ('xmin','ymin','xmax','ymax')]
        with rasterio.open(spot['source_tile']) as s:
            window=from_bounds(west,south,east,north,s.transform).round_offsets().round_lengths()
            a=s.read(1,window=window)
            b=rasterio.windows.bounds(window,s.transform)
        mapped=np.zeros(a.shape,dtype=np.int16)
        for i,c in enumerate(codes): mapped[a==c]=i
        ex=[west,east,south,north]; source_ex=[b[0],b[2],b[1],b[3]]
        rgb=plt.imread(path)
        axs[0].imshow(rgb,extent=ex,origin='upper')
        axs[1].imshow(mapped,extent=source_ex,origin='upper',cmap=cmap,norm=norm,interpolation='nearest')
        axs[2].imshow(rgb,extent=ex,origin='upper')
        mask=np.ma.masked_where(a!=188,np.ones(a.shape))
        axs[2].imshow(mask,extent=source_ex,origin='upper',cmap=ListedColormap(['#ff00ff']),vmin=0,vmax=1,alpha=.55,interpolation='nearest')
        for ax,title in zip(axs,['Satellite imagery','Original GWL 2020 classes','Satellite + class 188 overlay']):
            ax.scatter([spot['lon']],[spot['lat']],marker='+',s=80,color='red',linewidths=1)
            ax.set_xlim(west,east); ax.set_ylim(south,north); ax.set_aspect(1/math.cos(math.radians(spot['lat'])))
            ax.set_title(f"{spot['id']} | {title}\n{spot['lat']:.6f} N, {spot['lon']:.6f} E")
            ax.tick_params(labelsize=7)
    labels=['0 non-wetland','180 water','181 swamp','182 marsh','183 flooded flat','184 saline','185 mangrove','186 salt marsh','187 tidal flat','188 undocumented','255 ocean']
    from matplotlib.patches import Patch
    fig.legend([Patch(facecolor=c) for c in colors],labels,loc='lower center',bbox_to_anchor=(.5,.027),ncol=4,fontsize=9)
    fig.suptitle('Class 188 diagnostic comparison | red cross: confirmed 188 pixel center',y=.995)
    fig.text(.5,.008,'Satellite: Esri World Imagery / imagery providers; mosaic dates vary and are not necessarily 2020. GWL codes shown without remapping.',ha='center',fontsize=9)
    fig.tight_layout(rect=(0,.085,1,.975))
    output=DIRECTORY/'188_satellite_and_original_classes.png'
    fig.savefig(output,dpi=160); plt.close(fig)
    print(output,flush=True)


if __name__=='__main__':main()
