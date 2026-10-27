"""Audit original 2020 categorical values; do not assign unknown classes."""

from concurrent.futures import ProcessPoolExecutor
import json
from pathlib import Path

import numpy as np
import rasterio
from rasterio.windows import Window

from gwl_upland_005deg import DATA, REFERENCE, DOCUMENTED_CLASSES as CLASSES, grid, atomic_json


def audit(task):
    e,g=task
    old=DATA / 'tile_counts/2020' / (Path(e['name']).stem+'.npz')
    if old.exists():
        with np.load(old) as z:
            hist=z['histogram']
        if not any(hist[i] for i in np.flatnonzero(hist) if i not in CLASSES):
            return {'name':e['name'],'histogram':{str(i):int(hist[i]) for i in np.flatnonzero(hist)},
                    'unknown_count':0,'reused_full_validated_pixel_scan':True}
    hist=np.zeros(256,dtype=np.uint64)
    known=np.zeros(256,dtype=bool); known[list(CLASSES)]=True
    left,bottom,right,top=e['nominal_bounds']
    samples=[]; bbox=[10**9,-1,10**9,-1]
    with rasterio.Env(GDAL_CACHEMAX=32*1024*1024),rasterio.open(e['path']) as s:
        x=s.transform.c+(np.arange(s.width)+.5)*s.transform.a
        y=s.transform.f+(np.arange(s.height)+.5)*s.transform.e
        xx=np.flatnonzero((x>=left)&(x<right)); yy=np.flatnonzero((y<=top)&(y>bottom))
        cols=np.floor((x[xx]-g['transform'][2])/g['transform'][0]).astype(int)
        rows=np.floor((y[yy]-g['transform'][5])/g['transform'][4]).astype(int)
        r0,r1,c0,c1=rows.min(),rows.max()+1,cols.min(),cols.max()+1
        unknown_grid=np.zeros((r1-r0,c1-c0),dtype='uint32')
        valid_grid=np.zeros_like(unknown_grid)
        ci=np.r_[0,np.flatnonzero(np.diff(cols))+1]
        for start in range(0,len(yy),256):
            n=min(256,len(yy)-start)
            a=s.read(1,window=Window(int(xx[0]),int(yy[start]),len(xx),n))
            hist+=np.bincount(a.ravel(),minlength=256).astype(np.uint64)
            unknown=~known[a]
            rr,cc=np.where(unknown)
            if len(rr):
                bbox=[min(bbox[0],int(yy[start]+rr.min())),max(bbox[1],int(yy[start]+rr.max())),
                      min(bbox[2],int(xx[0]+cc.min())),max(bbox[3],int(xx[0]+cc.max()))]
                for i,j in zip(rr[:max(0,12-len(samples))],cc[:max(0,12-len(samples))]):
                    samples.append({'lon':float(x[xx[j]]),'lat':float(y[yy[start+i]]),'value':int(a[i,j])})
            ri=np.r_[0,np.flatnonzero(np.diff(rows[start:start+n]))+1]
            for values,target in [(unknown,unknown_grid),(np.ones(a.shape,dtype=bool),valid_grid)]:
                b=np.add.reduceat(values,ci,axis=1,dtype=np.uint32)
                b=np.add.reduceat(b,ri,axis=0,dtype=np.uint32)
                target[np.ix_(rows[start:start+n][ri]-r0,cols[ci]-c0)]+=b
        total=int(unknown_grid.sum(dtype=np.uint64))
        result={'name':e['name'],'histogram':{str(i):int(hist[i]) for i in np.flatnonzero(hist)},
                'unknown_count':total,'reused_full_validated_pixel_scan':False}
        if total:
            ratios=unknown_grid[unknown_grid>0]/valid_grid[unknown_grid>0]
            result.update({'unknown_bbox_rows_cols':bbox,'unknown_samples':samples,
                           'affected_target_cells':int((unknown_grid>0).sum()),
                           'max_unknown_fraction_in_target_cell':float(ratios.max()),
                           'mean_unknown_fraction_in_affected_cells':float(ratios.mean())})
            np.savez_compressed(DATA/'metadata'/f"unknown_grid_{Path(e['name']).stem}.npz",
                                bounds=[r0,r1,c0,c1],unknown_count=unknown_grid,source_count=valid_grid)
    return result


def main():
    entries=json.loads((DATA/'metadata/inventory_2020.json').read_text())['tiles']
    g=grid(REFERENCE)
    small={k:g[k] for k in ('transform','height','width')}
    results=[]
    with ProcessPoolExecutor(max_workers=8) as pool:
        for i,r in enumerate(pool.map(audit,[(e,small) for e in entries]),1):
            results.append(r)
            if r['unknown_count'] or i%50==0:
                print(f"Audit {i}/{len(entries)}: {r['name']} unknown={r['unknown_count']}",flush=True)
    hist=np.zeros(256,dtype=np.uint64)
    for r in results:
        for k,v in r['histogram'].items(): hist[int(k)]+=v
    report={'year':2020,'tile_count':len(entries),'documented_classes':CLASSES,
            'observed_classes':{str(i):int(hist[i]) for i in np.flatnonzero(hist)},
            'undocumented_classes':{str(i):int(hist[i]) for i in np.flatnonzero(hist) if i not in CLASSES},
            'tiles_with_undocumented_classes':[r for r in results if r['unknown_count']],
            'tiles':results,'class_policy':'No undocumented values have been assigned an upland/wetland class.'}
    atomic_json(DATA/'metadata/class_audit_2020.json',report)
    print(json.dumps({k:v for k,v in report.items() if k not in ('tiles','tiles_with_undocumented_classes')},indent=2),flush=True)


if __name__=='__main__': main()
