"""Count native GWL pixels on the existing methane GeoTIFF grid."""

import argparse
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import re
import subprocess
import time
import zipfile

import netCDF4
import numpy as np
import rasterio
import requests
from rasterio.enums import MaskFlags
from rasterio.windows import Window


ROOT = Path(__file__).resolve().parents[2]
REFERENCE = ROOT / "code/training/extrapolation_maps/static_ae_history/Global_CH4_Map_lstm_alphaearth_unet_2020_005deg_ynorm.tif"
DATA = Path("/glade/work/rdong/GWL_FCS30D")
SOURCE = "https://zenodo.org/records/10068479"
PAPER = "https://doi.org/10.1038/s41597-024-03143-0"
ALGORITHM = "native_pixel_center_counts_nominal_tile_clip_v2_exclude188255"
DOCUMENTED_CLASSES = {0: "non-wetland", 180: "permanent water", 181: "swamp", 182: "marsh", 183: "flooded flat", 184: "saline", 185: "mangrove", 186: "salt marsh", 187: "tidal flat", 255: "ocean"}
CLASSES = {**DOCUMENTED_CLASSES, 188: "undocumented/unknown; excluded by user policy"}
VALID_CODES = [0, *range(180,188)]
NAME = re.compile(r"GWL_FCS30D_(\d{4})Maps_([EW])(\d+)([NS])(\d+)\.tif$")


def atomic_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")
    tmp.replace(path)


def grid(path):
    with rasterio.open(path) as src:
        t = src.transform
        if src.crs != rasterio.crs.CRS.from_epsg(4326) or t.b != 0 or t.d != 0 or t.a <= 0 or t.e >= 0:
            raise ValueError("Reference must be a north-up EPSG:4326 grid")
        lat = t.f + (np.arange(src.height) + 0.5) * t.e
        lon = t.c + (np.arange(src.width) + 0.5) * t.a
        lat_edges = t.f + np.arange(src.height + 1) * t.e
        lon_edges = t.c + np.arange(src.width + 1) * t.a
        signature = hashlib.sha256(lat.tobytes() + lon.tobytes() + np.array(t).tobytes()).hexdigest()
        return {"reference": str(Path(path).resolve()), "height": src.height, "width": src.width,
                "transform": list(t), "crs": str(src.crs), "lat": lat, "lon": lon,
                "lat_edges": lat_edges, "lon_edges": lon_edges, "signature": signature}


def tile_bounds(name):
    m = NAME.fullmatch(Path(name).name)
    if not m:
        raise ValueError(f"Unexpected tile name: {name}")
    year, ew, x, ns, y = m.groups()
    left = int(x) * (1 if ew == "E" else -1)
    top = int(y) * (1 if ns == "N" else -1)
    return int(year), left, top - 5, left + 5, top


def md5(path):
    h = hashlib.md5()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(8 * 1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def download_piece(task):
    url, start, end, path = task
    path = Path(path)
    length = end-start+1
    for attempt in range(20):
        offset = path.stat().st_size if path.exists() else 0
        if offset == length:
            return path
        if offset > length:
            raise RuntimeError(f"Oversized partial download: {path}")
        try:
            with requests.get(url, headers={"Range":f"bytes={start+offset}-{end}","Accept-Encoding":"identity"}, stream=True, timeout=(30,120)) as r:
                r.raise_for_status()
                expected=f"bytes {start+offset}-{end}/"
                if r.status_code!=206 or not r.headers.get("Content-Range", "").startswith(expected):
                    raise RuntimeError(f"Server did not honor requested byte range: {r.status_code}, {r.headers.get('Content-Range')}")
                with path.open("ab") as out:
                    for block in r.iter_content(chunk_size=1024*1024):
                        out.write(block)
            if path.stat().st_size != length:
                raise requests.exceptions.ConnectionError("Incomplete byte range")
            print(f"Downloaded range {start:,}:{end:,}",flush=True)
            return path
        except (requests.RequestException, OSError) as e:
            print(f"Range {start:,}:{end:,}, retry {attempt+1}: {e}",flush=True)
            if attempt == 19:
                raise
            time.sleep(10)


def resume_download(entry, part):
    if part.exists() and part.stat().st_size==entry['size']:
        return
    shards=part.with_suffix(".ranges")
    shards.mkdir(exist_ok=True)
    plan_path=shards / "plan.json"
    if plan_path.exists():
        plan=json.loads(plan_path.read_text())
        if plan['checksum']!=entry['checksum']:
            raise RuntimeError("Partial download belongs to a different source checksum")
    else:
        prefix=part.stat().st_size if part.exists() else 0
        if prefix>entry['size']:
            raise RuntimeError("Partial archive exceeds published source size")
        edges=np.linspace(prefix,entry['size'],5,dtype=np.int64)
        plan={"checksum":entry['checksum'],"prefix_bytes":prefix,
              "ranges":[[int(a),int(b)-1] for a,b in zip(edges[:-1],edges[1:]) if b>a]}
        atomic_json(plan_path,plan)
    tasks=[(entry['links']['self'],a,b,str(shards/f"{i}.part")) for i,(a,b) in enumerate(plan['ranges'])]
    with ThreadPoolExecutor(max_workers=4) as pool:
        list(pool.map(download_piece,tasks))
    with part.open("ab") as out:
        for i,(a,b) in enumerate(plan['ranges']):
            current=out.tell()
            if current>=b+1:
                continue
            if current<a:
                raise RuntimeError("Gap in partial archive")
            with (shards/f"{i}.part").open("rb") as inp:
                inp.seek(current-a)
                for block in iter(lambda: inp.read(4*1024*1024),b""):
                    out.write(block)


def download_unlocked(year, base):
    metadata = base / "metadata/zenodo_record.json"
    if not metadata.exists():
        metadata.parent.mkdir(parents=True, exist_ok=True)
        subprocess.run(["curl", "-fLsS", "--retry", "8", "--retry-all-errors", "https://zenodo.org/api/records/10068479", "-o", str(metadata)], check=True)
    record = json.loads(metadata.read_text())
    entry = next(f for f in record["files"] if f["key"] == f"GWL_FCS30_{year}.zip")
    raw = base / "raw"
    raw.mkdir(parents=True, exist_ok=True)
    final = raw / entry["key"]
    part = final.with_suffix(".zip.part")
    stamp = final.with_suffix(".zip.verified.json")
    start = time.monotonic()
    if final.exists() and stamp.exists():
        old = json.loads(stamp.read_text())
        if final.stat().st_size == entry["size"] and old.get("checksum") == entry["checksum"] and old.get("mtime_ns") == final.stat().st_mtime_ns:
            print(f"{year}: verified archive cached", flush=True)
            return final
    if not final.exists():
        print(f"{year}: download/resume {entry['size']:,} bytes with four ranged streams", flush=True)
        resume_download(entry,part)
        candidate = part
    else:
        candidate = final
    if candidate.stat().st_size != entry["size"] or "md5:" + md5(candidate) != entry["checksum"]:
        raise RuntimeError(f"Checksum/size mismatch: {candidate}. File preserved; do not process.")
    if candidate != final:
        candidate.replace(final)
    atomic_json(stamp, {"checksum": entry["checksum"], "bytes": final.stat().st_size,
                        "mtime_ns": final.stat().st_mtime_ns, "verification_utc": datetime.now(timezone.utc).isoformat(),
                        "download_verification_seconds_this_run": time.monotonic() - start})
    shards=part.with_suffix(".ranges")
    if shards.exists():
        plan=json.loads((shards/'plan.json').read_text())
        for i in range(len(plan['ranges'])): (shards/f'{i}.part').unlink()
        (shards/'plan.json').unlink(); shards.rmdir()
    print(f"{year}: MD5 verified", flush=True)
    return final


def download(year,base):
    raw=base / "raw"; raw.mkdir(parents=True,exist_ok=True)
    lock=raw/f"GWL_FCS30_{year}.download_lock"
    try:
        lock.mkdir()
    except FileExistsError:
        raise RuntimeError(f"Another download owns {lock}. If its process was interrupted, remove this empty lock directory before resuming.")
    try:
        return download_unlocked(year,base)
    finally:
        lock.rmdir()


def extract_inventory(year, archive, base):
    directory = base / "tiles" / str(year)
    directory.mkdir(parents=True, exist_ok=True)
    entries = []
    with zipfile.ZipFile(archive) as z:
        for e in z.infolist():
            if e.is_dir():
                continue
            y, left, bottom, right, top = tile_bounds(e.filename)
            if y != year or Path(e.filename).parts != (str(year), Path(e.filename).name):
                raise ValueError(f"Unexpected archive member {e.filename}")
            dest = directory / Path(e.filename).name
            if not dest.exists() or dest.stat().st_size != e.file_size:
                tmp = dest.with_suffix(".tif.part")
                with z.open(e) as source, tmp.open("wb") as out:
                    for block in iter(lambda: source.read(4 * 1024 * 1024), b""):
                        out.write(block)
                tmp.replace(dest)
            with rasterio.open(dest) as s:
                if s.count != 1 or s.dtypes != ("uint8",) or s.crs != rasterio.crs.CRS.from_epsg(4326):
                    raise ValueError(f"Unexpected raster format: {dest}")
                if s.transform.b != 0 or s.transform.d != 0 or s.transform.a <= 0 or s.transform.e >= 0:
                    raise ValueError(f"Unexpected raster orientation: {dest}")
                if not np.isclose(s.transform.c, left, atol=1e-8, rtol=0) or not np.isclose(s.transform.f, top, atol=1e-8, rtol=0):
                    raise ValueError(f"Filename/georeferencing disagreement: {dest}")
                if s.nodata in VALID_CODES:
                    raise ValueError(f"Nodata conflicts with a documented valid class in {dest}: {s.nodata}")
                entries.append({"path": str(dest), "name": dest.name, "crc": e.CRC,
                                "nominal_bounds": [left, bottom, right, top], "bounds": list(s.bounds),
                                "shape": list(s.shape), "transform": list(s.transform), "nodata": s.nodata,
                                "mask_flags": [[f.name for f in b] for b in s.mask_flag_enums]})
    footprints = [tuple(e["nominal_bounds"]) for e in entries]
    if len(set(footprints)) != len(footprints):
        raise ValueError("Duplicate tile footprints")
    atomic_json(base / f"metadata/inventory_{year}.json", {"year": year, "tile_count": len(entries), "tiles": entries})
    return entries


def grouped_counts(data, valid, rows, cols):
    ri = np.r_[0, np.flatnonzero(np.diff(rows)) + 1]
    ci = np.r_[0, np.flatnonzero(np.diff(cols)) + 1]
    def reduce(values):
        horizontal = np.add.reduceat(values, ci, axis=1, dtype=np.uint32)
        return np.add.reduceat(horizontal, ri, axis=0, dtype=np.uint32)
    return (rows[ri], cols[ci], reduce(valid & (data == 0)), reduce(valid),
            reduce(np.ones(data.shape,dtype=bool)), reduce(data == 255), reduce(data == 188))


def fractions(upland,valid,source):
    upland_fraction=np.full(upland.shape,np.nan,dtype=np.float32)
    valid_fraction=np.full(upland.shape,np.nan,dtype=np.float32)
    np.divide(upland,valid,out=upland_fraction,where=valid>0)
    np.divide(valid,source,out=valid_fraction,where=source>0)
    return upland_fraction,valid_fraction


def count_tile(task):
    entry, g, cache, rows_per_chunk = task
    cache = Path(cache)
    identity = f"{ALGORITHM}:{g['signature']}:{entry['crc']}"
    if cache.exists():
        with np.load(cache) as z:
            if z["identity"].item() == identity:
                return str(cache)
            old_identity=f"native_pixel_center_counts_nominal_tile_clip_v1:{g['signature']}:{entry['crc']}"
            if (z['identity'].item()==old_identity and entry.get('mask_flags')==[['all_valid']]
                    and entry.get('nodata') is None and int(z['invalid_pixels'])==0 and int(z['histogram'][188])==0):
                old={k:z[k].copy() for k in z.files}
            else:
                old=None
        if old is not None:
            old.update(identity=identity,source=old['valid'].copy(),valid=old['valid']-old['ocean'],
                       unknown=np.zeros_like(old['valid']),nodata_only=0,masked_valid_pixels=0,
                       masked_upland_pixels=0,reused_policy_migration=True)
            tmp=cache.with_suffix('.npz.part')
            with tmp.open('wb') as f: np.savez_compressed(f,**old)
            tmp.replace(cache)
            return str(cache)
    started = time.monotonic()
    left, bottom, right, top = entry["nominal_bounds"]
    target = g["transform"]
    hist = np.zeros(256, dtype=np.uint64)
    lookup = np.zeros(256, dtype=bool)
    lookup[list(CLASSES)] = True
    valid_lookup=np.zeros(256,dtype=bool); valid_lookup[VALID_CODES]=True
    with rasterio.Env(GDAL_CACHEMAX=32 * 1024 * 1024), rasterio.open(entry["path"]) as src:
        x = src.transform.c + (np.arange(src.width) + 0.5) * src.transform.a
        y = src.transform.f + (np.arange(src.height) + 0.5) * src.transform.e
        sx = np.flatnonzero((x >= left) & (x < right))
        sy = np.flatnonzero((y <= top) & (y > bottom))
        col_map = np.floor((x[sx] - target[2]) / target[0]).astype(np.int64)
        row_map = np.floor((y[sy] - target[5]) / target[4]).astype(np.int64)
        if not len(sx) or not len(sy) or col_map.min() < 0 or col_map.max() >= g["width"] or row_map.min() < 0 or row_map.max() >= g["height"]:
            raise ValueError(f"Tile outside reference grid: {entry['name']}")
        r0, r1, c0, c1 = int(row_map.min()), int(row_map.max() + 1), int(col_map.min()), int(col_map.max() + 1)
        upland = np.zeros((r1-r0, c1-c0), dtype=np.uint32)
        valid_count = np.zeros_like(upland)
        source_count = np.zeros_like(upland)
        ocean = np.zeros_like(upland)
        unknown = np.zeros_like(upland)
        invalid_pixels = 0
        nodata_only=0; masked_valid_pixels=0; masked_upland_pixels=0
        all_valid = src.mask_flag_enums[0] == [MaskFlags.all_valid]
        for offset in range(0, len(sy), rows_per_chunk):
            length = min(rows_per_chunk, len(sy) - offset)
            win = Window(int(sx[0]), int(sy[offset]), len(sx), length)
            data = src.read(1, window=win)
            source_valid = np.ones(data.shape, dtype=bool) if all_valid else src.read_masks(1, window=win) != 0
            if np.any(source_valid & ~lookup[data]):
                raise ValueError(f"Undocumented valid classes in {entry['name']}: {np.unique(data[source_valid & ~lookup[data]])}")
            hist += np.bincount(data.ravel(), minlength=256).astype(np.uint64)
            invalid_pixels += int(data.size - np.count_nonzero(source_valid))
            nodata_only+=int(np.count_nonzero(~source_valid & (data!=188) & (data!=255)))
            masked_valid_pixels+=int(np.count_nonzero(~source_valid & valid_lookup[data]))
            masked_upland_pixels+=int(np.count_nonzero(~source_valid & (data==0)))
            valid=source_valid & valid_lookup[data]
            rr, cc, u, v, s, o, q = grouped_counts(data, valid, row_map[offset:offset+length], col_map)
            ix = np.ix_(rr-r0, cc-c0)
            upland[ix] += u
            valid_count[ix] += v
            source_count[ix] += s
            ocean[ix] += o
            unknown[ix] += q
    tmp = cache.with_suffix(".npz.part")
    with tmp.open("wb") as f:
        np.savez_compressed(f, identity=identity, bounds=np.array([r0,r1,c0,c1]), upland=upland,
                            valid=valid_count, source=source_count, ocean=ocean, unknown=unknown,
                            histogram=hist, invalid_pixels=invalid_pixels,nodata_only=nodata_only,
                            masked_valid_pixels=masked_valid_pixels,masked_upland_pixels=masked_upland_pixels,
                            seconds=time.monotonic()-started)
    tmp.replace(cache)
    return str(cache)


def netcdf(path, g, years, counts=True):
    f = netCDF4.Dataset(path, "w", format="NETCDF4")
    for name, length in [("year", len(years)), ("lat",g["height"]), ("lon",g["width"]), ("nv",2)]:
        f.createDimension(name,length)
    f.createVariable("year", "i4", ("year",))[:] = years
    f["year"].long_name = "calendar year"
    for name, units, standard in [("lat","degrees_north","latitude"),("lon","degrees_east","longitude")]:
        v=f.createVariable(name,"f8",(name,)); v[:]=g[name]
        v.units=units; v.standard_name=standard; v.axis="Y" if name=="lat" else "X"
        v.bounds=name+"_bounds"
        b=f.createVariable(name+"_bounds","f8",(name,"nv"))
        b[:]=np.column_stack([g[name+"_edges"][:-1],g[name+"_edges"][1:]])
    chunks=(1,min(100,g['height']),min(200,g['width']))
    for name,desc in [('upland_fraction','Fraction of valid class-0/180-187 pixels classified as non-wetland'),
                      ('valid_fraction','Valid class-0/180-187 pixels divided by all observed source pixel positions')]:
        v=f.createVariable(name,"f4",("year","lat","lon"),zlib=True,complevel=4,shuffle=True,
                           chunksizes=chunks,fill_value=np.float32(np.nan))
        v.units="1"; v.long_name=desc
        v.valid_min=np.float32(0); v.valid_max=np.float32(1)
        v.cell_methods="lat: lon: mean (equal native pixel counts assigned by pixel center)"
        v.grid_mapping="crs"
    diagnostics=[('source_count','All observed native pixel positions, including excluded and source-masked pixels'),
                 ('unknown_count','Raw class-188 pixel count, excluded from valid denominator')]
    if counts:
        diagnostics += [('upland_count','Source-valid class-0 pixels'),('valid_count','Source-valid class-0/180-187 pixels'),
                        ('ocean_count','Raw class-255 ocean pixel count, excluded from valid denominator')]
    for name,desc in diagnostics:
        c=f.createVariable(name,"u4",("year","lat","lon"),zlib=True,complevel=4,shuffle=True,chunksizes=chunks,fill_value=False)
        c.units="1"; c.long_name=desc; c.grid_mapping="crs"
    crs=f.createVariable("crs","i4")
    crs.grid_mapping_name="latitude_longitude"; crs.epsg_code="EPSG:4326"
    crs.semi_major_axis=6378137.; crs.inverse_flattening=298.257223563
    crs.GeoTransform=" ".join(str(g["transform"][i]) for i in [2,0,1,5,3,4])
    f.Conventions="CF-1.10"
    f.title="GWL_FCS30D upland fraction on the methane product 0.05 degree grid"
    f.source=SOURCE; f.source_doi="10.5281/zenodo.10068479"; f.reference_paper=PAPER
    f.source_resolution="Nominal 30 m; geographic pixel spacing approximately 0.000269494585 degrees; exact native transforms retained in annual inventories"
    f.class_definition=json.dumps(CLASSES)
    f.class_mapping="0 -> upland numerator 1; 180-187 -> non-upland, valid denominator 1; 188 and 255 -> excluded from numerator and valid denominator"
    f.nodata_handling="Source invalid masks and raw codes 188/255 excluded from upland numerator and valid denominator. Upland fraction is NaN when valid_count=0."
    f.valid_fraction_definition="valid_count/source_count; source_count includes all observed nominal-clipped pixel positions, including excluded classes and source nodata. NaN where source_count=0. Missing tiles are not filled."
    f.class_policy_authority="User-approved mapping 2026-10-10; code188 has no confirmed formal class definition. Ocean255 intentionally excluded."
    f.aggregation_method="Equal native pixel counts; source pixel centers assigned to reference cell boundaries; nominal 5x5 degree tile clipping removes GeoTIFF overhang."
    f.reprojection="None; both grids are EPSG:4326. No resampling."
    f.grid_reference=g["reference"]; f.grid_sha256=g["signature"]; f.algorithm=ALGORITHM
    f.history=datetime.now(timezone.utc).isoformat()+": generated by gwl_upland_005deg.py"
    return f


def aggregate(year, base, reference, workers, chunk_rows):
    started=time.monotonic()
    archive=download(year,base)
    after_download=time.monotonic()
    g=grid(reference)
    entries=extract_inventory(year,archive,base)
    after_inventory=time.monotonic()
    cache=base / "tile_counts" / str(year)
    cache.mkdir(parents=True,exist_ok=True)
    small_grid={k:g[k] for k in ("height","width","transform","signature")}
    tasks=[(e,small_grid,str(cache / (Path(e["name"]).stem+".npz")),chunk_rows) for e in entries]
    shape=(g["height"],g["width"])
    u=np.zeros(shape,dtype=np.uint32); v=np.zeros(shape,dtype=np.uint32); o=np.zeros(shape,dtype=np.uint32)
    s=np.zeros(shape,dtype=np.uint32); q=np.zeros(shape,dtype=np.uint32)
    hist=np.zeros(256,dtype=np.uint64); invalid=0; nodata_only=0; masked_valid=0; masked_upland=0; tile_seconds=[]
    with ProcessPoolExecutor(max_workers=workers) as pool:
        for i,p in enumerate(pool.map(count_tile,tasks,chunksize=1),1):
            with np.load(p) as z:
                r0,r1,c0,c1=z["bounds"]
                sl=np.s_[r0:r1,c0:c1]
                u[sl]+=z["upland"]; v[sl]+=z["valid"]; o[sl]+=z["ocean"]
                s[sl]+=z['source']; q[sl]+=z['unknown']
                hist+=z["histogram"]; invalid+=int(z["invalid_pixels"]); tile_seconds.append(float(z["seconds"]))
                nodata_only+=int(z['nodata_only']); masked_valid+=int(z['masked_valid_pixels']); masked_upland+=int(z['masked_upland_pixels'])
            if i%20==0 or i==len(tasks):
                print(f"{year}: {i}/{len(tasks)} tiles; elapsed {(time.monotonic()-started)/60:.1f} min",flush=True)
    frac,coverage=fractions(u,v,s)
    after_counts=time.monotonic()
    if (int(u.sum(dtype=np.uint64))!=int(hist[0])-masked_upland
            or int(o.sum(dtype=np.uint64))!=int(hist[255]) or int(q.sum(dtype=np.uint64))!=int(hist[188])
            or int(v.sum(dtype=np.uint64))!=int(hist[VALID_CODES].sum(dtype=np.uint64))-masked_valid
            or int(s.sum(dtype=np.uint64))!=int(hist.sum(dtype=np.uint64))
            or int(s.sum(dtype=np.uint64))!=int(v.sum(dtype=np.uint64))+int(o.sum(dtype=np.uint64))+int(q.sum(dtype=np.uint64))+nodata_only):
        raise RuntimeError("Global count conservation check failed")
    directory=base / "upland_005deg"; directory.mkdir(parents=True,exist_ok=True)
    output=directory / f"GWL_FCS30D_upland_fraction_{year}_005deg.nc"
    tmp=output.with_suffix(".nc.part")
    with netcdf(tmp,g,[year]) as f:
        for name,value in [('upland_fraction',frac),('valid_fraction',coverage),('upland_count',u),
                           ('valid_count',v),('source_count',s),('ocean_count',o),('unknown_count',q)]:
            f[name][0]=value
        f.source_archive_md5=md5(archive); f.source_tile_count=len(entries)
        f.source_nodata_values=json.dumps(list({e['nodata'] for e in entries}))
        f.source_native_pixel_spacing_degrees=json.dumps(sorted({(e['transform'][0],e['transform'][4]) for e in entries}))
    tmp.replace(output)
    elapsed=time.monotonic()-started
    stats={"year":year,"tile_count":len(entries),"wall_seconds_this_run":elapsed,
           "download_or_wait_seconds":after_download-started,"inventory_extraction_seconds":after_inventory-after_download,
           "aggregation_wall_seconds":after_counts-after_inventory,"netcdf_write_seconds":time.monotonic()-after_counts,
           "sum_tile_compute_seconds":sum(tile_seconds),"output_bytes":output.stat().st_size,
           "classes":{str(i):int(hist[i]) for i in np.flatnonzero(hist)},"invalid_source_pixels":invalid,
           "covered_cells":int(np.count_nonzero(s)),"uncovered_cells":int(np.count_nonzero(s==0)),
           "valid_cells":int(np.count_nonzero(v)),"excluded_pixels":int(s.sum(dtype=np.uint64)-v.sum(dtype=np.uint64)),
           "unknown_pixel_count":int(hist[188]),"unknown_target_cells":int(np.count_nonzero(q)),
           "unknown_max_fraction":float(np.max(q[s>0]/s[s>0]))}
    atomic_json(directory / f"timing_{year}.json",stats)
    print(f"{year}: saved {output}; {elapsed/60:.1f} min",flush=True)
    return output


def source_cell_counts(entries,g,row,col):
    west,east=g['lon_edges'][col:col+2]
    north,south=g['lat_edges'][row:row+2]
    counts=np.zeros(5,dtype=np.uint64)
    for entry in entries:
        left,bottom,right,top=entry['nominal_bounds']
        if right<=west or left>=east or top<=south or bottom>=north:
            continue
        with rasterio.open(entry['path']) as s:
            x=s.transform.c+(np.arange(s.width)+.5)*s.transform.a
            y=s.transform.f+(np.arange(s.height)+.5)*s.transform.e
            cc=np.flatnonzero((x>=max(left,west))&(x<min(right,east)))
            rr=np.flatnonzero((y<=min(top,north))&(y>max(bottom,south)))
            if not len(cc) or not len(rr):
                continue
            window=Window(int(cc[0]),int(rr[0]),len(cc),len(rr))
            raw=s.read(1,window=window)
            source_valid=s.read_masks(1,window=window)!=0
            valid=source_valid & ((raw==0)|((raw>=180)&(raw<=187)))
            counts+=np.array([np.count_nonzero(valid&(raw==0)),np.count_nonzero(valid),raw.size,
                              np.count_nonzero(raw==255),np.count_nonzero(raw==188)],dtype=np.uint64)
    return counts


def validate(year,base,reference):
    g=grid(reference)
    path=base / f"upland_005deg/GWL_FCS30D_upland_fraction_{year}_005deg.nc"
    with netCDF4.Dataset(path) as f:
        f.set_auto_mask(False)
        frac=f["upland_fraction"][0]; coverage=f['valid_fraction'][0]
        u=f["upland_count"][0]; v=f["valid_count"][0]; o=f["ocean_count"][0]
        s=f['source_count'][0]; q=f['unknown_count'][0]
        exact_lat=np.array_equal(f["lat"][:],g["lat"]); exact_lon=np.array_equal(f["lon"][:],g["lon"])
        exact_bounds=bool(np.array_equal(f['lat_bounds'][:],np.column_stack([g['lat_edges'][:-1],g['lat_edges'][1:]]))
                          and np.array_equal(f['lon_bounds'][:],np.column_stack([g['lon_edges'][:-1],g['lon_edges'][1:]])))
        same_algorithm=f.algorithm==ALGORITHM
    finite=np.isfinite(frac)
    source_covered=s>0
    pure_ocean=(o>0)&(o==s)
    pure_unknown=(q>0)&(q==s)
    recompute,recoverage=fractions(u,v,s)
    checks={"shape":frac.shape==(g["height"],g["width"]),"exact_lat":exact_lat,"exact_lon":exact_lon,
            'exact_bounds':exact_bounds,'algorithm':same_algorithm,
            "range":bool(np.all((frac[finite]>=0)&(frac[finite]<=1))),
            'valid_fraction_range':bool(np.all((coverage[source_covered]>=0)&(coverage[source_covered]<=1))),
            "ratio":bool(np.array_equal(frac,recompute,equal_nan=True)),
            'valid_fraction_ratio':bool(np.array_equal(coverage,recoverage,equal_nan=True)),
            "invalid_nan":bool(np.array_equal(~finite,v==0)),
            'source_uncovered_nan':bool(np.array_equal(~np.isfinite(coverage),s==0)),
            'ocean_excluded':bool(np.all(v[pure_ocean]==0)&np.all(~finite[pure_ocean])&np.all(coverage[pure_ocean]==0)),
            'unknown_excluded':bool(np.all(v[pure_unknown]==0)&np.all(~finite[pure_unknown])&np.all(coverage[pure_unknown]==0)),
            "counts_consistent":bool(np.all(u<=v)&np.all(v.astype(np.uint64)+o+q<=s))}
    checks['ocean_present']=bool(pure_ocean.sum()>0)
    entries=json.loads((base/f'metadata/inventory_{year}.json').read_text())['tiles']
    samples=[("Lake Superior",47.7,-87.5,"low"),("Lake Victoria",-1.0,33.0,"low"),
             ("Lake Baikal",53.5,108.5,"low"),("Sudd",7.5,30.5,"wetland"),
             ("Mukhrino station mixed cell",60.8889,68.7026,"mixed"),
             ("Mukhrino mire west cell",60.875,68.675,"wetland"),("West Siberian upland",60.5,72.5,"high"),
             ("Sahara",25.0,10.0,"high"),
             ("Australian upland",-25.0,133.0,"high"),("US upland",39.0,-105.0,"high"),
             ("Pacific ocean",0.0,-150.0,"ocean"),("Atlantic coastal ocean",28.0,-15.0,"ocean"),
             ("Tile seam west",31.0,119.975,"seam"),("Tile seam east",31.0,120.025,"seam"),
             ("Tile seam north",30.025,120.0,"seam"),("Tile seam south",29.975,120.0,"seam"),
             ('Unknown188 A',63.919192,57.081441,'unknown'),('Unknown188 B',61.966973,55.501934,'unknown'),
             ('Unknown188 Mauritius',-20.255616,57.489187,'unknown')]
    sample_results=[]
    for name,lat,lon,kind in samples:
        r=int(np.floor((lat-g['transform'][5])/g['transform'][4])); c=int(np.floor((lon-g['transform'][2])/g['transform'][0]))
        value=float(frac[r,c]) if finite[r,c] else None
        native=source_cell_counts(entries,g,r,c)
        same=bool(np.array_equal(native,[u[r,c],v[r,c],s[r,c],o[r,c],q[r,c]]))
        checks[name+' native_counts']=same
        sample_results.append({"name":name,"lat_center":float(g['lat'][r]),"lon_center":float(g['lon'][c]),
                               "kind":kind,"fraction":value,'valid_fraction':float(coverage[r,c]) if source_covered[r,c] else None,
                               "upland_count":int(u[r,c]),"valid_count":int(v[r,c]),"ocean_count":int(o[r,c]),
                               'source_count':int(s[r,c]),'unknown_count':int(q[r,c]),
                               "independent_native_counts_match":same})
        if year==2020 and kind in ("low","high"):
            checks[name]=value is not None and (value<0.1 if kind=="low" else value>0.9)
        elif year==2020 and kind=='wetland':
            checks[name]=value is not None and value<0.5
        elif kind=="ocean":
            checks[name]=value is None and v[r,c]==0
        elif year==2020 and kind=='unknown':
            checks[name]=q[r,c]>0 and coverage[r,c]<1
    with rasterio.open(reference) as methane_source:
        methane_valid=np.isfinite(methane_source.read(1))
    seam=[]
    for axis in (0,1):
        if axis==0:
            valid=finite[1:]&finite[:-1]; delta=np.abs(frac[1:]-frac[:-1]); indices=np.arange(1,frac.shape[0])
            seam_mask=(indices%100==0)[:,None]
        else:
            valid=finite[:,1:]&finite[:,:-1]; delta=np.abs(frac[:,1:]-frac[:,:-1]); indices=np.arange(1,frac.shape[1])
            seam_mask=(indices%100==0)[None,:]
        for label,mask in [("tile_boundaries",valid&seam_mask),("other_cells",valid&~seam_mask)]:
            values=delta[mask]
            seam.append({"axis":axis,"group":label,"pairs":int(values.size),"mean_abs_difference":float(values.mean()),"p99":float(np.quantile(values,.99))})
    peat_rows=np.flatnonzero((g['lat']>60.8)&(g['lat']<60.95))
    peat_cols=np.flatnonzero((g['lon']>68.6)&(g['lon']<68.8))
    peat_index=np.ix_(peat_rows,peat_cols)
    peat_valid=int(v[peat_index].sum(dtype=np.uint64))
    peat_fraction=float(u[peat_index].sum(dtype=np.uint64)/peat_valid) if peat_valid else None
    if year==2020:
        checks['Mukhrino peatland neighborhood']=peat_fraction is not None and peat_fraction<.5
    checks={name:bool(value) for name,value in checks.items()}
    report={"year":year,"checks":checks,"passed_automatic_checks":all(checks.values()),"samples":sample_results,
            "finite_cells":int(finite.sum()),"nan_cells":int((~finite).sum()),"pure_ocean_cells":int(pure_ocean.sum()),
            'algorithm':ALGORITHM,'source_covered_cells':int(source_covered.sum()),
            'excluded_only_cells':int(np.count_nonzero(source_covered&(v==0))),
            'methane_valid_without_source':int(np.count_nonzero(methane_valid&~source_covered)),
            'methane_valid_with_no_valid_gwl_pixels':int(np.count_nonzero(methane_valid&(v==0))),
            'methane_valid_excluded_only_cells':int(np.count_nonzero(methane_valid&source_covered&(v==0))),
            'unknown_pixel_count':int(q.sum(dtype=np.uint64)),'unknown_target_cells':int(np.count_nonzero(q)),
            'unknown_max_fraction':float(np.max(q[source_covered]/s[source_covered])),
            'ocean_pixel_count':int(o.sum(dtype=np.uint64)),
            'valid_fraction_mean_on_source_covered_cells':float(np.mean(coverage[source_covered])),
            "methane_valid_without_gwl":int(np.count_nonzero(methane_valid&~finite)),
            "methane_valid_cells":int(methane_valid.sum()),"tile_seam_differences":seam,
            "valid_count_min":int(v[v>0].min()),"valid_count_max":int(v.max()),
            "site_reference_Mukhrino":"https://essd.copernicus.org/articles/13/2595/2021/",
            'Mukhrino_neighborhood_bounds':[68.6,60.8,68.8,60.95],
            'Mukhrino_neighborhood_upland_fraction':peat_fraction,
            'Mukhrino_site_note':'The published northeast-edge station cell is mixed (2020 upland fraction about0.694); nearby western peatland cell about0.090. A point location does not imply an entirely wetland0.05degree cell.',
            "visual_review_required":True}
    atomic_json(base / f"upland_005deg/qa_{year}.json",report)
    print(json.dumps(report,indent=2),flush=True)
    if not all(checks.values()):
        raise RuntimeError("QA failed; do not continue other years")
    return report


def plot(year,base,reference):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    g=grid(reference)
    with netCDF4.Dataset(base / f"upland_005deg/GWL_FCS30D_upland_fraction_{year}_005deg.nc") as f:
        f.set_auto_mask(False); values=f["upland_fraction"][0]; coverage=f['valid_fraction'][0]
    extent=[g["lon_edges"][0],g["lon_edges"][-1],g["lat_edges"][-1],g["lat_edges"][0]]
    cmap=plt.get_cmap("YlGn").copy(); cmap.set_bad("#d3d3d3")
    fig,ax=plt.subplots(figsize=(16,8))
    im=ax.imshow(values,origin="upper",extent=extent,vmin=0,vmax=1,cmap=cmap,interpolation="nearest")
    ax.set(xlabel="Longitude",ylabel="Latitude",title=f"GWL_FCS30D upland fraction {year} | methane 0.05 degree grid")
    fig.colorbar(im,ax=ax,orientation="horizontal",pad=.08,shrink=.75,label="Upland fraction among valid pixels (grey: no valid pixels; zero: wetland / inland water)")
    fig.tight_layout(); fig.savefig(base / f"upland_005deg/GWL_FCS30D_upland_fraction_{year}_global.png",dpi=180); plt.close(fig)
    fig,ax=plt.subplots(figsize=(16,8))
    coverage_cmap=plt.get_cmap('viridis').copy(); coverage_cmap.set_bad('#d3d3d3')
    im=ax.imshow(coverage,origin='upper',extent=extent,vmin=0,vmax=1,cmap=coverage_cmap,interpolation='nearest')
    ax.set(xlabel='Longitude',ylabel='Latitude',title=f'GWL_FCS30D valid fraction {year} | excludes 188 / 255 / source nodata')
    fig.colorbar(im,ax=ax,orientation='horizontal',pad=.08,shrink=.75,label='Valid pixels / observed source pixels (grey: no source coverage)')
    fig.tight_layout(); fig.savefig(base/f'upland_005deg/GWL_FCS30D_valid_fraction_{year}_global.png',dpi=180); plt.close(fig)
    regions=[("Great Lakes",(-95,-75,40,51)),("Lake Victoria",(28,36,-5,3)),("West Siberia",(60,85,53,68)),
             ("Sudd",(27,34,5,12)),("Yangtze coast",(115,125,27,37)),("Amazon",(-75,-45,-15,5))]
    fig,axes=plt.subplots(2,3,figsize=(15,9))
    for ax,(title,(west,east,south,north)) in zip(axes.ravel(),regions):
        rr=np.flatnonzero((g['lat']>=south)&(g['lat']<=north)); cc=np.flatnonzero((g['lon']>=west)&(g['lon']<=east))
        local=values[rr[0]:rr[-1]+1,cc[0]:cc[-1]+1]
        ex=[g['lon_edges'][cc[0]],g['lon_edges'][cc[-1]+1],g['lat_edges'][rr[-1]+1],g['lat_edges'][rr[0]]]
        ax.imshow(local,origin="upper",extent=ex,vmin=0,vmax=1,cmap=cmap,interpolation="nearest",aspect="auto")
        for lon in range(int(west//5)*5,int(east)+1,5): ax.axvline(lon,color="black",alpha=.15,lw=.5)
        for lat in range(int(south//5)*5,int(north)+1,5): ax.axhline(lat,color="black",alpha=.15,lw=.5)
        ax.set_xlim(ex[0],ex[1]); ax.set_ylim(ex[2],ex[3])
        ax.set_title(title); ax.set_xlabel("Longitude"); ax.set_ylabel("Latitude")
    fig.tight_layout(); fig.savefig(base / f"upland_005deg/GWL_FCS30D_upland_fraction_{year}_regions.png",dpi=180); plt.close(fig)


def combine(base,reference,years):
    g=grid(reference)
    output=base / f"upland_005deg/GWL_FCS30D_upland_fraction_{min(years)}_{max(years)}_005deg.nc"
    tmp=output.with_suffix(".nc.part")
    with netcdf(tmp,g,years,counts=False) as dst:
        dst.source_archive_checksums=json.dumps({str(y):json.loads((base/f'raw/GWL_FCS30_{y}.zip.verified.json').read_text())['checksum'] for y in years})
        dst.source_tile_counts=json.dumps({str(y):json.loads((base/f'metadata/inventory_{y}.json').read_text())['tile_count'] for y in years})
        dst.source_native_pixel_spacings_by_year=json.dumps({str(y):sorted({(e['transform'][0],e['transform'][4]) for e in json.loads((base/f'metadata/inventory_{y}.json').read_text())['tiles']}) for y in years})
        for i,year in enumerate(years):
            with netCDF4.Dataset(base / f"upland_005deg/GWL_FCS30D_upland_fraction_{year}_005deg.nc") as src:
                src.set_auto_mask(False)
                if not np.array_equal(src['lat'][:],g['lat']) or not np.array_equal(src['lon'][:],g['lon']):
                    raise RuntimeError(f"Coordinate mismatch in {year}")
                if src.algorithm!=ALGORITHM:
                    raise RuntimeError(f'Class policy mismatch in {year}')
                for name in ['upland_fraction','valid_fraction','source_count','unknown_count']:
                    for r in range(0,g['height'],100): dst[name][i,r:r+100,:]=src[name][0,r:r+100,:]
    tmp.replace(output)
    print(f"Combined {output}: {output.stat().st_size:,} bytes",flush=True)


def require_2020_review(base):
    directory=base / 'upland_005deg'
    marker=directory / '2020_visual_review_passed.json'
    if not marker.exists():
        raise RuntimeError('Other years require completed numerical and visual review of 2020')
    review=json.loads(marker.read_text())
    qa=json.loads((directory/'qa_2020.json').read_text())
    if (not qa['passed_automatic_checks'] or qa.get('algorithm')!=ALGORITHM
            or not review.get('passed') or review.get('algorithm')!=ALGORITHM
            or review.get('netcdf_md5')!=md5(directory/'GWL_FCS30D_upland_fraction_2020_005deg.nc')):
        raise RuntimeError('2020 review does not match the current validated output')


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command",choices=["download","process","validate","plot","combine"])
    parser.add_argument("--years",type=int,nargs="+",default=[2020])
    parser.add_argument("--data-dir",type=Path,default=DATA)
    parser.add_argument("--reference",type=Path,default=REFERENCE)
    parser.add_argument("--workers",type=int,default=8)
    parser.add_argument("--chunk-rows",type=int,default=256)
    args=parser.parse_args()
    if args.workers<1 or args.chunk_rows<1: parser.error("Workers and chunk rows must be positive")
    if args.command in ('download','process') and any(y!=2020 for y in args.years):
        require_2020_review(args.data_dir)
    if args.command=='download' and len(args.years)>1:
        if len(set(args.years))!=len(args.years) or any(not 2000<=y<=2022 for y in args.years):
            parser.error('Download years must be unique and within 2000-2022')
        with ThreadPoolExecutor(max_workers=4) as pool:
            list(pool.map(lambda y:download(y,args.data_dir),args.years))
        return
    if args.command=="combine": combine(args.data_dir,args.reference,args.years); return
    for year in args.years:
        if not 2000<=year<=2022: parser.error("Years must be 2000-2022")
        if args.command=="download": download(year,args.data_dir)
        elif args.command=="process": aggregate(year,args.data_dir,args.reference,args.workers,args.chunk_rows)
        elif args.command=="validate": validate(year,args.data_dir,args.reference)
        elif args.command=="plot": plot(year,args.data_dir,args.reference)


if __name__=="__main__":
    main()
