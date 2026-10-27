"""Evaluate the EXISTING LSTM on its native 0.5° driver grid; never train."""
import calendar
from pathlib import Path

import netCDF4
import numpy as np

from common import ROOT, signature, write_json, product_metadata, UNITS


def prepare_baseline(config):
    """Cache monthly predictions, using the exact Base checkpoint of panel (a).

    The original extrapolation.py has import-time inference and only a 2020
    input file. Reuse its model loader and the existing all-year driver caches
    instead. No AlphaEarth or upland mask is required by the Base LSTM.
    """
    import torch
    from config import Config
    from train_residual_downscaler import load_base_lstm

    start, end = config["years"]
    _, product_tags = product_metadata(config, start)
    checkpoint = Path(product_tags["base_checkpoint"])
    driver_dir = config["driver_dir"]
    stats_path = driver_dir / "normalization_all.npz"
    coord_path = ROOT / "Dataset/driver/clelev.nc"
    grid_path = driver_dir / "grid.npz"
    sources = [checkpoint, stats_path, coord_path, grid_path]
    for year in range(start, end + 1):
        sources += [driver_dir / f"coarse_drivers_{year}.npy", driver_dir / f"soil_moisture_{year}.npy"]
        _, tags = product_metadata(config, year)
        if tags["base_checkpoint"] != str(checkpoint):
            raise ValueError("Monthly products mix Base checkpoints")
    identity = {"algorithm": "native_coarse_lstm_v1", "sources": signature(sources),
                "years": config["years"], "units": UNITS,
                "checkpoint": str(checkpoint), "upland_fraction_applied": False,
                "mask": "finite values of all 17 drivers in every month; no AE/GWL mask"}
    manifest = config["cache_dir"] / "lstm_baseline_sources.json"
    import json
    reuse = manifest.exists() and json.loads(manifest.read_text()) == identity
    if not reuse:
        # Invalidate before writing any new year, so partial jobs cannot be reused.
        manifest.unlink(missing_ok=True)
    settings = Config()
    settings.base_lstm_ckpt = str(checkpoint)
    torch.set_num_threads(4)
    model = None
    with netCDF4.Dataset(coord_path) as ds:
        lat, lon = np.asarray(ds["lat"][:]), np.asarray(ds["lon"][:])
    with np.load(stats_path) as stats, np.load(grid_path) as grid:
        x_mean, x_std = stats["x_mean"], stats["x_std"]
        y_mean, y_std = stats["y_mean"], stats["y_std"]
        soil_lat, soil_lon = grid["soil_latitude"], grid["soil_longitude"]
    # These exact coordinates are also the nearest-cell selection used by final inference.
    r = np.abs(soil_lat[:, None] - lat[None]).argmin(axis=0)
    c = np.abs(((soil_lon[:, None] - np.mod(lon, 360)[None] + 180) % 360) - 180).argmin(axis=0)
    if not np.allclose(soil_lat[r], lat) or not np.allclose(soil_lon[c], np.mod(lon, 360)):
        raise ValueError("Soil-moisture centers do not coincide with the native coarse grid")
    for year in range(start, end + 1):
        path = config["cache_dir"] / f"lstm_baseline_05deg_{year}.npz"
        if reuse and path.exists():
            continue
        if model is None:
            model = load_base_lstm(settings)
        coarse = np.load(driver_dir / f"coarse_drivers_{year}.npy", mmap_mode="r")
        soil = np.load(driver_dir / f"soil_moisture_{year}.npy", mmap_mode="r")
        if coarse.shape != (len(lat), len(lon), 12, 16):
            raise ValueError(f"Unexpected coarse drivers for {year}: {coarse.shape}")
        values = np.empty((len(lat), len(lon), 12, 17), dtype=np.float32)
        values[..., :16] = coarse
        values[..., 16] = soil[:, r[:, None], c[None, :]].transpose(1, 2, 0)
        values = values.reshape(-1, 12, 17)
        valid = np.isfinite(values).all(axis=(1, 2))
        indices = np.flatnonzero(valid)
        flux = np.full((len(values), 12), np.nan, dtype=np.float32)
        with torch.inference_mode():
            for offset in range(0, len(indices), 4096):
                selected = indices[offset:offset + 4096]
                drivers = torch.as_tensor((values[selected] - x_mean) / x_std, device=settings.device)
                _, prediction = model(drivers)
                flux[selected] = prediction.cpu().numpy() * y_std + y_mean
        flux = flux.reshape(len(lat), len(lon), 12).transpose(2, 0, 1)
        if not np.isfinite(flux[:, valid.reshape(len(lat), len(lon))]).all():
            raise ValueError(f"Nonfinite baseline prediction on valid drivers: {year}")
        temp = path.with_suffix(".part.npz")
        np.savez_compressed(temp, flux=flux, lat=lat, lon=lon,
                            days=[calendar.monthrange(year, m)[1] for m in range(1, 13)])
        temp.replace(path)
        print(f"Cached native 0.5° LSTM {year}: {valid.sum():,} cells; {settings.device}", flush=True)
    write_json(manifest, identity)
    return identity
