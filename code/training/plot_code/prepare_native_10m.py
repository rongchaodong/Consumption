"""Direct native 10 m AE inference using the accepted existing seed42 U-Net."""
import json

import numpy as np
import rasterio

from common import ROOT, UNITS, signature, selected_checkpoints, write_json


def value_statistics(values):
    data = values[np.isfinite(values)].astype(np.float64)
    if not len(data):
        raise ValueError("No finite native predictions")
    return {"n": len(data), "min": float(data.min()), "max": float(data.max()),
            "std": float(data.std()), "p01": float(np.percentile(data, 1)),
            "p99": float(np.percentile(data, 99)), "unique_values": len(np.unique(data))}


def prepare_case(config, case):
    import torch
    import plot_local_10m_unet as legacy
    from config import Config
    from plot_local_residual_diagnostics import load_models
    from extrapolation_005deg import save_geotiff

    month = config["month"]
    if month != 7:
        raise ValueError("The combined figure and its existing basemap/case selection are for July")
    prefix = f"{case['slug']}_{case['year']}_july_native_10m"
    directory = config["native_10m_dir"]
    directory.mkdir(parents=True, exist_ok=True)
    manifest = directory / f"{prefix}_inference.json"
    ae_paths = [legacy.AE_DIR / f"AlphaEarth_64D_{case['year']}_10m_{case['file_name']}_r{r:04d}_c{c:04d}.tif"
                for r, c in case["cells"]]
    input_paths = [*ae_paths, legacy.DATA_DIR / f"coarse_drivers_{case['year']}.npy",
                   legacy.DATA_DIR / "normalization_all.npz"]
    identity = {"algorithm": "direct_native_10m_seed42_original_inference_v1", "month": month,
                "checkpoints": selected_checkpoints(), "inputs": signature(input_paths)}
    paths = {name: directory / f"{prefix}_{name}.tif" for name in ("base", "final", "residual", "gate")}
    if manifest.exists() and all(p.exists() for p in paths.values()):
        metadata = json.loads(manifest.read_text())
        if metadata["identity"] == identity:
            return paths, metadata

    settings = Config(batch_size=1)
    if config.get("device", "auto") != "auto":
        settings.device = torch.device(config["device"])
    torch.set_num_threads(4)
    if settings.device.type == "cpu":
        print("Native 10 m inference is running on CPU; submit plot_figures.pbs for GPU execution", flush=True)
    base, unet = load_models(settings, identity["checkpoints"]["unet_checkpoint"])
    # This is the original complete-mosaic forward pass: 64 native AE bands,
    # no 0.05° averaging, interpolation, output upsampling or model retraining.
    outputs, transform, crs = legacy.predict_case(case, month, settings, base, unet)
    statistics = {name: value_statistics(values) for name, values in outputs.items()}
    ae, ae_transform, ae_crs = legacy.load_mosaic(case)
    valid = np.isfinite(ae).all(axis=0)
    if ae_transform != transform or ae_crs != crs or valid.shape != outputs["final"].shape:
        raise ValueError("Native AE and prediction geometry differ")
    band_std = ae[:, valid].astype(np.float64).std(axis=1)
    if np.median(band_std) <= 0:
        raise ValueError("Native AE input is spatially constant")
    if statistics["final"]["unique_values"] <= 1:
        raise ValueError("Seed42 U-Net output is spatially constant despite variable native AE; investigate the model")
    np.testing.assert_allclose(outputs["final"][valid],
                               (outputs["base"] + outputs["residual"])[valid], rtol=1e-5, atol=1e-6)
    for name, values in outputs.items():
        temporary = paths[name].with_suffix(".part.tif")
        save_geotiff(temporary, values, crs, transform)
        with rasterio.open(temporary, "r+") as target:
            target.update_tags(**identity["checkpoints"], units="1" if name == "gate" else UNITS,
                               month=str(month), year=str(case["year"]),
                               inference="Direct native 10 m AE mosaic through trained U-Net",
                               source_resolution="10 m", sign_convention="negative denotes uptake")
        temporary.replace(paths[name])
    metadata = {"identity": identity, "prediction_statistics": statistics,
                "ae_shape": list(ae.shape), "ae_median_band_spatial_std": float(np.median(band_std)),
                "ae_band_spatial_std": band_std.tolist(), "transform": list(transform), "crs": str(crs),
                "units": UNITS, "checkpoint_version": "seed42", "device": str(settings.device),
                "method": "Reuse plot_local_10m_unet.predict_case: direct 64-band native 10 m mosaic; Base drivers copied spatially; final = Base + gated residual"}
    write_json(manifest, metadata)
    print(f"{case['slug']} seed42 native output: {statistics['final']}; AE median band std={np.median(band_std):.6f}", flush=True)
    return paths, metadata
