"""Japan 2004 and Norway 2022: chambers, raw LSTM and fully processed U-Net."""
import calendar

import cartopy.crs as ccrs
import matplotlib.pyplot as plt
from matplotlib.colors import Normalize
from matplotlib.lines import Line2D
from matplotlib.ticker import MaxNLocator
import numpy as np
import rasterio
from rasterio.windows import Window, bounds

from common import (FLUX_LABEL, read_chambers, cached_basemap, add_sites, flux_cmap,
                    product_metadata, postprocess_product, signature, save_figure,
                    selected_checkpoints, UNITS)


def paired_rmse(observed, *predictions):
    observed = np.asarray(observed, dtype=np.float64)
    predictions = [np.asarray(v, dtype=np.float64) for v in predictions]
    if observed.ndim != 1 or any(v.shape != observed.shape for v in predictions):
        raise ValueError("RMSE requires matching one-dimensional chamber/prediction arrays")
    used = np.isfinite(np.stack([observed, *predictions])).all(axis=0)
    if not used.any():
        raise ValueError("No common finite chamber/model observations for RMSE")
    return int(used.sum()), [float(np.sqrt(np.mean((v[used] - observed[used])**2))) for v in predictions]


def raw_lstm_region(config, year, month, source, window):
    """Re-evaluate raw Base; dividing a masked product cannot recover zeroed cells."""
    import torch
    from config import Config
    from train_residual_downscaler import load_base_lstm, sample_driver_tile

    settings = Config()
    if config.get("device", "auto") != "auto":
        settings.device = torch.device(config["device"])
    settings.base_lstm_ckpt = source.tags()["base_checkpoint"]
    torch.set_num_threads(4)
    driver_path = config["driver_dir"] / f"coarse_drivers_{year}.npy"
    stats_path = config["driver_dir"] / "normalization_all.npz"
    with np.load(stats_path) as stats:
        x_mean, x_std = stats["x_mean"], stats["x_std"]
        y_mean, y_std = stats["y_mean"][month - 1], stats["y_std"][month - 1]
    latitude = source.transform.f + (window.row_off + np.arange(int(window.height)) + .5) * source.transform.e
    longitude = source.transform.c + (window.col_off + np.arange(int(window.width)) + .5) * source.transform.a
    drivers, _ = sample_driver_tile(np.load(driver_path, mmap_mode="r"), latitude, longitude)
    sequences = drivers.reshape(-1, 12, settings.input_size)
    valid = np.isfinite(sequences).all(axis=(1, 2))
    flux = np.full(len(sequences), np.nan, dtype=np.float32)
    model = load_base_lstm(settings)
    with torch.inference_mode():
        inputs = torch.as_tensor((sequences[valid] - x_mean) / x_std, device=settings.device)
        _, prediction = model(inputs)
        flux[valid] = prediction[:, month - 1].cpu().numpy() * y_std + y_mean
    tags = source.tags()
    metadata = {key: tags[key] for key in ("base_checkpoint", "base_checkpoint_sha256")}
    metadata.update(postprocessing_formula="none", units=UNITS,
                    mask="Finite drivers in all 12 months; no upland, aridity or AlphaEarth mask",
                    sources=signature([settings.base_lstm_ckpt, driver_path, stats_path]),
                    device=str(settings.device))
    return flux.reshape(drivers.shape[:2]), metadata


def load_region(config, name, year):
    # Preserve original case selection, coarse-parent assignment, crop and grid annotations.
    from plot_local_residual_diagnostics import CASES, parent_ids, crop_parent
    case = next(c.copy() for c in CASES if c["name"] == name and c["year"] == year)
    case["month"] = config["month"]
    samples = read_chambers(config, year, case["month"])
    target_id = case["parent_row"] * 720 + case["parent_col"]
    keep = parent_ids(samples["row"], samples["col"]) == target_id
    samples = {key: value[keep] for key, value in samples.items()}
    if not len(samples["flux"]):
        raise ValueError(f"No chamber observations for {name}, {year}, month {case['month']}")
    origin = (min(int(samples["row"][0]) // 256 * 256, 3600 - 256),
              min(int(samples["col"][0]) // 256 * 256, 7200 - 256))
    rows, cols = np.meshgrid(np.arange(origin[0], origin[0] + 256),
                             np.arange(origin[1], origin[1] + 256), indexing="ij")
    crop = crop_parent({"parent_mask": parent_ids(rows, cols) == target_id})
    r0, r1, c0, c1 = crop["local_window"]
    window = Window(origin[1] + c0, origin[0] + r0, c1 - c0, r1 - r0)
    outputs, metadata = {}, {}
    path, _ = product_metadata(config, year)
    with rasterio.open(path) as source:
        stored = source.read(case["month"], window=window, masked=True).filled(np.nan)
        outputs["residual"], metadata["residual"] = postprocess_product(stored, source, config, window)
        outputs["base"], metadata["base"] = raw_lstm_region(config, year, case["month"], source, window)
        west, south, east, north = bounds(window, source.transform)
    samples["local_row"] = samples["row"] - int(window.row_off)
    samples["local_col"] = samples["col"] - int(window.col_off)
    center_lon = case["parent_col"] / 2 - 180
    center_lat = case["parent_row"] / 2 - 90
    return {"name": name, "year": year, "case": case, "samples": samples, "outputs": outputs,
            "extent": (west, east, south, north),
            "target_extent": (center_lon - 0.25, center_lon + 0.25, center_lat - 0.25, center_lat + 0.25),
            "metadata": metadata, "sources": signature([path, config["aridity_path"]]),
            "window": list(window.flatten())}


def plot_figure(config):
    plt.rcParams.update({
        "font.size": 14,
        "axes.titlesize": 15,
        "axes.labelsize": 14,
        "xtick.labelsize": 12,
        "ytick.labelsize": 12,
        "legend.fontsize": 13,
    })
    from plot_local_residual_diagnostics import add_grid
    regions = [load_region(config, config["japan_case"], 2004), load_region(config, "Norway", 2022)]
    fig, axes = plt.subplots(2, 3, figsize=(11.5, 9.2), subplot_kw={"projection": ccrs.PlateCarree()})
    fig.subplots_adjust(left=0.065, right=0.985, top=0.92, bottom=0.14, wspace=0.12, hspace=0.32)
    lower, upper = config["regional_limits"]
    cmap = flux_cmap()
    cmap.set_over(cmap(1.0))
    norm = Normalize(vmin=lower, vmax=upper)
    ticks = MaxNLocator(nbins=5, integer=True).tick_values(lower, upper)
    ticks = ticks[(ticks >= lower) & (ticks <= upper)]
    audit = {"month": config["month"], "color_limits": config["regional_limits"], "cases": [],
             "color_normalization": {"type": "linear", "ticks": ticks.tolist()},
             "checkpoints": selected_checkpoints(),
             "rmse_method": "Individual chamber observations in the displayed month; Base/final share the same finite observations; physical mg CH4 m-2 day-1; all-data fit, not held-out validation",
             "product": "Raw LSTM on native ERA5 driver cells; U-Net * annual upland fraction * static aridity fraction",
             "observations": "Individual physical-unit chamber measurements retained unchanged; model products are per grid area and chamber footprints need not match that area definition",
             "basemap": "none" if config["without_basemap"] else "cached OpenStreetMap"}
    for i, region in enumerate(regions):
        samples = region["samples"]
        values_at_sites = [samples["flux"]] + [region["outputs"][key][samples["local_row"], samples["local_col"]]
                                                     for key in ("base", "residual")]
        n_used, rmses = paired_rmse(*values_at_sites)
        titles = [f"Chamber sites (n={len(samples['flux'])})",
                  f"LSTM\nRMSE = {rmses[0]:.3f} (n={n_used})",
                  f"U-Net × post process\nRMSE = {rmses[1]:.3f} (n={n_used})"]
        name = "Japan (43°N, 142°E)" if region["name"] == "Japan_43N_142E" else (
               "Japan (35°N, 137.5°E)" if region["name"].startswith("Japan") else "Norway (60°N, 10.5°E)")
        for j, axis in enumerate(axes[i]):
            axis.set_facecolor("0.92")
            axis.set_extent(region["extent"], crs=ccrs.PlateCarree())
            if j == 0:
                if not config["without_basemap"]:
                    cached_basemap(axis, config["regional_basemap_cache"], 9)
            else:
                key = ("base", "residual")[j - 1]
                image = axis.imshow(region["outputs"][key], origin="upper", extent=region["extent"],
                                    transform=ccrs.PlateCarree(), interpolation="nearest", cmap=cmap,
                                    norm=norm, rasterized=True)
            add_grid(axis, region["extent"], region["target_extent"])
            add_sites(axis, samples, values_at_sites[j])
            axis.set_title(titles[j], fontsize=15)
            if j:
                axis.set_ylabel("")
            if i == 0:
                axis.set_xlabel("")
            axis.tick_params(labelsize=12)
        axes[i, 0].text(0, 1.18, f"({chr(97 + i)}) {name}, {calendar.month_name[config['month']]} {region['year']}",
                        transform=axes[i, 0].transAxes, fontsize=16)
        audit["cases"].append({key: region[key] for key in ("name", "year", "sources", "metadata", "window", "extent")} | {
            "rmse": {"base": rmses[0], "final": rmses[1], "n_used": n_used, "units": "mg CH4 m-2 day-1"},
            "n_chambers": len(samples["flux"]), "values_at_chambers": {
                key: [float(v) if np.isfinite(v) else None for v in vals]
                for key, vals in zip(("observed", "base", "final"), values_at_sites)}})
    cax = fig.add_axes([0.34, 0.065, 0.47, 0.019])
    bar = fig.colorbar(image, cax=cax, orientation="horizontal", extend="min", ticks=ticks)
    bar.set_label(FLUX_LABEL, fontsize=14)
    bar.ax.tick_params(labelsize=12)
    fig.legend(handles=[Line2D([], [], marker="o", linestyle="none", color="#c62828", markersize=5, label="Chamber site")],
               loc="lower left", bbox_to_anchor=(0.055, 0.015), frameon=False, fontsize=14)
    # fig.text(0.985, 0.008, "RMSE: displayed-month chamber observations; all-data fit", ha="right", fontsize=8.5)
    return save_figure(fig, "regional_comparison_japan_2004_norway_2022", config, audit)


if __name__ == "__main__":
    from plot_figures import single_main
    single_main("regional")
