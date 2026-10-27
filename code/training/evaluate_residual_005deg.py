"""Evaluate Base and history U-Net at all observed 0.05-degree chamber pixels."""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import rasterio
from rasterio.windows import Window
from sklearn.metrics import mean_squared_error, r2_score
import torch

from config import Config
from train_residual_downscaler import (
    HISTORY_CHECKPOINT, ROOT, ResidualTileDataset, ResidualUNetDownscaler,
    base_lstm_for_tiles, load_base_lstm,
)


@torch.inference_mode()
def evaluate_year(year, base_model, unet, device, dataset=None, check_global=True):
    """Sample monthly ``[12,1,H,W]`` predictions at original chamber locations."""
    dataset = ResidualTileDataset(year, tile_size=256) if dataset is None else dataset
    with np.load(dataset.data_dir / f"chamber_{year}.npz") as source:
        chamber = {key: source[key][dataset.site_indices] for key in source.files}
    predictions = np.full((len(dataset.site_rows), 12, 2), np.nan, np.float32)
    valid_sites = np.zeros(len(dataset.site_rows), dtype=bool)
    annual_checks = []
    map_dir = Path(__file__).resolve().parent / "extrapolation_maps/static_ae_history"
    annual_path = map_dir / f"Global_CH4_Map_lstm_alphaearth_unet_{year}_005deg_ynorm.tif"

    for index, (row0, col0) in enumerate(dataset.origins):
        item = dataset[index]
        drivers = item["drivers"][None].to(device)  # [1,12,17,H,W]
        height, width = drivers.shape[-2:]
        valid = item["valid"].to(device)
        base = base_lstm_for_tiles(base_model, drivers).reshape(12, 1, height, width)
        base = base.masked_fill(~valid[None, None], 0)
        final = base
        if unet is not None:
            final, _, _ = unet(
                base, drivers[0],
                item["alphaearth"][None].to(device).expand(12, -1, -1, -1),
            )
        mean = torch.as_tensor(dataset.y_mean, device=device)[:, None, None, None]
        std = torch.as_tensor(dataset.y_std, device=device)[:, None, None, None]
        base = (base * std + mean)[:, 0].cpu().numpy()
        final = (final * std + mean)[:, 0].cpu().numpy()

        inside = (
            (dataset.site_rows >= row0) & (dataset.site_rows < row0 + height)
            & (dataset.site_cols >= col0) & (dataset.site_cols < col0 + width)
        )
        rows = dataset.site_rows[inside] - row0
        cols = dataset.site_cols[inside] - col0
        predictions[inside, :, 0] = base[:, rows, cols].T
        predictions[inside, :, 1] = final[:, rows, cols].T
        valid_sites[inside] = item["valid"].numpy()[rows, cols]

        if unet is not None and check_global and annual_path.exists():
            with rasterio.open(annual_path) as source:
                saved = source.read(1, window=Window(col0, row0, width, height))
            difference = np.abs(final[:, rows, cols].mean(axis=0) - saved[rows, cols])
            annual_checks.extend(difference[np.isfinite(difference)].tolist())

    sites, months = np.where(np.isfinite(chamber["labels"]))
    result = pd.DataFrame({
        "year": year, "site_year_index": dataset.site_indices[sites], "month": months + 1,
        "latitude": chamber["latitude"][sites], "longitude": chamber["longitude"][sites],
        "row": chamber["row"][sites], "col": chamber["col"][sites],
        "observed": chamber["labels"][sites, months],
        "base": predictions[sites, months, 0], "unet": predictions[sites, months, 1],
        "valid_input": valid_sites[sites],
    })
    models = ["base", "unet"]
    if unet is None:
        result = result.drop(columns="unet")
        models = ["base"]
    result.loc[~result["valid_input"], models] = np.nan
    result["used"] = result["valid_input"] & np.isfinite(result[models]).all(axis=1)
    print(f"{year}: {result['used'].sum()}/{len(result)} chamber-months; {len(dataset)} tiles", flush=True)
    return result, annual_checks


def metric_rows(data, period, unit, models=("base", "unet")):
    """Compute pooled physical-unit RMSE and R² on the same observations."""
    observed = data["observed"].to_numpy(dtype=np.float64)
    rows = []
    for model in models:
        predicted = data[model].to_numpy(dtype=np.float64)
        rows.append({
            "period": period, "unit": unit, "model": model, "n": len(data),
            "r2": r2_score(observed, predicted),
            "rmse": np.sqrt(mean_squared_error(observed, predicted)),
        })
    return rows


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--years", type=int, nargs="+")
    parser.add_argument(
        "--output-dir", type=Path,
        default=Path(__file__).resolve().parent / "extrapolation_maps/evaluation_005deg",
    )
    args = parser.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    years = args.years or [
        int(path.stem.split("_")[1])
        for path in sorted((ROOT / "data_processed/residual_005deg").glob("chamber_*.npz"))
        if np.isfinite(np.load(path)["labels"]).any()
    ]
    config = Config()
    torch.set_num_threads(4)
    base = load_base_lstm(config)
    unet = ResidualUNetDownscaler(
        config.input_size, config.alphaearth_channels,
        config.residual_hidden, config.residual_depth,
    ).to(config.device)
    checkpoint = (Path(__file__).resolve().parent / HISTORY_CHECKPOINT).resolve()
    unet.load_state_dict(torch.load(checkpoint, map_location=config.device, weights_only=True))
    unet.eval()
    print(f"Device: {config.device}; U-Net: {checkpoint}", flush=True)
    print("All-data fit; monthly physical units; R² = 1 - SSE/SST", flush=True)

    frames, annual_checks = [], []
    for year in years:
        frame, checks = evaluate_year(year, base, unet, config.device)
        frames.append(frame)
        annual_checks.extend(checks)
    observations = pd.concat(frames, ignore_index=True)
    observations.to_csv(args.output_dir / "chamber_month_predictions.csv", index=False)
    used = observations[observations["used"]]
    pixels = used.groupby(["year", "month", "row", "col"], as_index=False).agg(
        observed=("observed", "mean"), base=("base", "first"),
        unet=("unet", "first"), chambers=("observed", "size"),
    )
    pixels.to_csv(args.output_dir / "pixel_month_predictions.csv", index=False)

    metrics = []
    for unit, data in (("chamber_month", used), ("pixel_month_mean", pixels)):
        for period, selected in (
            ("ALL", data), ("before_2017", data[data.year < 2017]),
            ("2017_onward", data[data.year >= 2017]),
        ):
            if len(selected) >= 2:
                metrics.extend(metric_rows(selected, period, unit))
    summary = pd.DataFrame(metrics)
    summary.to_csv(args.output_dir / "metrics.csv", index=False)
    yearly = [row for year, data in used.groupby("year")
              for row in metric_rows(data, str(year), "chamber_month")]
    pd.DataFrame(yearly).to_csv(args.output_dir / "metrics_by_year.csv", index=False)
    print(summary.to_string(index=False), flush=True)
    print(
        f"Coverage: {len(used)}/{len(observations)} chamber-months; "
        f"{len(used[['latitude', 'longitude']].drop_duplicates())} coordinates; "
        f"{len(pixels)} pixel-months", flush=True,
    )
    if annual_checks:
        print(f"Max annual U-Net difference vs saved global maps: {max(annual_checks):.8g}", flush=True)
    print(f"Results: {args.output_dir}", flush=True)


if __name__ == "__main__":
    main()
