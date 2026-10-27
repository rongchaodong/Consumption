"""Plot all-chamber driver PDPs for Base LSTM, final 0.05° U-Net, or both.

As in the original analysis, set one driver to a constant over all 12 months,
then average physical-unit predictions over every chamber site-year and month
(including months without a chamber label). Continuous grids span the observed
min/max; categorical drivers use only the observed category codes.
AE is a fixed condition, sampled once at each station's native 0.05° pixel:
annual AE from 2017 onward, temporal-mean AE before 2017, as in final inference.
The U-Net receives a 1x1 station cell and handles replicate padding internally;
these conditional PDPs do not include neighbouring pixels or an upland mask.

Run from any directory; --max-samples and --features allow a small smoke test.
--plot-only redraws saved curves without repeating inference.
--models base skips AE and U-Net loading. --retrain-base trains a fresh LSTM
with the existing training routine, overwrites the chosen checkpoint, then plots
its PDPs. Reusing a seed and checkpoint path is allowed.
"""

import argparse
import json
import logging
import math
from pathlib import Path
import random
from types import SimpleNamespace

import matplotlib
matplotlib.use("Agg")
from matplotlib import font_manager
import matplotlib.pyplot as plt
import numpy as np
import rasterio
import torch
from torch.utils.data import DataLoader, Dataset, TensorDataset
from tqdm import tqdm

from config import Config, BASE_CHECKPOINT, REFERENCE_BASE_CHECKPOINT
from alpha_earth import Base_LSTM
from train_residual_downscaler import (
    HISTORY_CHECKPOINT, ROOT, ResidualUNetDownscaler, alphaearth_path, load_base_lstm,
)


HERE = Path(__file__).resolve().parent
NORMALIZATION = ROOT / "data_processed/residual_005deg/normalization_all.npz"
DRIVER_NAMES = [
    "clelev", "Clay", "Sand", "Silt", "cltveg", "Ph", "Bd",
    "vegetation_type_11", "climatetype", "SOC", "ch4_concentration",
    "co2_concentration", "precipitation", "solar radiation", "temperature",
    "vapor_pressure", "soil_moisture",
]
DRIVER_LABELS = [
    "Elevation", "Clay", "Sand", "Silt", "cltveg", "pH",
    "Bulk density", "Vegetation type 11", "Climate type", "Soil organic carbon",
    "CH$_4$ concentration", "CO$_2$ concentration", "Precipitation",
    "Solar radiation", "Temperature", "Vapor pressure", "Soil moisture",
]
CATEGORICAL_DRIVERS = {"cltveg", "vegetation_type_11", "climatetype"}
Y_LABEL = r"Predicted CH$_4$ flux (mg m$^{-2}$ day$^{-1}$)"


def configure_fonts(font_dir=None):
    """Register the actual Times New Roman files, including on compute nodes."""
    directories = [Path.home() / ".local/share/fonts", Path.home() / ".fonts"]
    if font_dir is not None:
        directories.insert(0, font_dir)
    for directory in directories:
        if directory.is_dir():
            for path in sorted(directory.rglob("*.ttf")):
                font_manager.fontManager.addfont(str(path))
    # Fail clearly instead of silently producing figures with a fallback font.
    font_path = font_manager.findfont(
        font_manager.FontProperties(family="Times New Roman"),
        fallback_to_default=False,
    )
    plt.rcParams.update({
        "font.family": "Times New Roman",
        "font.serif": ["Times New Roman"],
        "font.cursive": ["Times New Roman"],
        "font.size": 11,
        "mathtext.fontset": "custom",
        "mathtext.rm": "Times New Roman",
        "mathtext.it": "Times New Roman:italic",
        "mathtext.bf": "Times New Roman:bold",
        "mathtext.cal": "Times New Roman",
        "mathtext.sf": "Times New Roman",
        "mathtext.tt": "Times New Roman",
        "mathtext.fallback": None,
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
        "axes.unicode_minus": False,
    })
    print(f"Times New Roman: {font_path}", flush=True)
    return font_path


class ChamberPDPDataset(Dataset):
    """Original train+test chamber sequences, with cached station AE conditions."""

    def __init__(self, max_samples=None, load_alphaearth=True):
        data_dir = ROOT / "data_processed/chamber/all"
        x = np.concatenate([
            np.load(data_dir / f"{split}_data_x.npy").astype(np.float32)
            for split in ("train", "test")
        ])
        y = np.concatenate([
            np.load(data_dir / f"{split}_data_y.npy").astype(np.float32)
            for split in ("train", "test")
        ])
        self.total_samples = len(x)
        with np.load(NORMALIZATION) as stats:
            self.x_mean = stats["x_mean"].astype(np.float32)
            self.x_std = stats["x_std"].astype(np.float32)
            self.y_mean = stats["y_mean"].astype(np.float32)
            self.y_std = stats["y_std"].astype(np.float32)
        if x.shape[1:] != (12, 20) or not np.isfinite(x).all():
            raise ValueError("Expected finite chamber inputs with shape [N,12,20]")
        if (not np.isfinite(self.x_std).all() or np.any(self.x_std <= 0)
                or not np.isfinite(self.y_std).all() or np.any(self.y_std <= 0)):
            raise ValueError("Invalid normalization standard deviations")
        # Ensure the final model's statistics retain the original all-data scale.
        np.testing.assert_allclose(self.x_mean, np.nanmean(x, axis=(0, 1))[3:])
        np.testing.assert_allclose(self.x_std, np.nanstd(x, axis=(0, 1))[3:])
        np.testing.assert_allclose(self.y_mean, np.nanmean(y, axis=0))
        np.testing.assert_allclose(self.y_std, np.nanstd(y, axis=0))
        if max_samples is not None and max_samples < len(x):
            selected = np.linspace(0, len(x) - 1, max_samples, dtype=int)
            x, y = x[selected], y[selected]
            print(f"SMOKE TEST: using {len(x)}/{self.total_samples} site-years", flush=True)
        self.x_data = torch.from_numpy(x)
        self.features = torch.from_numpy((x[:, :, 3:] - self.x_mean) / self.x_std)
        self.y_data = y
        self.targets = torch.from_numpy((y - self.y_mean) / self.y_std)
        self.years = 1950 + (np.rint(x[:, 0, 0]).astype(int) - 1) // 12
        self.n_sites = len(np.unique(x[:, 0, 1:3], axis=0))
        self.ae_sources = {}
        if not load_alphaearth:
            self.alphaearth = torch.zeros((len(x), 64), dtype=torch.float32)
            print(f"Loaded {len(x)} site-years, {self.n_sites} stations; Base only (no AE)", flush=True)
            return
        embeddings = np.empty((len(x), 64), dtype=np.float32)
        paths = [alphaearth_path(int(year)) for year in self.years]
        for path in sorted(set(paths)):
            selected = np.array([i for i, value in enumerate(paths) if value == path])
            coords, inverse = np.unique(x[selected, 0, 1:3], axis=0, return_inverse=True)
            points = [(float(lon), float(lat)) for lat, lon in coords]
            with rasterio.open(path) as source:
                if source.count != 64 or not np.allclose(source.res, (0.05, 0.05)):
                    raise ValueError(f"Expected 64-band 0.05° AE: {path}")
                for lon, lat in points:
                    row, col = source.index(lon, lat)
                    if not (0 <= row < source.height and 0 <= col < source.width):
                        raise ValueError(f"Station ({lat}, {lon}) outside AE grid: {path}")
                values = np.ma.stack(list(source.sample(points, masked=True)))
                values = values.filled(np.nan).astype(np.float32)
            if not np.isfinite(values).all():
                bad = coords[~np.isfinite(values).all(axis=1)]
                raise ValueError(f"Missing AE for stations {bad.tolist()} in {path}")
            embeddings[selected] = values[inverse]
            self.ae_sources[str(path)] = {"site_years": len(selected), "sites": len(coords)}
            print(f"AE: {path.name}: {len(coords)} sites, {len(selected)} site-years", flush=True)
        self.alphaearth = torch.from_numpy(embeddings)
        print(f"Loaded {len(x)} site-years, {self.n_sites} stations; all 12 months retained", flush=True)

    def __len__(self):
        return len(self.features)

    def __getitem__(self, index):
        return self.features[index], self.alphaearth[index]


def build_models(config, unet_checkpoint, models="both"):
    base = load_base_lstm(config)
    if models == "base":
        return base, None
    unet = ResidualUNetDownscaler(
        config.input_size, config.alphaearth_channels,
        config.residual_hidden, config.residual_depth,
    ).to(config.device)
    unet.load_state_dict(torch.load(
        unet_checkpoint, map_location=config.device, weights_only=True,
    ))
    unet.eval().requires_grad_(False)
    return base, unet


def retrain_base(config, dataset, args):
    """One fresh fit with the existing optimizer, loss, schedule and final epoch."""
    from train_residual import train_base

    checkpoint = args.base_checkpoint.resolve()
    checkpoint.parent.mkdir(parents=True, exist_ok=True)
    logging.basicConfig(filename=args.output_dir / "train.log", filemode="w",
                        format="%(asctime)s - %(message)s", level=logging.INFO)
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    if config.device.type == "cuda":
        torch.cuda.manual_seed_all(args.seed)
    # Match train_base's five-item batch interface; the LSTM ignores AE/flags.
    training_data = TensorDataset(
        dataset.features, dataset.alphaearth, torch.empty((len(dataset), 0)),
        torch.zeros(len(dataset), dtype=torch.bool), dataset.targets,
    )
    loader = DataLoader(training_data, batch_size=args.train_batch_size, shuffle=True)
    model = Base_LSTM(config).to(config.device)  # Fresh initialization, no warm start.
    metadata = {
        "checkpoint": str(checkpoint), "initialization": "fresh", "seed": args.seed,
        "epochs": args.base_epochs, "batch_size": args.train_batch_size, "lr": args.lr,
        "optimizer": "Adam", "weight_decay": 1e-4, "gradient_clip": 1.0,
        "scheduler": "CosineAnnealingLR; eta_min=1e-6",
        "loss": "MSE on observed, month-normalized chamber labels",
        "checkpoint_selection": "final epoch; no PDP-based selection",
        "site_years": len(dataset), "total_site_years": dataset.total_samples,
        "normalization": str(NORMALIZATION), "status": "training",
    }
    metadata_path = checkpoint.with_suffix(".json")
    metadata_path.write_text(json.dumps(metadata, indent=2) + "\n")
    np.savez(checkpoint.with_suffix(".normalization.npz"),
             x_mean=dataset.x_mean, x_std=dataset.x_std,
             y_mean=dataset.y_mean, y_std=dataset.y_std)
    print(f"Fresh Base: seed={args.seed}; epochs={args.base_epochs}; checkpoint={checkpoint}", flush=True)
    train_base(model, loader, config,
               SimpleNamespace(epoch=args.base_epochs, lr=args.lr), str(checkpoint))
    metadata["status"] = "complete"
    metadata_path.write_text(json.dumps(metadata, indent=2) + "\n")
    return model.eval().requires_grad_(False)


@torch.inference_mode()
def evaluate_base_fit(model, dataset, dataloader, device):
    """Physical-unit fit metrics on observed labels, not a held-out evaluation."""
    predictions = np.concatenate([
        model(drivers.to(device))[1].cpu().numpy() * dataset.y_std + dataset.y_mean
        for drivers, _ in dataloader
    ])
    observed = dataset.y_data.astype(np.float64)
    mask = np.isfinite(observed)
    if not np.isfinite(predictions[mask]).all():
        raise ValueError("Non-finite Base predictions at observed chamber labels")
    residual = predictions[mask].astype(np.float64) - observed[mask]
    return {"n": int(mask.sum()), "rmse": float(np.sqrt(np.mean(residual ** 2))),
            "r2": float(1 - np.sum(residual ** 2)
                        / np.sum((observed[mask] - observed[mask].mean()) ** 2))}


@torch.inference_mode()
def predict_models(base, unet, drivers, alphaearth):
    """Predict normalized monthly Base and final Base+residual at a station cell."""
    _, base_pred = base(drivers)
    if unet is None:
        return base_pred, None
    batch, time, channels = drivers.shape
    final, _, _ = unet(
        base_pred.reshape(batch * time, 1, 1, 1),
        drivers.reshape(batch * time, channels, 1, 1),
        alphaearth[:, None, :, None, None].expand(-1, time, -1, -1, -1)
        .reshape(batch * time, 64, 1, 1),
    )
    return base_pred, final.reshape(batch, time)


@torch.inference_mode()
def generate_pdp_for_feature(base, unet, dataset, dataloader, feature_idx,
                             device, num_grid_points=50):
    """Preserve the original constant-over-time intervention and pooled mean."""
    raw_data = dataset.x_data[:, :, feature_idx + 3].numpy().flatten()
    finite = raw_data[np.isfinite(raw_data)]
    if DRIVER_NAMES[feature_idx] in CATEGORICAL_DRIVERS:
        grid_values = np.unique(finite)  # Use the original observed category codes.
    else:
        grid_values = np.linspace(*np.percentile(finite, [0, 100]), num_grid_points)
    n_models = 1 if unet is None else 2
    predictions = np.empty((len(grid_values), n_models), dtype=np.float64)
    y_mean = torch.as_tensor(dataset.y_mean, device=device)
    y_std = torch.as_tensor(dataset.y_std, device=device)
    for i, value in enumerate(tqdm(grid_values, desc=f"PDP: {DRIVER_NAMES[feature_idx]}")):
        norm_value = (value - dataset.x_mean[feature_idx]) / dataset.x_std[feature_idx]
        total = np.zeros(n_models, dtype=np.float64)
        count = 0
        for drivers, alphaearth in dataloader:
            perturbed = drivers.to(device).clone()
            perturbed[:, :, feature_idx] = float(norm_value)
            base_pred, unet_pred = predict_models(base, unet, perturbed, alphaearth.to(device))
            model_preds = (base_pred,) if unet is None else (base_pred, unet_pred)
            for model_idx, pred in enumerate(model_preds):
                physical = pred * y_std + y_mean
                if not torch.isfinite(physical).all():
                    raise ValueError(f"Non-finite predictions for {DRIVER_NAMES[feature_idx]}={value}")
                total[model_idx] += physical.sum(dtype=torch.float64).item()
            count += base_pred.numel()
        predictions[i] = total / count  # Weight the last, smaller batch correctly.
    return grid_values, predictions[:, 0], predictions[:, 1] if unet is not None else None, raw_data


def draw_pdp(axis, grid, base, unet, raw_data, label, panel=None, models="both",
             feature_name=None):
    categorical = feature_name in CATEGORICAL_DRIVERS
    if models in ("base", "both"):
        axis.plot(grid, base, color="#2166ac", linewidth=2, label="Base LSTM")
    if models in ("unet", "both"):
        if unet is None:
            raise ValueError("Saved curves contain no U-Net PDP; select --models base")
        axis.plot(grid, unet, color="#b2182b", linewidth=2, label="U-Net")
    finite = raw_data[np.isfinite(raw_data)]
    rug = np.random.default_rng(42).choice(finite, size=min(1000, len(finite)), replace=False)
    # A rug in axis coordinates keeps it clear of the response curves.
    axis.plot(rug, np.full(len(rug), 0.035), "|", transform=axis.get_xaxis_transform(),
              color="black", alpha=0.15, markersize=8, markeredgewidth=0.5)
    title = label if panel is None else f"({chr(97 + panel)}) {label}"
    axis.set_title(title, fontsize=12)
    axis.set_xlabel(label, fontsize=11)
    axis.tick_params(labelsize=10)
    axis.ticklabel_format(axis="y" if categorical else "both", style="sci",
                          scilimits=(-3, 4), useMathText=True)
    if categorical:
        codes = np.unique(np.rint(finite).astype(int))
        tick_indices = np.unique(np.linspace(0, len(codes) - 1, min(7, len(codes)), dtype=int))
        ticks = codes[tick_indices]
        axis.set_xticks(ticks, labels=[str(code) for code in ticks])
    axis.grid(True, linestyle="--", alpha=0.25)
    for spine in axis.spines.values():
        spine.set_visible(True)
        spine.set_color("black")
        spine.set_linewidth(0.8)
    axis.set_box_aspect(1)


def plot_pdps(curves, output_dir, columns=4, models="both"):
    feature_indices = curves["feature_indices"].astype(int)
    rows = math.ceil(len(feature_indices) / columns)
    overview, axes = plt.subplots(rows, columns, figsize=(3.5 * columns, 3.5 * rows),
                                  squeeze=False)
    for panel, feature_idx in enumerate(feature_indices):
        name, label = DRIVER_NAMES[feature_idx], DRIVER_LABELS[feature_idx]
        data = [curves[f"{name}_{key}"] if f"{name}_{key}" in curves else None
                for key in ("grid", "base", "unet", "raw")]
        figure, axis = plt.subplots(figsize=(6, 6))
        draw_pdp(axis, *data, label, models=models, feature_name=name)
        axis.set_ylabel(Y_LABEL, fontsize=12)
        axis.legend(frameon=False)
        figure.tight_layout()
        prefix = "base_unet" if models == "both" else models
        stem = f"{prefix}_pdp_{name.replace(' ', '_')}_005deg"
        figure.savefig(output_dir / f"{stem}.png", dpi=300)
        figure.savefig(output_dir / f"{stem}.pdf")
        plt.close(figure)
        draw_pdp(axes.flat[panel], *data, label, panel=panel, models=models, feature_name=name)
    for axis in axes.flat[len(feature_indices):]:
        axis.set_visible(False)
    handles, labels = axes.flat[0].get_legend_handles_labels()
    overview.legend(handles, labels, loc="upper center", ncol=len(labels), frameon=False,
                    bbox_to_anchor=(0.5, 0.998), fontsize=12)
    overview.supylabel(Y_LABEL, fontsize=13, x=0.008)
    overview.tight_layout(rect=(0.025, 0, 1, 0.97), h_pad=1.8, w_pad=1.6)
    overview.savefig(output_dir / f"{prefix}_pdp_all_drivers_005deg.pdf")
    overview.savefig(output_dir / f"{prefix}_pdp_all_drivers_005deg.png", dpi=300)
    plt.close(overview)
    print(f"Saved {len(feature_indices)} individual PNG/PDF pairs and one-page overview: {output_dir}", flush=True)


def main():
    defaults = Config()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument("--models", choices=("base", "unet", "both"), default="both")
    parser.add_argument("--base-checkpoint", type=Path, help="Base weights; overwritten when --retrain-base is used")
    parser.add_argument("--unet-checkpoint", type=Path, default=(HERE / HISTORY_CHECKPOINT).resolve())
    parser.add_argument("--retrain-base", action="store_true", help="Fresh fit, then PDP; requires --models base")
    parser.add_argument("--base-epochs", type=int, default=defaults.base_epochs)
    parser.add_argument("--train-batch-size", type=int, default=defaults.base_train_batch_size)
    parser.add_argument("--lr", type=float, default=defaults.base_lr)
    parser.add_argument("--seed", type=int, default=defaults.seed)
    parser.add_argument("--batch-size", type=int, default=defaults.pdp_batch_size)
    parser.add_argument("--num-grid-points", type=int, default=defaults.pdp_num_grid_points,
                        help="Continuous drivers only; categorical drivers use observed codes")
    parser.add_argument("--features", nargs="+", choices=DRIVER_NAMES, default=DRIVER_NAMES)
    parser.add_argument("--max-samples", type=int, help="Smoke test only; default uses all chamber data")
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    parser.add_argument("--threads", type=int, default=defaults.num_threads)
    parser.add_argument("--font-dir", type=Path, help="Directory containing Times New Roman TTF files")
    parser.add_argument("--columns", type=int, default=4, help="Number of columns in the one-page PDF")
    parser.add_argument("--plot-only", action="store_true", help="Redraw pdp_curves.npz in --output-dir")
    args = parser.parse_args()
    if (min(args.batch_size, args.threads, args.columns, args.base_epochs, args.train_batch_size) < 1
            or args.lr <= 0 or args.num_grid_points < 2
            or (args.max_samples is not None and args.max_samples < 1)):
        parser.error("Sizes, epochs and learning rate must be positive; grid points >= 2")
    if args.retrain_base and (args.models != "base" or args.plot_only or args.base_checkpoint is None):
        parser.error("--retrain-base requires --models base and an explicit --base-checkpoint")
    args.base_checkpoint = (args.base_checkpoint or BASE_CHECKPOINT).resolve()
    if args.output_dir is None:
        label = "unet_base" if args.models == "both" else args.models
        folder = args.base_checkpoint.stem if args.retrain_base else f"{label}_005deg"
        args.output_dir = HERE / "pdp_plots" / folder
    args.output_dir.mkdir(parents=True, exist_ok=True)
    font_path = configure_fonts(args.font_dir)
    curve_path = args.output_dir / "pdp_curves.npz"
    if args.plot_only:
        with np.load(curve_path) as curves:
            plot_pdps(curves, args.output_dir, args.columns, args.models)
        return

    torch.set_num_threads(args.threads)
    config = Config(batch_size=args.batch_size)
    if args.device != "auto":
        config.device = torch.device(args.device)
    config.base_lstm_ckpt = str(args.base_checkpoint)
    print(f"Device: {config.device}; plotted models: {args.models}; Base: {args.base_checkpoint}", flush=True)
    dataset = ChamberPDPDataset(args.max_samples, load_alphaearth=args.models != "base")
    dataloader = DataLoader(dataset, batch_size=args.batch_size, shuffle=False)
    if args.retrain_base:
        reference_config = Config()
        reference_config.device = config.device
        reference_config.base_lstm_ckpt = str(REFERENCE_BASE_CHECKPOINT)
        reference = load_base_lstm(reference_config)
        base, unet = retrain_base(config, dataset, args), None
        metrics = {
            "evaluation": "All-data fitting observations; these are not held-out scores",
            "units": "mg CH4 m-2 day-1", "reference_checkpoint": str(REFERENCE_BASE_CHECKPOINT),
            "new_checkpoint": str(args.base_checkpoint),
            "original_base": evaluate_base_fit(reference, dataset, dataloader, config.device),
            "retrained_base": evaluate_base_fit(base, dataset, dataloader, config.device),
        }
        del reference
        (args.output_dir / "base_fit_metrics.json").write_text(json.dumps(metrics, indent=2) + "\n")
        print(f"Observed-label fit metrics (not held out): {metrics}", flush=True)
    else:
        base, unet = build_models(config, args.unet_checkpoint, args.models)
    indices = [DRIVER_NAMES.index(name) for name in dict.fromkeys(args.features)]
    metadata = {
        "site_years": len(dataset), "total_site_years": dataset.total_samples,
        "stations": dataset.n_sites, "grid_points": args.num_grid_points,
        "drivers": [DRIVER_NAMES[i] for i in indices],
        "base_checkpoint": str((HERE / config.base_lstm_ckpt).resolve()),
        "unet_checkpoint": str(args.unet_checkpoint.resolve()) if unet is not None else None,
        "plotted_models": args.models,
        "training_metadata": str(args.base_checkpoint.with_suffix(".json")) if args.retrain_base else None,
        "normalization": str(NORMALIZATION), "font": font_path,
        "ae_sources": dataset.ae_sources,
        "ae_policy": "annual >=2017; 2017-2025 temporal mean before 2017; fixed during driver sweep" if unet is not None else None,
        "unet_input": "1x1 station cell; replicate padding inside U-Net; final = base + residual" if unet is not None else None,
        "pdp_method": "continuous: observed min/max linear grid; categorical: observed category codes; constant driver across 12 months; pooled site-year/month mean",
        "categorical_drivers": [DRIVER_NAMES[i] for i in indices if DRIVER_NAMES[i] in CATEGORICAL_DRIVERS],
        "label_mask": False, "upland_mask": False, "units": "mg CH4 m-2 day-1",
    }
    (args.output_dir / "pdp_metadata.json").write_text(json.dumps(metadata, indent=2) + "\n")
    curves = {}
    for position, feature_idx in enumerate(indices):
        values = generate_pdp_for_feature(
            base, unet, dataset, dataloader, feature_idx, config.device, args.num_grid_points,
        )
        for key, value in zip(("grid", "base", "unet", "raw"), values):
            if value is not None:
                curves[f"{DRIVER_NAMES[feature_idx]}_{key}"] = value
        curves["feature_indices"] = np.asarray(indices[:position + 1])
        np.savez_compressed(curve_path, **curves)
    plot_pdps(curves, args.output_dir, args.columns, args.models)


if __name__ == "__main__":
    main()
