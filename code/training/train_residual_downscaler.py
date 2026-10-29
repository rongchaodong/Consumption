"""Residual U-Net training on annual 0.05° AlphaEarth tiles."""

import argparse
import hashlib
import json
import logging
from pathlib import Path
import random

import numpy as np
import rasterio
from rasterio.windows import Window
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import ConcatDataset, DataLoader, Dataset

from alpha_earth import Base_LSTM
from config import Config, UNET_CHECKPOINT


ROOT = Path(__file__).resolve().parents[2]
AE_DIR = ROOT / "Dataset/AlphaEarthEmbedding"
STATIC_AE = AE_DIR / "AlphaEarth_64D_2017_2025_0p05deg_temporal_mean.tif"
TRAIN_YEARS = [1984, *range(1987, 2024)]
HISTORY_CHECKPOINT = str(UNET_CHECKPOINT)


def alphaearth_path(year):
    if year < 2017:
        return STATIC_AE
    return AE_DIR / f"AlphaEarth_64D_{year}_0p05deg_mean.vrt"


def sample_driver_tile(coarse, soil, latitude, longitude):
    """Sample matching drivers for native 0.05° pixel centers."""
    if soil.shape == (12, 360, 720):
        rows = np.floor((latitude + 90.0) * 2.0).astype(int).clip(0, 359)
        cols = np.floor((longitude + 180.0) * 2.0).astype(int).clip(0, 719)
        soil_rows, soil_cols = rows, cols
    elif soil.shape == (12, 721, 1440):
        # Retain historical sampling for the original mixed-source cache.
        rows = np.rint((latitude + 90.0) * 2.0).astype(int).clip(0, 359)
        cols = np.rint((longitude + 180.0) * 2.0).astype(int).clip(0, 719)
        soil_rows = np.rint((90.0 - latitude) / 0.25).astype(int).clip(0, 720)
        soil_cols = np.rint(np.mod(longitude, 360.0) / 0.25).astype(int) % 1440
    else:
        raise ValueError(f"Unexpected soil moisture grid: {soil.shape}")
    drivers = np.empty((len(latitude), len(longitude), 12, 17), dtype=np.float32)
    drivers[..., :16] = coarse[rows[:, None], cols[None, :]]
    drivers[..., 16] = soil[:, soil_rows[:, None], soil_cols[None, :]].transpose(1, 2, 0)
    parent_id = rows[:, None] * 720 + cols[None, :]
    return drivers, parent_id


class ConvBlock(nn.Module):
    def __init__(self, in_channels, out_channels):
        super().__init__()
        self.block = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, 3, padding=1, bias=False),
            nn.GroupNorm(1, out_channels),
            nn.GELU(),
            nn.Conv2d(out_channels, out_channels, 3, padding=1, bias=False),
            nn.GroupNorm(1, out_channels),
            nn.GELU(),
        )

    def forward(self, x):
        """Map ``[B,Cin,H,W]`` to ``[B,Cout,H,W]``."""
        return self.block(x)


class ResidualUNetDownscaler(nn.Module):
    def __init__(
        self,
        drivers_channels=17,
        alphaearth_channels=64,
        hidden_channels=64,
        depth=3,
    ):
        super().__init__()
        self.depth = depth

        channels = [hidden_channels * 2**level for level in range(depth)]
        self.encoders = nn.ModuleList()
        in_channels = 1 + drivers_channels + alphaearth_channels
        for out_channels in channels:
            self.encoders.append(ConvBlock(in_channels, out_channels))
            in_channels = out_channels
        self.pool = nn.MaxPool2d(2)
        self.bottleneck = ConvBlock(channels[-1], channels[-1] * 2)

        self.decoders = nn.ModuleList()
        in_channels = channels[-1] * 2
        for skip_channels in reversed(channels):
            self.decoders.append(ConvBlock(in_channels + skip_channels, skip_channels))
            in_channels = skip_channels

        self.residual_head = nn.Conv2d(channels[0], 1, 1)
        self.gate_head = nn.Conv2d(channels[0], 1, 1)
        nn.init.zeros_(self.residual_head.weight)
        nn.init.zeros_(self.residual_head.bias)
        nn.init.zeros_(self.gate_head.weight)
        nn.init.constant_(self.gate_head.bias, -4.0)

    def forward(self, base_hr, drivers_hr, alphaearth_hr):
        """Predict maps from NCHW inputs.

        Args:
            base_hr: Base prediction ``[B,1,H,W]``.
            drivers_hr: Normalized drivers ``[B,17,H,W]``.
            alphaearth_hr: AlphaEarth raster ``[B,64,H,W]``.

        Returns:
            ``final``, ``residual``, and ``gate``, each ``[B,1,H,W]``.
        """
        height, width = base_hr.shape[-2:]
        x = torch.cat([base_hr, drivers_hr, alphaearth_hr], dim=1)
        pad_h = (-height) % (2**self.depth)
        pad_w = (-width) % (2**self.depth)
        if pad_h or pad_w:
            x = F.pad(x, (0, pad_w, 0, pad_h), mode="replicate")

        skips = []
        for encoder in self.encoders:
            x = encoder(x)
            skips.append(x)
            x = self.pool(x)

        x = self.bottleneck(x)
        for decoder, skip in zip(self.decoders, reversed(skips)):
            x = F.interpolate(x, size=skip.shape[-2:], mode="bilinear", align_corners=False)
            x = decoder(torch.cat([x, skip], dim=1))

        raw = self.residual_head(x)[..., :height, :width]
        gate = torch.sigmoid(self.gate_head(x)[..., :height, :width])
        residual = raw * gate
        return base_hr + residual, residual, gate


class ResidualTileDataset(Dataset):
    """Return annual 0.05° tiles aligned to the AlphaEarth VRT."""

    def __init__(self, year=2020, tile_size=256, site_keys=None, normalization=None,
                 temporal_split=None, data_dir=None):
        self.year = year
        self.tile_size = tile_size
        self.data_dir = Path(data_dir) if data_dir is not None else ROOT / "data_processed/residual_005deg"
        self.alphaearth_path = alphaearth_path(year)
        self.coarse = np.load(
            self.data_dir / f"coarse_drivers_{year}.npy", mmap_mode="r"
        )
        self.soil = np.load(
            self.data_dir / f"soil_moisture_{year}.npy", mmap_mode="r"
        )
        stats = normalization if normalization is not None else np.load(self.data_dir / "normalization_all.npz")
        self.x_mean = stats["x_mean"].astype(np.float32)
        self.x_std = stats["x_std"].astype(np.float32)
        self.y_mean = stats["y_mean"].astype(np.float32)
        self.y_std = stats["y_std"].astype(np.float32)

        chamber = np.load(self.data_dir / f"chamber_{year}.npz")
        self.site_indices = np.arange(len(chamber["row"]))
        if temporal_split is not None:
            # Original chamber split: 0 = train, 1 = test; filter before pixel averaging.
            self.site_indices = self.site_indices[chamber["split"] == temporal_split]
        if site_keys is not None:
            # Filter original station keys before averaging labels in a shared pixel.
            keep = [f"{lat:.4f}_{lon:.4f}" in site_keys
                    for lat, lon in zip(chamber["latitude"], chamber["longitude"])]
            self.site_indices = self.site_indices[np.asarray(keep, dtype=bool)[self.site_indices]]
        self.site_rows = chamber["row"][self.site_indices]
        self.site_cols = chamber["col"][self.site_indices]
        self.site_labels = chamber["labels"][self.site_indices].astype(np.float32)
        self.site_labels = (self.site_labels - self.y_mean) / self.y_std

        stride = tile_size
        if self.soil.shape == (12, 360, 720):
            if tile_size < 10:
                raise ValueError("ERA5 tiles must contain at least one 10×10 parent cell")
            # Align ownership to parent boundaries; overlap keeps full parent cells.
            stride = tile_size // 10 * 10
        self.site_origins = np.column_stack([
            np.minimum(self.site_rows // stride * stride, 3600 - tile_size),
            np.minimum(self.site_cols // stride * stride, 7200 - tile_size),
        ]).astype(np.int32)
        self.origins = sorted(set(map(tuple, self.site_origins)))

    def __len__(self):
        return len(self.origins)

    def site_mask(self, row0, col0):
        """Assign ERA5 observations to one window; retain legacy overlap behavior."""
        if self.soil.shape == (12, 360, 720):
            return np.all(self.site_origins == (row0, col0), axis=1)
        return (
            (self.site_rows >= row0) & (self.site_rows < row0 + self.tile_size)
            & (self.site_cols >= col0) & (self.site_cols < col0 + self.tile_size)
        )

    def __getitem__(self, index):
        row0, col0 = self.origins[index]
        size = self.tile_size
        rows = np.arange(row0, row0 + size)
        cols = np.arange(col0, col0 + size)
        lat = 90.0 - (rows + 0.5) * 0.05
        lon = -180.0 + (cols + 0.5) * 0.05

        drivers, parent_id = sample_driver_tile(self.coarse, self.soil, lat, lon)

        with rasterio.open(self.alphaearth_path) as source:
            window = Window(col0, row0, size, size)
            alphaearth = source.read(window=window, masked=True).filled(np.nan).astype(np.float32)

        valid = np.isfinite(drivers).all(axis=(2, 3))
        valid &= np.isfinite(alphaearth).all(axis=0)
        drivers = (drivers - self.x_mean) / self.x_std
        drivers[~np.isfinite(drivers)] = 0
        drivers[~valid] = 0
        alphaearth[:, ~valid] = 0

        label_sum = np.zeros((12, size, size), dtype=np.float32)
        label_count = np.zeros((12, size, size), dtype=np.float32)
        inside = self.site_mask(row0, col0)
        for row, col, values in zip(
            self.site_rows[inside], self.site_cols[inside], self.site_labels[inside]
        ):
            local_row, local_col = int(row) - row0, int(col) - col0
            months = np.where(np.isfinite(values))[0]
            label_sum[months, local_row, local_col] += values[months]
            label_count[months, local_row, local_col] += 1
        labels = np.divide(
            label_sum,
            label_count,
            out=np.zeros_like(label_sum),
            where=label_count > 0,
        )

        return {
            "drivers": torch.from_numpy(drivers.transpose(2, 3, 0, 1).copy()),
            "alphaearth": torch.from_numpy(alphaearth.copy()),
            "labels": torch.from_numpy(labels),
            "label_count": torch.from_numpy(label_count),
            "valid": torch.from_numpy(valid),
            "parent_id": torch.from_numpy(parent_id.astype(np.int64)),
        }


def residual_downscaling_loss(
    final,
    residual,
    labels,
    label_count,
    valid,
    parent_id,
    lambda_site=1.0,
    lambda_coarse=1.0,
    lambda_residual=0.1,
    lambda_tv=0.01,
):
    """Return site, coarse-parent, residual-magnitude, and TV losses."""
    site_weight = label_count * valid
    site_loss = (((final - labels) ** 2) * site_weight).sum() / site_weight.sum().clamp_min(1)

    coarse_terms = []
    for delta, groups, mask in zip(residual[:, 0], parent_id, valid[:, 0]):
        values = delta[mask]
        groups = groups[mask]
        _, inverse = torch.unique(groups, return_inverse=True)
        sums = values.new_zeros(inverse.max() + 1).scatter_add_(0, inverse, values)
        counts = values.new_zeros(inverse.max() + 1).scatter_add_(
            0, inverse, torch.ones_like(values)
        )
        coarse_terms.append(((sums / counts) ** 2).mean())
    coarse_loss = torch.stack(coarse_terms).mean()

    magnitude_loss = (residual[valid] ** 2).mean()
    horizontal = valid[..., :, 1:] & valid[..., :, :-1]
    vertical = valid[..., 1:, :] & valid[..., :-1, :]
    tv_loss = (residual[..., :, 1:] - residual[..., :, :-1]).abs()[horizontal].mean()
    tv_loss = tv_loss + (residual[..., 1:, :] - residual[..., :-1, :]).abs()[vertical].mean()

    total = (
        lambda_site * site_loss
        + lambda_coarse * coarse_loss
        + lambda_residual * magnitude_loss
        + lambda_tv * tv_loss
    )
    return total, {
        "site": site_loss,
        "coarse": coarse_loss,
        "residual": magnitude_loss,
        "tv": tv_loss,
    }


def load_base_lstm(config):
    checkpoint = Path(config.base_lstm_ckpt)
    if not checkpoint.is_absolute():
        checkpoint = Path(__file__).resolve().parent / checkpoint
    model = Base_LSTM(config).to(config.device)
    model.load_state_dict(torch.load(checkpoint, map_location=config.device, weights_only=True))
    model.eval()
    model.requires_grad_(False)
    return model


def check_all_chamber_data(yearly_datasets, base_checkpoint):
    """Check that selected years contain both original splits and Base scaling."""
    chamber_dir = ROOT / "data_processed/chamber/all"
    x_parts = [np.load(chamber_dir / f"{split}_data_x.npy") for split in ("train", "test")]
    y_parts = [np.load(chamber_dir / f"{split}_data_y.npy").astype(np.float32)
               for split in ("train", "test")]
    x, y = np.concatenate(x_parts), np.concatenate(y_parts)
    years = 1950 + (np.rint(x[:, 0, 0]).astype(int) - 1) // 12
    splits = np.concatenate([np.zeros(len(y_parts[0]), dtype=np.int8),
                             np.ones(len(y_parts[1]), dtype=np.int8)])
    selected = np.isin(years, [dataset.year for dataset in yearly_datasets])
    snapshot = Path(base_checkpoint).with_suffix(".normalization.npz")
    if snapshot.exists():
        with np.load(snapshot) as stats:
            for dataset in yearly_datasets:
                for key in ("x_mean", "x_std", "y_mean", "y_std"):
                    np.testing.assert_array_equal(getattr(dataset, key), stats[key])
    for dataset in yearly_datasets:
        expected = years == dataset.year
        with np.load(dataset.data_dir / f"chamber_{dataset.year}.npz") as chamber:
            np.testing.assert_array_equal(dataset.site_indices, np.arange(expected.sum()))
            np.testing.assert_array_equal(chamber["labels"], y[expected])
            np.testing.assert_array_equal(chamber["split"], splits[expected])
            np.testing.assert_array_equal(chamber["latitude"], x[expected, 0, 1])
            np.testing.assert_array_equal(chamber["longitude"], x[expected, 0, 2])
        np.testing.assert_allclose(dataset.site_labels,
                                   (y[expected] - dataset.y_mean) / dataset.y_std,
                                   equal_nan=True)
    return {
        "mode": "all chambers in selected years; no held-out sites or years",
        "site_years": int(selected.sum()),
        "observed_chamber_months": int(np.isfinite(y[selected]).sum()),
        "original_train_site_years": int(np.sum(selected & (splits == 0))),
        "original_test_site_years": int(np.sum(selected & (splits == 1))),
        "normalization": str(yearly_datasets[0].data_dir / "normalization_all.npz"),
        "base_normalization_snapshot": str(snapshot) if snapshot.exists() else None,
    }


@torch.inference_mode()
def base_lstm_for_tiles(base_lstm, drivers, chunk_size=8192):
    """Convert normalized annual X to normalized-Y Base maps."""
    batch, time, channels, height, width = drivers.shape
    sequences = drivers.permute(0, 3, 4, 1, 2).reshape(-1, time, channels)
    unique_sequences, inverse = torch.unique(sequences, dim=0, return_inverse=True)
    unique_predictions = torch.empty((len(unique_sequences), time), device=drivers.device)
    for start in range(0, len(unique_sequences), chunk_size):
        end = min(start + chunk_size, len(unique_sequences))
        _, unique_predictions[start:end] = base_lstm(unique_sequences[start:end])
    predictions = unique_predictions[inverse]
    return predictions.reshape(batch, height, width, time).permute(0, 3, 1, 2).unsqueeze(2)


def train_residual_downscaler(
    config,
    train_loader,
    epochs,
    learning_rate=None,
    checkpoint_path=None,
    training_metadata=None,
):
    """Train annual tiles after reshaping time into the 2D U-Net batch."""
    device = config.device
    learning_rate = config.residual_lr if learning_rate is None else learning_rate
    base_lstm = load_base_lstm(config)
    model = ResidualUNetDownscaler(
        drivers_channels=config.input_size,
        alphaearth_channels=config.alphaearth_channels,
        hidden_channels=config.residual_hidden,
        depth=config.residual_depth,
    ).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=learning_rate)
    checkpoint = Path(config.residual_unet_ckpt if checkpoint_path is None else checkpoint_path)
    if not checkpoint.is_absolute():
        checkpoint = Path(__file__).resolve().parent / checkpoint
    checkpoint.parent.mkdir(parents=True, exist_ok=True)
    best_loss = float("inf")
    base_checkpoint = Path(config.base_lstm_ckpt)
    if not base_checkpoint.is_absolute():
        base_checkpoint = Path(__file__).resolve().parent / base_checkpoint
    metadata = dict(training_metadata or {})
    metadata.update({
        "base_checkpoint": str(base_checkpoint.resolve()),
        "base_checkpoint_sha256": hashlib.sha256(base_checkpoint.read_bytes()).hexdigest(),
        "epochs": epochs, "batch_size": train_loader.batch_size,
        "learning_rate": learning_rate, "tiles": len(train_loader.dataset),
        "selection": "minimum mean training loss", "base_frozen": True,
    })

    for epoch in range(epochs):
        model.train()
        totals = {name: 0.0 for name in ("total", "site", "coarse", "residual", "tv")}
        for batch in train_loader:
            drivers = batch["drivers"].to(device)
            alphaearth = batch["alphaearth"].to(device)
            labels = batch["labels"].to(device)
            label_count = batch["label_count"].to(device)
            valid = batch["valid"].to(device)
            parent_id = batch["parent_id"].to(device)

            base = base_lstm_for_tiles(base_lstm, drivers)
            batch_size, time, _, height, width = base.shape
            base_2d = base.reshape(batch_size * time, 1, height, width)
            drivers_2d = drivers.reshape(batch_size * time, 17, height, width)
            alphaearth_2d = alphaearth[:, None].expand(-1, time, -1, -1, -1)
            alphaearth_2d = alphaearth_2d.reshape(batch_size * time, 64, height, width)
            labels_2d = labels.reshape(batch_size * time, 1, height, width)
            counts_2d = label_count.reshape(batch_size * time, 1, height, width)
            valid_2d = valid[:, None, None].expand(-1, time, 1, -1, -1)
            valid_2d = valid_2d.reshape(batch_size * time, 1, height, width)
            base_2d = base_2d.masked_fill(~valid_2d, 0)
            parent_2d = parent_id[:, None].expand(-1, time, -1, -1)
            parent_2d = parent_2d.reshape(batch_size * time, height, width)

            final, residual, _ = model(base_2d, drivers_2d, alphaearth_2d)
            loss, parts = residual_downscaling_loss(
                final,
                residual,
                labels_2d,
                counts_2d,
                valid_2d,
                parent_2d,
                config.lambda_site,
                config.lambda_coarse,
                config.lambda_residual,
                config.lambda_tv,
            )
            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()

            totals["total"] += loss.item()
            for name, value in parts.items():
                totals[name] += value.item()

        message = " ".join(
            f"{name}={value / len(train_loader):.5f}" for name, value in totals.items()
        )
        message = f"epoch {epoch + 1}/{epochs} {message}"
        print(message)
        logging.info(message)
        epoch_loss = totals["total"] / len(train_loader)
        if epoch_loss < best_loss:
            best_loss = epoch_loss
            torch.save(model.state_dict(), checkpoint)
            metadata.update(best_epoch=epoch + 1, best_training_loss=best_loss)
            checkpoint.with_suffix(".json").write_text(json.dumps(metadata, indent=2) + "\n")

    logging.info("saved best checkpoint: %s (loss %.6f)", checkpoint, best_loss)
    return model


def main():
    defaults = Config()
    parser = argparse.ArgumentParser()
    parser.add_argument("--years", type=int, nargs="+", default=TRAIN_YEARS)
    parser.add_argument("--tile-size", type=int, default=defaults.residual_tile_size)
    parser.add_argument("--batch-size", type=int, default=defaults.residual_batch_size)
    parser.add_argument("--epoch", type=int, default=defaults.residual_epochs)
    parser.add_argument("--lr", type=float, default=defaults.residual_lr)
    parser.add_argument("--base-checkpoint", type=Path, default=Path(defaults.base_lstm_ckpt))
    parser.add_argument("--checkpoint", type=Path, default=Path(defaults.residual_unet_ckpt))
    parser.add_argument("--data-dir", type=Path, default=ROOT / "data_processed/residual_005deg")
    parser.add_argument("--seed", type=int, default=defaults.seed)
    parser.add_argument("--threads", type=int, default=defaults.num_threads)
    parser.add_argument("--check-data", action="store_true", help="Check all-chamber coverage and scaling, then exit")
    args = parser.parse_args()
    args.years = sorted(set(args.years))
    if min(args.tile_size, args.batch_size, args.epoch, args.threads) < 1 or args.lr <= 0:
        parser.error("Tile size, batch size, epochs, threads and learning rate must be positive")

    log_dir = Path(__file__).resolve().parent / "log"
    log_dir.mkdir(exist_ok=True)
    year_label = f"{min(args.years)}-{max(args.years)}"
    logging.basicConfig(
        filename=log_dir / f"{args.checkpoint.stem}_{year_label}.log",
        filemode="a",
        format="%(asctime)s - %(message)s",
        level=logging.INFO,
    )

    config = Config(batch_size=args.batch_size)
    config.base_lstm_ckpt = str(args.base_checkpoint.resolve())
    config.residual_unet_ckpt = str(args.checkpoint.resolve())
    torch.set_num_threads(args.threads)
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    if config.device.type == "cuda" and not args.check_data:
        torch.cuda.manual_seed_all(args.seed)
    logging.info(
        "start years=%s tile_size=%s batch_size=%s epochs=%s lr=%s "
        "residual=raw*gate static_ae_before_2017=%s",
        args.years, args.tile_size, args.batch_size, args.epoch, args.lr,
        STATIC_AE,
    )
    yearly_datasets = [
        ResidualTileDataset(year, args.tile_size, site_keys=None, temporal_split=None,
                            data_dir=args.data_dir)
        for year in args.years
    ]
    coverage = check_all_chamber_data(yearly_datasets, config.base_lstm_ckpt)
    print(f"Base checkpoint: {config.base_lstm_ckpt}\nU-Net checkpoint: {config.residual_unet_ckpt}", flush=True)
    print(json.dumps(coverage, indent=2), flush=True)
    if args.check_data:
        return
    dataset = ConcatDataset(yearly_datasets)
    print(
        f"Joint training years {args.years}: "
        f"{[len(year_dataset) for year_dataset in yearly_datasets]} tiles"
    )
    loader = DataLoader(dataset, batch_size=args.batch_size, shuffle=True)
    train_residual_downscaler(config, loader, args.epoch, args.lr,
                             training_metadata={**coverage, "years": args.years, "seed": args.seed})


if __name__ == "__main__":
    main()
