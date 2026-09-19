"""Five-fold station holdout: train a fold-specific LSTM, then its 0.05° U-Net."""

import argparse
import logging
import os
from pathlib import Path
import random
from types import SimpleNamespace

import numpy as np
import pandas as pd
import torch
from torch.utils.data import ConcatDataset, DataLoader

from alpha_earth import Base_LSTM
from config import Config
from dataset import ChamberAllDataset
from evaluate_residual_005deg import evaluate_year, metric_rows
from train_residual import train_base
from train_residual_downscaler import (
    ROOT, TRAIN_YEARS, ResidualTileDataset, load_base_lstm,
    train_residual_downscaler,
)

OUTPUT = ROOT / "code/model_save/residual_unet/spatial_005deg"


def report(message):
    print(message, flush=True)
    logging.info(message)


def summarize(output):
    """Report equal-weight fold means, separately from pooled out-of-fold scores."""
    folds = pd.concat([pd.read_csv(output / f"fold_{fold}/metrics.csv")
                       for fold in range(1, 6)], ignore_index=True)
    predictions = pd.concat([
        pd.read_csv(output / f"fold_{fold}/predictions.csv") for fold in range(1, 6)
    ], ignore_index=True)
    assert not predictions.duplicated(["year", "site_year_index", "month"]).any()
    folds.to_csv(output / "fold_metrics.csv", index=False)
    predictions.to_csv(output / "oof_predictions.csv", index=False)
    pooled = pd.DataFrame(metric_rows(predictions[predictions.used], "OOF", "chamber_month"))
    pooled.to_csv(output / "oof_metrics.csv", index=False)
    summary = folds.groupby("model", sort=False).agg(
        folds=("fold", "count"), r2_mean=("r2", "mean"), r2_std=("r2", "std"),
        rmse_mean=("rmse", "mean"), rmse_std=("rmse", "std"),
    ).reset_index()
    summary.to_csv(output / "five_fold_mean.csv", index=False)
    report("Per-fold held-out scores:\n" + folds.to_string(index=False))
    report("Pooled OOF scores (not the fold mean):\n" + pooled.to_string(index=False))
    report("Five-fold mean ± sample std; de-normalized chamber-month observations")
    for row in summary.itertuples():
        report(f"{row.model}: R²={row.r2_mean:.6f} ± {row.r2_std:.6f}; "
               f"RMSE={row.rmse_mean:.6f} ± {row.rmse_std:.6f}")


def train_fold(args):
    fold_dir = args.output_dir / f"fold_{args.fold}"
    fold_dir.mkdir(parents=True, exist_ok=True)
    logging.basicConfig(filename=fold_dir / "train.log", filemode="w",
                        format="%(asctime)s - %(message)s", level=logging.INFO)
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    torch.cuda.manual_seed_all(args.seed)
    torch.set_num_threads(4)
    config = Config(batch_size=32)
    report(f"Fold {args.fold}/5; device={config.device}; settings={vars(args)}")
    report("Station split unchanged; normalized X/Y from training sites only. "
           "Evaluation uses physical-unit monthly labels and R² = 1 - SSE/SST.")

    datasets = [ChamberAllDataset(
        config, mode=mode, task_type="spatial", fold=args.fold - 1,
        random_seed=args.seed, model="lstm", alphaearth="005deg",
    ) for mode in ("train", "test")]
    train, test = datasets
    stats = dict(x_mean=train.mean_vals[3:], x_std=train.std_vals[3:],
                 y_mean=train.y_mean, y_std=train.y_std)
    np.savez(fold_dir / "normalization.npz", **stats)
    pd.DataFrame([
        {"site": site, "split": split}
        for split, dataset in zip(("train", "test"), datasets)
        for site in sorted(dataset.spatial_sites)
    ]).to_csv(fold_dir / "sites.csv", index=False)

    config.base_lstm_ckpt = str(fold_dir / "base_lstm.pth")
    base = Base_LSTM(config).to(config.device)
    train_base(base, DataLoader(train, batch_size=32, shuffle=True), config,
               SimpleNamespace(epoch=args.base_epochs, lr=1e-3), config.base_lstm_ckpt)
    del base

    tiles = [ResidualTileDataset(year, 256, train.spatial_sites, stats)
             for year in TRAIN_YEARS]
    report(f"U-Net: {sum(map(len, tiles))} annual tiles; tile size=256; "
           f"train sites={len(train.spatial_sites)}, test sites={len(test.spatial_sites)}; "
           "loss weights: site=1, coarse=1, residual=0.1, TV=0.01")
    unet_checkpoint = fold_dir / "unet.pth"
    unet = train_residual_downscaler(
        config, DataLoader(ConcatDataset(tiles), batch_size=1, shuffle=True),
        args.epochs, learning_rate=3e-5, checkpoint_path=unet_checkpoint,
    )
    # Select only by training loss; held-out labels never choose an epoch.
    unet.load_state_dict(torch.load(unet_checkpoint, map_location=config.device, weights_only=True))
    unet.eval()
    base = load_base_lstm(config)
    frames = []
    for year in TRAIN_YEARS:
        heldout = ResidualTileDataset(year, 256, test.spatial_sites, stats)
        frame, _ = evaluate_year(year, base, unet, config.device,
                                 dataset=heldout, check_global=False)
        frames.append(frame)
    predictions = pd.concat(frames, ignore_index=True)
    predictions["fold"] = args.fold
    assert len(predictions) == int(torch.isfinite(test.y_data).sum())
    predictions.to_csv(fold_dir / "predictions.csv", index=False)
    metrics = pd.DataFrame(metric_rows(
        predictions[predictions.used], "heldout", "chamber_month",
    ))
    metrics.insert(0, "fold", args.fold)
    metrics.to_csv(fold_dir / "metrics.csv", index=False)
    report(f"Held-out coverage: {predictions.used.sum()}/{len(predictions)} chamber-months")
    report("Both models sampled on the same 0.05° driver grid:\n" + metrics.to_string(index=False))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--fold", type=int, choices=range(1, 6), default=1)
    parser.add_argument("--epochs", type=int, default=80)
    parser.add_argument("--base-epochs", type=int, default=80)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output-dir", type=Path, default=OUTPUT)
    parser.add_argument("--summarize", action="store_true")
    args = parser.parse_args()
    args.output_dir = args.output_dir.resolve()
    os.chdir(Path(__file__).resolve().parent)  # ChamberAllDataset uses relative paths.
    if args.summarize:
        logging.basicConfig(filename=args.output_dir / "summary.log", filemode="w",
                            format="%(asctime)s - %(message)s", level=logging.INFO)
        summarize(args.output_dir)
    else:
        train_fold(args)


if __name__ == "__main__":
    main()
