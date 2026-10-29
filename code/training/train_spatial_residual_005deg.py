"""Spatial or temporal holdout: train the split's LSTM, then its 0.05° U-Net."""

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
    pooled = pd.DataFrame(metric_rows(predictions[predictions.used], "OOF", "chamber_month",
                                     models=tuple(folds.model.unique())))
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


def split_tiles(dataset, task, stats, split, data_dir=None):
    return [ResidualTileDataset(
        year, 256, normalization=stats,
        site_keys=dataset.spatial_sites if task == "spatial" else None,
        temporal_split=split if task == "temporal" else None,
        data_dir=data_dir,
    ) for year in TRAIN_YEARS]


def compare_base_epochs(output, epochs):
    previous = pd.read_csv(OUTPUT / "fold_metrics.csv")
    previous = previous[previous.model == "base"][["fold", "n", "r2", "rmse"]]
    current = pd.read_csv(output / "fold_metrics.csv")[["fold", "n", "r2", "rmse"]]
    comparison = previous.merge(current, on=["fold", "n"], validate="one_to_one",
                                suffixes=("_80", f"_{epochs}"))
    assert len(comparison) == 5
    comparison["delta_r2"] = comparison[f"r2_{epochs}"] - comparison.r2_80
    comparison["delta_rmse"] = comparison[f"rmse_{epochs}"] - comparison.rmse_80
    comparison.to_csv(output / f"comparison_80_vs_{epochs}.csv", index=False)
    report(f"Base LSTM: 80 vs {epochs} epochs on the same held-out 0.05° observations:\n"
           + comparison.to_string(index=False))
    report(f"Five-fold mean R²: {comparison.r2_80.mean():.6f} -> "
           f"{comparison[f'r2_{epochs}'].mean():.6f}; RMSE: {comparison.rmse_80.mean():.6f} -> "
           f"{comparison[f'rmse_{epochs}'].mean():.6f}")


@torch.inference_mode()
def evaluate_base_sequences(model, dataset, device):
    """Evaluate the original site sequences, including observed TAIR overrides."""
    model.eval()
    predictions = np.concatenate([
        model(x.to(device))[1].cpu().numpy() * dataset.y_std + dataset.y_mean
        for x, _ in DataLoader(dataset, batch_size=32, shuffle=False)
    ])
    sequences, months = np.where(np.isfinite(dataset.y_data.numpy()))
    values = predictions[sequences, months]
    assert np.isfinite(values).all()
    # Preserve the annual source index used by residual caches and TEM comparisons.
    directory = ROOT / "data_processed/chamber/all"
    parts = [np.load(directory / f"{split}_data_x.npy")
             for split in ("train", "test")]
    x = np.concatenate(parts)
    years = 1950 + (np.rint(x[:, 0, 0]).astype(int) - 1) // 12
    source_indices = np.empty(len(x), dtype=int)
    for year in np.unique(years):
        source_indices[years == year] = np.arange(np.sum(years == year))
    if dataset.task_type == "spatial":
        selected = np.array([f"{lat:.4f}_{lon:.4f}" in dataset.spatial_sites
                             for lat, lon in x[:, 0, 1:3]])
    else:
        selected = np.arange(len(x)) >= len(parts[0])
    source_indices = source_indices[selected]
    return pd.DataFrame({
        "year": [dataset.samples[index][1] for index in sequences],
        "site_year_index": source_indices[sequences], "month": months + 1,
        "latitude": dataset.x_data[sequences, 0, 1].numpy(),
        "longitude": dataset.x_data[sequences, 0, 2].numpy(),
        "observed": dataset.y_data[sequences, months].numpy(),
        "base": values, "used": True,
    })


def train_experiment(args):
    run_dir = args.output_dir / f"fold_{args.fold}" if args.task == "spatial" else args.output_dir
    run_dir.mkdir(parents=True, exist_ok=True)
    logging.basicConfig(filename=run_dir / "train.log", filemode="w",
                        format="%(asctime)s - %(message)s", level=logging.INFO)
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    torch.cuda.manual_seed_all(args.seed)
    torch.set_num_threads(4)
    config = Config(batch_size=32)
    report(f"Task={args.task}; device={config.device}; settings={vars(args)}")
    report("Original dataset split unchanged; normalized X/Y from training data only. "
           "Evaluation uses physical-unit monthly labels and R² = 1 - SSE/SST.")

    datasets = [ChamberAllDataset(
        config, mode=mode, task_type=args.task, fold=args.fold - 1,
        random_seed=args.seed,
    ) for mode in ("train", "test")]
    train, test = datasets
    for attribute in ("mean_vals", "std_vals", "y_mean", "y_std"):
        setattr(test, attribute, getattr(train, attribute))
    stats = dict(x_mean=train.mean_vals[3:], x_std=train.std_vals[3:],
                 y_mean=train.y_mean, y_std=train.y_std)
    if args.base_checkpoint is not None:
        with np.load(args.base_checkpoint.parent / "normalization.npz") as saved:
            for name, values in stats.items():
                np.testing.assert_array_equal(saved[name], values)
        if args.task == "spatial":
            base_sites = pd.read_csv(args.base_checkpoint.parent / "sites.csv")
            for split, dataset in zip(("train", "test"), datasets):
                assert set(base_sites.loc[base_sites.split == split, "site"]) == dataset.spatial_sites
    np.savez(run_dir / "normalization.npz", **stats)
    if args.task == "spatial":
        pd.DataFrame([
            {"site": site, "split": split}
            for split, dataset in zip(("train", "test"), datasets)
            for site in sorted(dataset.spatial_sites)
        ]).to_csv(run_dir / "sites.csv", index=False)
    else:
        for mode, dataset in zip(("train", "test"), datasets):
            years = sorted({year for _, year in dataset.samples})
            report(f"{mode}: {len(dataset)} site-years; years={years}")

    suffix = "_temporal" if args.task == "temporal" else ""
    if args.checkpoint_suffix:
        suffix += f"_{args.checkpoint_suffix}"
    if args.base_checkpoint is None:
        config.base_lstm_ckpt = str(run_dir / f"base_lstm{suffix}.pth")
        base = Base_LSTM(config).to(config.device)
        train_base(base, DataLoader(train, batch_size=32, shuffle=True), config,
                   SimpleNamespace(epoch=args.base_epochs, lr=1e-3), config.base_lstm_ckpt)
    else:
        config.base_lstm_ckpt = str(args.base_checkpoint)
        base = load_base_lstm(config)
        report(f"Reuse Base checkpoint with matching training normalization: {args.base_checkpoint}")
    unet = None
    if args.base_only:
        report("Base-only evaluation: held-out site sequences, including observed TAIR; "
               "no residual cache or AlphaEarth input.")
        predictions = evaluate_base_sequences(base, test, config.device)
    else:
        del base
        tiles = split_tiles(train, args.task, stats, split=0, data_dir=args.data_dir)
        assert sum(np.isfinite(tile.site_labels).sum() for tile in tiles) == int(torch.isfinite(train.y_data).sum())
        report(f"U-Net: {sum(map(len, tiles))} annual tiles; tile size=256; "
               f"train/test site-years={len(train)}/{len(test)}; "
               "loss weights: site=1, coarse=1, residual=0.1, TV=0.01")
        unet_checkpoint = run_dir / f"unet{suffix}.pth"
        unet = train_residual_downscaler(
            config, DataLoader(ConcatDataset(tiles), batch_size=1, shuffle=True),
            args.epochs, learning_rate=3e-5, checkpoint_path=unet_checkpoint,
            training_metadata={"task": args.task, "fold": args.fold, "seed": args.seed,
                               "data_dir": str(args.data_dir),
                               "normalization": str(run_dir / "normalization.npz")},
        )
        # Select only by training loss; held-out labels never choose an epoch.
        unet.load_state_dict(torch.load(unet_checkpoint, map_location=config.device, weights_only=True))
        unet.eval()
        base = load_base_lstm(config)
        frames = []
        for heldout in split_tiles(test, args.task, stats, split=1, data_dir=args.data_dir):
            frame, _ = evaluate_year(heldout.year, base, unet, config.device,
                                     dataset=heldout, check_global=False)
            frames.append(frame)
        predictions = pd.concat(frames, ignore_index=True)
    if args.task == "spatial":
        predictions["fold"] = args.fold
    assert len(predictions) == int(torch.isfinite(test.y_data).sum())
    predictions.to_csv(run_dir / "predictions.csv", index=False)
    metrics = pd.DataFrame(metric_rows(
        predictions[predictions.used], "heldout", "chamber_month",
        models=("base",) if args.base_only else ("base", "unet"),
    ))
    if args.task == "spatial":
        metrics.insert(0, "fold", args.fold)
    metrics.to_csv(run_dir / "metrics.csv", index=False)
    report(f"Held-out coverage: {predictions.used.sum()}/{len(predictions)} chamber-months")
    report("Held-out metrics (physical units):\n" + metrics.to_string(index=False))


def main(default_task="spatial"):
    parser = argparse.ArgumentParser()
    parser.add_argument("--task", choices=("spatial", "temporal"), default=default_task)
    parser.add_argument("--fold", type=int, choices=range(1, 6), default=1)
    parser.add_argument("--epochs", type=int, default=80)
    parser.add_argument("--base-epochs", type=int, default=80)
    parser.add_argument("--base-only", action="store_true")
    parser.add_argument("--base-checkpoint", type=Path,
                        help="Reuse a Base fit with matching normalization.npz in its directory")
    parser.add_argument("--data-dir", type=Path, default=ROOT / "data_processed/residual_005deg")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument("--checkpoint-suffix", default="")
    parser.add_argument("--summarize", action="store_true")
    parser.add_argument("--compare-base-epochs", action="store_true",
                        help="Also compare the historical 80-epoch spatial Base experiment")
    args = parser.parse_args()
    default_output = (ROOT / f"code/model_save/lstm/{args.task}_005deg_{args.base_epochs}ep"
                      if args.base_only else OUTPUT.with_name(f"{args.task}_005deg"))
    args.output_dir = (args.output_dir or default_output).resolve()
    args.data_dir = args.data_dir.resolve()
    if args.base_checkpoint is not None:
        args.base_checkpoint = args.base_checkpoint.resolve()
    if args.summarize and args.task != "spatial":
        parser.error("--summarize is only for the spatial five-fold experiment")
    if args.compare_base_epochs and not (args.summarize and args.base_only):
        parser.error("--compare-base-epochs requires --base-only --summarize")
    os.chdir(Path(__file__).resolve().parent)  # ChamberAllDataset uses relative paths.
    if args.summarize:
        logging.basicConfig(filename=args.output_dir / "summary.log", filemode="w",
                            format="%(asctime)s - %(message)s", level=logging.INFO)
        summarize(args.output_dir)
        if args.compare_base_epochs:
            compare_base_epochs(args.output_dir, args.base_epochs)
    else:
        train_experiment(args)


if __name__ == "__main__":
    main()
