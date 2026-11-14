"""Fit the 15-driver, 12-month BiLSTM and draw ALEs without response caches."""
import argparse
from contextlib import chdir
import hashlib
import json
import logging
from pathlib import Path
import random
from types import SimpleNamespace

import numpy as np
import torch
from torch.utils.data import DataLoader

from common import TRAINING, configure_style, load_config, write_json
from config import BASE_CHECKPOINT, Config, DRIVER_NAMES
from alpha_earth import Base_LSTM
from dataset import ChamberAllDataset
from train_residual import train_base
from plot_ale import generate_figures


def load_dataset(config, normalization=None):
    """Read the current NPY inputs; a checkpoint snapshot is optional validation."""
    with chdir(TRAINING):
        dataset = ChamberAllDataset(config, task_type="all")
    stats = dict(x_mean=dataset.mean_vals[3:], x_std=dataset.std_vals[3:],
                 y_mean=dataset.y_mean, y_std=dataset.y_std)
    if normalization is not None:
        with np.load(normalization) as saved:
            for name, values in stats.items():
                np.testing.assert_array_equal(saved[name], values)
            if "driver_names" in saved:
                np.testing.assert_array_equal(saved["driver_names"], DRIVER_NAMES)
    return dataset, stats


def fit_base(config, dataset, stats, args, total_samples):
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    if config.device.type == "cuda":
        torch.cuda.manual_seed_all(args.seed)
    model = Base_LSTM(config).to(config.device)
    checkpoint = args.base_checkpoint
    checkpoint.parent.mkdir(parents=True, exist_ok=True)
    logging.basicConfig(filename=checkpoint.with_suffix(".log"), filemode="w",
                        format="%(asctime)s - %(message)s", level=logging.INFO)
    metadata = dict(
        checkpoint=str(checkpoint), initialization="fresh", seed=args.seed,
        epochs=args.base_epochs, batch_size=args.train_batch_size, lr=args.lr,
        input_size=len(DRIVER_NAMES), driver_names=DRIVER_NAMES,
        bidirectional=True, sequence_length=12, hidden_size=config.hidden_size,
        optimizer="Adam", weight_decay=1e-4, gradient_clip=1.0,
        scheduler="CosineAnnealingLR; eta_min=1e-6",
        loss="MSE on observed, month-normalized chamber labels",
        checkpoint_selection="final epoch", site_years=len(dataset),
        total_site_years=total_samples,
        normalization=str(checkpoint.with_suffix(".normalization.npz")),
        status="training",
    )
    write_json(checkpoint.with_suffix(".json"), metadata)
    np.savez(checkpoint.with_suffix(".normalization.npz"),
             driver_names=np.asarray(DRIVER_NAMES), **stats)
    print(f"Fresh BiLSTM: seed={args.seed}; epochs={args.base_epochs}; checkpoint={checkpoint}", flush=True)
    loader = DataLoader(dataset, batch_size=args.train_batch_size, shuffle=True)
    history = train_base(model, loader, config,
                         SimpleNamespace(epoch=args.base_epochs, lr=args.lr), str(checkpoint))
    metadata.update(final_training_loss=history[-1]["training_loss"], status="complete",
                    epoch_samples=len(dataset), optimizer_steps_per_epoch=len(loader),
                    checkpoint_sha256=hashlib.sha256(checkpoint.read_bytes()).hexdigest())
    write_json(checkpoint.with_suffix(".json"), metadata)
    return model.eval().requires_grad_(False)


@torch.inference_mode()
def evaluate_fit(model, dataset, loader, device):
    predictions = np.concatenate([
        model(drivers.to(device))[1].cpu().numpy() * dataset.y_std + dataset.y_mean
        for drivers, _ in loader
    ])
    observed = dataset.y_data.numpy().astype(np.float64)
    valid = np.isfinite(observed)
    error = predictions[valid].astype(np.float64) - observed[valid]
    return dict(n=int(valid.sum()), rmse=float(np.sqrt(np.mean(error ** 2))),
                r2=float(1 - np.sum(error ** 2)
                         / np.sum((observed[valid] - observed[valid].mean()) ** 2)))


def main():
    defaults = Config()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path)
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument("--font-dir", type=Path)
    parser.add_argument("--base-checkpoint", type=Path, default=BASE_CHECKPOINT)
    parser.add_argument("--retrain-base", action="store_true")
    parser.add_argument("--base-epochs", type=int, default=defaults.base_epochs)
    parser.add_argument("--train-batch-size", type=int, default=defaults.base_train_batch_size)
    parser.add_argument("--lr", type=float, default=defaults.base_lr)
    parser.add_argument("--seed", type=int, default=defaults.seed)
    parser.add_argument("--batch-size", type=int, default=defaults.ale_batch_size)
    parser.add_argument("--bins", type=int, default=defaults.ale_num_bins)
    parser.add_argument("--max-samples", type=int, help="Smoke test only; default uses all data")
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    parser.add_argument("--threads", type=int, default=defaults.num_threads)
    args = parser.parse_args()
    args.base_checkpoint = args.base_checkpoint.resolve()
    figure = load_config(args.config, args.output_dir)
    configure_style(args.font_dir)
    torch.set_num_threads(args.threads)
    config = Config()
    if args.device != "auto":
        config.device = torch.device(args.device)
    normalization = None if args.retrain_base else args.base_checkpoint.with_suffix(".normalization.npz")
    dataset, stats = load_dataset(config, normalization)
    total_samples = len(dataset)
    if args.max_samples is not None and args.max_samples < total_samples:
        indices = np.linspace(0, total_samples - 1, args.max_samples, dtype=int)
        dataset.x_data = dataset.x_data[indices]
        dataset.y_data = dataset.y_data[indices]
        dataset.samples = [dataset.samples[index] for index in indices]
        print(f"SMOKE TEST: {len(dataset)}/{total_samples} site-years", flush=True)
    if args.retrain_base:
        model = fit_base(config, dataset, stats, args, total_samples)
    else:
        model = Base_LSTM(config).to(config.device)
        model.load_state_dict(torch.load(args.base_checkpoint, map_location=config.device, weights_only=True))
        model.eval().requires_grad_(False)
    loader = DataLoader(dataset, batch_size=args.batch_size, shuffle=False)
    fit = evaluate_fit(model, dataset, loader, config.device)
    print(f"All-data training fit, not held out: {fit}", flush=True)
    if args.retrain_base:
        path = args.base_checkpoint.with_suffix(".json")
        metadata = json.loads(path.read_text())
        write_json(path, {**metadata, "all_data_fit": fit})
    figure.update(ale_bins=args.bins, ale_batch_size=args.batch_size)
    generate_figures(model, dataset, stats, config.device, figure, args.base_checkpoint)


if __name__ == "__main__":
    main()
