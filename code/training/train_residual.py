"""Train the v3 residual model or the v4 AlphaEarth-conditioned LSTM."""
import argparse
import logging
import os
import random

import numpy as np
import torch
import torch.nn.functional as F
from sklearn.metrics import mean_squared_error, r2_score
from torch.utils.data import DataLoader

from alpha_earth import Base_LSTM, LSTM_AlphaEarth_v3, LSTM_AlphaEarth_v4
from config import Config
from dataset import ChamberAllDataset


parser = argparse.ArgumentParser()
parser.add_argument("--epoch", type=int, default=80)
parser.add_argument("--lr", type=float, default=1e-3)
parser.add_argument("--task", default="temporal", choices=["temporal", "all"])
parser.add_argument("--batch_size", type=int, default=32)
parser.add_argument("--random_seed", type=int, default=42)
parser.add_argument("--lambda_base", type=float, default=0.0)
parser.add_argument("--lambda_annual", type=float, default=0.0)
parser.add_argument("--alphaearth", default="005deg", choices=["005deg", "10m"])
parser.add_argument("--model", default="v3", choices=["v3", "v4"])


def make_datasets(config, task, model, normalizer=None, alphaearth="10m"):
    train_dataset = ChamberAllDataset(
        config, mode="train", task_type=task, model=model, alphaearth=alphaearth
    )
    test_dataset = None
    if task == "temporal":
        test_dataset = ChamberAllDataset(
            config, mode="test", task_type=task, model=model, alphaearth=alphaearth
        )

    if normalizer is not None:
        train_dataset.mean_vals = normalizer.mean_vals
        train_dataset.std_vals = normalizer.std_vals
        train_dataset.y_mean = normalizer.y_mean
        train_dataset.y_std = normalizer.y_std
    if test_dataset is not None:
        source = normalizer if normalizer is not None else train_dataset
        test_dataset.mean_vals = source.mean_vals
        test_dataset.std_vals = source.std_vals
        test_dataset.y_mean = source.y_mean
        test_dataset.y_std = source.y_std
    return train_dataset, test_dataset


def residual_loss(final_pred, target, delta, lambda_base, lambda_annual):
    mask = ~torch.isnan(target)
    site_loss = F.mse_loss(final_pred[mask], target[mask])
    base_loss = torch.mean(delta ** 2)
    annual_loss = torch.mean(torch.mean(delta, dim=1) ** 2)
    total = site_loss + lambda_base * base_loss + lambda_annual * annual_loss
    return total, site_loss, base_loss, annual_loss


def train_base(model, loader, config, args, checkpoint):
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=args.epoch, eta_min=1e-6
    )

    for epoch in range(args.epoch):
        model.train()
        running_loss = 0.0
        for x, _alphaearth, _all_years, _flag, target in loader:
            x = x.to(config.device)
            target = target.to(config.device)
            if torch.isnan(x).any():
                continue

            _, pred = model(x)
            mask = ~torch.isnan(target)
            loss = F.mse_loss(pred[mask], target[mask])

            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            running_loss += loss.item()

        scheduler.step()
        message = (
            f"Base epoch {epoch + 1}/{args.epoch}, "
            f"loss={running_loss / len(loader):.6f}"
        )
        print(message)
        logging.info(message)

    os.makedirs(os.path.dirname(checkpoint), exist_ok=True)
    torch.save(model.state_dict(), checkpoint)


def train_residual(model, base_model, loader, config, args, checkpoint):
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=args.epoch, eta_min=1e-6
    )
    base_model.eval()

    for epoch in range(args.epoch):
        model.train()
        site_sum = base_sum = annual_sum = 0.0

        for x, alphaearth, _all_years, _flag, target in loader:
            x = x.to(config.device)
            alphaearth = alphaearth.to(config.device)
            target = target.to(config.device)
            if torch.isnan(x).any():
                continue

            with torch.no_grad():
                _, base_pred = base_model(x)
            _, delta = model(base_pred, alphaearth, drivers=None)
            final_pred = base_pred + delta

            loss, site_loss, base_loss, annual_loss = residual_loss(
                final_pred,
                target,
                delta,
                args.lambda_base,
                args.lambda_annual,
            )
            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()

            site_sum += site_loss.item()
            base_sum += base_loss.item()
            annual_sum += annual_loss.item()

        scheduler.step()
        message = (
            f"Residual epoch {epoch + 1}/{args.epoch}, "
            f"site={site_sum / len(loader):.6f}, "
            f"base={base_sum / len(loader):.6f}, "
            f"annual={annual_sum / len(loader):.6f}"
        )
        print(message)
        logging.info(message)

    os.makedirs(os.path.dirname(checkpoint), exist_ok=True)
    torch.save(model.state_dict(), checkpoint)


def train_v4(model, loader, config, args, checkpoint):
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=args.epoch, eta_min=1e-6
    )

    for epoch in range(args.epoch):
        model.train()
        running_loss = 0.0

        for x, alphaearth, _all_years, _flag, target in loader:
            x = x.to(config.device)
            alphaearth = alphaearth.to(config.device)
            target = target.to(config.device)

            _, pred = model(alphaearth, x)
            mask = ~torch.isnan(target)
            loss = F.mse_loss(pred[mask], target[mask])

            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            running_loss += loss.item()

        scheduler.step()
        message = (
            f"V4 epoch {epoch + 1}/{args.epoch}, "
            f"loss={running_loss / len(loader):.6f}"
        )
        print(message)
        logging.info(message)

    os.makedirs(os.path.dirname(checkpoint), exist_ok=True)
    torch.save(model.state_dict(), checkpoint)


def evaluate_v4(model, loader, config, y_mean, y_std):
    model.eval()
    pred_all, target_all = [], []

    with torch.no_grad():
        for x, alphaearth, _all_years, _flag, target in loader:
            x = x.to(config.device)
            alphaearth = alphaearth.to(config.device)
            target = target.to(config.device)
            _, pred = model(alphaearth, x)
            pred_all.append((pred * y_std + y_mean).cpu().numpy())
            target_all.append((target * y_std + y_mean).cpu().numpy())

    pred = np.concatenate(pred_all).reshape(-1)
    target = np.concatenate(target_all).reshape(-1)
    mask = ~np.isnan(target)
    metrics = {
        "rmse": np.sqrt(mean_squared_error(target[mask], pred[mask])),
        "r2": r2_score(target[mask], pred[mask]),
    }
    print(metrics)
    logging.info(metrics)
    return metrics


def evaluate(base_model, residual_model, loader, config, y_mean, y_std):
    base_model.eval()
    residual_model.eval()
    base_all, final_all, target_all, delta_all = [], [], [], []

    with torch.no_grad():
        for x, alphaearth, _all_years, _flag, target in loader:
            x = x.to(config.device)
            alphaearth = alphaearth.to(config.device)
            target = target.to(config.device)
            _, base_pred = base_model(x)
            _, delta = residual_model(base_pred, alphaearth, drivers=None)
            final_pred = base_pred + delta

            base_all.append((base_pred * y_std + y_mean).cpu().numpy())
            final_all.append((final_pred * y_std + y_mean).cpu().numpy())
            target_all.append((target * y_std + y_mean).cpu().numpy())
            delta_all.append((delta * y_std).cpu().numpy())

    base = np.concatenate(base_all).reshape(-1)
    final = np.concatenate(final_all).reshape(-1)
    target = np.concatenate(target_all).reshape(-1)
    delta = np.abs(np.concatenate(delta_all).reshape(-1))
    mask = ~np.isnan(target)

    metrics = {
        "base_rmse": np.sqrt(mean_squared_error(target[mask], base[mask])),
        "base_r2": r2_score(target[mask], base[mask]),
        "final_rmse": np.sqrt(mean_squared_error(target[mask], final[mask])),
        "final_r2": r2_score(target[mask], final[mask]),
        "delta_mean": delta.mean(),
        "delta_p95": np.quantile(delta, 0.95),
        "delta_max": delta.max(),
    }
    print(metrics)
    logging.info(metrics)
    return metrics


def main():
    args = parser.parse_args()
    random.seed(args.random_seed)
    np.random.seed(args.random_seed)
    torch.manual_seed(args.random_seed)

    config = Config()
    os.makedirs("log", exist_ok=True)
    logging.basicConfig(
        filename=f"log/chamber_{args.model}_{args.task}_{args.alphaearth}_ynorm.log",
        filemode="a",
        format="%(asctime)s - %(message)s",
        level=logging.INFO,
    )

    if args.model == "v4":
        train_dataset, test_dataset = make_datasets(
            config, args.task, "alpha", alphaearth=args.alphaearth
        )
        train_loader = DataLoader(
            train_dataset, batch_size=args.batch_size, shuffle=True
        )
        model = LSTM_AlphaEarth_v4(
            config, use_spatial_attn=False
        ).to(config.device)
        y_mean = torch.as_tensor(
            train_dataset.y_mean, dtype=torch.float32, device=config.device
        )
        y_std = torch.as_tensor(
            train_dataset.y_std, dtype=torch.float32, device=config.device
        )
        checkpoint = (
            f"../model_save/alpha/chamber_{args.task}_alpha_"
            f"{args.alphaearth}_condition_v4_ynorm.pth"
        )
        train_v4(model, train_loader, config, args, checkpoint)

        evaluation_dataset = test_dataset or train_dataset
        evaluation_loader = DataLoader(
            evaluation_dataset, batch_size=args.batch_size, shuffle=False
        )
        evaluate_v4(
            model,
            evaluation_loader,
            config,
            y_mean,
            y_std,
        )
        return

    base_train, _ = make_datasets(config, args.task, "lstm")
    base_loader = DataLoader(
        base_train, batch_size=args.batch_size, shuffle=True
    )
    base_checkpoint = f"../model_save/lstm/chamber_{args.task}_baseline_ynorm.pth"
    base_model = Base_LSTM(config).to(config.device)
    if os.path.exists(base_checkpoint):
        base_model.load_state_dict(
            torch.load(base_checkpoint, map_location=config.device, weights_only=True)
        )
    else:
        train_base(base_model, base_loader, config, args, base_checkpoint)
    base_model.requires_grad_(False)

    residual_train, residual_test = make_datasets(
        config,
        args.task,
        "alpha",
        normalizer=base_train,
        alphaearth=args.alphaearth,
    )
    residual_loader = DataLoader(
        residual_train, batch_size=args.batch_size, shuffle=True
    )
    residual_model = LSTM_AlphaEarth_v3(
        config, use_spatial_attn=False
    ).to(config.device)
    residual_checkpoint = (
        f"../model_save/alpha/chamber_{args.task}_base_alpha_"
        f"{args.alphaearth}_residual_ynorm.pth"
    )
    train_residual(
        residual_model,
        base_model,
        residual_loader,
        config,
        args,
        residual_checkpoint,
    )

    evaluation_dataset = residual_test or residual_train
    evaluation_loader = DataLoader(
        evaluation_dataset, batch_size=args.batch_size, shuffle=False
    )
    y_mean = torch.as_tensor(
        base_train.y_mean, dtype=torch.float32, device=config.device
    )
    y_std = torch.as_tensor(
        base_train.y_std, dtype=torch.float32, device=config.device
    )
    evaluate(
        base_model,
        residual_model,
        evaluation_loader,
        config,
        y_mean,
        y_std,
    )


if __name__ == "__main__":
    main()
