import torch
import torch.nn as nn
import numpy as np
import os
import logging
import time
from torch.utils.data import Dataset, DataLoader
from sklearn.metrics import r2_score, mean_squared_error
from baseline_models import LSTM, Transformer


# ============================================================
# Dataset for baseline models (sequence-based: 12 months per sample)
# ============================================================
class BaselineDataset(Dataset):
    """
    For TEM or Chamber data.
    Each sample = one site/gridpoint's 12-month sequence.
    X: (12, n_features), Y: (12,)
    """
    def __init__(self, X, Y, x_mean, x_std, y_mean, y_std):
        """
        X: (N, 12, V) raw features
        Y: (N, 12) raw targets
        """
        # Handle NaN
        valid_mask = ~np.isnan(Y)  # (N, 12)
        X_clean = np.nan_to_num(X, nan=0.0)
        Y_clean = np.nan_to_num(Y, nan=0.0)

        # Normalize
        self.X = torch.as_tensor((X_clean - x_mean) / x_std, dtype=torch.float32)
        self.Y = torch.as_tensor((Y_clean - y_mean) / y_std, dtype=torch.float32)
        self.valid = torch.as_tensor(valid_mask, dtype=torch.bool)

    def __len__(self):
        return self.X.shape[0]

    def __getitem__(self, idx):
        return self.X[idx], self.Y[idx], self.valid[idx]


def prepare_tem_data(tem_dir, year_range, input_vars=slice(0, 3)):
    """Load TEM data and flatten to (N_points, 12, V) format"""
    all_x = []
    all_y = []
    for year in range(year_range[0], year_range[1]):
        xi = np.load(os.path.join(tem_dir, f"input_{year}.npy"))   # (N_grid, 12, V)
        yi = np.load(os.path.join(tem_dir, f"output_{year}.npy"))  # (N_grid, 12)
        all_x.append(xi[:, :, input_vars])
        all_y.append(yi)

    # (N_years * N_grid, 12, V)
    X = np.concatenate(all_x, axis=0)
    Y = np.concatenate(all_y, axis=0)
    return X, Y


def prepare_chamber_data(chamber_dir, station_indices=None, input_vars=slice(0, 3)):
    """Load Chamber data, optionally filtered by station_indices"""
    train_x = np.load(os.path.join(chamber_dir, "train_data_x.npy"))
    train_y = np.load(os.path.join(chamber_dir, "train_data_y.npy"))
    test_x = np.load(os.path.join(chamber_dir, "test_data_x.npy"))
    test_y = np.load(os.path.join(chamber_dir, "test_data_y.npy"))

    X = np.concatenate([train_x, test_x], axis=0)  # (N, 12, V)
    Y = np.concatenate([train_y, test_y], axis=0)   # (N, 12)

    if station_indices is not None:
        X = X[station_indices]
        Y = Y[station_indices]
    
    X = X[:, :, input_vars]  # Select input variables

    return X, Y


def get_station_splits(n_stations, scenario, spatial_seed=42, train_ratio=0.8,
                       chamber_x=None, test_region='europe'):
    """Return train_ids, test_ids"""
    regions = {
        'north_america': ((15, 75), (-170, -50)),
        'south_america': ((-60, 15), (-90, -30)),
        'europe':        ((35, 72), (-15, 45)),
        'africa':        ((-40, 38), (-20, 55)),
        'asia':          ((0, 75), (45, 180)),
        'oceania':       ((-50, 0), (100, 180)),
    }

    if scenario == 'spatial_random':
        rng = np.random.RandomState(spatial_seed)
        perm = rng.permutation(n_stations)
        n_train = int(train_ratio * n_stations)
        return np.sort(perm[:n_train]), np.sort(perm[n_train:])

    elif scenario == 'spatial_region':
        station_lats = np.full(n_stations, np.nan)
        station_lons = np.full(n_stations, np.nan)
        for sid in range(n_stations):
            for m in range(12):
                if not np.isnan(chamber_x[sid, m, 1]):
                    station_lats[sid] = chamber_x[sid, m, 1]
                    station_lons[sid] = chamber_x[sid, m, 2]
                    break

        lat_range, lon_range = regions[test_region]
        in_region = (
            (station_lats >= lat_range[0]) & (station_lats <= lat_range[1]) &
            (station_lons >= lon_range[0]) & (station_lons <= lon_range[1])
        )
        return np.where(~in_region)[0], np.where(in_region)[0]

    elif scenario == 'temporal':
        # Temporal: all stations used for both, split by year
        return np.arange(n_stations), np.arange(n_stations)

    else:
        raise ValueError(f"Unknown scenario: {scenario}")


def get_temporal_splits(chamber_x, train_year_range=(1979, 2014), test_year_range=(2014, 2019)):
    """Split train/test station indices by year"""
    n = chamber_x.shape[0]
    train_ids = []
    test_ids = []

    for sid in range(n):
        time_vals = chamber_x[sid, :, 0]
        first_valid = np.where(~np.isnan(time_vals))[0]
        if len(first_valid) == 0:
            continue
        month_total = int(round(time_vals[first_valid[0]]))
        year = 1950 + (month_total - 1) // 12

        if train_year_range[0] <= year < train_year_range[1]:
            train_ids.append(sid)
        elif test_year_range[0] <= year <= test_year_range[1]:
            test_ids.append(sid)

    return np.array(train_ids), np.array(test_ids)


# ============================================================
# Training function
# ============================================================
def train_baseline(logger, scenario='temporal', model_name='LSTM',
                   chamber_dir="../../../data_processed/chamber/all/",
                   tem_dir="../../../data_processed/TEM/full/",
                   test_region='europe'):

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    save_dir = "./checkpoints"
    os.makedirs(save_dir, exist_ok=True)

    # Hyperparams
    default_input_vars = slice(3, 22)  # Use all 19 driver vars by default
    input_size = default_input_vars.stop - default_input_vars.start   # (time, lat, lon) + 19 vars
    hidden_size = 128
    num_layers = 3
    output_size = 1
    tem_epochs = 100
    chamber_epochs = 100
    lr = 1e-3
    batch_size = 256

    # =============================================
    # 1. Load all chamber data (for split computation)
    # =============================================
    chamber_x_all, chamber_y_all = prepare_chamber_data(chamber_dir, input_vars=default_input_vars)
    n_stations = chamber_x_all.shape[0]

    # =============================================
    # 2. Split stations
    # =============================================
    if scenario == 'temporal':
        train_ids, test_ids = get_temporal_splits(
            chamber_x_all,
            train_year_range=(1979, 2014),
            test_year_range=(2014, 2019),
        )
        tem_train_years = (1979, 2014)
    elif scenario == 'spatial_random':
        train_ids, test_ids = get_station_splits(
            n_stations, scenario, spatial_seed=42, train_ratio=0.8
        )
        tem_train_years = (1979, 2019) 
    elif scenario == 'spatial_region':
        train_ids, test_ids = get_station_splits(
            n_stations, scenario, chamber_x=chamber_x_all, test_region=test_region
        )
        tem_train_years = (1979, 2019)
    else:
        raise ValueError(f"Unknown scenario: {scenario}")

    logger.info(f"Scenario: {scenario}")
    logger.info(f"Train stations: {len(train_ids)}, Test stations: {len(test_ids)}")

    # =============================================
    # 3. Compute normalization stats from TRAINING data only
    # =============================================
    train_chamber_x = chamber_x_all[train_ids]
    train_chamber_y = chamber_y_all[train_ids]

    cx_flat = np.nan_to_num(train_chamber_x.reshape(-1, input_size), nan=0.0)
    cy_flat = train_chamber_y.reshape(-1)

    x_mean = np.nanmean(train_chamber_x.reshape(-1, input_size), axis=0).astype(np.float32)
    x_std = (np.nanstd(train_chamber_x.reshape(-1, input_size), axis=0) + 1e-8).astype(np.float32)
    y_mean = np.nanmean(cy_flat).astype(np.float32)
    y_std = (np.nanstd(cy_flat) + 1e-8).astype(np.float32)

    # =============================================
    # 4. Create model
    # =============================================
    if model_name == 'LSTM':
        model = LSTM(input_size, hidden_size, num_layers, output_size).to(device)
    elif model_name == 'Transformer':
        model = Transformer(input_size, hidden_size, num_layers, output_size).to(device)
    else:
        raise ValueError(f"Unknown model: {model_name}")

    num_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    logger.info(f"Model: {model_name}, Parameters: {num_params / 1e6:.2f}M")

    optimizer = torch.optim.AdamW(model.parameters(), lr=lr)
    criterion = nn.MSELoss()

    # =============================================
    # 5. Phase 1: Pretrain on TEM
    # =============================================
    logger.info("Phase 1: Pretraining on TEM data...")
    tem_x, tem_y = prepare_tem_data(tem_dir, tem_train_years, input_vars=default_input_vars)
    tem_dataset = BaselineDataset(tem_x, tem_y, x_mean, x_std, y_mean, y_std)
    tem_loader = DataLoader(tem_dataset, batch_size=batch_size, shuffle=True,
                            num_workers=0, drop_last=True)

    best_tem_loss = float('inf')
    for epoch in range(1, tem_epochs + 1):
        model.train()
        epoch_loss = 0
        n_batches = 0
        for bx, by, bv in tem_loader:
            bx, by, bv = bx.to(device), by.to(device), bv.to(device)

            _, pred = model(bx)  # pred: (B, 12)

            # Masked loss
            loss = ((pred - by) ** 2 * bv).sum() / bv.sum().clamp(min=1)

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

            epoch_loss += loss.item()
            n_batches += 1

        avg_loss = epoch_loss / max(n_batches, 1)
        if avg_loss < best_tem_loss:
            best_tem_loss = avg_loss
            torch.save(model.state_dict(),
                       os.path.join(save_dir, f"best_baseline_{model_name}_{scenario}_tem.pt"))

        if epoch % 10 == 0 or epoch == 1:
            logger.info(f"  TEM Epoch {epoch}/{tem_epochs} | Loss: {avg_loss:.6f}")

    # Load best TEM checkpoint
    model.load_state_dict(torch.load(
        os.path.join(save_dir, f"best_baseline_{model_name}_{scenario}_tem.pt"),
        map_location=device
    ))

    # =============================================
    # 6. Phase 2: Fine-tune on Chamber train set
    # =============================================
    logger.info("Phase 2: Fine-tuning on Chamber training data...")
    train_dataset = BaselineDataset(
        chamber_x_all[train_ids], chamber_y_all[train_ids],
        x_mean, x_std, y_mean, y_std
    )
    train_loader = DataLoader(train_dataset, batch_size=4,
                              shuffle=True, num_workers=0, drop_last=False)

    # Lower learning rate for fine-tuning
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr)

    best_chamber_loss = float('inf')
    for epoch in range(1, chamber_epochs + 1):
        model.train()
        epoch_loss = 0
        n_batches = 0
        for bx, by, bv in train_loader:
            bx, by, bv = bx.to(device), by.to(device), bv.to(device)

            _, pred = model(bx)

            loss = ((pred - by) ** 2 * bv).sum() / bv.sum().clamp(min=1)

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

            epoch_loss += loss.item()
            n_batches += 1

        avg_loss = epoch_loss / max(n_batches, 1)
        if avg_loss < best_chamber_loss:
            best_chamber_loss = avg_loss
            torch.save(model.state_dict(),
                       os.path.join(save_dir, f"best_baseline_{model_name}_{scenario}.pt"))

        if epoch % 10 == 0 or epoch == 1:
            logger.info(f"  Chamber Epoch {epoch}/{chamber_epochs} | Loss: {avg_loss:.6f}")

    # =============================================
    # 7. Evaluate on test set
    # =============================================
    logger.info("Evaluating on test set...")
    model.load_state_dict(torch.load(
        os.path.join(save_dir, f"best_baseline_{model_name}_{scenario}.pt"),
        map_location=device
    ))
    model.eval()

    test_dataset = BaselineDataset(
        chamber_x_all[test_ids], chamber_y_all[test_ids],
        x_mean, x_std, y_mean, y_std
    )
    test_loader = DataLoader(test_dataset, batch_size=4,
                             shuffle=False, num_workers=0)

    all_preds = []
    all_trues = []
    all_valid = []

    with torch.no_grad():
        for bx, by, bv in test_loader:
            bx = bx.to(device)
            _, pred = model(bx)  # (B, 12)

            all_preds.append(pred.cpu())
            all_trues.append(by)
            all_valid.append(bv)

    all_preds = torch.cat(all_preds, dim=0).numpy()  # (N_test, 12)
    all_trues = torch.cat(all_trues, dim=0).numpy()
    all_valid = torch.cat(all_valid, dim=0).numpy()

    # Denormalize
    all_preds_orig = all_preds * y_std + y_mean
    all_trues_orig = all_trues * y_std + y_mean

    # Flatten and filter valid
    mask = all_valid.flatten().astype(bool)
    preds_flat = all_preds_orig.flatten()[mask]
    trues_flat = all_trues_orig.flatten()[mask]

    # Metrics
    rmse = np.sqrt(mean_squared_error(trues_flat, preds_flat))
    nrmse = rmse / np.mean(trues_flat)
    r2 = r2_score(trues_flat, preds_flat)

    logger.info(f"\n{'='*50}")
    logger.info(f"Test Results ({model_name} on {scenario})")
    logger.info(f"{'='*50}")
    logger.info(f"R²:    {r2:.4f}")
    logger.info(f"RMSE:  {rmse:.4f}")
    logger.info(f"NRMSE: {nrmse:.4f}")
    logger.info(f"Valid test points: {mask.sum()}")

    print(f"\nTest Results ({model_name} on {scenario})")
    print(f"R²:    {r2:.4f}")
    print(f"RMSE:  {rmse:.4f}")
    print(f"NRMSE: {nrmse:.4f}")

    return r2, rmse, nrmse