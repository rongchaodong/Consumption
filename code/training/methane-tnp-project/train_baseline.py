import torch
import torch.nn as nn
import numpy as np
import os
import sys
import logging
import time
from torch.utils.data import Dataset, DataLoader
from sklearn.metrics import r2_score, mean_squared_error
from config import make_baseline_config
from dataset import append_tem_y_to_chamber_inputs
from utils import spatial_kfold_split

BASELINE_DIR = os.path.join(os.path.dirname(__file__), "baseline")
if BASELINE_DIR not in sys.path:
    sys.path.insert(0, BASELINE_DIR)
from model import DUET, FlowMixer, LSTM, STSSDL, TimeMixer, TimeXer, Transformer, iTransformer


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


def _as_3d_feature_array(x):
    if x.ndim == 2:
        return x[..., None]
    return x


def prepare_tem_data(tem_dir, year_range = (1979, 2026), input_vars=slice(0, 3),
                     include_tem_y_input=False):
    """Load TEM data and flatten to (N_points, 12, V) format"""
    all_x = []
    all_y = []
    for year in range(year_range[0], year_range[1]):
        xi = np.load(os.path.join(tem_dir, f"input_{year}.npy"))   # (N_grid, 12, V)
        yi = np.load(os.path.join(tem_dir, f"output_{year}.npy"))  # (N_grid, 12)
        xi = _as_3d_feature_array(xi[:, :, input_vars])
        if include_tem_y_input:
            xi = np.concatenate([xi, yi[..., None]], axis=-1)
        all_x.append(xi)
        all_y.append(yi)

    # (N_years, N_grid, 12, V)
    X = np.concatenate(all_x, axis=0)
    Y = np.concatenate(all_y, axis=0)

    # normalization stats
    x_flat = X.reshape(-1, X.shape[-1])
    y_flat = Y.reshape(-1)
    x_mean = np.nanmean(x_flat, axis=0).astype(np.float32)
    x_std = (np.nanstd(x_flat, axis=0) + 1e-8).astype(np.float32)
    y_mean = np.nanmean(y_flat).astype(np.float32)
    y_std = (np.nanstd(y_flat) + 1e-8).astype(np.float32)
    return X, Y, x_mean, x_std, y_mean, y_std


def _select_chamber_inputs(chamber_x_raw, input_vars, include_tem_y_input, tem_dir, tem_year_range):
    if include_tem_y_input:
        if tem_dir is None:
            raise ValueError("tem_dir is required when include_tem_y_input=True")
        return append_tem_y_to_chamber_inputs(
            chamber_x_raw,
            tem_dir,
            input_vars=input_vars,
            year_range=tem_year_range,
        )
    return _as_3d_feature_array(chamber_x_raw[:, :, input_vars])


def prepare_chamber_data(chamber_dir, station_indices=None, input_vars=slice(0, 3),
                         scenario='temporal', tem_dir=None, tem_year_range=(1979, 2026),
                         include_tem_y_input=False, return_raw=False):
    """Load Chamber data, optionally filtered by station_indices"""
    train_x = np.load(os.path.join(chamber_dir, "train_data_x.npy"))
    train_y = np.load(os.path.join(chamber_dir, "train_data_y.npy"))
    test_x = np.load(os.path.join(chamber_dir, "test_data_x.npy"))
    test_y = np.load(os.path.join(chamber_dir, "test_data_y.npy"))

    if scenario == 'temporal':
        if include_tem_y_input:
            all_x = np.concatenate([train_x, test_x], axis=0)
            all_inputs = _select_chamber_inputs(
                all_x, input_vars, include_tem_y_input, tem_dir, tem_year_range
            )
            train_inputs = all_inputs[:train_x.shape[0]]
            test_inputs = all_inputs[train_x.shape[0]:]
        else:
            train_inputs = _select_chamber_inputs(
                train_x, input_vars, include_tem_y_input, tem_dir, tem_year_range
            )
            test_inputs = _select_chamber_inputs(
                test_x, input_vars, include_tem_y_input, tem_dir, tem_year_range
            )
        return train_inputs, train_y, test_inputs, test_y
    else: # for spatial
        X_raw = np.concatenate([train_x, test_x], axis=0)  # (N, 12, V)
        Y = np.concatenate([train_y, test_y], axis=0)   # (N, 12)

    if station_indices is not None:
        X_raw = X_raw[station_indices]
        Y = Y[station_indices]

    X = _select_chamber_inputs(
        X_raw, input_vars, include_tem_y_input, tem_dir, tem_year_range
    )
    if return_raw:
        return X, Y, X_raw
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


def create_baseline_model(model_name, input_size, hidden_size, num_layers, output_size,
                          seq_len=12, pred_len=12):
    normalized_name = model_name.replace("-", "").replace("_", "").lower()
    config = make_baseline_config(input_size, hidden_size, num_layers, output_size, seq_len, pred_len)

    if normalized_name == "lstm":
        return LSTM(input_size, hidden_size, num_layers, output_size)
    if normalized_name == "transformer":
        return Transformer(input_size, hidden_size, num_layers, output_size)
    if normalized_name == "stssdl":
        # ST-SSDL uses original one-layer setting.
        return STSSDL(input_size, hidden_size, 1, output_size, seq_len=seq_len, pred_len=pred_len)
    if normalized_name == "flowmixer":
        return FlowMixer(input_size, hidden_size, num_layers, output_size, seq_len=seq_len, pred_len=pred_len)
    if normalized_name == "itransformer":
        return iTransformer(config)
    if normalized_name == "timemixer":
        return TimeMixer(config)
    if normalized_name == "timexer":
        return TimeXer(config)
    if normalized_name == "duet":
        return DUET(config)

    raise ValueError(f"Unknown model: {model_name}")


# ============================================================
# Training function
# ============================================================
def train_baseline(logger, scenario='temporal', model_name='LSTM',
                   chamber_dir="../../../data_processed/chamber/all/",
                   tem_dir="../../../data_processed/TEM/full/",
                   test_region='europe', fold=0,
                   include_tem_y_input=False):

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    save_dir = os.environ.get("METHANE_CHECKPOINT_DIR", "./checkpoints")
    os.makedirs(save_dir, exist_ok=True)

    # Hyperparams
    default_input_vars = slice(3, 20)  # Use all 17 driver vars by default
    tem_year_range = (1979, 2026)
    hidden_size = 128
    num_layers = 3
    output_size = 1
    tem_epochs = 50
    chamber_epochs = 50
    lr = 1e-3
    normalized_model_name = model_name.replace("-", "").replace("_", "").lower()
    large_batch_models = {"stssdl", "timemixer"}
    batch_size = 1024 if normalized_model_name in large_batch_models else 512
    chamber_batch_size = 64 if normalized_model_name in large_batch_models else 4

    # =============================================
    # 1. Load chamber data
    # =============================================
    if scenario == 'temporal':
        train_chamber_x, train_chamber_y, test_chamber_x, test_chamber_y = prepare_chamber_data(
            chamber_dir, input_vars=default_input_vars, scenario=scenario,
            tem_dir=tem_dir, tem_year_range=tem_year_range,
            include_tem_y_input=include_tem_y_input,
        )
    else:
        chamber_x_all, chamber_y_all, chamber_x_raw_all = prepare_chamber_data(
            chamber_dir, input_vars=default_input_vars, scenario='spatial',
            tem_dir=tem_dir, tem_year_range=tem_year_range,
            include_tem_y_input=include_tem_y_input, return_raw=True,
        )
        n_stations = chamber_x_all.shape[0]

        if scenario == 'spatial_random':
            sample_sites = []
            for i in range(n_stations):
                lat = chamber_x_raw_all[i, 0, 1]
                lon = chamber_x_raw_all[i, 0, 2]
                sample_sites.append(f"{lat:.4f}_{lon:.4f}")
            
            unique_sites = sorted(set(sample_sites))
            site_to_idx = {s: i for i, s in enumerate(unique_sites)}
            sample_site_ids = np.array([site_to_idx[s] for s in sample_sites])  # (N_samples,)

            spatial_splits = spatial_kfold_split(len(unique_sites), n_splits=5)
            (train_idx, test_idx) = spatial_splits[fold]
            
            # speedup by converting train/test site ids to sets for O(1) lookup
            train_site_set = set(train_idx.tolist())
            test_site_set = set(test_idx.tolist())
            
            train_mask = np.array([sample_site_ids[i] in train_site_set for i in range(len(chamber_x_all))])
            test_mask = np.array([sample_site_ids[i] in test_site_set for i in range(len(chamber_x_all))])

            train_sites = set(np.array(unique_sites)[train_idx])
            test_sites = set(np.array(unique_sites)[test_idx])
            assert len(train_sites & test_sites) == 0, "DATA LEAKAGE: overlapping sites!"

            print(f"Spatial split (seed=42): fold {fold+1}/5, "
                f"{len(unique_sites)} sites -> {len(train_idx)} train, {len(test_idx)} test")
            
            training_idx = train_mask
            testing_idx = test_mask
    
        elif scenario == 'spatial_region':
            train_ids, test_ids = get_station_splits(
                n_stations, scenario, chamber_x=chamber_x_raw_all, test_region=test_region
            )
            training_idx = train_ids
            testing_idx = test_ids
        else:
            raise ValueError(f"Unknown scenario: {scenario}")

        train_chamber_x = chamber_x_all[training_idx]
        train_chamber_y = chamber_y_all[training_idx]
        test_chamber_x = chamber_x_all[testing_idx]
        test_chamber_y = chamber_y_all[testing_idx]

    input_size = train_chamber_x.shape[-1]
    setting_suffix = "_tem_y_input" if include_tem_y_input else ""
    fold_suffix = f"_fold{fold + 1}" if scenario == "spatial_random" else ""
    logger.info(f"Input size: {input_size} | include_tem_y_input={include_tem_y_input}")

    # =============================================
    # 3. Compute normalization stats 
    # =============================================
    cx_flat = train_chamber_x.reshape(-1, train_chamber_x.shape[-1])
    cy_flat = train_chamber_y.reshape(-1)
    chamber_x_mean = np.nanmean(cx_flat, axis=0).astype(np.float32)
    chamber_x_std = (np.nanstd(cx_flat, axis=0) + 1e-8).astype(np.float32)

    chamber_y_mean = np.nanmean(cy_flat).astype(np.float32)
    chamber_y_std = (np.nanstd(cy_flat) + 1e-8).astype(np.float32)

    # =============================================
    # 4. Create model
    # =============================================
    seq_len = train_chamber_x.shape[1]
    pred_len = train_chamber_y.shape[1] if train_chamber_y.ndim > 1 else seq_len
    model = create_baseline_model(
        model_name, input_size, hidden_size, num_layers, output_size,
        seq_len=seq_len, pred_len=pred_len,
    ).to(device)

    num_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    logger.info(f"Model: {model_name}, Parameters: {num_params / 1e6:.2f}M")

    chamber_ckpt_path = os.path.join(
        save_dir,
        f"best_baseline_{model_name}_{scenario}{setting_suffix}{fold_suffix}.pt",
    )

    if include_tem_y_input:
        logger.info("Skipping TEM pretraining because TEM Y is included as an input feature.")
    else:
        tem_x, tem_y, tem_x_mean, tem_x_std, tem_y_mean, tem_y_std = prepare_tem_data(
            tem_dir,
            year_range=tem_year_range,
            input_vars=default_input_vars,
            include_tem_y_input=False,
        )
        if tem_x.shape[-1] != input_size:
            raise ValueError(f"TEM input size {tem_x.shape[-1]} does not match chamber input size {input_size}.")
        tem_dataset = BaselineDataset(tem_x, tem_y, tem_x_mean, tem_x_std, tem_y_mean, tem_y_std)
        tem_loader = DataLoader(tem_dataset, batch_size=batch_size, shuffle=True,
                                num_workers=0, drop_last=True)

        optimizer = torch.optim.AdamW(model.parameters(), lr=lr)
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=tem_epochs, eta_min=1e-5)

        logger.info("Phase 1: Pretraining on TEM data...")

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
            
            scheduler.step()
            if epoch % 10 == 0 or epoch == 1:
                logger.info(f"  TEM Epoch {epoch}/{tem_epochs} | Loss: {avg_loss:.6f}")

        # Save and reload last TEM epoch model before chamber fine-tuning.
        tem_ckpt_path = os.path.join(save_dir, f"best_baseline_{model_name}_{scenario}_tem.pt")
        torch.save(model.state_dict(), tem_ckpt_path)
        model.load_state_dict(torch.load(
            tem_ckpt_path,
            map_location=device, weights_only=True
        ))

    # =============================================
    # 6. Phase 2: Fine-tune on Chamber train set
    # =============================================
    if include_tem_y_input:
        logger.info("Phase 1: Training on Chamber training data...")
    else:
        logger.info("Phase 2: Fine-tuning on Chamber training data...")
    train_dataset = BaselineDataset(
        train_chamber_x, train_chamber_y,
        chamber_x_mean, chamber_x_std, chamber_y_mean, chamber_y_std
    )
    train_loader = DataLoader(train_dataset, batch_size=chamber_batch_size,
                              shuffle=True, num_workers=0, drop_last=False)

    optimizer = torch.optim.AdamW(model.parameters(), lr=lr)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=chamber_epochs, eta_min=1e-5)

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

        scheduler.step()
        if epoch % 10 == 0 or epoch == 1:
            logger.info(f"  Chamber Epoch {epoch}/{chamber_epochs} | Loss: {avg_loss:.6f}")
    # Save last epoch model
    torch.save(model.state_dict(), chamber_ckpt_path)

    # =============================================
    # 7. Evaluate on test set
    # =============================================
    logger.info("Evaluating on test set...")
    model.load_state_dict(torch.load(
        chamber_ckpt_path,
        map_location=device, weights_only=True
    ))
    model.eval()

    test_dataset = BaselineDataset(
        test_chamber_x, test_chamber_y,
        chamber_x_mean, chamber_x_std, chamber_y_mean, chamber_y_std
    )
    test_loader = DataLoader(test_dataset, batch_size=chamber_batch_size,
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
    all_preds_orig = all_preds * chamber_y_std + chamber_y_mean
    all_trues_orig = all_trues * chamber_y_std + chamber_y_mean

    # Flatten and filter valid
    mask = all_valid.flatten().astype(bool)
    preds_flat = all_preds_orig.flatten()[mask]
    trues_flat = all_trues_orig.flatten()[mask]

    # Metrics
    rmse = np.sqrt(mean_squared_error(trues_flat, preds_flat))
    nrmse = rmse / np.mean(trues_flat)
    r2 = r2_score(trues_flat, preds_flat)

    logger.info(f"{'='*50}")
    logger.info(f"Test Results ({model_name} on {scenario}{setting_suffix})")
    logger.info(f"{'='*50}")
    logger.info(f"R²:    {r2:.4f}")
    logger.info(f"RMSE:  {rmse:.4f}")
    logger.info(f"NRMSE: {nrmse:.4f}")
    logger.info(f"Valid test points: {mask.sum()}")

    print(f"\nTest Results ({model_name} on {scenario}{setting_suffix})")
    print(f"R²:    {r2:.4f}")
    print(f"RMSE:  {rmse:.4f}")
    print(f"NRMSE: {nrmse:.4f}")

    return rmse, r2
