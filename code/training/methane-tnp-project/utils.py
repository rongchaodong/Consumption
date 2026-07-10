import torch
import os
import numpy as np
from sklearn.metrics import r2_score, mean_squared_error
import matplotlib.pyplot as plt
import torch.nn as nn

def window_partition(x: torch.Tensor, window_size: int) -> torch.Tensor:
    """
    Partitions a 2D grid into non-overlapping local windows.
    Args:
        x: [B, H, W, C]
        window_size (int): window size (e.g., 8)
    Returns:
        windows: [B * num_windows, window_size * window_size, C]
    """
    B, H, W, C = x.shape
    x = x.view(B, H // window_size, window_size, W // window_size, window_size, C)
    # Permute to group windows together: [B, H//Ws, W//Ws, Ws, Ws, C]
    windows = x.permute(0, 1, 3, 2, 4, 5).contiguous()
    # Flatten spatial dimensions within each window
    windows = windows.view(-1, window_size * window_size, C)
    return windows

def window_reverse(windows: torch.Tensor, window_size: int, H: int, W: int) -> torch.Tensor:
    """
    Merges local windows back into the full 2D grid.
    Args:
        windows: [B * num_windows, window_size * window_size, C]
    Returns:
        x: [B, H, W, C]
    """
    B = int(windows.shape[0] / (H * W / window_size / window_size))
    x = windows.view(B, H // window_size, W // window_size, window_size, window_size, -1)
    x = x.permute(0, 1, 3, 2, 4, 5).contiguous().view(B, H, W, -1)
    return x

class SwinAttentionLayer(nn.Module):
    """
    Swin Transformer Block adapted for 1D flattened inputs representing a 2D physical grid.
    """
    def __init__(self, d_model: int, n_heads: int = 8, window_size: int = 8, 
                 shift_size: int = 0, grid_h: int = 32, grid_w: int = 64, dropout: float = 0.0):
        super().__init__()
        self.d_model = d_model
        self.window_size = window_size
        self.shift_size = shift_size
        self.grid_h = grid_h
        self.grid_w = grid_w
        
        assert grid_h % window_size == 0, "Grid height must be divisible by window size."
        assert grid_w % window_size == 0, "Grid width must be divisible by window size."
        
        # Standard PyTorch MHSA (highly optimized, handles FlashAttention automatically)
        self.mhsa = nn.MultiheadAttention(
            embed_dim=d_model, num_heads=n_heads,
            dropout=dropout, batch_first=True
        )
        
        self.norm1 = nn.LayerNorm(d_model)
        self.norm2 = nn.LayerNorm(d_model)
        self.attn_dropout = nn.Dropout(dropout)
        
        self.ffn = nn.Sequential(
            nn.Linear(d_model, d_model * 4),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_model * 4, d_model),
        )
        self.ffn_dropout = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x shape: [B, L, C] (where L = grid_h * grid_w = 2048)
        B, L, C = x.shape
        shortcut = x
        
        x = self.norm1(x)
        
        # 1. Reshape 1D sequence back to 2D physical grid
        x = x.view(B, self.grid_h, self.grid_w, C)
        
        # 2. Cyclic Shift (The "S" in Swin: allows cross-window communication)
        if self.shift_size > 0:
            shifted_x = torch.roll(x, shifts=(-self.shift_size, -self.shift_size), dims=(1, 2))
        else:
            shifted_x = x
            
        # 3. Partition grid into non-overlapping windows
        # x_windows shape: [B * num_windows, window_size^2, C]
        x_windows = window_partition(shifted_x, self.window_size)
        
        # 4. Perform localized Self-Attention
        # Here, the sequence length is only window_size^2 (e.g., 64). Extremely fast!
        attn_windows, _ = self.mhsa(x_windows, x_windows, x_windows)
        
        # 5. Reverse the window partition
        shifted_x = window_reverse(attn_windows, self.window_size, self.grid_h, self.grid_w)
        
        # 6. Reverse the cyclic shift
        if self.shift_size > 0:
            x = torch.roll(shifted_x, shifts=(self.shift_size, self.shift_size), dims=(1, 2))
        else:
            x = shifted_x
            
        # 7. Flatten back to 1D sequence
        x = x.view(B, L, C)
        
        # 8. Residual connections & FFN
        x = shortcut + self.attn_dropout(x)
        x = x + self.ffn_dropout(self.ffn(self.norm2(x)))
        
        return x


def spatial_kfold_split(n_chamber, n_splits=5, spatial_seed=42):
    """
    Returns a list of (train_ids, test_ids) tuples for k-fold spatial CV.
    Each station appears in the test set exactly once.
    """
    rng = np.random.RandomState(spatial_seed)
    perm = rng.permutation(n_chamber)
    
    folds = np.array_split(perm, n_splits)  # split into k roughly equal chunks
    
    splits = []
    for k in range(n_splits):
        test_ids  = np.sort(folds[k])
        train_ids = np.sort(np.concatenate([folds[i] for i in range(n_splits) if i != k]))
        splits.append((train_ids, test_ids))
    
    return splits

def time_feature_to_year_month(time_val):
    """Convert time feature back to year and month."""
    month_total = int(round(time_val))  # 1-based month count from 1950-01
    year = 1950 + (month_total - 1) // 12
    month = (month_total - 1) % 12  # 0-based month index
    return year, month


def infer_temperature_feature_idx(input_dim: int):
    if input_dim == 17:
        return 14
    if input_dim > 17:
        return 17
    return None


def temperature_up10(x: torch.Tensor, scale: float, feature_idx: int) -> torch.Tensor:
    if feature_idx is None or x.shape[-1] <= feature_idx:
        raise ValueError(
            f"Q10 requires a temperature feature at index {feature_idx}, "
            f"but input dimension is {x.shape[-1]}."
        )
    x_up10 = x.clone()
    x_up10[..., feature_idx] += 10 / scale
    return x_up10


def compute_overall_metrics(all_pred, all_true):
    """Compute overall R2, RMSE, NRMSE"""
    mask = ~np.isnan(all_true) & ~np.isnan(all_pred)
    rmse = np.sqrt(mean_squared_error(all_true[mask], all_pred[mask]))
    nrmse = rmse / np.mean(all_true[mask])
    r2 = r2_score(all_true[mask], all_pred[mask])
    return r2, rmse, nrmse

def plot_station(result, save_dir):
    """Plot 12-month prediction for a single station"""
    fig, ax = plt.subplots(figsize=(10, 5))
    months = np.arange(1, 13)
    valid = result['valid']

    ax.plot(months[valid], result['trues'][valid], 'bo-',
            linewidth=2, markersize=8, label='Ground Truth', zorder=5)

    ax.plot(months, result['preds'], 'g-', linewidth=2, label='TNP', zorder=3)
    ax.plot(months[valid], result['preds'][valid], 'go', markersize=6, zorder=4)

    ax.fill_between(months,
                    result['preds'] - 1.96 * result['stds'],
                    result['preds'] + 1.96 * result['stds'],
                    alpha=0.2, color='green', label='95% CI')

    ax.set_xlabel('Month of Year', fontsize=12)
    ax.set_ylabel('Methane Consumption', fontsize=12)
    ax.set_xticks(months)
    ax.set_title(f"site: {result['lat']}, {result['lon']} ({result['year']}), "
                 f"rmse: {result['rmse']:.4f}, R2: {result['r2']:.4f}", fontsize=13)
    ax.legend(fontsize=11)
    ax.grid(True, alpha=0.3)
    plt.tight_layout()

    fname = f"chamber_{result['sid']}_{result['lat']}_{result['lon']}_{result['year']}.pdf"
    plt.savefig(os.path.join(save_dir, fname.replace(" ", "_")), bbox_inches='tight')
    plt.close()

def predict_all_stations(model, gen, train_gen, device,
                         target_station_ids=None, use_temporal=True):
    """
    Predict all 12 months for each station (or stations in a specified year range).
    
    Args:
        model: trained model
        gen: data generator (needs full data loaded for normalization and TEM)
        train_gen: training data generator (get context from training data)
        device: cuda/cpu
        target_station_ids: only evaluate these stations as targets. None=all
        use_temporal: whether to use temporal model

    Returns:
        results: list of dict, one dict per station containing predictions, true values, metrics, etc.
        all_pred: all valid predicted values (denormalized)
        all_true: all valid true values (denormalized)
    """
    n_stations = gen.n_chamber
    model.eval()

    results = []
    all_pred = []
    all_true = []
    skipped = 0

    tem_cache = {}
    context_cache = {}
    target_cache = {}
    gen_chamber_x_raw = getattr(gen, "chamber_x_raw", gen.chamber_x)
    train_chamber_x_raw = getattr(train_gen, "chamber_x_raw", train_gen.chamber_x)
    temperature_feature_idx = infer_temperature_feature_idx(gen.chamber_x.shape[-1])
    needs_q10_grid = bool(getattr(model, "q10_constraint", False))
    needs_q10_target = bool(getattr(model, "target_q10_contraint", False))
    if (needs_q10_grid or needs_q10_target) and temperature_feature_idx is None:
        raise ValueError("Q10 evaluation requires temperature inputs. Use --with_env or --driver_only.")

    def get_tem_cache(year_idx, month):
        key = (year_idx, month)
        if key not in tem_cache:
            if hasattr(gen, "tem_x_normed") and hasattr(gen, "tem_y_normed"):
                xc_grid = gen.tem_x_normed[year_idx, :, :, month, :]
                yc_grid = gen.tem_y_normed[year_idx, :, :, month].unsqueeze(-1)
            else:
                tem_x_slice = gen.tem_x[year_idx, :, :, month, :]
                tem_y_slice = gen.tem_y[year_idx, :, :, month]
                xc_grid = gen._norm_tem_x(tem_x_slice)
                yc_grid = gen._norm_tem_y(tem_y_slice).unsqueeze(-1)
            tem_cache[key] = (xc_grid, yc_grid)
        return tem_cache[key]

    def get_target_cache(month):
        if month not in target_cache:
            if hasattr(gen, "chamber_x_normed") and hasattr(gen, "chamber_y_normed") and hasattr(gen, "chamber_valid"):
                tx = gen.chamber_x_normed[:, month, :]
                ty = gen.chamber_y_normed[:, month]
                valid_mask = gen.chamber_valid[:, month]
            else:
                target_chamber_x_month = gen.chamber_x[:, month, :]
                target_chamber_y_month = gen.chamber_y[:, month]
                valid_mask = (~np.isnan(target_chamber_x_month).any(axis=1)) & (~np.isnan(target_chamber_y_month))
                chamber_x_month = np.nan_to_num(target_chamber_x_month, nan=0.0)
                chamber_y_month = np.nan_to_num(target_chamber_y_month, nan=0.0)
                tx = gen._norm_chamber_x(chamber_x_month)
                ty = gen._norm_chamber_y(chamber_y_month)
                valid_mask = torch.as_tensor(valid_mask, dtype=torch.bool)
            target_cache[month] = (tx, ty, valid_mask)
        return target_cache[month]

    def get_context_cache(year, month):
        key = (year, month) if use_temporal else month
        if key not in context_cache:
            if hasattr(train_gen, "chamber_x_normed") and hasattr(train_gen, "chamber_y_normed") and hasattr(train_gen, "chamber_valid"):
                cx = train_gen.chamber_x_normed[:, month, :]
                cy = train_gen.chamber_y_normed[:, month]
                valid_mask = train_gen.chamber_valid[:, month]
            else:
                context_chamber_x_month = train_gen.chamber_x[:, month, :]
                context_chamber_y_month = train_gen.chamber_y[:, month]
                valid_mask = (~np.isnan(context_chamber_x_month).any(axis=1)) & (~np.isnan(context_chamber_y_month))
                chamber_x_month = np.nan_to_num(context_chamber_x_month, nan=0.0)
                chamber_y_month = np.nan_to_num(context_chamber_y_month, nan=0.0)
                cx = train_gen._norm_chamber_x(chamber_x_month)
                cy = train_gen._norm_chamber_y(chamber_y_month)
                valid_mask = torch.as_tensor(valid_mask, dtype=torch.bool)

            if use_temporal:
                target_time_val = (year - 1950) * 12 + month + 1
                year_mask = torch.as_tensor(
                    train_chamber_x_raw[:, month, 0] == target_time_val,
                    dtype=torch.bool,
                )
                context_mask = year_mask & valid_mask
            else:
                context_mask = valid_mask

            xc_off = cx[context_mask].unsqueeze(0)
            yc_off = cy[context_mask].unsqueeze(-1).unsqueeze(0)
            context_cache[key] = (xc_off, yc_off)
        return context_cache[key]

    # Determine which stations to iterate over as targets
    if target_station_ids is not None:
        eval_sids = target_station_ids
    else:
        eval_sids = list(range(n_stations))

    for sid in eval_sids:
        # --- Infer year from time variable ---
        h = None
        z_current = None
        time_vals = gen_chamber_x_raw[sid, :, 0]
        first_valid = np.where(~np.isnan(time_vals))[0]
        if len(first_valid) == 0:
            skipped += 1
            continue

        sample_time = time_vals[first_valid[0]]
        year, _ = time_feature_to_year_month(sample_time)

        # TEM year range check
        if year < gen.year_start:
            # If gen does not have TEM for this year, need to use the closest gen
            year = gen.year_start
        if year >= gen.year_end:
            year = gen.year_end - 1

        eval_year_idx = year - gen.year_start

        lat = gen_chamber_x_raw[sid, 0, 1]
        lon = gen_chamber_x_raw[sid, 0, 2]

        preds_12 = []
        trues_12 = []
        stds_12 = []
        valid_12 = []

        for month in range(12):
            # --- TEM grid context ---
            xc_grid_cpu, yc_grid_cpu = get_tem_cache(eval_year_idx, month)
            xc_grid = xc_grid_cpu.unsqueeze(0).to(device)
            yc_grid = yc_grid_cpu.unsqueeze(0).to(device)
            xc_grid_up10 = (
                temperature_up10(xc_grid, gen.tem_x_std[temperature_feature_idx], temperature_feature_idx)
                if needs_q10_grid else None
            )

            # --- Context Chamber data for this month ---
            xc_off_cpu, yc_off_cpu = get_context_cache(year, month)
            xc_off = xc_off_cpu.to(device)
            yc_off = yc_off_cpu.to(device)
            xc_off_up10 = (
                temperature_up10(xc_off, gen.chamber_x_std[temperature_feature_idx], temperature_feature_idx)
                if needs_q10_grid else None
            )

            tx_all, ty_all, target_valid_mask = get_target_cache(month)

            xt = tx_all[sid:sid + 1].unsqueeze(0).to(device)
            xt_up10 = (
                temperature_up10(xt, gen.chamber_x_std[temperature_feature_idx], temperature_feature_idx)
                if needs_q10_target else None
            )
            yt_true_norm = ty_all[sid].item()
            is_valid = bool(target_valid_mask[sid].item())

            with torch.no_grad():
                if use_temporal:
                    dist, driver_dist, methane_from_driver, h, z_current, q10_loss = model.forward_single_month(xc_grid, yc_grid, xc_off, yc_off, xt, h, xc_grid_up10, xc_off_up10, z_current, xt_up10)
                else:
                    dist, driver_dist, methane_from_driver = model(xc_grid, yc_grid, xc_off, yc_off, xt)

            pred_norm = dist.loc[0, 0, 0].cpu().item()
            std_norm = dist.scale[0, 0, 0].cpu().item()

            pred_val = pred_norm * gen.chamber_y_std + gen.chamber_y_mean
            true_val = yt_true_norm * gen.chamber_y_std + gen.chamber_y_mean
            std_val = std_norm * gen.chamber_y_std

            preds_12.append(pred_val)
            trues_12.append(true_val)
            stds_12.append(std_val)
            valid_12.append(is_valid)

            if is_valid:
                all_pred.append(pred_val)
                all_true.append(true_val)

        preds_12 = np.array(preds_12)
        trues_12 = np.array(trues_12)
        stds_12 = np.array(stds_12)
        valid_12 = np.array(valid_12)

        # Per-station metrics
        if valid_12.sum() >= 2:
            p_valid = preds_12[valid_12]
            t_valid = trues_12[valid_12]
            ss_res = np.sum((t_valid - p_valid) ** 2)
            ss_tot = np.sum((t_valid - np.mean(t_valid)) ** 2)
            r2 = 1 - ss_res / ss_tot if ss_tot > 0 else float('nan')
            rmse = np.sqrt(np.mean((t_valid - p_valid) ** 2))
            nrmse = rmse / (np.mean(t_valid) + 1e-8)
        else:
            r2 = float('nan')
            rmse = float('nan')
            nrmse = float('nan')

        results.append({
            'sid': sid, 'year': year, 'lat': lat, 'lon': lon,
            'preds': preds_12, 'trues': trues_12, 'stds': stds_12,
            'valid': valid_12, 'r2': r2, 'rmse': rmse, 'nrmse': nrmse,
        })

        if (sid + 1) % 100 == 0 or sid == eval_sids[0]:
            print(f"  Station {sid + 1}/{n_stations} | year={year} | "
                  f"R2: {r2:.4f} | RMSE: {rmse:.4f}")

    all_pred = np.array(all_pred)
    all_true = np.array(all_true)

    print(f"\nDone. Evaluated {len(results)} stations, skipped {skipped}")
    return results, all_pred, all_true


def eval_temporal(model, test_generator, train_generator, device, logger=None, plot=False, save_dir=None, use_temporal=True):
    if save_dir is None:
        save_dir = "./figures/default_figures"
    os.makedirs(save_dir, exist_ok=True)

    print("=== Evaluation ===")
    results, all_pred, all_true = predict_all_stations(
        model, test_generator, train_generator, device, use_temporal=use_temporal
    )

    r2, rmse, nrmse = compute_overall_metrics(all_pred, all_true)
    print(f"\nOverall R²: {r2:.4f}")
    print(f"Overall RMSE: {rmse:.4f}")
    if logger is not None:
        logger.info(f"Evaluation | R²: {r2:.4f} | RMSE: {rmse:.4f} | NRMSE: {nrmse:.4f}")

    # # Plot each station
    if plot:
        for res in results:
            if not np.isnan(res['r2']):
                plot_station(res, save_dir)

    return rmse, r2


def draw_training_curves(losses, r2s, rmses, save_dir, scenario, with_env, logger, use_temporal=True):
    if save_dir is None:
        save_dir = "./figures/default_figures"
    os.makedirs(save_dir, exist_ok=True)
    plt.figure(figsize=(12, 12))
    plt.subplot(3, 1, 1)
    plt.plot(losses, marker='o')
    plt.title('Training Loss')
    plt.xlabel('Epoch')
    plt.ylabel('Loss')

    plt.subplot(3, 1, 2)
    plt.plot(r2s, marker='o')
    plt.title('Validation R²')
    plt.xlabel('Epoch')
    plt.ylabel('R²')

    plt.subplot(3, 1, 3)
    plt.plot(rmses, marker='o')
    plt.title('Validation RMSE')
    plt.xlabel('Epoch')
    plt.ylabel('RMSE')

    temporal_str = "temporal" if use_temporal else "spatial_only"
    fname = f"training_curves_{scenario}_{with_env}_{temporal_str}.pdf"
    plt.tight_layout()
    plt.savefig(os.path.join(save_dir, fname.replace(" ", "_")), bbox_inches='tight')
    plt.close()
    logger.info(f"Saved training curves to {fname}")
