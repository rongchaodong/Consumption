import torch
import numpy as np
import matplotlib.pyplot as plt
import os
from dataset import MethaneTNPDataGenerator
from PseudoTokenTNP import PseudoTokenTNP  
from sklearn.metrics import r2_score, mean_squared_error


def time_feature_to_year_month(time_val):
    """Convert time feature back to year and month."""
    month_total = int(round(time_val))  # 1-based month count from 1950-01
    year = 1950 + (month_total - 1) // 12
    month = (month_total - 1) % 12  # 0-based month index
    return year, month

def predict_all_stations_3d(model, gen, device, year_filter=None,
                             target_station_ids=None, context_station_ids=None,
                             no_context=False):
    """
    3D version: for each station, build full 12-month grid + context,
    predict all 12 months in one forward pass.
    """
    n_stations = gen.n_chamber
    model.eval()

    results = []
    all_pred = []
    all_true = []
    skipped = 0

    if target_station_ids is not None:
        eval_sids = target_station_ids
    else:
        eval_sids = list(range(n_stations))

    for sid in eval_sids:
        # --- Infer year ---
        time_vals = gen.chamber_x[sid, :, 0]
        first_valid = np.where(~np.isnan(time_vals))[0]
        if len(first_valid) == 0:
            skipped += 1
            continue

        sample_time = time_vals[first_valid[0]]
        year, _ = time_feature_to_year_month(sample_time)

        if year_filter is not None:
            if year < year_filter[0] or year > year_filter[1]:
                skipped += 1
                continue

        if year < gen.year_start or year >= gen.year_end:
            skipped += 1
            continue

        eval_year_idx = year - gen.year_start

        lat = gen.chamber_x[sid, 0, 1]
        lon = gen.chamber_x[sid, 0, 2]
        if np.isnan(lat) or np.isnan(lon):
            for m in range(12):
                if not np.isnan(gen.chamber_x[sid, m, 1]):
                    lat = gen.chamber_x[sid, m, 1]
                    lon = gen.chamber_x[sid, m, 2]
                    break

        # ============================================
        # Build 3D grid: full 12 months for this year
        # ============================================
        # tem_x_normed: (n_years, N_lat, N_lon, 12, n_vars)
        # We need: (1, 12, N_lat, N_lon, n_vars)
        xc_grid = gen.tem_x_normed[eval_year_idx].permute(2, 0, 1, 3).unsqueeze(0).to(device)
        yc_grid = gen.tem_y_normed[eval_year_idx].permute(2, 0, 1).unsqueeze(-1).unsqueeze(0).to(device)

        # ============================================
        # Build context: other stations' all 12 months as (station,month) pairs
        # ============================================
        # Get all chamber data for all months (normalized, nan handled)
        chamber_x_all = gen.chamber_x_normed  # (N, 12, n_vars)
        chamber_y_all = gen.chamber_y_normed  # (N, 12)
        chamber_valid_all = gen.chamber_valid  # (N, 12)

        if no_context:
            n_features = chamber_x_all.shape[-1]
            xc_off = torch.zeros(1, 0, n_features).to(device)
            yc_off = torch.zeros(1, 0, 1).to(device)
        else:
            # Select context stations
            ctx_mask = torch.ones(n_stations, dtype=torch.bool)
            ctx_mask[sid] = False
            if context_station_ids is not None:
                explicit_mask = torch.zeros(n_stations, dtype=torch.bool)
                explicit_mask[context_station_ids] = True
                explicit_mask[sid] = False
                ctx_mask = ctx_mask & explicit_mask

            ctx_sids = torch.where(ctx_mask)[0]

            # Flatten context stations × 12 months
            ctx_x = chamber_x_all[ctx_sids].reshape(-1, chamber_x_all.shape[-1])  # (Nc*12, n_vars)
            ctx_y = chamber_y_all[ctx_sids].reshape(-1).unsqueeze(-1)  # (Nc*12, 1)
            ctx_valid = chamber_valid_all[ctx_sids].reshape(-1)  # (Nc*12,)

            # Only keep valid (station, month) pairs
            ctx_x = ctx_x[ctx_valid]
            ctx_y = ctx_y[ctx_valid]

            xc_off = ctx_x.unsqueeze(0).to(device)  # (1, valid_Nc, n_vars)
            yc_off = ctx_y.unsqueeze(0).to(device)   # (1, valid_Nc, 1)

        # ============================================
        # Build target: this station's 12 months
        # ============================================
        target_x = chamber_x_all[sid]  # (12, n_vars)
        target_y = chamber_y_all[sid]  # (12,)
        target_valid = chamber_valid_all[sid]  # (12,)

        xt = target_x.unsqueeze(0).to(device)  # (1, 12, n_vars)

        # ============================================
        # Forward: one pass for all 12 months
        # ============================================
        with torch.no_grad():
            dist, _, _ = model(xc_grid, yc_grid, xc_off, yc_off, xt)

        # dist.loc: (1, 12, 1)
        preds_norm = dist.loc[0, :, 0].cpu().numpy()  # (12,)
        stds_norm = dist.scale[0, :, 0].cpu().numpy()  # (12,)
        trues_norm = target_y.numpy()  # (12,)
        valid_12 = target_valid.numpy()  # (12,)

        # Denormalize
        preds_12 = preds_norm * gen.chamber_y_std + gen.chamber_y_mean
        trues_12 = trues_norm * gen.chamber_y_std + gen.chamber_y_mean
        stds_12 = stds_norm * gen.chamber_y_std

        # ============================================
        # Per-station metrics (only valid months)
        # ============================================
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
            nrmse = float('nan')

        # Collect valid predictions for overall metrics
        for m in range(12):
            if valid_12[m]:
                all_pred.append(preds_12[m])
                all_true.append(trues_12[m])

        results.append({
            'sid': sid, 'year': year, 'lat': lat, 'lon': lon,
            'preds': preds_12, 'trues': trues_12, 'stds': stds_12,
            'valid': valid_12, 'r2': r2, 'nrmse': nrmse,
        })

        if (sid + 1) % 100 == 0 or sid == eval_sids[0]:
            print(f"  Station {sid + 1}/{n_stations} | year={year} | "
                  f"R2: {r2:.4f} | NRMSE: {nrmse:.4f}")

    all_pred = np.array(all_pred)
    all_true = np.array(all_true)
    print(f"\nDone. Evaluated {len(results)} stations, skipped {skipped}")
    return results, all_pred, all_true


def temporal_predict_all_stations(model, gen, device, year_filter=None,
                         target_station_ids=None, context_station_ids=None,
                         two_stage=True):
    """
    Added: two_stage mode.
    - Stage 1: run with no_context=True once, collecting all (sid, month) predictions
    - Stage 2: run again using stage 1 predictions as pseudo-context
    """
    n_stations = gen.n_chamber
    model.eval()

    # ===========================================================
    # Stage 1: collect pseudo-context for all stations (only if two_stage=True)
    # ===========================================================
    pseudo_context = None
    if two_stage:
        print("=== Stage 1: collecting pseudo-context predictions ===")
        # pseudo_x[sid, month] = (time, lat, lon, ...) i.e. the current month slice of cx[sid]
        # pseudo_y[sid, month] = stage 1 predicted methane (normalized)
        pseudo_y = np.full((n_stations, 12), np.nan, dtype=np.float32)

        with torch.no_grad():
            for sid in range(n_stations):
                # Infer year (same logic as before)
                time_vals = gen.chamber_x[sid, :, 0]
                first_valid = np.where(~np.isnan(time_vals))[0]
                if len(first_valid) == 0:
                    continue
                sample_time = time_vals[first_valid[0]]
                year, _ = time_feature_to_year_month(sample_time)
                if year < gen.year_start or year >= gen.year_end:
                    continue
                eval_year_idx = year - gen.year_start

                for month in range(12):
                    tem_x_slice = gen.tem_x[eval_year_idx, :, :, month, :]
                    tem_y_slice = gen.tem_y[eval_year_idx, :, :, month]

                    xc_grid = gen._norm_tem_x(tem_x_slice).unsqueeze(0).to(device)
                    yc_grid = gen._norm_tem_y(tem_y_slice).unsqueeze(-1).unsqueeze(0).to(device)

                    chamber_x_month = np.nan_to_num(gen.chamber_x[:, month, :], nan=0.0)
                    cx = gen._norm_chamber_x(chamber_x_month)

                    # Stage 1: completely no context
                    n_features = cx.shape[-1]
                    xc_off = torch.zeros(1, 0, n_features).to(device)
                    yc_off = torch.zeros(1, 0, 1).to(device)

                    xt = cx[sid:sid + 1].unsqueeze(0).to(device)

                    dist, _, _ = model(xc_grid, yc_grid, xc_off, yc_off, xt)
                    pseudo_y[sid, month] = dist.loc[0, 0, 0].cpu().item()

                if (sid + 1) % 200 == 0:
                    print(f"  Stage 1: {sid + 1}/{n_stations}")

        pseudo_y_tensor = torch.as_tensor(pseudo_y, dtype=torch.float32)
        print("Stage 1 done. Starting Stage 2...")

    # ===========================================================
    # Stage 2 (or normal mode): evaluate target stations
    # ===========================================================
    results = []
    all_pred = []
    all_true = []
    skipped = 0

    if target_station_ids is not None:
        eval_sids = target_station_ids
    else:
        eval_sids = list(range(n_stations))

    for sid in eval_sids:
        time_vals = gen.chamber_x[sid, :, 0]
        first_valid = np.where(~np.isnan(time_vals))[0]
        if len(first_valid) == 0:
            skipped += 1
            continue

        sample_time = time_vals[first_valid[0]]
        year, _ = time_feature_to_year_month(sample_time)

        if year_filter is not None:
            if year < year_filter[0] or year > year_filter[1]:
                skipped += 1
                continue

        if year < gen.year_start or year >= gen.year_end:
            skipped += 1
            continue

        eval_year_idx = year - gen.year_start

        lat = gen.chamber_x[sid, 0, 1]
        lon = gen.chamber_x[sid, 0, 2]
        if np.isnan(lat) or np.isnan(lon):
            for m in range(12):
                if not np.isnan(gen.chamber_x[sid, m, 1]):
                    lat = gen.chamber_x[sid, m, 1]
                    lon = gen.chamber_x[sid, m, 2]
                    break

        preds_12 = []
        trues_12 = []
        stds_12 = []
        valid_12 = []

        for month in range(12):
            tem_x_slice = gen.tem_x[eval_year_idx, :, :, month, :]
            tem_y_slice = gen.tem_y[eval_year_idx, :, :, month]

            xc_grid = gen._norm_tem_x(tem_x_slice).unsqueeze(0).to(device)
            yc_grid = gen._norm_tem_y(tem_y_slice).unsqueeze(-1).unsqueeze(0).to(device)

            chamber_x_month = gen.chamber_x[:, month, :]
            chamber_y_month = gen.chamber_y[:, month]

            valid_all = (~np.isnan(chamber_x_month).any(axis=1)) & \
                        (~np.isnan(chamber_y_month))

            chamber_x_month = np.nan_to_num(chamber_x_month, nan=0.0)
            chamber_y_month = np.nan_to_num(chamber_y_month, nan=0.0)

            cx = gen._norm_chamber_x(chamber_x_month)
            cy = gen._norm_chamber_y(chamber_y_month)

            # ----- Build context -----
            if two_stage:
                # Use stage 1 pseudo-predictions as context
                # context = all stations except current sid with valid stage 1 predictions
                pseudo_valid = ~torch.isnan(pseudo_y_tensor[:, month])  # (N,)
                pseudo_valid[sid] = False  # exclude the target itself
                if context_station_ids is not None:
                    ctx_mask = torch.zeros(n_stations, dtype=torch.bool)
                    ctx_mask[context_station_ids] = True
                    ctx_mask[sid] = False
                    pseudo_valid = pseudo_valid & ctx_mask

                xc_off = cx[pseudo_valid].unsqueeze(0).to(device)
                yc_off = pseudo_y_tensor[pseudo_valid, month].unsqueeze(-1).unsqueeze(0).to(device)
            else:
                other_mask = torch.ones(n_stations, dtype=torch.bool)
                other_mask[sid] = False
                if context_station_ids is not None:
                    ctx_mask = torch.zeros(n_stations, dtype=torch.bool)
                    ctx_mask[context_station_ids] = True
                    ctx_mask[sid] = False
                    context_mask = ctx_mask & torch.as_tensor(valid_all)
                else:
                    context_mask = other_mask & torch.as_tensor(valid_all)

                xc_off = cx[context_mask].unsqueeze(0).to(device)
                yc_off = cy[context_mask].unsqueeze(-1).unsqueeze(0).to(device)

            xt = cx[sid:sid + 1].unsqueeze(0).to(device)
            yt_true_norm = cy[sid].item()
            is_valid = valid_all[sid]

            with torch.no_grad():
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

        # The per-station metrics and results.append logic below is identical to before
        preds_12 = np.array(preds_12)
        trues_12 = np.array(trues_12)
        stds_12 = np.array(stds_12)
        valid_12 = np.array(valid_12)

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
            nrmse = float('nan')

        results.append({
            'sid': sid, 'year': year, 'lat': lat, 'lon': lon,
            'preds': preds_12, 'trues': trues_12, 'stds': stds_12,
            'valid': valid_12, 'r2': r2, 'nrmse': nrmse,
        })

        if (sid + 1) % 100 == 0 or sid == eval_sids[0]:
            print(f"  Station {sid + 1}/{n_stations} | year={year} | "
                  f"R2: {r2:.4f} | NRMSE: {nrmse:.4f}")

    all_pred = np.array(all_pred)
    all_true = np.array(all_true)

    print(f"\nDone. Evaluated {len(results)} stations, skipped {skipped}")
    return results, all_pred, all_true


def predict_all_stations(model, gen, device, year_filter=None,
                         target_station_ids=None, context_station_ids=None,
                         no_context=False):
    """
    Predict all 12 months for each station (or stations in a specified year range).
    
    Args:
        model: trained model
        gen: data generator (needs full data loaded for normalization and TEM)
        device: cuda/cpu
        year_filter: (min_year, max_year) tuple, only evaluate stations in this range. None=all
        target_station_ids: only evaluate these stations as targets. None=all
        context_station_ids: only use these stations as context. None=all except target
        no_context: if True, do not use any off-grid context (only TEM grid)
    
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

    # Determine which stations to iterate over as targets
    if target_station_ids is not None:
        eval_sids = target_station_ids
    else:
        eval_sids = list(range(n_stations))

    for sid in eval_sids:
        # --- Infer year from time variable ---
        time_vals = gen.chamber_x[sid, :, 0]
        first_valid = np.where(~np.isnan(time_vals))[0]
        if len(first_valid) == 0:
            skipped += 1
            continue

        sample_time = time_vals[first_valid[0]]
        year, _ = time_feature_to_year_month(sample_time)

        # Year filter
        if year_filter is not None:
            if year < year_filter[0] or year > year_filter[1]:
                skipped += 1
                continue

        # TEM year range check
        if year < gen.year_start or year >= gen.year_end:
            # If gen does not have TEM for this year, need to use the full gen
            skipped += 1
            continue

        eval_year_idx = year - gen.year_start

        lat = gen.chamber_x[sid, 0, 1]
        lon = gen.chamber_x[sid, 0, 2]
        if np.isnan(lat) or np.isnan(lon):
            for m in range(12):
                if not np.isnan(gen.chamber_x[sid, m, 1]):
                    lat = gen.chamber_x[sid, m, 1]
                    lon = gen.chamber_x[sid, m, 2]
                    break

        preds_12 = []
        trues_12 = []
        stds_12 = []
        valid_12 = []

        for month in range(12):
            # --- TEM grid context ---
            tem_x_slice = gen.tem_x[eval_year_idx, :, :, month, :]
            tem_y_slice = gen.tem_y[eval_year_idx, :, :, month]

            xc_grid = gen._norm_tem_x(tem_x_slice).unsqueeze(0).to(device)
            yc_grid = gen._norm_tem_y(tem_y_slice).unsqueeze(-1).unsqueeze(0).to(device)

            # --- Chamber data for this month ---
            chamber_x_month = gen.chamber_x[:, month, :]
            chamber_y_month = gen.chamber_y[:, month]

            valid_all = (~np.isnan(chamber_x_month).any(axis=1)) & \
                        (~np.isnan(chamber_y_month))

            chamber_x_month = np.nan_to_num(chamber_x_month, nan=0.0)
            chamber_y_month = np.nan_to_num(chamber_y_month, nan=0.0)

            cx = gen._norm_chamber_x(chamber_x_month)
            cy = gen._norm_chamber_y(chamber_y_month)

            # Context: use specified context stations, or all other stations
            if no_context:
                # No off-grid context: only TEM grid information
                xc_off = torch.zeros(1, 0, cx.shape[-1]).to(device)
                yc_off = torch.zeros(1, 0, 1).to(device)
            else:
                other_mask = torch.ones(n_stations, dtype=torch.bool)
                other_mask[sid] = False
                if context_station_ids is not None:
                    ctx_mask = torch.zeros(n_stations, dtype=torch.bool)
                    ctx_mask[context_station_ids] = True
                    ctx_mask[sid] = False  # never put the target itself in context
                    context_mask = ctx_mask & torch.as_tensor(valid_all)
                else:
                    context_mask = other_mask & torch.as_tensor(valid_all)

                xc_off = cx[context_mask].unsqueeze(0).to(device)
                yc_off = cy[context_mask].unsqueeze(-1).unsqueeze(0).to(device)

            xt = cx[sid:sid + 1].unsqueeze(0).to(device)
            yt_true_norm = cy[sid].item()
            is_valid = valid_all[sid]

            with torch.no_grad():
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
            nrmse = float('nan')

        results.append({
            'sid': sid, 'year': year, 'lat': lat, 'lon': lon,
            'preds': preds_12, 'trues': trues_12, 'stds': stds_12,
            'valid': valid_12, 'r2': r2, 'nrmse': nrmse,
        })

        if (sid + 1) % 100 == 0 or sid == eval_sids[0]:
            print(f"  Station {sid + 1}/{n_stations} | year={year} | "
                  f"R2: {r2:.4f} | NRMSE: {nrmse:.4f}")

    all_pred = np.array(all_pred)
    all_true = np.array(all_true)

    print(f"\nDone. Evaluated {len(results)} stations, skipped {skipped}")
    return results, all_pred, all_true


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
                 f"nrmse: {result['nrmse']:.4f}, R2: {result['r2']:.4f}", fontsize=13)
    ax.legend(fontsize=11)
    ax.grid(True, alpha=0.3)
    plt.tight_layout()

    fname = f"chamber_{result['sid']}_{result['lat']}_{result['lon']}_{result['year']}.pdf"
    plt.savefig(os.path.join(save_dir, fname.replace(" ", "_")), bbox_inches='tight')
    plt.close()


def plot_overall_scatter(all_pred, all_true, r2, rmse, save_path):
    """Plot overall scatter plot"""
    fig, ax = plt.subplots(figsize=(7, 7))
    ax.scatter(all_true, all_pred, alpha=0.3, s=10, c='steelblue')
    vmin = min(all_true.min(), all_pred.min())
    vmax = max(all_true.max(), all_pred.max())
    ax.plot([vmin, vmax], [vmin, vmax], 'r--', linewidth=2, label='1:1 line')
    ax.set_xlabel('Ground Truth', fontsize=13)
    ax.set_ylabel('Predicted', fontsize=13)
    ax.set_title(f'R²={r2:.4f}, RMSE={rmse:.4f}', fontsize=14)
    ax.legend(fontsize=12)
    ax.set_aspect('equal')
    ax.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    plt.close()


# ============================================================
# Main evaluation entry points
# ============================================================

def eval_temporal(checkpoint_path="./checkpoints/best_TNP_model_temporal.pt"):
    """Temporal extrapolation: train 1979-2013, test 2014-2018"""
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    save_dir = "./figures/temporal_3d_novar"
    os.makedirs(save_dir, exist_ok=True)

    # Load full data (needs TEM for 2014-2018)
    gen = MethaneTNPDataGenerator(
        samples_per_epoch=256, batch_size=2,
        chamber_dir="../../../data_processed/chamber/all/",
        tem_dir="../../../data_processed/TEM/full/",
        tem_input_vars=slice(0, 3),
        year_range=(1979, 2019),  # Load full TEM for evaluation
    )

    model = PseudoTokenTNP(d_x=3, d_y=1, d_model=128, coarse_grid_shape=(12, 32, 64), window_size=(4, 8, 8)).to(device)
    model.load_state_dict(torch.load(checkpoint_path, map_location=device, weights_only=True))

    print("=== Temporal Extrapolation: Test on 2014-2018 ===")
    results, all_pred, all_true = predict_all_stations_3d(
        model, gen, device, year_filter=(2014, 2018), no_context=True
    )

    r2, rmse, nrmse = compute_overall_metrics(all_pred, all_true)
    print(f"\nOverall R²: {r2:.4f}")
    print(f"Overall RMSE: {rmse:.4f}")

    # print("=== Temporal Extrapolation w/o Context: Test on 2014-2018 ===")
    # results, all_pred, all_true = temporal_predict_all_stations(
    #     model, gen, device, year_filter=(2014, 2018), two_stage=True
    # )

    # r2, rmse, nrmse = compute_overall_metrics(all_pred, all_true)
    # print(f"\nOverall R²: {r2:.4f}")
    # print(f"Overall RMSE: {rmse:.4f}")

    # # Plot each station
    # for res in results:
    #     if not np.isnan(res['r2']):
    #         plot_station(res, save_dir)

    # # Plot overall scatter
    # plot_overall_scatter(all_pred, all_true, r2, rmse,
    #                      os.path.join(save_dir, 'overall_scatter.png'))
    # print(f"Figures saved to {save_dir}/")


def eval_all_stations(checkpoint_path="./checkpoints/best_model.pt"):
    """Evaluate all stations (without train/test split)"""
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    save_dir = "./figures/all_stations"
    os.makedirs(save_dir, exist_ok=True)

    gen = MethaneTNPDataGenerator(
        samples_per_epoch=256, batch_size=4,
        chamber_dir="../../../data_processed/chamber/all/",
        tem_dir="../../../data_processed/TEM/full/",
        tem_input_vars=slice(0, 3),
        year_range=(1979, 2019),
    )

    model = PseudoTokenTNP(d_x=3, d_y=1, d_model=128).to(device)
    model.load_state_dict(torch.load(checkpoint_path, map_location=device, weights_only=True))

    print("=== All Stations Evaluation ===")
    results, all_pred, all_true = predict_all_stations(
        model, gen, device, year_filter=None
    )

    r2, rmse, nrmse = compute_overall_metrics(all_pred, all_true)
    print(f"\nOverall R²: {r2:.4f}")
    print(f"Overall RMSE: {rmse:.4f}")
    print(f"Overall NRMSE: {nrmse:.4f}")

    for res in results:
        if not np.isnan(res['r2']):
            plot_station(res, save_dir)

    plot_overall_scatter(all_pred, all_true, r2, rmse,
                         os.path.join(save_dir, 'overall_scatter.png'))
    print(f"Figures saved to {save_dir}/")

def eval_spatial_random(checkpoint_path="./checkpoints/best_model.pt",
                        spatial_seed=42, train_ratio=0.8):
    """Spatial random split: train 80% stations, test 20% stations.
       Context = train stations only, target = test stations."""
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    save_dir = "./figures/spatial_random_allvars"
    os.makedirs(save_dir, exist_ok=True)

    # Load all data
    gen = MethaneTNPDataGenerator(
        samples_per_epoch=256, batch_size=4,
        chamber_dir="../../../data_processed/chamber/all/",
        tem_dir="../../../data_processed/TEM/full/",
        tem_input_vars=slice(0, 22),
        year_range=(1979, 2019),
    )

    model = PseudoTokenTNP(d_x=22, d_y=1, d_model=128).to(device)
    model.load_state_dict(torch.load(checkpoint_path, map_location=device))

    # Use the same seed for splitting
    rng = np.random.RandomState(spatial_seed)
    perm = rng.permutation(gen.n_chamber)
    n_train = int(train_ratio * gen.n_chamber)
    train_ids = np.sort(perm[:n_train])
    test_ids = np.sort(perm[n_train:])

    print(f"=== Spatial Random: {len(train_ids)} train, {len(test_ids)} test ===")

    results, all_pred, all_true = predict_all_stations(
        model, gen, device,
        year_filter=None,
        target_station_ids=test_ids,
        context_station_ids=train_ids,  # context uses training set stations only
    )

    r2, rmse, nrmse = compute_overall_metrics(all_pred, all_true)
    print(f"\nOverall R²: {r2:.4f}")
    print(f"Overall RMSE: {rmse:.4f}")

    for res in results:
        if not np.isnan(res['r2']):
            plot_station(res, save_dir)

    # plot_overall_scatter(all_pred, all_true, r2, rmse,
    #                      os.path.join(save_dir, 'overall_scatter.png'))
    # print(f"Figures saved to {save_dir}/")


def eval_spatial_region(checkpoint_path="./checkpoints/best_model.pt",
                         test_region='europe'):
    """Spatial regional split: train on all except test_region, test on test_region.
       Context = non-region stations only, target = region stations."""
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    save_dir = f"./figures/spatial_{test_region}_allvars"
    os.makedirs(save_dir, exist_ok=True)

    gen = MethaneTNPDataGenerator(
        samples_per_epoch=256, batch_size=4,
        chamber_dir="../../../data_processed/chamber/all/",
        tem_dir="../../../data_processed/TEM/full/",
        tem_input_vars=slice(0, 3),
        year_range=(1979, 2019),
    )

    model = PseudoTokenTNP(d_x=3, d_y=1, d_model=128).to(device)
    model.load_state_dict(torch.load(checkpoint_path, map_location=device))

    # Split by region
    regions = {
        'north_america': ((15, 75), (-170, -50)),
        'south_america': ((-60, 15), (-90, -30)),
        'europe':        ((35, 72), (-15, 45)),
        'africa':        ((-40, 38), (-20, 55)),
        'asia':          ((0, 75), (45, 180)),
        'oceania':       ((-50, 0), (100, 180)),
    }

    lat_range, lon_range = regions[test_region]
    station_lats = np.full(gen.n_chamber, np.nan)
    station_lons = np.full(gen.n_chamber, np.nan)
    for sid in range(gen.n_chamber):
        for m in range(12):
            if not np.isnan(gen.chamber_x[sid, m, 1]):
                station_lats[sid] = gen.chamber_x[sid, m, 1]
                station_lons[sid] = gen.chamber_x[sid, m, 2]
                break

    in_region = (
        (station_lats >= lat_range[0]) & (station_lats <= lat_range[1]) &
        (station_lons >= lon_range[0]) & (station_lons <= lon_range[1])
    )
    train_ids = np.where(~in_region)[0]
    test_ids = np.where(in_region)[0]

    print(f"=== Spatial Regional ({test_region}): {len(train_ids)} train, {len(test_ids)} test ===")

    results, all_pred, all_true = predict_all_stations(
        model, gen, device,
        year_filter=None,
        target_station_ids=test_ids,
        context_station_ids=train_ids,
        no_context=True
    )

    r2, rmse, nrmse = compute_overall_metrics(all_pred, all_true)
    print(f"\nOverall R²: {r2:.4f}")
    print(f"Overall RMSE: {rmse:.4f}")

    for res in results:
        if not np.isnan(res['r2']):
            plot_station(res, save_dir)

    plot_overall_scatter(all_pred, all_true, r2, rmse,
                         os.path.join(save_dir, 'overall_scatter.png'))
    print(f"Figures saved to {save_dir}/")

if __name__ == "__main__":
    eval_temporal("./checkpoints/best_TNP_TS_temporal_no_vars_autodriver.pt")
    # eval_all_stations("./checkpoints/best_TNP_model_temporal.pt")
    # eval_spatial_random("./checkpoints/best_TNP_model_spatial_random_with_vars.pt")
    # eval_spatial_region("./checkpoints/best_TNP_model_spatial_region_no_vars.pt", test_region='europe')