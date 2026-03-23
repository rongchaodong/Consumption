import torch
import numpy as np
import matplotlib.pyplot as plt
import os
from dataset import MethaneTNPDataGenerator
from PseudoTokenTNP import PseudoTokenTNP  


def time_feature_to_year_month(time_val):
    """Convert time feature back to year and month."""
    month_total = int(round(time_val))  # 1-based month count from 1950-01
    year = 1950 + (month_total - 1) // 12
    month = (month_total - 1) % 12  # 0-based month index
    return year, month


def evaluate_per_station():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # =============================================
    # Load data generator
    # =============================================
    gen = MethaneTNPDataGenerator(
        samples_per_epoch=1024,
        batch_size=4,
        min_pc=0.0001,
        max_pc=0.30,
        pt=1.0,
        chamber_dir="../../../data_processed/chamber/all/",
        tem_dir="../../../data_processed/TEM/full/",
        tem_input_vars=slice(0, 3),
    )

    # =============================================
    # Load model
    # =============================================
    model = PseudoTokenTNP(d_x=3, d_y=1, d_model=128).to(device)
    model.load_state_dict(torch.load("./checkpoints/best_model.pt", map_location=device))
    model.eval()

    # =============================================
    # For each station, predict all 12 months
    # Using all OTHER stations as context, predict this one as target
    # =============================================
    n_stations = gen.n_chamber

    # Output directory
    save_dir = "./figures/station_predictions_8heads_cross_attn"
    os.makedirs(save_dir, exist_ok=True)

    print(f"Evaluating {n_stations} stations...")

    all_station_r2 = []
    all_station_nrmse = []
    skipped = 0

    for sid in range(n_stations):
        preds_12 = []
        trues_12 = []
        stds_12 = []
        valid_12 = []

        # --- 从时间变量推算这个站点的年份 ---
        time_vals = gen.chamber_x[sid, :, 0]  # (12,) 时间变量
        first_valid = np.where(~np.isnan(time_vals))[0]
        if len(first_valid) == 0:
            skipped += 1
            continue

        sample_time = time_vals[first_valid[0]]
        year, _ = time_feature_to_year_month(sample_time)

        lat = gen.chamber_x[sid, 0, 1]
        lon = gen.chamber_x[sid, 0, 2]

        # 如果lat/lon是NaN，从其他月份找
        if np.isnan(lat) or np.isnan(lon):
            for m in range(12):
                if not np.isnan(gen.chamber_x[sid, m, 1]):
                    lat = gen.chamber_x[sid, m, 1]
                    lon = gen.chamber_x[sid, m, 2]
                    break

        # 计算对应的TEM年份index (TEM是1979-2018)
        if year < 1979 or year > 2018:
            skipped += 1
            continue
        eval_year_idx = year - 1979

        for month in range(12):
            # --- TEM grid context ---
            tem_x_slice = gen.tem_x[eval_year_idx, :, :, month, :]
            tem_y_slice = gen.tem_y[eval_year_idx, :, :, month]

            xc_grid = gen._norm_tem_x(tem_x_slice).unsqueeze(0).to(device)
            yc_grid = gen._norm_tem_y(tem_y_slice).unsqueeze(-1).unsqueeze(0).to(device)

            # --- Chamber data for this month ---
            chamber_x_month = gen.chamber_x[:, month, :]  # (N, V)
            chamber_y_month = gen.chamber_y[:, month]      # (N,)

            # Valid mask
            valid_all = (~np.isnan(chamber_x_month).any(axis=1)) & \
                        (~np.isnan(chamber_y_month))

            chamber_x_month = np.nan_to_num(chamber_x_month, nan=0.0)
            chamber_y_month = np.nan_to_num(chamber_y_month, nan=0.0)

            # Normalize
            cx = gen._norm_chamber_x(chamber_x_month)   # (N, V)
            cy = gen._norm_chamber_y(chamber_y_month)    # (N,)

            # --- Context: all other valid stations ---
            other_mask = torch.ones(n_stations, dtype=torch.bool)
            other_mask[sid] = False
            context_mask = other_mask & torch.as_tensor(valid_all)

            xc_off = cx[context_mask].unsqueeze(0).to(device)                # (1, Nc, V)
            yc_off = cy[context_mask].unsqueeze(-1).unsqueeze(0).to(device)  # (1, Nc, 1)

            # --- Target: this station ---
            xt = cx[sid:sid+1].unsqueeze(0).to(device)     # (1, 1, V)
            yt_true_norm = cy[sid].item()
            is_valid = valid_all[sid]

            # --- Forward ---
            with torch.no_grad():
                dist = model(xc_grid, yc_grid, xc_off, yc_off, xt)

            pred_norm = dist.loc[0, 0, 0].cpu().item()
            std_norm = dist.scale[0, 0, 0].cpu().item()

            # Denormalize
            pred_val = pred_norm * gen.chamber_y_std + gen.chamber_y_mean
            true_val = yt_true_norm * gen.chamber_y_std + gen.chamber_y_mean
            std_val = std_norm * gen.chamber_y_std

            preds_12.append(pred_val)
            trues_12.append(true_val)
            stds_12.append(std_val)
            valid_12.append(is_valid)

        preds_12 = np.array(preds_12)
        trues_12 = np.array(trues_12)
        stds_12 = np.array(stds_12)
        valid_12 = np.array(valid_12)

        # --- Compute per-station metrics (only valid months) ---
        if valid_12.sum() >= 2:
            p_valid = preds_12[valid_12]
            t_valid = trues_12[valid_12]

            ss_res = np.sum((t_valid - p_valid) ** 2)
            ss_tot = np.sum((t_valid - np.mean(t_valid)) ** 2)
            r2 = 1 - ss_res / ss_tot if ss_tot > 0 else float('nan')
            rmse = np.sqrt(np.mean((t_valid - p_valid) ** 2))
            nrmse = rmse / (np.mean(t_valid) + 1e-8)  # 除以mean，跟你原来一致
        else:
            r2 = float('nan')
            nrmse = float('nan')

        all_station_r2.append(r2)
        all_station_nrmse.append(nrmse)

        # --- Plot ---
        fig, ax = plt.subplots(figsize=(10, 4))
        months = np.arange(1, 13)

        # Ground truth
        ax.plot(months[valid_12], trues_12[valid_12], 'bo-',
                linewidth=2, markersize=8, label='Ground Truth', zorder=5)

        # Mark invalid months with open circles
        # if (~valid_12).any():
        #     ax.plot(months[~valid_12], trues_12[~valid_12], 'o',
        #             color='blue', markersize=8, fillstyle='none',
        #             label='Missing Data', zorder=4)

        # Predictions
        ax.plot(months, preds_12, 'g-', linewidth=2, label='TNP', zorder=3)
        ax.plot(months[valid_12], preds_12[valid_12], 'go', markersize=6, zorder=4)

        # Confidence interval (95%)
        ax.fill_between(months,
                        preds_12 - 1.96 * stds_12,
                        preds_12 + 1.96 * stds_12,
                        alpha=0.2, color='green', label='95% CI')

        ax.set_xlabel('Month of Year', fontsize=12)
        ax.set_ylabel('Methane Consumption', fontsize=12)
        ax.set_xticks(months)

        title = (f"site: {lat:.2f}, {lon:.2f} ({year}), "
                 f"nrmse: {nrmse:.4f}, R2: {r2:.4f}")
        ax.set_title(title, fontsize=13)

        ax.legend(fontsize=11)
        ax.grid(True, alpha=0.3)

        plt.tight_layout()

        fname = f"chamber_{sid}_{lat:.2f}_{lon:.2f}_{year}.pdf"
        fname = fname.replace(" ", "_")
        plt.savefig(os.path.join(save_dir, fname), bbox_inches='tight')
        plt.close()

        if (sid + 1) % 50 == 0 or sid == 0:
            print(f"  Station {sid+1}/{n_stations} | year={year} | "
                  f"R2: {r2:.4f} | NRMSE: {nrmse:.4f}")

    # =============================================
    # Summary statistics
    # =============================================
    r2_arr = np.array(all_station_r2)
    nrmse_arr = np.array(all_station_nrmse)
    valid_r2 = r2_arr[~np.isnan(r2_arr)]
    valid_nrmse = nrmse_arr[~np.isnan(nrmse_arr)]

    print(f"\n{'='*50}")
    print(f"Summary across {len(valid_r2)} stations with valid metrics")
    print(f"(Skipped {skipped} stations outside TEM year range or all NaN)")
    print(f"{'='*50}")
    print(f"R²:    mean={np.mean(valid_r2):.4f}, "
          f"median={np.median(valid_r2):.4f}, "
          f"std={np.std(valid_r2):.4f}")
    print(f"NRMSE: mean={np.mean(valid_nrmse):.4f}, "
          f"median={np.median(valid_nrmse):.4f}, "
          f"std={np.std(valid_nrmse):.4f}")

    # =============================================
    # Summary plots
    # =============================================
    fig, axes = plt.subplots(1, 2, figsize=(12, 4))

    axes[0].hist(valid_r2, bins=30, color='steelblue', edgecolor='white')
    axes[0].axvline(np.median(valid_r2), color='red', linestyle='--',
                    label=f'median={np.median(valid_r2):.3f}')
    axes[0].set_xlabel('R²', fontsize=12)
    axes[0].set_ylabel('Number of Stations', fontsize=12)
    axes[0].set_title('R² Distribution Across Stations', fontsize=13)
    axes[0].legend()

    axes[1].hist(valid_nrmse[valid_nrmse < 10], bins=30, color='steelblue', edgecolor='white')  # clip极端值
    axes[1].axvline(np.median(valid_nrmse), color='red', linestyle='--',
                    label=f'median={np.median(valid_nrmse):.3f}')
    axes[1].set_xlabel('NRMSE', fontsize=12)
    axes[1].set_ylabel('Number of Stations', fontsize=12)
    axes[1].set_title('NRMSE Distribution Across Stations', fontsize=13)
    axes[1].legend()

    plt.tight_layout()
    plt.savefig(os.path.join(save_dir, 'summary_metrics.png'), dpi=150)

    # =============================================
    # Scatter plot: all valid predictions vs truth
    # =============================================
    print("\nGenerating overall scatter plot...")

    # Re-collect all valid (pred, true) pairs
    all_pred = []
    all_true = []

    for sid in range(n_stations):
        time_vals = gen.chamber_x[sid, :, 0]
        first_valid = np.where(~np.isnan(time_vals))[0]
        if len(first_valid) == 0:
            continue
        sample_time = time_vals[first_valid[0]]
        year, _ = time_feature_to_year_month(sample_time)
        if year < 1979 or year > 2018:
            continue
        eval_year_idx = year - 1979

        for month in range(12):
            chamber_x_month = gen.chamber_x[:, month, :]
            chamber_y_month = gen.chamber_y[:, month]

            valid_all = (~np.isnan(chamber_x_month).any(axis=1)) & \
                        (~np.isnan(chamber_y_month))

            if not valid_all[sid]:
                continue

            chamber_x_month = np.nan_to_num(chamber_x_month, nan=0.0)
            chamber_y_month = np.nan_to_num(chamber_y_month, nan=0.0)

            cx = gen._norm_chamber_x(chamber_x_month)
            cy = gen._norm_chamber_y(chamber_y_month)

            other_mask = torch.ones(n_stations, dtype=torch.bool)
            other_mask[sid] = False
            context_mask = other_mask & torch.as_tensor(valid_all)

            tem_x_slice = gen.tem_x[eval_year_idx, :, :, month, :]
            tem_y_slice = gen.tem_y[eval_year_idx, :, :, month]

            xc_grid = gen._norm_tem_x(tem_x_slice).unsqueeze(0).to(device)
            yc_grid = gen._norm_tem_y(tem_y_slice).unsqueeze(-1).unsqueeze(0).to(device)
            xc_off = cx[context_mask].unsqueeze(0).to(device)
            yc_off = cy[context_mask].unsqueeze(-1).unsqueeze(0).to(device)
            xt = cx[sid:sid+1].unsqueeze(0).to(device)

            with torch.no_grad():
                dist = model(xc_grid, yc_grid, xc_off, yc_off, xt)

            pred_norm = dist.loc[0, 0, 0].cpu().item()
            true_norm = cy[sid].item()

            all_pred.append(pred_norm * gen.chamber_y_std + gen.chamber_y_mean)
            all_true.append(true_norm * gen.chamber_y_std + gen.chamber_y_mean)

        if (sid + 1) % 100 == 0:
            print(f"  Scatter: {sid+1}/{n_stations}")

    all_pred = np.array(all_pred)
    all_true = np.array(all_true)

    # Overall metrics
    from sklearn.metrics import r2_score, mean_squared_error
    
    mask = ~np.isnan(all_true)
    overall_rmse = np.sqrt(mean_squared_error(all_true[mask], all_pred[mask]))
    overall_nrmse = overall_rmse / np.mean(all_true[mask])
    overall_r2 = r2_score(all_true[mask], all_pred[mask])

    fig, ax = plt.subplots(figsize=(7, 7))
    ax.scatter(all_true, all_pred, alpha=0.3, s=10, c='steelblue')
    vmin = min(all_true.min(), all_pred.min())
    vmax = max(all_true.max(), all_pred.max())
    ax.plot([vmin, vmax], [vmin, vmax], 'r--', linewidth=2, label='1:1 line')
    ax.set_xlabel('Ground Truth', fontsize=13)
    ax.set_ylabel('Predicted', fontsize=13)
    ax.set_title(f'All Stations: R²={overall_r2:.4f}, '
                 f'NRMSE={overall_nrmse:.4f}', fontsize=14)
    ax.legend(fontsize=12)
    ax.set_aspect('equal')
    ax.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(os.path.join(save_dir, 'overall_scatter.png'), dpi=150)

    print(f"\nOverall R²: {overall_r2:.4f}")
    print(f"Overall RMSE: {overall_rmse:.4f}")
    print(f"Overall NRMSE: {overall_nrmse:.4f}")
    print(f"\nAll figures saved to {save_dir}/")


if __name__ == "__main__":
    evaluate_per_station()