import torch
import os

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


def eval_temporal(model, test_generator, device, logger):
    save_dir = "./figures/temporal_extrapolation_with_vars"
    os.makedirs(save_dir, exist_ok=True)

    print("=== Temporal Extrapolation: Test on 2014-2018 ===")
    results, all_pred, all_true = predict_all_stations(
        model, test_generator, device, year_filter=(2014, 2018), no_context=False
    )

    r2, rmse, nrmse = compute_overall_metrics(all_pred, all_true)
    print(f"\nOverall R²: {r2:.4f}")
    print(f"Overall RMSE: {rmse:.4f}")

    print("=== Temporal Extrapolation w/o Context: Test on 2014-2018 ===")
    results, all_pred, all_true = temporal_predict_all_stations(
        model, test_generator, device, year_filter=(2014, 2018), two_stage=True
    )

    r2, rmse, nrmse = compute_overall_metrics(all_pred, all_true)
    print(f"\nOverall R²: {r2:.4f}")
    print(f"Overall RMSE: {rmse:.4f}")

    # Plot each station
    for res in results:
        if not np.isnan(res['r2']):
            plot_station(res, save_dir)
