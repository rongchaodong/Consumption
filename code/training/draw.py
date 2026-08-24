import torch
import torch.nn as nn
import numpy as np
import matplotlib.pyplot as plt
from torch.utils.data import DataLoader
from alpha_earth import LSTM_AlphaEarth_v2, Base_LSTM
from model import LSTM, Transformer, iTransformer, Pyraformer, TSMixer, TimeMixer, PatchTST, P_sLSTM, DUET
from dataset import ChamberInterpolationDataset, FluxnetBaselineDataset, FluxnetHierarchicalDataset, ChamberBaselineDataset, ChamberHierarchicalDataset, ChamberAllDataset
from learnable_hierarchical import LearnableHierarchicalWrapper
import geopandas as gpd
from matplotlib.colors import SymLogNorm
from matplotlib.colors import TwoSlopeNorm

import argparse
import math 
from sklearn.metrics import mean_squared_error, r2_score
from sklearn.exceptions import UndefinedMetricWarning
import warnings
warnings.filterwarnings("ignore", category=UndefinedMetricWarning)

import cartopy.crs as ccrs
import cartopy.feature as cfeature
from collections import defaultdict
import pandas as pd

parser = argparse.ArgumentParser(description="draw prediction for models")
parser.add_argument("--simulated", action="store_true", help="training simulated data or observed data")
parser.add_argument("--model", type=str, help="Model selection")
# parser.add_argument("--index", type=int, help="print which site")
parser.add_argument("--dataset", type=str, default="fluxnet", help="Dataset selection: fluxnet, chamber")
args = parser.parse_args()

from config import Config
config = Config(interpolation=False)


def denormalize_chamber_y(values, dataset):
    return values * np.asarray(dataset.y_std) + np.asarray(dataset.y_mean)

plt.rcParams['font.family'] = 'serif'
plt.rcParams['font.serif'] = ['Times New Roman']


def compare_models_draw(simulated: bool, index: int = 0):
    # Prepare datasets
    if simulated:
        pass
    else:
        if args.dataset == "fluxnet":
            test_dataset = FluxnetBaselineDataset(config, mode='test')
            test_dataloader = DataLoader(test_dataset, batch_size=1, shuffle=False)
            
            train_dataset = FluxnetHierarchicalDataset(config, mode='train')
            test_dataset_chamnet = FluxnetHierarchicalDataset(config, mode='test')
            test_dataloader_chamnet = DataLoader(test_dataset_chamnet, batch_size=1, shuffle=False)
        elif args.dataset == "chamber":
            test_dataset = ChamberBaselineDataset(config, mode='test')
            test_dataloader = DataLoader(test_dataset, batch_size=1, shuffle=False)
            
            train_dataset = ChamberHierarchicalDataset(config, mode='train')
            test_dataset_chamnet = ChamberHierarchicalDataset(config, mode='test')
        test_dataset.mean_vals = train_dataset.mean_vals
        test_dataset.std_vals = train_dataset.std_vals
        test_dataset_chamnet.mean_vals = train_dataset.mean_vals
        test_dataset_chamnet.std_vals = train_dataset.std_vals
        test_dataloader_chamnet = DataLoader(test_dataset_chamnet, batch_size=1, shuffle=False)

    # best 5 models
    if simulated:
        model_configs = [
            ("lstm", "LSTM", LSTM(config)),
            ("transformer", "Transformer", Transformer(config)),
            ("chamnet", "CHAM-net", LearnableHierarchicalWrapper(
            input_dim=config.input_size,  
            annual_hidden_dim=16,
            daily_hidden_dim=8,
            output_dim=config.output_size,
            inner_loss_weight=1.0,
            enable_contrastive=False,
            dataset=test_dataset_chamnet))
        ]
    else:
        model_configs = [
            ("lstm", "LSTM", LSTM(config)),
            ("transformer", "Transformer", Transformer(config)),
            ("chamnet", "CHAM-net", LearnableHierarchicalWrapper(
            input_dim=config.input_size,  
            annual_hidden_dim=16,
            daily_hidden_dim=8,
            output_dim=config.output_size,
            inner_loss_weight=1.0,
            enable_contrastive=False,
            dataset=test_dataset_chamnet))
        ]
    all_model_configs = [
        ("lstm", "LSTM", LSTM(config)),
        ("pslstm", "P-sLSTM", P_sLSTM(config)),
        ("transformer", "Transformer", Transformer(config)),
        ("itransformer", "iTransformer", iTransformer(config)),
        ("pyraformer", "Pyraformer", Pyraformer(config)),
        ("tsmixer", "TSMixer", TSMixer(config)),
        ("timemixer", "TimeMixer", TimeMixer(config)),
        ("patchtst", "PatchTST", PatchTST(config)),
        ("duet", "DUET", DUET(config)),
        ("chamnet", "CHAM-net", LearnableHierarchicalWrapper(
            input_dim=config.input_size,  
            annual_hidden_dim=16,
            daily_hidden_dim=8,
            output_dim=config.output_size,
            inner_loss_weight=1.0,
            enable_contrastive=False,
            dataset=test_dataset_chamnet))
    ]

    
    # Collect predictions for all models
    all_model_predictions = []
    ground_truth = None
    
    R2_list = []
    nrmse_list = []
    for model_key, model_name, model in model_configs:
        model = model.to(config.device)
        
        # Load model weights
        try:
            if simulated:
                pass
            else:
                if model_key == "chamnet":
                    path = f'../model_save/learnable_hierarchical/base_{args.dataset}.pth'
                else:
                    path = f'../model_save/{model_key}/{args.dataset}_base_obs.pth'
            
            model.load_state_dict(torch.load(path, weights_only=True))
            print(f"Loaded model: {model_name} from {path}")
        except FileNotFoundError:
            print(f"Warning: Could not find {path}, skipping {model_name}")
            all_model_predictions.append((model_name, None))
            continue
        
        # Run inference
        model.eval()
        predictions_list = []
        targets_list = []
        
        with torch.no_grad():
            if simulated:
                pass
            else:
                if model_key == "chamnet":
                    for batch_x_current, batch_historical_inputs, batch_y, batch_historical_targets, batch_file_idx in test_dataloader_chamnet:
                        predictions, _, _, _ = model(
                            batch_x_current, 
                            batch_historical_inputs, 
                            batch_file_idx,
                            batch_historical_targets
                        )
                        predictions_list.append(predictions.cpu().numpy().reshape(-1))
                        targets_list.append(batch_y.cpu().numpy().reshape(-1))
                else:
                    for batch_x, batch_y in test_dataloader:
                        _, prediction = model(batch_x)
                        predictions_list.append(prediction.cpu().numpy().reshape(-1))
                        targets_list.append(batch_y.cpu().numpy().reshape(-1))
                
                predictions = predictions_list[index]
                targets = targets_list[index]
                mask = ~np.isnan(targets)
                if np.sum(mask) == 0:
                    print(f"Warning: No valid targets for {model_name} at index {index}, skipping metrics calculation.")
                    all_model_predictions.append((model_name, predictions))
                    return
                R2 = r2_score(targets[mask], predictions[mask])
                nrmse = np.sqrt(mean_squared_error(targets[mask], predictions[mask])) / (np.max(targets[mask]) - np.min(targets[mask]))
                R2_list.append(R2)
                nrmse_list.append(nrmse)
        
        all_model_predictions.append((model_name, predictions))
        
        if ground_truth is None:
            ground_truth = targets
    
    if not simulated:
        print("R2 scores for models:", R2_list)
        print("NRMSE scores for models:", nrmse_list)
    # Create comparison plot
    plt.figure(figsize=(12, 6))
    
    # Plot ground truth
    if ground_truth is not None:
        if simulated:
            plt.plot(ground_truth[index], label='Ground Truth', linewidth=3, color='blue', linestyle='solid', marker='o', markersize=8)
        else:
            nan_counter = np.isnan(ground_truth).sum()
            print(f"Index {index} has {nan_counter} NaN values in ground truth.")

            if nan_counter <= 6:
                plt.plot(ground_truth, label='Ground Truth', linewidth=3, color='blue', linestyle='solid', marker='o', markersize=8)
            else:
                print(f"Skipping plot for index {index} due to insufficient valid data points ({nan_counter} NaNs).")
                return
    
    # Plot predictions from all models
    if simulated:
        colors = ['green', 'purple', 'red']
    else:
        colors = ['green', 'purple', 'red']
    all_colors = [
        'green',         # 1. - LSTM
        'orange',        # 2. - Ps-LSTM
        'purple',        # 3. - transformer
        'brown',         # 4. - iTransformer
        'pink',          # 5. - Pyraformer
        'gray',          # 6. - TSMixer
        'olive',         # 7. - TimeMixer
        'cyan',          # 8. - PatchTST
        'gold',          # 9. - DUET
        'red'            # 10. - CHAM-net
        ]
    for i, (model_name, predictions) in enumerate(all_model_predictions):
        if predictions is not None:
            if simulated:
                if model_name == "CHAM-net":
                    plt.plot(predictions[index], label=model_name, linewidth=3, color=colors[i], alpha=0.8)
                else:
                    plt.plot(predictions[index], label=model_name, linewidth=2, color=colors[i], alpha=0.8)
            else:
                if model_name == "CHAM-net":
                    plt.plot(predictions, label=model_name, linewidth=3, color=colors[i], alpha=0.8)
                else:
                    plt.plot(predictions, label=model_name, linewidth=2, color=colors[i], alpha=0.8)
    
    # Add title based on dataset type
    if simulated:
        plt.title(f'TEM dataset', fontsize=18, fontweight='bold')
    else:
        site, year = test_dataset.samples[index]
        plt.title(f'site: {site} ({year})', fontsize=14, fontweight='bold')
    
    plt.xlabel('Month of Year', fontsize=26, fontweight='bold')
    plt.ylabel('Methane Consumption', fontsize=26, fontweight='bold')
    plt.legend(loc='best', fontsize=22)
    plt.xticks(fontsize=24, ticks=range(12), labels=range(1, 13))
    plt.yticks(fontsize=24)
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    
    # Save figure
    if simulated:
        plt.savefig(f'figure/TEM_{index}.pdf', dpi=300)
        print(f"Saved: figure/TEM_{index}.pdf")
    else:
        plt.savefig(f'figure/{args.dataset}_{index}.pdf', dpi=300)
        print(f"Saved: figure/{args.dataset}_{index}.pdf")
    
    plt.close()


def draw_all_chamber_plots(model_keys: list):
    all_model_predictions = {}  # model_key -> predictions_list
    
    for model_key in model_keys:
        if model_key == "CHAM-net":
            path = f'../model_save/learnable_hierarchical/base_chamber.pth'
            test_dataset = ChamberHierarchicalDataset(config, mode='test')
            test_dataloader = DataLoader(test_dataset, batch_size=1, shuffle=False)
            train_dataset = ChamberHierarchicalDataset(config, mode='train')
            train_dataloader = DataLoader(train_dataset, batch_size=1, shuffle=False)
            model = LearnableHierarchicalWrapper(
                input_dim=config.input_size,  
                annual_hidden_dim=16,
                daily_hidden_dim=8,
                output_dim=config.output_size,
                inner_loss_weight=1.0,
                enable_contrastive=False,
                dataset=test_dataset).to(config.device)
            model.load_state_dict(torch.load(path, weights_only=True))
        elif model_key == "LSTM":
            path = f'../model_save/lstm/chamber_temporal_baseline_ynorm.pth'
            model = Base_LSTM(config).to(config.device)
            model.load_state_dict(torch.load(path, weights_only=True))
            test_dataset = ChamberAllDataset(config, mode='test')
            test_dataloader = DataLoader(test_dataset, batch_size=1, shuffle=False)
            train_dataset = ChamberAllDataset(config, mode='train')
            train_dataloader = DataLoader(train_dataset, batch_size=1, shuffle=False)
        elif model_key == "lstm_alphaearth_spatial":
            path = f'../model_save/lstm_alphaearth/{args.dataset}_base_obs_2.pth'
            model = LSTM_AlphaEarth_v2(config, use_spatial_attn=True).to(config.device)
            model.load_state_dict(torch.load(path, weights_only=True))
            test_dataset = ChamberAllDataset(config, mode='test')
            test_dataloader = DataLoader(test_dataset, batch_size=1, shuffle=False)
            train_dataset = ChamberAllDataset(config, mode='train')
            train_dataloader = DataLoader(train_dataset, batch_size=1, shuffle=False)
        elif model_key == "lstm_alphaearth":
            path = f'../model_save/alpha/chamber_temporal_residual.pth'
            model = LSTM_AlphaEarth_v2(config, use_spatial_attn=False).to(config.device)
            model.load_state_dict(torch.load(path, weights_only=True))
            test_dataset = ChamberAllDataset(config, mode='test')
            test_dataloader = DataLoader(test_dataset, batch_size=1, shuffle=False)
            train_dataset = ChamberAllDataset(config, mode='train')
            train_dataloader = DataLoader(train_dataset, batch_size=1, shuffle=False)
        test_dataset.mean_vals = train_dataset.mean_vals
        test_dataset.std_vals = train_dataset.std_vals
        test_dataset.y_mean = train_dataset.y_mean
        test_dataset.y_std = train_dataset.y_std

        model.eval()
        predictions_list = []
        
        with torch.no_grad():
            if model_key == "CHAM-net":
                for batch_x_current, batch_historical_inputs, batch_y, batch_historical_targets, batch_file_idx in train_dataloader:
                    predictions, _, _, _ = model(
                        batch_x_current, 
                        batch_historical_inputs, 
                        batch_file_idx,
                        batch_historical_targets
                    )
                    predictions_list.append(predictions.cpu().numpy().reshape(-1))
                for batch_x_current, batch_historical_inputs, batch_y, batch_historical_targets, batch_file_idx in test_dataloader:
                    predictions, _, _, _ = model(
                        batch_x_current, 
                        batch_historical_inputs, 
                        batch_file_idx,
                        batch_historical_targets
                    )
                    predictions_list.append(predictions.cpu().numpy().reshape(-1))
            elif model_key == 'LSTM':
                # for batch_x, pixel_emb, batch_y in train_dataloader:
                #     batch_x = batch_x.to(config.device)
                #     _, prediction = model(batch_x, pixel_emb)
                #     predictions_list.append(prediction.cpu().numpy().reshape(-1))
                for batch_x, pixel_emb, all_years_embs, flag, batch_y in test_dataloader:
                    batch_x = batch_x.to(config.device)
                    pixel_emb = pixel_emb.to(config.device)
                    _, prediction = model(batch_x)
                    prediction = denormalize_chamber_y(
                        prediction.cpu().numpy(), train_dataset
                    )
                    predictions_list.append(prediction.reshape(-1))
            else:
                for batch_x, pixel_emb, all_years_embs, flag, batch_y in test_dataloader:
                    batch_x = batch_x.to(config.device)
                    pixel_emb = pixel_emb.to(config.device)
                    all_years_embs = all_years_embs.to(config.device)
                    flag = flag.to(config.device)
                    _, prediction = model(batch_x, pixel_emb, all_years_embs, flag)
                    prediction = denormalize_chamber_y(
                        prediction.cpu().numpy(), train_dataset
                    )
                    predictions_list.append(prediction.reshape(-1))
        
        all_model_predictions[model_key] = predictions_list

    all_samples_info = []
    # for sample in train_dataset.samples:
    #     all_samples_info.append({'site': sample[0], 'year': sample[1], 'mode': 'train'})
    for sample in test_dataset.samples:
        all_samples_info.append({'site': sample[0], 'year': sample[1], 'mode': 'test'})


    targets_list = []
    with torch.no_grad():
        # for batch in train_dataloader:
        #     batch_y = batch[-2] if len(batch) > 2 else batch[1]
        #     targets_list.append(batch_y.cpu().numpy().reshape(-1))
        for batch_x, pixel_emb, all_years_embs, flag, batch_y in test_dataloader:
            batch_y = denormalize_chamber_y(batch_y.numpy(), train_dataset)
            targets_list.append(batch_y.reshape(-1))
    
    print(f"Total samples: {len(targets_list)}")
    colors = ['orange', 'purple', 'red', 'orange', 'brown']
    for index in range(len(targets_list)):
        targets = targets_list[index]
        info = all_samples_info[index]
        site = info['site']
        year = info['year']
        mode = info['mode']

        mask = ~np.isnan(targets)
        if np.sum(mask) == 0:
            continue
        
        # Create comparison plot
        plt.figure(figsize=(12, 6))
        
        # Plot ground truth
        nan_counter = np.isnan(targets).sum()
        # print(f"Index {index} has {nan_counter} NaN values in ground truth.")

        plt.plot(targets, label='Ground Truth', linewidth=3, color='blue', linestyle='solid', marker='o', markersize=8)
        
        title_parts = [f'{mode} site: {site} ({year})']
        for i, model_key in enumerate(model_keys):
            preds = all_model_predictions[model_key][index]
            nrmse = np.sqrt(mean_squared_error(targets[mask], preds[mask])) / np.mean(targets[mask])
            R2 = r2_score(targets[mask], preds[mask])
            plt.plot(preds, label=f'{model_key}', linewidth=3, color=colors[i % len(colors)], alpha=0.8)
            title_parts.append(f'{model_key}: {nrmse:.4f}, {R2:.4f}')
        
        plt.title('\n'.join(title_parts), fontsize=14, fontweight='bold')
        plt.xlabel('Month of Year', fontsize=26, fontweight='bold')
        plt.ylabel('Methane Consumption', fontsize=26, fontweight='bold')
        plt.legend(loc='best', fontsize=18)
        plt.xticks(fontsize=24, ticks=range(12), labels=range(1, 13))
        plt.yticks(fontsize=24)
        plt.grid(True, alpha=0.3)
        plt.tight_layout()
        
        # Save figure
        plt.savefig(f'figure/all/{args.dataset}_{index}_{site}_{year}.pdf', dpi=300)
        # print(f"Saved: figure/all/{args.dataset}_{index}_{site}_{year}.pdf")
        
        plt.close()

def draw_spatial_map(model_str):
    if model_str == 'lstm':
        model = Base_LSTM(config).to(config.device)
    elif model_str == 'lstm_alphaearth':
        model = LSTM_AlphaEarth_v2(config, use_spatial_attn=False).to(config.device)
    
    fold = 0
    all_predictions = {}
    site_trues = defaultdict(list)
    site_preds = defaultdict(list)

    for i in range(5):
        fold = fold + 1
        if model_str == 'lstm':
            path = f'../model_save/lstm/chamber_spatial_baseline_ynorm_fold{fold}.pth'
        elif model_str == 'lstm_alphaearth':
            path = f'../model_save/alpha/chamber_spatial_residual_fold{fold}.pth'
        model.load_state_dict(torch.load(path, weights_only=True))
        train_dataset = ChamberAllDataset(config, mode='train', task_type='spatial', fold=fold-1)
        test_dataset = ChamberAllDataset(config, mode='test', task_type='spatial', fold=fold-1)
        test_dataset.mean_vals = train_dataset.mean_vals
        test_dataset.std_vals = train_dataset.std_vals
        test_dataset.y_mean = train_dataset.y_mean
        test_dataset.y_std = train_dataset.y_std
        test_dataloader = DataLoader(test_dataset, batch_size=1, shuffle=False)

        model.eval()
        assert len(test_dataloader) == len(test_dataset.samples), "should be equal"

        with torch.no_grad():
            if model_str == 'lstm':
                for idx, (batch_x, pixel_emb, all_years_embs, flag, batch_y) in enumerate(test_dataloader):
                    batch_x = batch_x.to(config.device)
                    _, prediction = model(batch_x)
                    prediction = denormalize_chamber_y(
                        prediction.cpu().numpy(), train_dataset
                    ).reshape(-1)

                    site = test_dataset.samples[idx][0]
                    year = test_dataset.samples[idx][1]
                    batch_y = denormalize_chamber_y(
                        batch_y.numpy(), train_dataset
                    ).reshape(-1)
                    mask = ~np.isnan(batch_y)

                    site_trues[site].extend(batch_y[mask])
                    site_preds[site].extend(prediction[mask])
                    all_predictions[(site, year)] = (prediction, batch_y[mask])
            elif model_str == 'lstm_alphaearth':
                for idx, (batch_x, pixel_emb, all_years_embs, flag, batch_y) in enumerate(test_dataloader):
                    batch_x = batch_x.to(config.device)
                    pixel_emb = pixel_emb.to(config.device)
                    all_years_embs = all_years_embs.to(config.device)
                    flag = flag.to(config.device)
                    _, prediction = model(batch_x, pixel_emb, all_years_embs, flag)
                    prediction = denormalize_chamber_y(
                        prediction.cpu().numpy(), train_dataset
                    ).reshape(-1)

                    site = test_dataset.samples[idx][0]
                    year = test_dataset.samples[idx][1]
                    all_predictions[(site, year)] = prediction

                    batch_y = denormalize_chamber_y(
                        batch_y.numpy(), train_dataset
                    ).reshape(-1)
                    mask = ~np.isnan(batch_y)
                    site_trues[site].extend(batch_y[mask])
                    site_preds[site].extend(prediction[mask])
                    all_predictions[(site, year)] = (prediction, batch_y[mask])
    
    agg_data = []
    all_predictions = {}
    counter = 0

    for site in site_trues.keys():
        y_true = np.array(site_trues[site])
        y_pred = np.array(site_preds[site])
        
        all_predictions[site] = {'y_true': y_true, 'y_pred': y_pred}

        if len(y_true) < 2:
            counter += 1
            print(f"Info: Site {site} has {len(y_true)} valid points, skipping RMSE and R2 calculation.")
            continue
            
        rmse = np.sqrt(mean_squared_error(y_true, y_pred))
        r2 = r2_score(y_true, y_pred)

        agg_data.append({
            'site': site,
            'RMSE': rmse,
            'R2': r2,
            'valid_points': len(y_true)
        })
        if r2 < -100:
            print(f"Info: Site {site} has R2 = {r2}")
            worst_site = site
            worst_r2 = r2

            print(f"🚨 锁定最差站点: {worst_site}")
            print(f"📊 该点 R2: {worst_r2:.2f}")


            fig, ax = plt.subplots(figsize=(12, 6))

            ax.plot(y_true, label='True Values (Observation)', 
                    marker='o', linestyle='-', color='tab:blue', alpha=0.8, linewidth=2)

            ax.plot(y_pred, label='Predicted Values (Model)', 
                    marker='x', linestyle='--', color='tab:red', alpha=0.8, linewidth=2)

            ax.set_title(f'Time Series for the Worst Site: {worst_site}\n$R^2$ = {worst_r2:.2f}', fontsize=14, pad=15)
            ax.set_xlabel('Sample Index (Time/Months)', fontsize=12)
            ax.set_ylabel('Methane Emission', fontsize=12)
            ax.legend(fontsize=12, loc='upper left')
            ax.grid(True, linestyle=':', alpha=0.7)

            plt.tight_layout()
            plt.savefig(f'figure/worst_site_{worst_site}_{model_str}.pdf', dpi=300)

    df_res = pd.DataFrame(agg_data)
    df_res[['lat', 'lon']] = df_res['site'].str.split('_', expand=True).astype(float)
    print("min R2:", df_res['R2'].min())
    print("max R2:", df_res['R2'].max())

    print("min RMSE:", df_res['RMSE'].min())
    print("max RMSE:", df_res['RMSE'].max())
    print(f"Total sites: {len(df_res)}, Sites with insufficient data: {counter}")

    df_res['size_bins'] = pd.qcut(df_res['RMSE'], q=4, labels=[10, 20, 30, 40])
    
    fig = plt.figure(figsize=(14, 8))
    ax = fig.add_subplot(1, 1, 1, projection=ccrs.PlateCarree())
    
    ax.add_feature(cfeature.COASTLINE, linewidth=0.8, edgecolor='dimgray')
    ax.add_feature(cfeature.BORDERS, linewidth=0.5, linestyle=':', edgecolor='gray')
    ax.add_feature(cfeature.LAND, facecolor='whitesmoke')
    ax.add_feature(cfeature.OCEAN, facecolor='aliceblue')

    norm = TwoSlopeNorm(vmin=-1000, vcenter=0, vmax=1)

    neg_color = '#8B0000'

    from matplotlib.cm import get_cmap
    import matplotlib.colors as mcolors
    pos_colors = get_cmap('Blues')(np.linspace(0.3, 1.0, 256))
    neg_colors = np.array([mcolors.to_rgba(neg_color)] * 1) 

    all_colors = np.vstack([neg_colors, pos_colors])
    custom_cmap = mcolors.ListedColormap(all_colors)
    boundaries = np.concatenate([[-1000, 0], np.linspace(0, 1, 257)[1:]])
    norm = mcolors.BoundaryNorm(boundaries, custom_cmap.N)

    scatter = ax.scatter(
        df_res['lon'], df_res['lat'],
        c=df_res['R2'], cmap=custom_cmap,
        s=df_res['size_bins'],
        norm=norm,
        alpha=0.85,
        edgecolors='black',
        linewidth=0.6,
        transform=ccrs.PlateCarree(),
        zorder=5
    )

    cbar = plt.colorbar(scatter, ax=ax, orientation='horizontal', extend='min', pad=0.05, shrink=0.6)
    cbar.set_label(r'Mean $R^2$ per site', fontsize=12)
    cbar.set_ticks([-1000, 0, 0.25, 0.5, 0.75, 1.0])
    cbar.set_ticklabels(['<0', '0', '0.25', '0.5', '0.75', '1'])

    handles, labels = scatter.legend_elements(prop="sizes", alpha=0.6)
    legend_labels = ["Low Error", "Medium Low", "Medium High", "High Error"]
    ax.legend(handles, legend_labels, title="Mean NRMSE", loc='lower left', bbox_to_anchor=(0.02, 0.05))

    plt.title(f'Spatial Extrapolation', fontsize=15, pad=15)
    plt.tight_layout()
    # plt.show()
    plt.savefig(f'figure/spatial_map_{model_str}.pdf', dpi=300)
    
    return df_res, all_predictions


def draw_r2_scatter_analysis(model_str: str, r2_floor: float = -10.0, r2_ceiling: float = 0.9):
    driver_names = ['clelev', 'Clay', 'Sand', 'Silt', 'cltveg', 'Ph', 'Bd', 
                    'vegetation_type_11', 'climatetype', 'SOC', 'ch4_concentration', 
                    'ko2_concentration', 'precipitation', 'solar radiation', 
                    'temperature', 'vapor_pressure', 'soil_moisture']
    if model_str == 'lstm':
        model_builder = lambda: Base_LSTM(config)
        path_template = '../model_save/lstm/chamber_spatial_baseline_ynorm_fold{fold}.pth'
    elif model_str == 'lstm_alphaearth':
        model_builder = lambda: LSTM_AlphaEarth_v2(config, use_spatial_attn=False)
        path_template = '../model_save/alpha/chamber_spatial_residual_fold{fold}.pth'
    else:
        raise ValueError("model_str must be 'lstm' or 'lstm_alphaearth'")

    site_trues = defaultdict(list)
    site_preds = defaultdict(list)
    site_features = defaultdict(list)

    for fold in range(1, 6):
        model = model_builder().to(config.device)
        path = path_template.format(fold=fold)
        model.load_state_dict(torch.load(path, weights_only=True))

        train_dataset = ChamberAllDataset(config, mode='train', task_type='spatial', fold=fold - 1)
        test_dataset = ChamberAllDataset(config, mode='test', task_type='spatial', fold=fold - 1)
        test_dataset.mean_vals = train_dataset.mean_vals
        test_dataset.std_vals = train_dataset.std_vals
        test_dataset.y_mean = train_dataset.y_mean
        test_dataset.y_std = train_dataset.y_std
        test_dataloader = DataLoader(test_dataset, batch_size=1, shuffle=False)

        f_mean = test_dataset.mean_vals.cpu().numpy() if torch.is_tensor(test_dataset.mean_vals) else test_dataset.mean_vals
        f_std = test_dataset.std_vals.cpu().numpy() if torch.is_tensor(test_dataset.std_vals) else test_dataset.std_vals
        f_mean = f_mean[3:]
        f_std = f_std[3:]

        model.eval()
        with torch.no_grad():
            for idx, (batch_x, pixel_emb, all_years_embs, flag, batch_y) in enumerate(test_dataloader):
                if model_str == 'lstm':
                    batch_x = batch_x.to(config.device)
                    _, prediction = model(batch_x)
                else:
                    batch_x = batch_x.to(config.device)
                    pixel_emb = pixel_emb.to(config.device)
                    all_years_embs = all_years_embs.to(config.device)
                    flag = flag.to(config.device)
                    _, prediction = model(batch_x, pixel_emb, all_years_embs, flag)

                prediction = denormalize_chamber_y(
                    prediction.cpu().numpy(), train_dataset
                ).reshape(-1)
                batch_y = denormalize_chamber_y(
                    batch_y.numpy(), train_dataset
                ).reshape(-1)

                batch_x_np = batch_x.cpu().numpy().reshape(-1, len(driver_names))
                batch_x_unnorm = batch_x_np * f_std + f_mean

                mask = ~np.isnan(batch_y)
                if not mask.any():
                    continue

                site = test_dataset.samples[idx][0]
                site_trues[site].extend(batch_y[mask])
                site_preds[site].extend(prediction[mask])
                site_features[site].extend(batch_x_unnorm[mask])

    rows = []
    less_than_two_sites = {}
    for site in site_trues.keys():
        y_true = np.asarray(site_trues[site], dtype=float)
        y_pred = np.asarray(site_preds[site], dtype=float)
        if y_true.size < 2:
            less_than_two_sites[site] = y_true.size
        if y_true.size == 0:
            continue
        r2 = np.nan if y_true.size < 2 else r2_score(y_true, y_pred)

        feat_matrix = np.asarray(site_features[site]) # shape: (valid_months, 17)
        mean_feats = np.mean(feat_matrix, axis=0)     # shape: (17,)

        row_dict = {
            'site': site,
            'R2': r2,
            'n_samples': int(y_true.size),
            'mean_gt': float(np.mean(y_true))
        }

        for i, feat_name in enumerate(driver_names):
            row_dict[feat_name] = mean_feats[i]
        rows.append(row_dict)

    print(f"{len(site_trues)} Sites with less than 2 valid samples (cannot compute R2): {len(less_than_two_sites)}")
    df = pd.DataFrame(rows).dropna(subset=['R2'])
    if df.empty:
        print('No valid sites for scatter analysis.')
        return df

    df['R2_clipped'] = df['R2'].clip(lower=r2_floor, upper=r2_ceiling)
    print(f"R2 raw min: {df['R2'].min():.2f}, max: {df['R2'].max():.2f}")
    print(f"R2 clipped min: {df['R2_clipped'].min():.2f}, max: {df['R2_clipped'].max():.2f}")

    conditions = [
        (df['R2'] > 0),
        (df['R2'] <= 0) & (df['R2'] > -10),
        (df['R2'] <= -10)
    ]
    choices = ['R2 > 0 (Good)', '-10 < R2 <= 0 (Poor)', 'R2 <= -10 (Terrible)']
    df['R2_Group'] = np.select(conditions, choices, default='Unknown')

    # draw_scatter_and_box(df, model_str)
    draw_feature_pattern_analysis(df, model_str, driver_names)

    return df


def draw_scatter_and_box(df: pd.DataFrame, model_str: str):
    fig, ax = plt.subplots(figsize=(10, 6))
    # ax.scatter(df['R2_clipped'], df['n_samples'], s=40, alpha=0.75, edgecolors='black', linewidth=0.3)
    # ax.set_xlabel('R2 (clipped)', fontsize=14, fontweight='bold')
    ax.scatter(df['R2'], df['n_samples'], s=40, alpha=0.75, edgecolors='black', linewidth=0.3)
    ax.set_xlabel('R2', fontsize=14, fontweight='bold')
    ax.set_xscale('symlog', linthresh=0.1)
    ax.set_ylabel('Valid months per site', fontsize=14, fontweight='bold')
    # ax.set_xlim(r2_floor, r2_ceiling)
    ax.axvline(0, color='gray', linestyle='--', linewidth=1, alpha=0.6)
    ax.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(f'figure/r2_vs_samples_{model_str}.pdf', dpi=300)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(10, 6))
    # ax.scatter(df['R2_clipped'], df['mean_gt'], s=40, alpha=0.75, edgecolors='black', linewidth=0.3)
    # ax.set_xlabel('R2 (clipped)', fontsize=14, fontweight='bold')
    ax.scatter(df['R2'], df['mean_gt'], s=40, alpha=0.75, edgecolors='black', linewidth=0.3)
    ax.set_xlabel('R2', fontsize=14, fontweight='bold')
    ax.set_xscale('symlog', linthresh=0.1)
    ax.set_ylabel('Mean ground truth per site', fontsize=14, fontweight='bold')
    # ax.set_xlim(r2_floor, r2_ceiling)
    ax.axvline(0, color='gray', linestyle='--', linewidth=1, alpha=0.6)
    ax.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(f'figure/r2_vs_mean_gt_{model_str}.pdf', dpi=300)
    plt.close(fig)

    conditions = [
        (df['R2'] > 0),
        (df['R2'] <= 0) & (df['R2'] > -10),
        (df['R2'] <= -10)
    ]

    choices = ['R2 > 0 (Good)', '-10 < R2 <= 0 (Poor)', 'R2 <= -10 (Terrible)']
    df['R2_Group'] = np.select(conditions, choices, default='Unknown')

    import seaborn as sns
    plt.figure(figsize=(10, 6))
    sns.boxplot(x='R2_Group', y='n_samples', data=df, order=choices)
    plt.title('Distribution of Valid Months across R2 Groups')
    plt.savefig(f'figure/r2_box_valid_months_{model_str}.pdf', dpi=300)

    plt.figure(figsize=(10, 6))
    sns.boxplot(x='R2_Group', y='mean_gt', data=df, order=choices)
    plt.title('Distribution of Mean Ground Truth across R2 Groups')
    plt.savefig(f'figure/r2_box_mean_gt_{model_str}.pdf', dpi=300)

def draw_feature_pattern_analysis(df: pd.DataFrame, model_str: str, driver_names: list):
    import cartopy.crs as ccrs
    import cartopy.feature as cfeature
    import seaborn as sns
    import os
    
    os.makedirs('figure/features_analysis', exist_ok=True)
    
    print("\n--- Starting Feature Pattern Visualization ---")
    
    # ---------------------------------------------------------
    # 任务 A：绘制 R2 <= -10 的极差站点世界地图
    # ---------------------------------------------------------
    terrible_df = df[df['R2'] <= -10].copy()
    if not terrible_df.empty:
        try:
            terrible_df[['lat', 'lon']] = terrible_df['site'].str.split('_', expand=True).astype(float)
            
            fig = plt.figure(figsize=(12, 6))
            ax = fig.add_subplot(1, 1, 1, projection=ccrs.PlateCarree())
            
            ax.add_feature(cfeature.COASTLINE, linewidth=0.8, edgecolor='dimgray')
            ax.add_feature(cfeature.BORDERS, linewidth=0.5, linestyle=':', edgecolor='gray')
            ax.add_feature(cfeature.LAND, facecolor='whitesmoke')
            ax.add_feature(cfeature.OCEAN, facecolor='aliceblue')
            
            ax.scatter(terrible_df['lon'], terrible_df['lat'],
                       color='red', marker='o', s=25, alpha=0.8,
                       label=f'Sites ($R^2 <= -10$) (Count: {len(terrible_df)})',
                       edgecolors='black', linewidth=0.5,
                       transform=ccrs.PlateCarree(), zorder=5)
            
            plt.title(f'Geographic Distribution of R2<-10 Sites', fontsize=16, pad=15, fontweight='bold')
            plt.legend(loc='lower left', fontsize=12)
            plt.tight_layout()
            plt.savefig(f'figure/features_analysis/map_-10_R2_sites_{model_str}.pdf', dpi=300)
            plt.close(fig)
            print(f"Generated Map: Terrible sites geographical distribution.")
        except Exception as e:
            print(f"Could not parse lat/lon from site name to draw map. Check your site naming format. Error: {e}")
    else:
        print("No terrible sites found (R2 <= -10) to plot on map.")

    # ---------------------------------------------------------
    # 任务 B：为 17 个 Feature 批量绘制 Box 分布图
    # ---------------------------------------------------------
    choices = ['R2 > 0 (Good)', '-10 < R2 <= 0 (Poor)', 'R2 <= -10 (Terrible)']
    
    print(f"Generating {len(driver_names)} feature boxplots...")
    for feature in driver_names:
        fig, ax = plt.subplots(figsize=(10, 6))
        
        sns.boxplot(x='R2_Group', y=feature, data=df, order=choices, ax=ax, hue='R2_Group', legend=False,palette='Set2')
        
        ax.set_title(f'Distribution of [{feature}] across $R^2$ Groups', fontsize=16, fontweight='bold')
        ax.set_ylabel(f'Mean {feature} (Original Scale)', fontsize=14, fontweight='bold')
        ax.set_xlabel('Model Performance ($R^2$ Group)', fontsize=14, fontweight='bold')
        ax.grid(True, alpha=0.3, axis='y')
        
        plt.tight_layout()
        
        safe_fname = feature.replace(" ", "_").replace("/", "_")
        plt.savefig(f'figure/features_analysis/boxplot_{safe_fname}_{model_str}.pdf', dpi=300)
        plt.close(fig)


        fig, ax = plt.subplots(figsize=(10, 6))
        # ax.scatter(df['R2_clipped'], df['mean_gt'], s=40, alpha=0.75, edgecolors='black', linewidth=0.3)
        # ax.set_xlabel('R2 (clipped)', fontsize=14, fontweight='bold')
        ax.scatter(df['R2'], df[feature], s=30, alpha=0.75, edgecolors='black', linewidth=0.3)
        ax.set_xlabel('R2', fontsize=14, fontweight='bold')
        ax.set_xscale('symlog', linthresh=0.1)
        ax.set_ylabel(f'Mean {feature} per site', fontsize=14, fontweight='bold')
        # ax.set_xlim(r2_floor, r2_ceiling)
        ax.axvline(0, color='gray', linestyle='--', linewidth=1, alpha=0.6)
        ax.grid(True, alpha=0.3)
        plt.tight_layout()
        plt.savefig(f'figure/features_analysis/scatter_{safe_fname}_{model_str}.pdf', dpi=300)
        plt.close(fig)
        
    print("Finished generating all feature boxplots. Check 'figure/features_analysis/' directory.")

def main():
    if args.dataset == "chamber":
        # draw_all_chamber_plots(["LSTM", 'lstm_alphaearth'])
        # draw_summary_and_map()
        # plot_individual_sites_timeseries()
        # draw_spatial_map('lstm_alphaearth')
        draw_r2_scatter_analysis('lstm_alphaearth')
main()
