import torch
import torch.nn as nn
import numpy as np
import matplotlib.pyplot as plt
from torch.utils.data import DataLoader
from alpha_earth import LSTM_AlphaEarth_v2
from model import LSTM, Transformer, iTransformer, Pyraformer, TSMixer, TimeMixer, PatchTST, P_sLSTM, DUET
from dataset import ChamberInterpolationDataset, FluxnetBaselineDataset, FluxnetHierarchicalDataset, ChamberBaselineDataset, ChamberHierarchicalDataset, ChamberAllDataset
from learnable_hierarchical import LearnableHierarchicalWrapper
import geopandas as gpd

import argparse
import math 
from sklearn.metrics import mean_squared_error, r2_score
from sklearn.exceptions import UndefinedMetricWarning
import warnings
warnings.filterwarnings("ignore", category=UndefinedMetricWarning)

parser = argparse.ArgumentParser(description="draw prediction for models")
parser.add_argument("--simulated", action="store_true", help="training simulated data or observed data")
parser.add_argument("--model", type=str, help="Model selection")
# parser.add_argument("--index", type=int, help="print which site")
parser.add_argument("--dataset", type=str, default="fluxnet", help="Dataset selection: fluxnet, chamber")
args = parser.parse_args()

from config import Config
config = Config(interpolation=False)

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
            path = f'../model_save/lstm/{args.dataset}_base_obs.pth'
            model = LSTM(config).to(config.device)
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
            path = f'../model_save/lstm_alphaearth/{args.dataset}_base_obs_1.pth'
            model = LSTM_AlphaEarth_v2(config).to(config.device)
            model.load_state_dict(torch.load(path, weights_only=True))
            test_dataset = ChamberAllDataset(config, mode='test')
            test_dataloader = DataLoader(test_dataset, batch_size=1, shuffle=False)
            train_dataset = ChamberAllDataset(config, mode='train')
            train_dataloader = DataLoader(train_dataset, batch_size=1, shuffle=False)
        test_dataset.mean_vals = train_dataset.mean_vals
        test_dataset.std_vals = train_dataset.std_vals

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
                    _, prediction = model(batch_x, pixel_emb)
                    predictions_list.append(prediction.cpu().numpy().reshape(-1))
            else:
                for batch_x, pixel_emb, all_years_embs, flag, batch_y in test_dataloader:
                    batch_x = batch_x.to(config.device)
                    pixel_emb = pixel_emb.to(config.device)
                    all_years_embs = all_years_embs.to(config.device)
                    flag = flag.to(config.device)
                    _, prediction = model(batch_x, pixel_emb, all_years_embs, flag)
                    predictions_list.append(prediction.cpu().numpy().reshape(-1))
        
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
            batch_y = batch_y.to(config.device)
            targets_list.append(batch_y.cpu().numpy().reshape(-1))
    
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



def draw_summary_and_map():
    path = f'../model_save/lstm/inter_chamber.pth'
    model = LSTM(config).to(config.device)
    # model.load_state_dict(torch.load(path, weights_only=True))
    
    test_dataset = ChamberInterpolationDataset(config, mode='test')
    test_dataloader = DataLoader(test_dataset, batch_size=1, shuffle=False)
    
    train_dataset = ChamberInterpolationDataset(config, mode='train')
    train_dataloader = DataLoader(train_dataset, batch_size=1, shuffle=False)
    
    test_dataset.mean_vals = train_dataset.mean_vals
    test_dataset.std_vals = train_dataset.std_vals

    pred_vs_true_data = {'true': [], 'pred': [], 'type': []}
    

    def collect_metrics(dataloader, dataset, mode):
        model.eval()
        with torch.no_grad():
            for i, (batch_x, batch_y) in enumerate(dataloader):
                batch_x = batch_x.to(config.device)
                batch_y = batch_y.to(config.device)

                _, prediction = model(batch_x)
                pred = prediction.cpu().numpy().reshape(-1)
                target = batch_y.cpu().numpy().reshape(-1)

                mask = ~np.isnan(target)
                if np.sum(mask) == 0:
                    continue

                valid_target = target[mask]
                valid_pred = pred[mask]
                
                pred_vs_true_data['true'].extend(valid_target.tolist())
                pred_vs_true_data['pred'].extend(valid_pred.tolist())
                pred_vs_true_data['type'].extend([mode] * len(valid_target))


    collect_metrics(train_dataloader, train_dataset, 'train')
    collect_metrics(test_dataloader, test_dataset, 'test')

    plt.figure(figsize=(10, 8))
    
    all_true = np.array(pred_vs_true_data['true'])
    all_pred = np.array(pred_vs_true_data['pred'])
    all_types = np.array(pred_vs_true_data['type'])
    
    train_mask = (all_types == 'train')
    test_mask = (all_types == 'test')
    
    plt.scatter(all_true[train_mask], all_pred[train_mask], 
                alpha=0.3, c='blue', s=15, label='Train')
    plt.scatter(all_true[test_mask], all_pred[test_mask], 
                alpha=0.5, c='red', s=20, marker='^', label='Test')
    
    min_val = min(np.min(all_true), np.min(all_pred))
    max_val = max(np.max(all_true), np.max(all_pred))
    
    plt.plot([min_val, max_val], [min_val, max_val], 'k--', lw=2, label='1:1 Line (Perfect Prediction)')
    
    plt.title('Predicted vs. True Values', fontsize=16)
    plt.xlabel('True Values (Label Y)', fontsize=14)
    plt.ylabel('Predicted Values (Predicted Y)', fontsize=14)
    
    plt.xlim(min_val, max_val)
    plt.ylim(min_val, max_val)
    
    plt.legend()
    plt.grid(True, alpha=0.3)
    
    plt.savefig(f'figure/{args.dataset}_consumption_pred_vs_true.pdf', dpi=300)
    plt.close()

def plot_individual_sites_timeseries():
    path = f'../model_save/lstm/inter_chamber.pth'
    model = LSTM(config).to(config.device)
    model.load_state_dict(torch.load(path, weights_only=True))
    model.eval()
    
    test_dataset = ChamberInterpolationDataset(config, mode='test')
    test_dataloader = DataLoader(test_dataset, batch_size=1, shuffle=True) 
    train_dataset = ChamberInterpolationDataset(config, mode='train')
    
    test_dataset.mean_vals = train_dataset.mean_vals
    test_dataset.std_vals = train_dataset.std_vals
    
    fig, axes = plt.subplots(len(test_dataloader), 1, figsize=(16, 6*len(test_dataloader)))
    
    plotted_count = 0
    
    with torch.no_grad():
        for i, (batch_x, batch_y) in enumerate(test_dataloader):
                
            batch_x = batch_x.to(config.device)
            batch_y = batch_y.to(config.device)
            
            
            _, prediction = model(batch_x)
            pred = prediction.cpu().numpy().reshape(-1) 
            target = batch_y.cpu().numpy().reshape(-1) 

            pred = pred * test_dataset.y_std + test_dataset.y_mean
            target = target * test_dataset.y_std + test_dataset.y_mean

            mask = ~np.isnan(target)
            if np.sum(mask) == 0:
                continue
                
            valid_target = target[mask]
            valid_pred = pred[mask]
            
            R2 = r2_score(valid_target, valid_pred)
            rmse = np.sqrt(mean_squared_error(valid_target, valid_pred))
            val_range = np.max(valid_target) - np.min(valid_target)
            nrmse = rmse / val_range if val_range != 0 else 0

            ax = axes[plotted_count]
            
            ax.plot(target, label='Ground Truth', linewidth=3, color='blue', linestyle='solid', marker='o', markersize=8)
            ax.plot(pred, label='lstm', linewidth=3, color='green', alpha=0.8)

            ax.set_title(f'nrmse: {nrmse:.4f}, R2: {R2:.4f}', fontsize=22, fontweight='bold')

            ax.set_xlabel('Month of Year', fontsize=26, fontweight='bold')
            ax.set_ylabel('Methane Consumption', fontsize=26, fontweight='bold')

            ax.legend(loc='best', fontsize=18)
            
            ax.set_xticks(range(12))
            ax.set_xticklabels(range(1, 13), fontsize=24)
            ax.tick_params(axis='y', labelsize=24)

            ax.grid(True, alpha=0.3)
            
            plotted_count += 1
            
    plt.tight_layout()
    plt.savefig(f'figure/{args.dataset}_10_sites_scrollable.pdf', dpi=300)
    plt.close()

def main():
    if args.dataset == "chamber":
        draw_all_chamber_plots(["LSTM", 'lstm_alphaearth', 'lstm_alphaearth_spatial'])
        # draw_summary_and_map()
        # plot_individual_sites_timeseries()

main()