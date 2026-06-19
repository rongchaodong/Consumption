import argparse
import torch
import numpy as np
import matplotlib.pyplot as plt
from torch.utils.data import DataLoader
from tqdm import tqdm
import seaborn as sns
from dataset import ChamberAllDataset
from alpha_earth import LSTM_AlphaEarth_v2, Base_LSTM
from config import Config
import os

config = Config()

parser = argparse.ArgumentParser(description="plot partial dependence plots from models trained on chamber dataset")
parser.add_argument('--model', type=str, default='lstm_alphaearth', choices=['lstm', 'lstm_alphaearth'], help='Model type to use for PDP')

args = parser.parse_args()

if args.model == 'lstm':
    model = Base_LSTM(config).to(config.device)
    model.load_state_dict(torch.load('../model_save/lstm/chamber_all_baseline.pth', weights_only=True))
else:
    model = LSTM_AlphaEarth_v2(config, use_spatial_attn=False).to(config.device)
    model.load_state_dict(torch.load('../model_save/alpha/chamber_all_norm_allneg.pth', weights_only=True))
model.eval()

train_dataset = ChamberAllDataset(config, mode='train', task_type='all')
test_dataset = train_dataset
test_dataset.mean_vals = train_dataset.mean_vals
test_dataset.std_vals = train_dataset.std_vals
test_dataloader = DataLoader(test_dataset, batch_size=64, shuffle=False)

def generate_pdp_for_feature(model, test_dataset:ChamberAllDataset, test_dataloader, feature_idx, feature_name, config: Config, num_grid_points=50):
    """
    feature_idx: (0 ~ 18)
    feature_name: str
    """
    model.eval()
    device = config.device
    
    raw_dim_idx = feature_idx + 3
    raw_feature_data = test_dataset.x_data[:, :, raw_dim_idx].numpy()
    
    min_val, max_val = np.percentile(raw_feature_data[~np.isnan(raw_feature_data)], [0, 100])
    grid_values = np.linspace(min_val, max_val, num_grid_points)
    
    f_mean = test_dataset.mean_vals[raw_dim_idx]
    f_std = test_dataset.std_vals[raw_dim_idx]
    
    mean_predictions = []
    
    for val in tqdm(grid_values, desc=f"Calculating PDP for {feature_name}"):
        norm_val = (val - f_mean) / f_std
        
        batch_preds = []
        with torch.no_grad():
            for x_features, pixel_embs, all_years_embs, flag, y_raw in test_dataloader:
                
                x_features_perturbed = x_features.clone()
                
                x_features_perturbed[:, :, feature_idx] = norm_val
                
                x_features_perturbed = x_features_perturbed.to(device)

                if args.model == 'lstm':
                    _, pred = model(x_features_perturbed)
                    pred = (pred.cpu().numpy() * test_dataset.y_std) + test_dataset.y_mean
                    batch_preds.append(pred.flatten())
                elif args.model == 'lstm_alphaearth':
                    pixel_embs = pixel_embs.to(device)
                    all_years_embs = all_years_embs.to(device)
                    flag = flag.to(device)
                    
                    _, pred = model(x_features_perturbed, pixel_embs, all_years_embs, flag)
                    
                    pred = (pred.cpu().numpy() * train_dataset.y_std) + train_dataset.y_mean
                    batch_preds.append(pred.flatten())
                
        mean_prediction_at_val = np.nanmean(np.concatenate(batch_preds))
        mean_predictions.append(mean_prediction_at_val)
        
    return grid_values, mean_predictions, raw_feature_data.flatten()

def plot_pdp(grid_values, mean_predictions, raw_data, feature_name):
    fig, ax = plt.subplots(figsize=(6, 5))
    
    # features
    ax.plot(grid_values, mean_predictions, color='blue', linewidth=2, label=f'{feature_name}')
    
    sampled_rug = np.random.choice(raw_data[~np.isnan(raw_data)], size=min(1000, len(raw_data)), replace=False)
    ax.plot(sampled_rug, [np.min(mean_predictions)] * len(sampled_rug), '|', color='black', alpha=0.3, markersize=15)
    
    ax.set_title(f'{feature_name}', fontsize=14)
    ax.set_xlabel(feature_name, fontsize=12)
    ax.set_ylabel('Predicted CH4 (Y_mean)', fontsize=12)
    ax.grid(True, linestyle='--', alpha=0.7)
    
    plt.tight_layout()
    path = 'pdp_plots/'
    os.makedirs(path, exist_ok=True)
    plt.savefig(f'{path}{args.model}_pdp_{feature_name}.png', dpi=300)
    # plt.show()



driver_names = ['clelev', 'Clay', 'Sand', 'Silt','cltveg', 'Ph', 'Bd', 'vegetation_type_11', 'climatetype', 'SOC', 'ch4_concentration', 'ko2_concentration', 'precipitation', 'solar radiation', 'temperature', 'vapor_pressure', 'soil_moisture']

for idx, name in enumerate(driver_names):
    grid_x, pred_y, raw_data = generate_pdp_for_feature(
        model=model, 
        test_dataset=test_dataset, 
        test_dataloader=test_dataloader, 
        feature_idx=idx,
        feature_name=name,
        config=config
    )
    plot_pdp(grid_x, pred_y, raw_data, name)