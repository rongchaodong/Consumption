import torch
import torch.nn as nn
import numpy as np
import matplotlib.pyplot as plt
from torch.utils.data import DataLoader, Dataset
from lstm import LSTM
import argparse
import math 

parser = argparse.ArgumentParser(description="draw prediction for models")
parser.add_argument("--simulated", action="store_true", help="training simulated data or observed data")
parser.add_argument("--model", type=str, help="Model selection")
parser.add_argument("--dataset", type=str, default="TEM", help="Dataset selection: TEM, MeMo")
parser.add_argument("--data_type", type=str, default="seq", help="Model selection: random, or seq")
parser.add_argument("--context", type=int, default=4, help="Length of context year as prior knowledge used in hierarchical model")
parser.add_argument("--index", type=int, help="print which site")
args = parser.parse_args()

from config import Config
config = Config()

class Dataset(Dataset):
    def __init__(self, x, y):
        self.x = x
        self.y = y

    def __len__(self):
        return len(self.y)

    def __getitem__(self, idx):
        return self.x[idx], self.y[idx]

class TemporalDataset(Dataset):
    def __init__(self, years, data_source: str, train: bool = True):
        self.years = years
        self.year_to_idx = {year: i for i, year in enumerate(range(1979, 1979 + config.max_num_years))}
        if args.data_type == "seq":
            if data_source == "full":
                self.input_files = [f"../../data_processed/TEM/full/temporal/input_{year}.npy" for year in years]
                self.output_files = [f"../../data_processed/TEM/full/temporal/output_{year}.npy" for year in years]
            elif data_source == "seq":
                self.input_files = [f"../../data_processed/TEM/seq/input_{year}.npy" for year in years]
                self.output_files = [f"../../data_processed/TEM/seq/output_{year}.npy" for year in years]
            elif data_source == "sparse":
                self.input_files = [f"../../data_processed/TEM/sparse/temporal/input_{year}.npy" for year in years]
                self.output_files = [f"../../data_processed/TEM/sparse/temporal/output_{year}.npy" for year in years]
            elif data_source == "1percent":
                self.input_files = [f"../../data_processed/TEM/1percent/temporal/input_{year}.npy" for year in years]
                self.output_files = [f"../../data_processed/TEM/1percent/temporal/output_{year}.npy" for year in years]
        elif args.data_type == "random":
            self.input_files = [f"../../data_processed/TEM/temporal/input_{year}.npy" for year in years]
            self.output_files = [f"../../data_processed/TEM/temporal/output_{year}.npy" for year in years]
        self.data_lengths = [np.load(f, mmap_mode='r').shape[0] for f in self.input_files] 
        self.cumsum_lengths = np.cumsum([0] + self.data_lengths)  
        self.mean_vals = None
        self.std_vals = None

        if train:
            x_train = []
            for i in range(len(self.input_files)):
                data = np.load(self.input_files[i], mmap_mode='r')
                x_train.append(data)
            x_train = np.concatenate(x_train, axis=0)
            
            self.mean_vals = np.mean(x_train, axis=(0, 1))
            self.std_vals = np.std(x_train, axis=(0, 1))
            print("mean vals:", self.mean_vals)
            print("std vals:", self.std_vals)

    def __len__(self):
        return self.cumsum_lengths[-1]  

    def __getitem__(self, idx):
        year_idx = np.searchsorted(self.cumsum_lengths, idx, side="right") - 1
        file_idx = idx - self.cumsum_lengths[year_idx]

        # actual_year = self.years[year_idx]
        # global_year_idx = self.year_to_idx[actual_year]

        input_data = (np.load(self.input_files[year_idx], mmap_mode='r')[file_idx] - self.mean_vals) / self.std_vals 
        output_data = np.load(self.output_files[year_idx], mmap_mode='r')[file_idx]

        return torch.tensor(input_data, dtype=torch.float32).to(config.device), torch.tensor(output_data, dtype=torch.float32).to(config.device)

class MeMoTemporalDataset(Dataset):
    def __init__(self, years, data_source: str, train: bool = True):
        self.years = years
        self.year_to_idx = {year: i for i, year in enumerate(range(1990, 2010))}
        if args.data_type == "seq":
            if data_source == "full":
                self.input_files = [f"../../data_processed/MeMo/full/temporal/input_{year}.npy" for year in years]
                self.output_files = [f"../../data_processed/MeMo/full/temporal/output_{year}.npy" for year in years]
            elif data_source == "seq":
                self.input_files = [f"../../data_processed/MeMo/seq/input_{year}.npy" for year in years]
                self.output_files = [f"../../data_processed/MeMo/seq/output_{year}.npy" for year in years]
            elif data_source == "sparse":
                self.input_files = [f"../../data_processed/MeMo/sparse/temporal/input_{year}.npy" for year in years]
                self.output_files = [f"../../data_processed/MeMo/sparse/temporal/output_{year}.npy" for year in years]
            elif data_source == "1percent":
                self.input_files = [f"../../data_processed/MeMo/1percent/temporal/input_{year}.npy" for year in years]
                self.output_files = [f"../../data_processed/MeMo/1percent/temporal/output_{year}.npy" for year in years]
        elif args.data_type == "random":
            self.input_files = [f"../../data_processed/MeMo/temporal/input_{year}.npy" for year in years]
            self.output_files = [f"../../data_processed/MeMo/temporal/output_{year}.npy" for year in years]
        self.data_lengths = [np.load(f, mmap_mode='r').shape[0] for f in self.input_files] 
        self.cumsum_lengths = np.cumsum([0] + self.data_lengths)  
        self.mean_vals = None
        self.std_vals = None

        if train:
            x_train = []
            for i in range(len(self.input_files)):
                data = np.load(self.input_files[i], mmap_mode='r')
                x_train.append(data)
            x_train = np.concatenate(x_train, axis=0)
            
            self.mean_vals = np.mean(x_train, axis=(0, 1))
            self.std_vals = np.std(x_train, axis=(0, 1))
            print("mean vals:", self.mean_vals)
            print("std vals:", self.std_vals)

    def __len__(self):
        return self.cumsum_lengths[-1]  

    def __getitem__(self, idx):
        year_idx = np.searchsorted(self.cumsum_lengths, idx, side="right") - 1
        file_idx = idx - self.cumsum_lengths[year_idx]

        # actual_year = self.years[year_idx]
        # global_year_idx = self.year_to_idx[actual_year]

        input_data = (np.load(self.input_files[year_idx], mmap_mode='r')[file_idx] - self.mean_vals) / self.std_vals 
        output_data = np.load(self.output_files[year_idx], mmap_mode='r')[file_idx]

        return torch.tensor(input_data, dtype=torch.float32).to(config.device), torch.tensor(output_data, dtype=torch.float32).to(config.device)

def yearly_draw(model_str: str, simulated: bool, year: int = 4, index: int = 0):
    if model_str == "lstm":
        model = LSTM(config).to(config.device)
        model.load_state_dict(torch.load(path, weights_only=True))

    try:
        if simulated:
             if model_str == "hierarchical":
                path = f'../model_save/{model_str}/base_model-TEM-MDM-seq-{year}.pth'
             elif model_str == "mul-emb":
                path = f'../model_save/{model_str}/base-{year}.pth'
             elif model_str == "learnable_hidden_lstm":
                path = f'../model_save/{model_str}/base_lstm.pth'
             else:
                path = f'../model_save/{model_str}/memo_base.pth'
        else:
            if model_str == "hierarchical":
                path = f'../model_save/{model_str}/base_obs-{year}.pth'
            elif model_str == "mul-emb":
                path = f'../model_save/{model_str}/base_obs-{year}.pth'
            elif model_str == "learnable_hidden_lstm":
                path = f'../model_save/{model_str}/base_obs_lstm.pth' 
            elif model_str == "learnable_hidden_fluxnet":
                path = f'../model_save/hierarchical/base_obs_norm.pth'
            else:
                path = f'../model_save/hierarchical/base_obs.pth'


        # model.load_state_dict(torch.load(path, weights_only=True))
    except FileNotFoundError:
        print(path)
        print(f"cannot find {path} the model!")
        exit()

    if simulated:
        if args.dataset == 'TEM':
            if model_str == "hierarchical":
                from learnable_hierarchical import LearnableHierarchicalWrapper, HierarchicalTemporalDataset, MemoTemporalDataset
                test_years = range(1999, 2019)
                test_dataset = HierarchicalTemporalDataset(
                    target_years=test_years,
                    config=config,
                    all_available_years_range=range(1979, 2019),
                    data_source="seq",
                    train=False
                )
                train_dataset = HierarchicalTemporalDataset(
                    target_years=range(1979 + year, 1999),
                    config=config,
                    all_available_years_range=range(1979, 2019),
                    data_source="seq",
                    train=True
                )
                model = LearnableHierarchicalWrapper(
                        input_dim=config.input_size,  # 17 features
                        annual_hidden_dim=32,
                        daily_hidden_dim=32,
                        output_dim=config.output_size,
                        inner_loss_weight=1.0,
                        enable_contrastive=True,
                        dataset=train_dataset
                    ).to(config.device)
                model.load_state_dict(torch.load(path, weights_only=True))
            else:
                test_years = range(1999, 2019)
                train_dataset = TemporalDataset(range(1979, 1999), "seq", train=True)
                test_dataset = TemporalDataset(test_years, "seq", train=False)
        else:
            test_years = range(2000, 2010)
            train_dataset = MeMoTemporalDataset(range(1990, 2000), "seq", train=True)
            test_dataset = MeMoTemporalDataset(test_years, "seq", train=False)
        test_dataset.mean_vals = train_dataset.mean_vals
        test_dataset.std_vals = train_dataset.std_vals
        test_dataloader = DataLoader(test_dataset, batch_size=128, shuffle=False)
    else:
        # test_x = torch.tensor(np.load('../../processed_data/FLUXNET-CH4/temporal/test_data_x.npy'), dtype=torch.float32)
        # test_y = torch.tensor(np.load('../../processed_data/FLUXNET-CH4/temporal/test_data_y.npy'), dtype=torch.float32)
        # mean = torch.tensor(np.load('../../data/TEM-MDM/mean_vals.npy'))
        # std = torch.tensor(np.load('../../data/TEM-MDM/std_vals.npy'))
        # test_x = (test_x - mean) / std
        # device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        # test_dataset = Dataset(test_x.to(device), test_y.to(device))
        # test_dataloader = DataLoader(test_dataset, batch_size=1, shuffle=False)
        if model_str == "learnable_hidden_fluxnet":
            test_dataloader = DataLoader(test_dataset, batch_size=1, shuffle=False)
        # else:
        #     from train_learnable_hierarchical_fluxnet import FluxnetBaselineDataset
        #     test_dataset = FluxnetBaselineDataset(config, mode='test')
        #     test_dataloader = DataLoader(test_dataset, batch_size=1, shuffle=False)

    model.eval()
    all_predictions = []
    all_targets = []
    with torch.no_grad():
        if simulated:
            if model_str == "hierarchical" or model_str == "mul-emb":
                for batch_x_current, batch_historical_inputs, batch_y, batch_historical_targets, batch_file_idx in test_dataloader:
                    prediction, _, _, _ = model(
                        batch_x_current, 
                        batch_historical_inputs, 
                        batch_file_idx,
                        batch_historical_targets
                    )
                    break
            elif model_str == "learnable_hidden_lstm":
                for batch_X, historical_X, batch_y, historical_y in test_dataloader:
                    if torch.isnan(batch_X).any():
                        continue
                    prediction, _, _  = model(batch_X, historical_X, historical_y)
                    break
            else:
                for batch_X, batch_y in test_dataloader:
                    _, prediction = model(batch_X)
                    print("shape", prediction.shape, batch_y.shape)
                    break
            all_targets = batch_y.cpu()
            all_predictions = prediction.cpu()
        else:
            # for batch_X, batch_y in test_dataloader:
            #     _, prediction = model(batch_X)
            #     all_predictions.append(prediction.cpu().numpy().reshape(-1))
            #     all_targets.append(batch_y.cpu().numpy().reshape(-1))
            if model_str == "lstm":
                for batch_x, batch_y in test_dataloader:
                    _, predictions = model(batch_x)
                    all_predictions.append(predictions.cpu().numpy().reshape(-1))
                    all_targets.append(batch_y.cpu().numpy().reshape(-1))
            else:
                for batch_x_current, batch_historical_inputs, batch_y, batch_historical_targets, batch_file_idx in test_dataloader:
                    predictions, _, _, _ = model(
                        batch_x_current, 
                        batch_historical_inputs, 
                        batch_file_idx,
                        batch_historical_targets
                    )
                    # predictions = predictions * train_dataset.y_std + train_dataset.y_mean
                    predictions_log = predictions.cpu().numpy() * train_dataset.y_std + train_dataset.y_mean
                    predictions = np.sign(predictions_log) * (np.exp(np.abs(predictions_log)) - 1)
                    all_predictions.append(predictions.reshape(-1))
                    all_targets.append(batch_y.cpu().numpy().reshape(-1))

    if simulated:
        num_indices = 9
        cols = 3  
        rows = math.ceil(num_indices / cols) 
        
        fig, axes = plt.subplots(rows, cols, figsize=(cols * 7, rows * 4), squeeze=False)
        axes = axes.flatten() 

        for i in range(num_indices):
            ax = axes[i] 
            ax.plot(all_targets[i + index], label='Ground Truth')
            ax.plot(all_predictions[i + index], label='Prediction')
            ax.set_title(f'{args.dataset} - Index {i + index}')
            ax.set_xlabel('Month of Year')
            ax.set_ylabel('Value')
            ax.legend()
            ax.grid(True)
        # plt.figure(figsize=(12, 4))
        # plt.plot(all_targets[index], label='Ground Truth')
        # plt.plot(all_predictions[index], label='Prediction')
        # plt.xlabel('Day of Year')
        # plt.ylabel('Value')
        # plt.legend()
        # plt.grid(True)
        # plt.tight_layout()
    
        for j in range(num_indices, len(axes)):
            axes[j].axis('off')

        plt.tight_layout() 

        plt.savefig(f'figure/{args.dataset}_{model_str}-{index}.png')
    else:
        num_indices = len(all_predictions)
        
        print(f"Total number of observed indices: {num_indices}") 

        if num_indices == 0:
            print("No predictions to plot.")
            return

        cols = 3  
        rows = math.ceil(num_indices / cols) 
        
        fig, axes = plt.subplots(rows, cols, figsize=(cols * 7, rows * 4), squeeze=False)
        axes = axes.flatten() 


        for i in range(num_indices):
            site, year = test_dataset.samples[i]
            ax = axes[i] 
            ax.plot(all_targets[i], label='Ground Truth')
            ax.plot(all_predictions[i], label='Prediction')
            ax.set_title(f'Observed Data - {site} ({year})')
            ax.set_xlabel('Day of Year')
            ax.set_ylabel('Value')
            ax.legend()
            ax.grid(True)
        

        for j in range(num_indices, len(axes)):
            axes[j].axis('off')

        plt.tight_layout() 

        plt.savefig(f'figure/pred_obs_norm.png')


yearly_draw("hierarchical", True, 6, 9)