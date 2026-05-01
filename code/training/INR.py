import torch
import torch.nn as nn
import numpy as np
from torch.utils.data import Dataset

class Dataset(Dataset):
    def __init__(self, x, y):
        self.x = x
        self.y = y

    def __len__(self):
        return len(self.y)

    def __getitem__(self, idx):
        return self.x[idx], self.y[idx]

class INRDataset(Dataset):
    def __init__(self, config, years, train: bool = True, target=[12, 14]):
        self.config = config
        self.years = years
        self.target = target
        self.year_to_idx = {year: i for i, year in enumerate(range(1979, 1979 + config.max_num_years))}

        self.input_files = [f"../../data_processed/TEM/INR_Training/input_{year}.npy" for year in self.years]
        self.output_files = [f"../../data_processed/TEM/INR_Training/output_{year}.npy" for year in self.years]
        
        self.inputs_mmap = [np.load(f, mmap_mode='r') for f in self.input_files]
        self.outputs_mmap = [np.load(f, mmap_mode='r') for f in self.output_files]

        self.data_lengths = [arr.shape[0] for arr in self.inputs_mmap] 
        self.cumsum_lengths = np.cumsum([0] + self.data_lengths)

        self.mean = None
        self.std = None

        all_data = []
        for arr in self.outputs_mmap:
            all_data.append(arr[:, self.target])
        all_data = np.concatenate(all_data, axis=0)
        if self.mean is None:
            self.mean = np.nanmean(all_data, axis=0)
            self.std = np.nanstd(all_data, axis=0)
            print(f"mean: {self.mean}, std: {self.std}")


    def __len__(self):
        return self.cumsum_lengths[-1]  

    def __getitem__(self, idx):
        year_idx = np.searchsorted(self.cumsum_lengths, idx, side="right") - 1
        file_idx = idx - self.cumsum_lengths[year_idx]

        # actual_year = self.years[year_idx]
        # global_year_idx = self.year_to_idx[actual_year]

        input_data = self.inputs_mmap[year_idx][file_idx]
        output_data = self.outputs_mmap[year_idx][file_idx][[12, 14]]
        output_data = (output_data - self.mean) / self.std

        return torch.tensor(input_data, dtype=torch.float32), torch.tensor(output_data, dtype=torch.float32)
    

class FourierFeatureMLP(nn.Module):
    def __init__(self, in_features=3, hidden_features=256, hidden_layers=4, out_features=2, mapping_size=128, scale=30.0):
        super().__init__()
        
        self.register_buffer('B', torch.randn(in_features, mapping_size) * scale)
        
        mlp_in_dim = mapping_size * 2
        
        layers = []
        layers.append(nn.Linear(mlp_in_dim, hidden_features))
        layers.append(nn.ReLU(inplace=True))
        
        for _ in range(hidden_layers - 1):
            layers.append(nn.Linear(hidden_features, hidden_features))
            layers.append(nn.ReLU(inplace=True))
            
        layers.append(nn.Linear(hidden_features, out_features))
        
        self.mlp = nn.Sequential(*layers)

    def forward(self, coords):
        # coords: (Batch, N_points, 3) 
        
        projected = (2. * np.pi * coords) @ self.B

        fourier_features = torch.cat([torch.sin(projected), torch.cos(projected)], dim=-1)

        output = self.mlp(fourier_features)
        return output


class SineLayer(nn.Module):
    def __init__(self, in_features, out_features, bias=True, is_first=False, omega_0=30):
        super().__init__()
        self.omega_0 = omega_0
        self.is_first = is_first
        self.linear = nn.Linear(in_features, out_features, bias=bias)
        self.init_weights()
    
    def init_weights(self):
        with torch.no_grad():
            if self.is_first:
                self.linear.weight.uniform_(-1 / self.linear.in_features, 1 / self.linear.in_features)
            else:
                self.linear.weight.uniform_(-np.sqrt(6 / self.linear.in_features) / self.omega_0, 
                                            np.sqrt(6 / self.linear.in_features) / self.omega_0)
        
    def forward(self, input):
        return torch.sin(self.omega_0 * self.linear(input))

class SIREN(nn.Module):
    def __init__(self, in_features=3, hidden_features=256, hidden_layers=4, out_features=2, first_omega_0=30., hidden_omega_0=30.):
        super().__init__()
        
        self.net = nn.ModuleList()
        self.net.append(SineLayer(in_features, hidden_features, is_first=True, omega_0=first_omega_0))
        
        for _ in range(hidden_layers - 1):
            self.net.append(SineLayer(hidden_features, hidden_features, is_first=False, omega_0=hidden_omega_0))
            
        self.final_linear = nn.Linear(hidden_features, out_features)
        
        # Special initialization for the final layer
        with torch.no_grad():
            self.final_linear.weight.uniform_(-np.sqrt(6 / hidden_features) / hidden_omega_0, 
                                              np.sqrt(6 / hidden_features) / hidden_omega_0)

    def forward(self, coords):
        # coords: (Batch, N_points, 3) 
        x = coords
        for layer in self.net:
            x = layer(x)
        output = self.final_linear(x)
        return output