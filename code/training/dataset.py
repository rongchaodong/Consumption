from check_shapes import check_shape
from torch.utils.data import Dataset
import numpy as np
import torch
import os
import pickle

class Dataset(Dataset):
    def __init__(self, x, y):
        self.x = x
        self.y = y

    def __len__(self):
        return len(self.y)

    def __getitem__(self, idx):
        return self.x[idx], self.y[idx]

class TEMTemporalDataset(Dataset):
    def __init__(self, config, years, train: bool = True):
        self.config = config
        self.years = years
        self.year_to_idx = {year: i for i, year in enumerate(range(1979, 1979 + config.max_num_years))}
        if config.data_type == "seq":
            if config.data_source == "full":
                self.input_files = [f"../../data_processed/TEM/full/input_{year}.npy" for year in self.years]
                self.output_files = [f"../../data_processed/TEM/full/output_{year}.npy" for year in self.years]
        
        self.inputs_mmap = [np.load(f, mmap_mode='r') for f in self.input_files]
        self.outputs_mmap = [np.load(f, mmap_mode='r') for f in self.output_files]
        
        self.data_lengths = [mmap.shape[0] for mmap in self.inputs_mmap] 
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

        input_data = (self.inputs_mmap[year_idx][file_idx] - self.mean_vals) / self.std_vals
        output_data = self.outputs_mmap[year_idx][file_idx]

        return torch.tensor(input_data, dtype=torch.float32), torch.tensor(output_data, dtype=torch.float32)

class MeMoTemporalDataset(Dataset):
    def __init__(self, config, years, train: bool = True):
        self.config = config
        self.years = years
        self.year_to_idx = {year: i for i, year in enumerate(range(1990, 2010))}
        if config.data_type == "seq":
            if config.data_source == "full":
                self.input_files = [f"../../data_processed/MeMo/full/temporal/input_{year}.npy" for year in years]
                self.output_files = [f"../../data_processed/MeMo/full/temporal/output_{year}.npy" for year in years]
            elif config.data_source == "seq":
                self.input_files = [f"../../data_processed/MeMo/seq/input_{year}.npy" for year in years]
                self.output_files = [f"../../data_processed/MeMo/seq/output_{year}.npy" for year in years]
            elif config.data_source == "sparse":
                self.input_files = [f"../../data_processed/MeMo/sparse/temporal/input_{year}.npy" for year in years]
                self.output_files = [f"../../data_processed/MeMo/sparse/temporal/output_{year}.npy" for year in years]
            elif config.data_source == "1percent":
                self.input_files = [f"../../data_processed/MeMo/1percent/temporal/input_{year}.npy" for year in years]
                self.output_files = [f"../../data_processed/MeMo/1percent/temporal/output_{year}.npy" for year in years]
        elif config.data_type == "random":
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

        return torch.tensor(input_data, dtype=torch.float32), torch.tensor(output_data, dtype=torch.float32)


class FluxnetBaselineDataset(Dataset):
    def __init__(self, config, mode='train'):
        self.config = config
        self.mode = mode
        
        data_dir = '../../data_processed/FLUXNET-CH4/site_centric/'
        
        with open(os.path.join(data_dir, 'all_data_cache.pkl'), 'rb') as f:
            self.all_data_cache = pickle.load(f)
            
        if mode == 'train':
            with open(os.path.join(data_dir, 'train_samples.pkl'), 'rb') as f:
                self.samples = pickle.load(f)
        elif mode == 'test':
            with open(os.path.join(data_dir, 'test_samples.pkl'), 'rb') as f:
                self.samples = pickle.load(f)
        else:
            raise ValueError(f"Mode '{mode}' not recognized. Use 'train' or 'test'.")

        self.mean_vals = None
        self.std_vals = None

        if mode == 'train':
            x_train = []
            for i in range(len(self.samples)):
                site_name, target_year = self.samples[i]
                data = self.all_data_cache[site_name][target_year]['input']
                x_train.append(data)
            x_train = np.concatenate(x_train, axis=0)
            
            self.mean_vals = np.mean(x_train, axis=(0, 1))
            self.std_vals = np.std(x_train, axis=(0, 1))
            print("mean vals:", self.mean_vals)
            print("std vals:", self.std_vals)
        
        print(f"Loaded baseline {mode} dataset with {len(self.samples)} samples.")

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        site_name, target_year = self.samples[idx]
        
        data = self.all_data_cache[site_name][target_year]
        x_raw = data['input']
        y_raw = data['output']
        
        x_normalized = (x_raw - self.mean_vals) / self.std_vals
        y_normalized = y_raw
        
        x_tensor = torch.tensor(x_normalized, dtype=torch.float32)
        y_tensor = torch.tensor(y_normalized, dtype=torch.float32)
        
        return x_tensor, y_tensor
    
class FluxnetHierarchicalDataset(Dataset):
    def __init__(self, config, mode='train'):
        self.config = config
        self.mode = mode
        
        data_dir = '../../data_processed/FLUXNET-CH4/site_centric/'
        self.mean_vals = None
        self.std_vals = None
        self.y_mean = None
        self.y_std = None
        
        import os
        with open(os.path.join(data_dir, 'all_data_cache.pkl'), 'rb') as f:
            self.all_data_cache = pickle.load(f)
            
        with open(os.path.join(data_dir, 'site_to_id_map.pkl'), 'rb') as f:
            self.site_to_id_map = pickle.load(f)
            
        if mode == 'train':
            with open(os.path.join(data_dir, 'train_samples.pkl'), 'rb') as f:
                self.samples = pickle.load(f)
        elif mode == 'test':
            with open(os.path.join(data_dir, 'test_samples.pkl'), 'rb') as f:
                self.samples = pickle.load(f)
        else:
            raise ValueError(f"Mode '{mode}' not recognized. Use 'train' or 'test'.")
        
        self.max_locations = len(self.site_to_id_map)

        if mode == 'train':
            x_train = []
            for i in range(len(self.samples)):
                site_name, target_year = self.samples[i]
                data = self.all_data_cache[site_name][target_year]['input']
                x_train.append(data)
            x_train = np.concatenate(x_train, axis=0)
            
            self.mean_vals = np.mean(x_train, axis=(0, 1))
            self.std_vals = np.std(x_train, axis=(0, 1))
            print("mean vals:", self.mean_vals)
            print("std vals:", self.std_vals)
        
        # self._get_normalization()

        print(f"Loaded {mode} dataset with {len(self.samples)} samples from {self.max_locations} unique sites.")

    def _get_normalization(self):
        if self.mode != 'train':
            return
        # std method: mean and std
        # all_y_data_list = []
        # for site_name, target_year in self.samples:
        #     data = self.all_data_cache[site_name][target_year]
        #     all_y_data_list.append(data['output']) 
        
        # all_y_data = np.concatenate(all_y_data_list, axis=0)

        # self.y_mean = all_y_data.mean(axis=0)
        # self.y_std = all_y_data.std(axis=0)

        # from sklearn.preprocessing import power_transform
        # all_y_data_list = []
        # for site_name, target_year in self.samples:
        #     data = self.all_data_cache[site_name][target_year]
        #     all_y_data_list.append(data['output']) 
        
        # all_y_data = np.concatenate(all_y_data_list, axis=0)
        # all_y_data_transformed = power_transform(all_y_data.reshape(-1, 1), method='yeo-johnson', standardize=True).flatten()

        # log method
        all_y_data_list = []
        for site_name, target_year in self.samples:
            data = self.all_data_cache[site_name][target_year]
            all_y_data_list.append(data['output'])
        all_y_data = np.concatenate(all_y_data_list, axis=0)
        all_y_data_logged = np.sign(all_y_data) * np.log1p(np.abs(all_y_data))

        self.y_mean = all_y_data_logged.mean(axis=0)
        self.y_std = all_y_data_logged.std(axis=0)

    def __len__(self):
        return len(self.samples)
    
    def __location_length__(self):
        return self.max_locations

    def __getitem__(self, idx):
        site_name, target_year = self.samples[idx]
        
        location_id = self.site_to_id_map[site_name]
        
        current_data = self.all_data_cache[site_name][target_year]
        
        x_current_raw = current_data['input']
        x_current = (x_current_raw - self.mean_vals) / self.std_vals
        
        y_target_raw = current_data['output']

        # if self.mode == 'train':
        #     y_target_raw = np.sign(y_target_raw) * np.log1p(np.abs(y_target_raw))
        #     y_target = (y_target_raw - self.y_mean) / self.y_std
        # else:
        y_target = y_target_raw
        
        x_current = torch.tensor(x_current, dtype=torch.float32)
        y_target = torch.tensor(y_target, dtype=torch.float32).squeeze(-1)

        historical_inputs = []
        historical_targets = []
        
        site_data = self.all_data_cache[site_name]
        
        available_hist_years = sorted(
            [y for y in site_data.keys() if y < target_year], 
            reverse=True
        )
        
        for i in range(self.config.num_context_years):
            if i < len(available_hist_years):
                hist_year = available_hist_years[i]
                hist_data = site_data[hist_year]
                
                hist_input_raw = hist_data['input']
                hist_input = (hist_input_raw - self.mean_vals) / self.std_vals
                # print("current year:", target_year, "hist_year:", hist_year)
                # print("hist_input: ", hist_input[150][:9])
                
                hist_target_raw = hist_data['output']
                # if self.mode == 'train':
                #     hist_target_raw = np.sign(hist_target_raw) * np.log1p(np.abs(hist_target_raw))
                #     hist_target = (hist_target_raw - self.y_mean) / self.y_std
                # else:
                hist_target = hist_target_raw

                historical_inputs.append(torch.tensor(hist_input, dtype=torch.float32))
                historical_targets.append(torch.tensor(hist_target, dtype=torch.float32))
                
            else:
                if len(available_hist_years) > 0:
                    earliest_year = available_hist_years[-1] 
                    earliest_data = site_data[earliest_year]
                    
                    earliest_input_raw = earliest_data['input']
                    earliest_input = (earliest_input_raw - self.mean_vals) / self.std_vals

                    # print("current year:", target_year, "earliest_year:", earliest_year)
                    # print("earliest_input: ", earliest_input[150][:9])
                    
                    earliest_target_raw = earliest_data['output']
                    # if self.mode == 'train':
                    #     earliest_target_raw = np.sign(earliest_target_raw) * np.log1p(np.abs(earliest_target_raw))
                    #     earliest_target = (earliest_target_raw - self.y_mean) / self.y_std
                    # else:
                    earliest_target = earliest_target_raw

                    historical_inputs.append(torch.tensor(earliest_input, dtype=torch.float32))
                    historical_targets.append(torch.tensor(earliest_target, dtype=torch.float32))
                else:
                    # print("Warning: No historical data available for site:", site_name, "year:", target_year)
                    # print("should not happen if data is prepared correctly.")
                    historical_inputs.append(x_current)
                    historical_targets.append(y_target)
        
        # exit()
        historical_inputs = torch.stack(historical_inputs)
        historical_targets = torch.stack(historical_targets).squeeze(-1)

        return (
            x_current.to(self.config.device),
            historical_inputs.to(self.config.device),
            y_target.to(self.config.device),
            historical_targets.to(self.config.device),
            torch.tensor(location_id, dtype=torch.long).to(self.config.device)
        )
    


class ChamberBaselineDataset(Dataset):
    def __init__(self, config, mode='train'):
        self.config = config
        self.mode = mode
        
        data_dir = '../../data_processed/chamber/site_centric/'
        
        with open(os.path.join(data_dir, 'all_data_cache.pkl'), 'rb') as f:
            self.all_data_cache = pickle.load(f)
            
        if mode == 'train':
            with open(os.path.join(data_dir, 'train_samples.pkl'), 'rb') as f:
                self.samples = pickle.load(f)
        elif mode == 'test':
            with open(os.path.join(data_dir, 'test_samples.pkl'), 'rb') as f:
                self.samples = pickle.load(f)
        else:
            raise ValueError(f"Mode '{mode}' not recognized. Use 'train' or 'test'.")

        self.mean_vals = None
        self.std_vals = None

        if mode == 'train':
            x_train = []
            for i in range(len(self.samples)):
                site_name, target_year = self.samples[i]
                data = self.all_data_cache[site_name][target_year]['input']
                x_train.append(data)
            x_train = np.concatenate(x_train, axis=0)
            
            self.mean_vals = np.mean(x_train, axis=(0, 1))
            self.std_vals = np.std(x_train, axis=(0, 1))
            print("mean vals:", self.mean_vals)
            print("std vals:", self.std_vals)
        
        print(f"Loaded baseline {mode} dataset with {len(self.samples)} samples.")

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        site_name, target_year = self.samples[idx]
        
        data = self.all_data_cache[site_name][target_year]
        x_raw = data['input']
        y_raw = data['output']
        
        x_normalized = (x_raw - self.mean_vals) / self.std_vals
        y_normalized = y_raw
        
        x_tensor = torch.tensor(x_normalized, dtype=torch.float32)
        y_tensor = torch.tensor(y_normalized, dtype=torch.float32)
        
        return x_tensor, y_tensor
    
class ChamberHierarchicalDataset(Dataset):
    def __init__(self, config, mode='train'):
        self.config = config
        self.mode = mode
        
        data_dir = '../../data_processed/chamber/site_centric/'
        self.mean_vals = None
        self.std_vals = None
        self.y_mean = None
        self.y_std = None
        
        import os
        with open(os.path.join(data_dir, 'all_data_cache.pkl'), 'rb') as f:
            self.all_data_cache = pickle.load(f)
            
        with open(os.path.join(data_dir, 'site_to_id_map.pkl'), 'rb') as f:
            self.site_to_id_map = pickle.load(f)
            
        if mode == 'train':
            with open(os.path.join(data_dir, 'train_samples.pkl'), 'rb') as f:
                self.samples = pickle.load(f)
        elif mode == 'test':
            with open(os.path.join(data_dir, 'test_samples.pkl'), 'rb') as f:
                self.samples = pickle.load(f)
        else:
            raise ValueError(f"Mode '{mode}' not recognized. Use 'train' or 'test'.")
        
        self.max_locations = len(self.site_to_id_map)

        if mode == 'train':
            x_train = []
            for i in range(len(self.samples)):
                site_name, target_year = self.samples[i]
                data = self.all_data_cache[site_name][target_year]['input']
                x_train.append(data)
            x_train = np.concatenate(x_train, axis=0)
            
            self.mean_vals = np.mean(x_train, axis=(0, 1))
            self.std_vals = np.std(x_train, axis=(0, 1))
            print("mean vals:", self.mean_vals)
            print("std vals:", self.std_vals)
        

        print(f"Loaded {mode} dataset with {len(self.samples)} samples from {self.max_locations} unique sites.")

    def __len__(self):
        return len(self.samples)
    
    def __location_length__(self):
        return self.max_locations

    def __getitem__(self, idx):
        site_name, target_year = self.samples[idx]
        
        location_id = self.site_to_id_map[site_name]
        
        current_data = self.all_data_cache[site_name][target_year]
        
        x_current_raw = current_data['input']
        x_current = (x_current_raw - self.mean_vals) / self.std_vals
        
        y_target_raw = current_data['output']

        # if self.mode == 'train':
        #     y_target_raw = np.sign(y_target_raw) * np.log1p(np.abs(y_target_raw))
        #     y_target = (y_target_raw - self.y_mean) / self.y_std
        # else:
        y_target = y_target_raw
        
        x_current = torch.tensor(x_current, dtype=torch.float32)
        y_target = torch.tensor(y_target, dtype=torch.float32).squeeze(-1)

        historical_inputs = []
        historical_targets = []
        
        site_data = self.all_data_cache[site_name]
        
        available_hist_years = sorted(
            [y for y in site_data.keys() if y < target_year], 
            reverse=True
        )
        
        for i in range(self.config.num_context_years):
            if i < len(available_hist_years):
                hist_year = available_hist_years[i]
                hist_data = site_data[hist_year]
                
                hist_input_raw = hist_data['input']
                hist_input = (hist_input_raw - self.mean_vals) / self.std_vals
                # print("current year:", target_year, "hist_year:", hist_year)
                # print("hist_input: ", hist_input[150][:9])
                
                hist_target_raw = hist_data['output']
                # if self.mode == 'train':
                #     hist_target_raw = np.sign(hist_target_raw) * np.log1p(np.abs(hist_target_raw))
                #     hist_target = (hist_target_raw - self.y_mean) / self.y_std
                # else:
                hist_target = hist_target_raw

                historical_inputs.append(torch.tensor(hist_input, dtype=torch.float32))
                historical_targets.append(torch.tensor(hist_target, dtype=torch.float32))
                
            else:
                if len(available_hist_years) > 0:
                    earliest_year = available_hist_years[-1] 
                    earliest_data = site_data[earliest_year]
                    
                    earliest_input_raw = earliest_data['input']
                    earliest_input = (earliest_input_raw - self.mean_vals) / self.std_vals

                    # print("current year:", target_year, "earliest_year:", earliest_year)
                    # print("earliest_input: ", earliest_input[150][:9])
                    
                    earliest_target_raw = earliest_data['output']
                    # if self.mode == 'train':
                    #     earliest_target_raw = np.sign(earliest_target_raw) * np.log1p(np.abs(earliest_target_raw))
                    #     earliest_target = (earliest_target_raw - self.y_mean) / self.y_std
                    # else:
                    earliest_target = earliest_target_raw

                    historical_inputs.append(torch.tensor(earliest_input, dtype=torch.float32))
                    historical_targets.append(torch.tensor(earliest_target, dtype=torch.float32))
                else:
                    # print("Warning: No historical data available for site:", site_name, "year:", target_year)
                    # print("should not happen if data is prepared correctly.")
                    historical_inputs.append(x_current)
                    historical_targets.append(y_target)
        
        # exit()
        historical_inputs = torch.stack(historical_inputs)
        historical_targets = torch.stack(historical_targets).squeeze(-1)

        return (
            x_current.to(self.config.device),
            historical_inputs.to(self.config.device),
            y_target.to(self.config.device),
            historical_targets.to(self.config.device),
            torch.tensor(location_id, dtype=torch.long).to(self.config.device)
        )
    


class ChamberInterpolationDataset(Dataset):
    # processing_method: 'copy' or 'interpolate', copy is fill 10th dim with the centric simulated data, interpolate tries to fill the 10th dim with model
    def __init__(self, config, mode='train', processing_method='copy'):
        self.config = config
        self.mode = mode
        self.processing_method = processing_method
        
        data_dir = '../../data_processed/chamber/interpolation/'
        
        if mode == 'train':
            self.x_data = torch.tensor(np.load(f'{data_dir}train_data_x.npy'), dtype=torch.float32)
            self.y_data = torch.tensor(np.load(f'{data_dir}train_data_y.npy'), dtype=torch.float32)
        elif mode == 'test':
            self.x_data = torch.tensor(np.load(f'{data_dir}test_data_x.npy'), dtype=torch.float32)
            self.y_data = torch.tensor(np.load(f'{data_dir}test_data_y.npy'), dtype=torch.float32)
        self.mean_vals = None
        self.std_vals = None

        self.y_mean = np.nanmean(self.y_data, axis=(0, 1))
        self.y_std = np.nanstd(self.y_data, axis=(0, 1))

        sim_data = self.x_data[:, :9, :, :].numpy()

        if mode == 'train':
            sliced_data = self.x_data[:, :9, :, :].numpy()
            self.mean_vals = np.nanmean(sliced_data, axis=(0, 1, 2))
            self.std_vals = np.nanstd(sliced_data, axis=(0, 1, 2))
            print("mean vals:", self.mean_vals)
            print("std vals:", self.std_vals)

            self.y_mean = np.nanmean(self.y_data, axis=(0, 1))
            self.y_std = np.nanstd(self.y_data, axis=(0, 1))
            print("y mean vals:", self.y_mean)
            print("y std vals:", self.y_std)
            # exit()
        
        print(f"Loaded interpolation {mode} dataset with {len(self.x_data)} samples.")

    def __len__(self):
        return len(self.y_data)

    def __getitem__(self, idx):
        x_raw = self.x_data[idx]
        y_raw = self.y_data[idx]
        
        if self.processing_method == 'copy':
            x_raw[9] = x_raw[4] # Fill the 10th dim with the centric simulated data
            x_raw = x_raw[9] # only use the 10th dim, shape (1, 12, 16)
            # print(x_raw.shape)
            # print(y_raw.shape)
            # exit()
        elif self.processing_method == 'interpolate':
            pass # interpolation, all data are used in model 
        
        x_normalized = (x_raw - self.mean_vals) / self.std_vals
        # y_normalized = (y_raw - self.y_mean) / self.y_std
        # x_normalized = x_raw
        y_normalized = y_raw
        
        
        return x_normalized, y_normalized


def time_feature_to_year_month(time_val):
    """Convert time feature back to year and month."""
    month_total = int(round(time_val))  # 1-based month count from 1950-01
    year = 1950 + (month_total - 1) // 12
    month = (month_total - 1) % 12  # 0-based month index
    return year, month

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

class ChamberAllDataset(Dataset):
    def __init__(self, config, mode='train', grid_size=3, task_type='temporal', random_seed=42, fold=0, model="lstm", alphaearth="10m"):
        self.config = config
        self.mode = mode
        self.alphaearth = alphaearth
        if alphaearth == "005deg":
            grid_size = 1
        self.grid_size = grid_size
        self.task_type = task_type
        n_pixels = grid_size * grid_size
        self.model = model
        
        data_dir = '../../data_processed/chamber/all/'
        
        # ---- Load pixel-level embeddings ----
        import pandas as pd
        alphaearth_file = (
            '../../Dataset/driver/AlphaEarth_Annual_1x1_005deg_2020.csv'
            if alphaearth == "005deg"
            else f'../../Dataset/driver/AlphaEarth_Annual_{grid_size}x{grid_size}_10m.csv'
        )
        alphaearth_df = pd.read_csv(alphaearth_file)
        band_cols = [f'A{i:02d}' for i in range(64)]
        
        # (site, year) -> [n_pixels, 64]
        raw_dict = {}
        for _, row in alphaearth_df.iterrows():
            lat_str, lon_str = str(row['Site']).split('_')
            site_key = f"{float(lat_str):.4f}_{float(lon_str):.4f}"
            # site_key = _make_site_key(lat_str, lon_str)
            year_key = int(row['Year'])
            pixel_idx = int(row['RowIdx']) * grid_size + int(row['ColIdx'])
            emb = row[band_cols].values.astype(np.float32)
            
            key = (site_key, year_key)
            if key not in raw_dict:
                raw_dict[key] = np.zeros((n_pixels, 64), dtype=np.float32)
            raw_dict[key][pixel_idx] = emb
        
        self.pixel_emb_dict = raw_dict
        
        # Cross-year mean for each site, used as fallback before 2017
        site_embs = {}
        for (site, year), arr in self.pixel_emb_dict.items():
            if site not in site_embs:
                site_embs[site] = []
            site_embs[site].append(arr)
        self.site_mean_emb = {
            site: np.mean(embs, axis=0) for site, embs in site_embs.items()
        }
        
        if task_type == 'all':
            x_train = torch.tensor(np.load(f'{data_dir}train_data_x.npy'), dtype=torch.float32)
            y_train = torch.tensor(np.load(f'{data_dir}train_data_y.npy'), dtype=torch.float32)
            x_test = torch.tensor(np.load(f'{data_dir}test_data_x.npy'), dtype=torch.float32)
            y_test = torch.tensor(np.load(f'{data_dir}test_data_y.npy'), dtype=torch.float32)
            
            self.x_data = torch.cat([x_train, x_test], dim=0)
            self.y_data = torch.cat([y_train, y_test], dim=0)
            # self.y_data = torch.where(self.y_data <= 0, self.y_data, float('nan'))
        elif task_type == 'temporal':
            if mode == 'train':
                self.x_data = torch.tensor(np.load(f'{data_dir}train_data_x.npy'), dtype=torch.float32)
                self.y_data = torch.tensor(np.load(f'{data_dir}train_data_y.npy'), dtype=torch.float32)
            elif mode == 'test':
                self.x_data = torch.tensor(np.load(f'{data_dir}test_data_x.npy'), dtype=torch.float32)
                self.y_data = torch.tensor(np.load(f'{data_dir}test_data_y.npy'), dtype=torch.float32)
        elif task_type == 'spatial':
            x_train = np.load(f'{data_dir}train_data_x.npy')
            y_train = np.load(f'{data_dir}train_data_y.npy')
            x_test = np.load(f'{data_dir}test_data_x.npy')
            y_test = np.load(f'{data_dir}test_data_y.npy')
            
            x_all = np.concatenate([x_train, x_test], axis=0)
            y_all = np.concatenate([y_train, y_test], axis=0)
            
            sample_sites = []
            for i in range(len(x_all)):
                lat = x_all[i, 0, 1]
                lon = x_all[i, 0, 2]
                sample_sites.append(f"{lat:.4f}_{lon:.4f}")
            
            unique_sites = sorted(set(sample_sites))
            site_to_idx = {s: i for i, s in enumerate(unique_sites)}
            sample_site_ids = np.array([site_to_idx[s] for s in sample_sites])  # (N_samples,)
            splits = spatial_kfold_split(len(unique_sites), n_splits=5, spatial_seed=random_seed)
            (train_ids, test_ids) = splits[fold]

            # sppedup by converting train/test site ids to sets for O(1) lookup
            train_site_set = set(train_ids.tolist())
            test_site_set = set(test_ids.tolist())
            
            train_mask = np.array([sample_site_ids[i] in train_site_set for i in range(len(x_all))])
            test_mask = np.array([sample_site_ids[i] in test_site_set for i in range(len(x_all))])
            
            if mode == 'train':
                self.x_data = torch.tensor(x_all[train_mask], dtype=torch.float32)
                self.y_data = torch.tensor(y_all[train_mask], dtype=torch.float32)
            elif mode == 'test':
                self.x_data = torch.tensor(x_all[test_mask], dtype=torch.float32)
                self.y_data = torch.tensor(y_all[test_mask], dtype=torch.float32)
            
            train_sites = set(np.array(unique_sites)[train_ids])
            test_sites = set(np.array(unique_sites)[test_ids])
            self.spatial_sites = train_sites if mode == 'train' else test_sites
            assert len(train_sites & test_sites) == 0, "DATA LEAKAGE: overlapping sites!"

            print(f"Spatial split (seed={random_seed}): fold {fold+1}/5, "
                  f"{len(unique_sites)} sites -> {len(train_ids)} train, {len(test_ids)} test")
        
        self.y_mean = np.nanmean(self.y_data, axis=0)
        self.y_std = np.nanstd(self.y_data, axis=0)
        print("y mean vals:", self.y_mean)
        print("y std vals:", self.y_std)
        
        if mode == 'train':
            self.mean_vals = np.nanmean(self.x_data, axis=(0, 1))
            self.std_vals = np.nanstd(self.x_data, axis=(0, 1))
        else:
            self.mean_vals = None
            self.std_vals = None
        
        # Extract site/year
        self.samples = []
        for i in range(len(self.x_data)):
            x_raw = self.x_data[i]
            time_val = x_raw[0, 0].item()
            year, _ = time_feature_to_year_month(time_val)
            lat = x_raw[0, 1].item()
            lon = x_raw[0, 2].item()
            # site_key = _make_site_key(lat, lon)
            site_key = f"{lat:.4f}_{lon:.4f}"
            self.samples.append((site_key, year))
        
        # Statistics
        n_exact = n_fallback = n_missing = 0
        if self.model != "lstm":
            for site, year in self.samples:
                # sk = f"{float(site.split('_')[0]):.4f}_{float(site.split('_')[1]):.4f}"
                sk = site
                if (sk, year) in self.pixel_emb_dict:
                    n_exact += 1
                elif sk in self.site_mean_emb:
                    n_fallback += 1
                else:
                    closest = self._find_closest_site(sk)
                    if (closest, year) in self.pixel_emb_dict:
                        n_exact += 1
                    elif closest in self.site_mean_emb:
                        n_fallback += 1
                    else:
                        n_missing += 1

        print(f"Loaded {mode}: {len(self.x_data)} samples | "
              f"Exact: {n_exact}, Fallback(mean): {n_fallback}, Missing: {n_missing}")

    def __len__(self):
        return len(self.y_data)

    def _find_closest_site(self, sk):
        candidates_lat = [k for k in self.site_mean_emb.keys() if abs(float(k.split('_')[0]) - float(sk.split('_')[0])) < 0.001]
        candidates_lon = [k for k in self.site_mean_emb.keys() if abs(float(k.split('_')[1]) - float(sk.split('_')[1])) < 0.001]
        # intersection candidates
        candidates = set(candidates_lat) & set(candidates_lon)
        if len(candidates) > 1:
            # find closest by lat/lon
            min_dist = float('inf')
            closest = None
            for c in candidates:
                c_lat, c_lon = map(float, c.split('_'))
                dist = (c_lat - float(sk.split('_')[0]))**2 + (c_lon - float(sk.split('_')[1]))**2
                if dist < min_dist:
                    min_dist = dist
                    closest = c
            # print(f"  Closest candidate: {closest} | dist: {min_dist}")
        else:
            # print(f"  Single candidate: {candidates}")
            closest = list(candidates)[0]
        return closest

    def __getitem__(self, idx):
        x_raw = self.x_data[idx]
        y_raw = self.y_data[idx]
        
        time_val = x_raw[0, 0].item()
        year, _ = time_feature_to_year_month(time_val)
        lat = x_raw[0, 1].item()
        lon = x_raw[0, 2].item()
        site_key = f"{lat:.4f}_{lon:.4f}"
        
        n_pixels = self.grid_size * self.grid_size
        
        flag = False
        pixel_embs = np.zeros((n_pixels, 64), dtype=np.float32)
        all_years_embs = None
        if self.model != "lstm":
            if self.alphaearth == "005deg":
                if site_key not in self.site_mean_emb:
                    site_key = self._find_closest_site(site_key)
                pixel_embs = self.site_mean_emb[site_key]
            elif (site_key, year) in self.pixel_emb_dict:
                pixel_embs = self.pixel_emb_dict[(site_key, year)]
            elif site_key in self.site_mean_emb:
                pixel_embs = self.site_mean_emb[site_key]
                flag = True
            else:
                site_key = self._find_closest_site(site_key)
                if (site_key, year) in self.pixel_emb_dict:
                    pixel_embs = self.pixel_emb_dict[(site_key, year)]
                elif site_key in self.site_mean_emb:
                    pixel_embs = self.site_mean_emb[site_key]
                    flag = True
                else:
                    raise ValueError(f"No pixel embedding found for site: {site_key}, year: {year}, even after fallback.")
        
        if flag:
            # assemble embs from 2017-2025, shape (8, 9, 64)
            embs_list = []
            for y in range(2017, 2025):
                if (site_key, y) in self.pixel_emb_dict:
                    embs_list.append(self.pixel_emb_dict[(site_key, y)])
            
            all_years_embs = np.stack(embs_list)
            assert all_years_embs.shape[0] == 8, f"Expected 8 years of embeddings, got {all_years_embs.shape[0]}"
        else: # dummy with 0s
            all_years_embs = np.zeros((8, n_pixels, 64), dtype=np.float32)  # shape (8, 9, 64)
        pixel_embs = torch.tensor(pixel_embs, dtype=torch.float32)  # [9, 64]
        all_years_embs = torch.tensor(all_years_embs, dtype=torch.float32)  # [8, 9, 64]
        flag = torch.tensor(flag, dtype=torch.bool)
        
        x_normalized = (x_raw - self.mean_vals) / self.std_vals
        # x_features = np.concatenate([x_normalized[:, 3:-3], x_normalized[:, -1:]], axis=1)
        x_features = x_normalized[:, 3:]

        y_normalized = (y_raw - self.y_mean) / self.y_std
        # y_normalized = y_raw
        
        return x_features, pixel_embs, all_years_embs, flag, y_normalized


class HalfDegreeExtrapolation(Dataset):
    # for spatial extrapolation only, only do the inference using trained model
    def __init__(self, config, year):
        self.config = config
        self.year = year

        data_dir = '../../data_processed/spatial_0.5deg/'
        self.x_data = torch.tensor(np.load(f'{data_dir}input_alphaearth_{self.year}.npy'), dtype=torch.float32)

        self.x_mean = None
        self.x_std = None
        
        print(f"Loaded extrapolation dataset with {len(self.x_data)} grid points.")

    def __len__(self):
        return len(self.x_data)

    def __getitem__(self, idx):
        assert self.x_mean is not None and self.x_std is not None, "Normalization stats not set. Please set mean/std first."
        x_raw = self.x_data[idx]
        x_features = x_raw[:, :20]  #
        x_alphaearth = x_raw[:, 20:]  # [64]
        # print(x_alphaearth.shape)
        # exit()

        pixel_embs = x_alphaearth[0].unsqueeze(0).expand(9, -1)  # [9, 64], same alphaearth for all pixels since 0.5deg is much coarser
        x_normalized = (x_features - self.x_mean) / self.x_std
        
        all_years_embs = torch.zeros((8, 9, 64), dtype=torch.float32)  # not used in extrapolation
        flag = torch.tensor(False, dtype=torch.bool)  # not used in extrapolation
        return x_normalized[:, 3:], pixel_embs, all_years_embs, flag
