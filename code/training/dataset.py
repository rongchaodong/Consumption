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


class ChamberAllDataset(Dataset):
    def __init__(self, config, mode='train'):
        self.config = config
        self.mode = mode
        
        data_dir = '../../data_processed/chamber/all/'
        
        if mode == 'train':
            self.x_data = torch.tensor(np.load(f'{data_dir}train_data_x.npy'), dtype=torch.float32)
            self.y_data = torch.tensor(np.load(f'{data_dir}train_data_y.npy'), dtype=torch.float32)
        elif mode == 'test':
            self.x_data = torch.tensor(np.load(f'{data_dir}test_data_x.npy'), dtype=torch.float32)
            self.y_data = torch.tensor(np.load(f'{data_dir}test_data_y.npy'), dtype=torch.float32)
        self.mean_vals = None
        self.std_vals = None

        self.y_mean = np.nanmean(self.y_data, axis=(0))
        self.y_std = np.nanstd(self.y_data, axis=(0))

        if mode == 'train':
            self.mean_vals = np.nanmean(self.x_data, axis=(0, 1))
            self.std_vals = np.nanstd(self.x_data, axis=(0, 1))
            print("mean vals:", self.mean_vals)
            print("std vals:", self.std_vals)

            # self.y_mean = np.nanmean(self.y_data, axis=(0, 1))
            # self.y_std = np.nanstd(self.y_data, axis=(0, 1))
            # print("y mean vals:", self.y_mean)
            # print("y std vals:", self.y_std)
            # # exit()
        
        print(f"Loaded chamber all {mode} dataset with {len(self.x_data)} samples.")

    def __len__(self):
        return len(self.y_data)

    def __getitem__(self, idx):
        x_raw = self.x_data[idx]
        y_raw = self.y_data[idx]
        
        x_normalized = (x_raw - self.mean_vals) / self.std_vals
        # y_normalized = (y_raw - self.y_mean) / self.y_std
        # x_normalized = x_raw
        y_normalized = y_raw
        
        return x_normalized, y_normalized