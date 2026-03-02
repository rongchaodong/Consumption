import torch
import torch.nn as nn
from model import LSTM, Transformer, iTransformer, Pyraformer, TSMixer, TimeMixer, PatchTST, P_sLSTM, DUET
import config
from INR import FourierFeatureMLP
import numpy as np

config = config.Config()

class SpatialTAIRInterpolator(nn.Module):
    def __init__(self, hidden_dim=32):
        super().__init__()
        self.attention_mlp = nn.Sequential(
            nn.Linear(3, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, 1)
        )

        self.prec_scale = nn.Parameter(torch.ones(1, 12))

    def forward(self, batch_X):
        # batch_X shape: (Batch, 10, 12, 22)
        # 0: Lat, 1: Lon, 15: PREC, 17: TAIR

        sim_X = batch_X[:, :9, :, :]      # (B, 9, 12, 22)
        obs_X = batch_X[:, 9, :, :]       # (B, 12, 22)
        center_sim_X = sim_X[:, 4, :, :]  # (B, 12, 22)
        
        sim_latlon = sim_X[:, :, :, 0:2]  # (B, 9, 12, 2)
        obs_latlon = obs_X[:, :, 0:2].unsqueeze(1).expand(-1, 9, -1, -1) 
        
        sim_tair = sim_X[:, :, :, 17]     # (B, 9, 12)
        obs_tair = obs_X[:, :, 17]        # (B, 12)
        sim_prec = sim_X[:, 4, :, 15]     # (B, 12)
        
        valid_mask = ~torch.isnan(obs_tair) # (B, 12)
        
        safe_obs_tair = torch.where(valid_mask, obs_tair, center_sim_X[:, :, 17])
        safe_obs_tair_expanded = safe_obs_tair.unsqueeze(1).expand(-1, 9, -1) # (B, 9, 12)
        
        delta_latlon = obs_latlon - sim_latlon
        delta_tair = safe_obs_tair_expanded - sim_tair
        
        # spatial and numerical relationships
        tair_input = torch.cat([delta_latlon, delta_tair.unsqueeze(-1)], dim=-1)
        
        tair_relation = self.attention_mlp(tair_input).squeeze(-1) # (B, 9, 12)

        tair_offset = tair_relation.mean(dim=1) # (B, 12)
        
        # core: interp = offset * scale + sim
        interp_prec = (tair_offset * self.prec_scale) + sim_prec # (B, 12)

        # interp_prec = torch.relu(interp_prec) # ensure non-negative precipitation
        
        center_prec = center_sim_X[:, :, 15]
        final_prec = torch.where(valid_mask, interp_prec, center_prec) # (B, 12)
        
        final_X = center_sim_X.clone()           
        final_X[:, :, 0:3] = obs_X[:, :, 0:3]    
        final_X[:, :, 17] = safe_obs_tair        
        final_X[:, :, 15] = final_prec          
        
        return final_X


class Interpolation(nn.Module):
    def __init__(self):
        super().__init__()
        self.interpolator = SpatialTAIRInterpolator(hidden_dim=32)

        # method 1: use LSTM for prediction
        self.lstm = LSTM(config)

        # method 2: use a pretrained model to do the prediction and loss is calculated based on the prediction and the real value, then backpropagate the loss to the interpolation module. TODO: need to retrain the pretrained model 
        self.pretrained_model = LSTM(config)
        model_path = '..\model_save\lstm\TEM_base.pth'
        self.pretrained_model.load_state_dict(torch.load(model_path, map_location=config.device, weights_only=True))

        # method 3: INR
        self.inr_model = FourierFeatureMLP(
            in_features=4,       
            hidden_features=256, 
            hidden_layers=4, 
            out_features=2, 
            mapping_size=128, 
            scale=10.0            
        ).to(config.device)
        model_path = 'best_inr_fourier_mlp.pth'
        self.inr_model.load_state_dict(torch.load(model_path, map_location=config.device, weights_only=True))
        
        # freeze the pretrained model parameters
        for param in self.pretrained_model.parameters():
            param.requires_grad = True
        
        for param in self.inr_model.parameters():
            param.requires_grad = False
        
        self.inr_model.eval()
        
        self.pretrained_model.train()

    def forward(self, batch_X):
        final_naive_X = self.interpolator(batch_X) # (B, 10, 12, 22) -> (B, 12, 22) 
        
        # _, prediction = self.lstm(final_naive_X[:, :, 3:22]) # remove lat and lon for pretrained prediction
        final_X = final_naive_X.clone()
        _ , prediction = self.pretrained_model(final_X[:, :, 3:22])

        # inr_x = self.inr_data_process(batch_X.clone()) # (B, 12, 4)
        # inr_prediction = self.inr_model(inr_x) # (B, 12, 2)

        # mean = [76.13058849, 7.12832715]
        # std = [89.70062584, 16.44352532]
        # # check tair with groudtruth
        # # inr_prediction_tair = inr_prediction[:, :, 0] * std[1] + mean[1]
        # inr_prediction_prec = inr_prediction[:, :, 1] * std[0] + mean[0]
    
        
        # mask = ~torch.isnan(batch_X[:, 9, :, :][:, :, 17]) # TAIR valid mask
        # inr_prediction_prec_masked = inr_prediction_prec[mask]
        
        # center_prec = batch_X[:, 4, :, :][:, :, 15].clone() # SIM PREC (B, 12)
        # final_prec = torch.where(mask, inr_prediction_prec, center_prec) # (B, 12)
        # final_tair = torch.where(mask, batch_X[:, 9, :, :][:, :, 17].clone(), batch_X[:, 4, :, :][:, :, 17].clone()) # (B, 12)
        
        # final_X = batch_X[:, 4, :, :].clone()           
        # final_X[:, :, 0:3] = batch_X[:, 9, :, :][:, :, 0:3].clone()    
        # final_X[:, :, 17] = final_tair        
        # final_X[:, :, 15] = final_prec    

        # _, prediction = self.lstm(final_X[:, :, 3:22]) # (B, 12, 19) -> (B, 12, 1)

        # if inr_prediction_prec_masked.numel() > 0:
        #     print("----"*5)
        #     print("INR PREC:\n", inr_prediction_prec[mask])
        #     print("naive interpolation PREC:\n", final_naive_X[:, :, 15][mask])
        #     print('center sim PREC:\n', batch_X[:, 4, :, :][:, :, 15][mask])
        #     print("----"*5)
        #     print("final TAIR:\n", final_X[:, :, 17])
        #     print("final PREC:\n", final_X[:, :, 15])
        #     exit()
            
        
        return final_X, prediction
    
    def inr_data_process(self, batch_X):
        # batch_X shape: (Batch, 10, 12, 21)
        obs_X = batch_X[:, 9, :, :]       # (B, 12, 21)

        lat = obs_X[:, :, 0]       # (B, 12)
        lon = obs_X[:, :, 1]       # (B, 12)
        year = obs_X[:, :, 2]     # (B, 12)
        # print(lat)
        # print(lon)
        # print(year)
        month = torch.arange(1, 13).unsqueeze(0).expand(batch_X.shape[0], -1).to(batch_X.device) # (B, 12)

        lat_norm, lon_norm, year_norm, month_norm = self.inr_get_normalization_params(lat, lon, year, month)

        inr_input = torch.stack([lat_norm, lon_norm, year_norm, month_norm], dim=-1) # (B, 12, 4)

        return inr_input
    

    def inr_get_normalization_params(self, lat, lon, year, month):
        # configs are defined in the preprocessing of INR dataset
        lat_min, lat_max = -89.5, 90.0
        lon_min, lon_max = -180.0, 179.5
        year_min, year_max = 1979.0, 2020.0
        month_min, month_max = 1.0, 12.0

        lat_norm = (lat - lat_min) / (lat_max - lat_min) * 2.0 - 1.0
        lon_norm = (lon - lon_min) / (lon_max - lon_min) * 2.0 - 1.0
        year_norm = (year - year_min) / (year_max - year_min) * 2.0 - 1.0
        month_norm = (month - month_min) / (month_max - month_min) * 2.0 - 1.0

        return lat_norm, lon_norm, year_norm, month_norm