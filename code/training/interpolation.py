import torch
import torch.nn as nn
from model import LSTM, Transformer, iTransformer, Pyraformer, TSMixer, TimeMixer, PatchTST, P_sLSTM, DUET
import config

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
        # batch_X shape: (Batch, 10, 12, 21)
        # 0: Lat, 1: Lon, 14: PREC, 16: TAIR

        sim_X = batch_X[:, :9, :, :]      # (B, 9, 12, 21)
        obs_X = batch_X[:, 9, :, :]       # (B, 12, 21)
        center_sim_X = sim_X[:, 4, :, :]  # (B, 12, 21)
        
        sim_latlon = sim_X[:, :, :, 0:2]  # (B, 9, 12, 2)
        obs_latlon = obs_X[:, :, 0:2].unsqueeze(1).expand(-1, 9, -1, -1) 
        
        sim_tair = sim_X[:, :, :, 16]     # (B, 9, 12)
        obs_tair = obs_X[:, :, 16]        # (B, 12)
        sim_prec = sim_X[:, 4, :, 14]     # (B, 12)
        
        valid_mask = ~torch.isnan(obs_tair) # (B, 12)
        
        safe_obs_tair = torch.where(valid_mask, obs_tair, center_sim_X[:, :, 16])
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
        
        center_prec = center_sim_X[:, :, 14]
        final_prec = torch.where(valid_mask, interp_prec, center_prec) # (B, 12)
        
        final_X = center_sim_X.clone()           
        final_X[:, :, 0:2] = obs_X[:, :, 0:2]    
        final_X[:, :, 16] = safe_obs_tair        
        final_X[:, :, 14] = final_prec          
        
        return final_X


class Interpolation(nn.Module):
    def __init__(self):
        super().__init__()
        self.interpolator = SpatialTAIRInterpolator(hidden_dim=32)

        # method 1: use LSTM for prediction
        self.lstm = LSTM(config)

        # method 2: use a pretrained model to do the prediction and loss is calculated based on the prediction and the real value, then backpropagate the loss to the interpolation module. 
        self.pretrained_model = LSTM(config)
        model_path = '..\model_save\lstm\TEM_base.pth'
        self.pretrained_model.load_state_dict(torch.load(model_path, map_location=config.device, weights_only=True))
        
        # freeze the pretrained model parameters
        for param in self.pretrained_model.parameters():
            param.requires_grad = True
        
        self.pretrained_model.train()

    def forward(self, batch_X):
        final_X = self.interpolator(batch_X) # (B, 10, 12, 21) -> (B, 12, 21) 
        
        # _, prediction = self.lstm(final_X[:, :, 2:21]) # remove lat and lon for pretrained prediction

        _ , prediction = self.pretrained_model(final_X[:, :, 2:21])

        
        return final_X, prediction