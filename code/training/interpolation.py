import torch
import torch.nn as nn
from model import LSTM, Transformer, iTransformer, Pyraformer, TSMixer, TimeMixer, PatchTST, P_sLSTM, DUET
import config

config = config.Config()

class SpatialTAIRInterpolator(nn.Module):
    def __init__(self, hidden_dim=16):
        super().__init__()
        self.attention_mlp = nn.Sequential(
            nn.Linear(3, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, 1)
        )

        self.prec_scale = nn.Parameter(torch.ones(1, 12))

    def forward(self, batch_X):
        # batch_X shape: (Batch, 10, 12, 19)
        # 0: Lat, 1: Lon, 13: PREC, 15: TAIR

        sim_X = batch_X[:, :9, :, :]      # (B, 9, 12, 19)
        obs_X = batch_X[:, 9, :, :]       # (B, 12, 19)
        center_sim_X = sim_X[:, 4, :, :]  # (B, 12, 19)
        
        sim_latlon = sim_X[:, :, :, 0:2]  # (B, 9, 12, 2)
        obs_latlon = obs_X[:, :, 0:2].unsqueeze(1).expand(-1, 9, -1, -1) 
        
        sim_tair = sim_X[:, :, :, 15]     # (B, 9, 12)
        obs_tair = obs_X[:, :, 15]        # (B, 12)
        sim_prec = sim_X[:, :, :, 13]     # (B, 9, 12)
        
        valid_mask = ~torch.isnan(obs_tair) # (B, 12)
        
        safe_obs_tair = torch.where(valid_mask, obs_tair, center_sim_X[:, :, 15])
        safe_obs_tair_expanded = safe_obs_tair.unsqueeze(1).expand(-1, 9, -1) # (B, 9, 12)
        
        delta_latlon = obs_latlon - sim_latlon                 # 空间关系 (B, 9, 12, 2)
        delta_tair = safe_obs_tair_expanded - sim_tair         # 数值关系 (B, 9, 12)
        
        # 拼成 (B, 9, 12, 3) 准备送入 MLP
        attn_input = torch.cat([delta_latlon, delta_tair.unsqueeze(-1)], dim=-1)
        
        # 4. Attention 权重计算与 PREC 插值
        attn_logits = self.attention_mlp(attn_input).squeeze(-1) # (B, 9, 12)
        # 在 9 个格点的维度(dim=1)上做 Softmax，保证权重和为1
        attn_weights = torch.softmax(attn_logits, dim=1)         # (B, 9, 12)
        
        # 加权求和：得到位于极值范围内的预测 PREC
        interp_prec = torch.sum(attn_weights * sim_prec, dim=1)  # (B, 12)
        interp_prec = interp_prec * self.prec_scale
        
        # 5. 结合 Mask，处理 TAIR 缺失的月份
        # 如果 TAIR 是 NaN (valid_mask 为 False)，就直接拿中心格点的 PREC
        center_prec = center_sim_X[:, :, 13]
        final_prec = torch.where(valid_mask, interp_prec, center_prec) # (B, 12)
        
        final_X = center_sim_X.clone()           
        final_X[:, :, 0:2] = obs_X[:, :, 0:2]    
        final_X[:, :, 15] = safe_obs_tair        
        final_X[:, :, 13] = final_prec          
        
        # if torch.isnan(final_X).any():
        #     print("NaN detected in final_X!")
        #     print("obs_X:", obs_X)
        #     print("sim_X:", center_sim_X)
        #     print("interp_prec:", interp_prec)
        #     print("final_prec:", final_prec)
        #     exit()
        return final_X


class Interpolation(nn.Module):
    def __init__(self):
        super().__init__()
        self.interpolator = SpatialTAIRInterpolator(hidden_dim=16)
        self.lstm = LSTM(config)

    def forward(self, batch_X):
        final_X = self.interpolator(batch_X) # 输入(B, 10, 12, 19) -> 输出(B, 12, 19) 
        
        _, prediction = self.lstm(final_X)

        # if torch.isnan(prediction).any():
        #     if torch.isnan(batch_X).any():
        #         print(batch_X[0, 0, 0, :])
        #         print(batch_X[0, 1, 0, :])
        #         print(batch_X[1, 0, 0, :])
        #         print(batch_X[1, 1, 0, :])
        #         print(batch_X[0, 9, 1, :])
        #     print("NaN detected in prediction!")
        #     print("final_X:", final_X.shape)
        #     print("prediction:", prediction)
        #     exit()
        
        return final_X, prediction