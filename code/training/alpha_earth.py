import torch
import torch.nn as nn

class Base_LSTM(nn.Module):
    def __init__(self, configs):
        super().__init__()
        self.lstm = nn.LSTM(configs.input_size, configs.hidden_size, num_layers=3, batch_first=True, dropout=0.2)
        # self.head = nn.Sequential(
        #     nn.Linear(configs.hidden_size, configs.hidden_size // 4),
        #     nn.GELU(),
        #     nn.Linear(configs.hidden_size // 4, configs.output_size)
        # )
        self.head = nn.Linear(configs.hidden_size, configs.output_size)
    def forward(self, x):
        out, _ = self.lstm(x)
        pred = self.head(out).squeeze(-1)
        return out, pred

class LSTM_AlphaEarth_v2(nn.Module):
    def __init__(self, configs, use_spatial_attn=True):
        super().__init__()
        self.use_spatial_attn = use_spatial_attn
        emb_dim = 64
        hidden = configs.hidden_size
        
        if use_spatial_attn:
            self.spatial_attn = nn.MultiheadAttention(emb_dim, num_heads=4, batch_first=True, dropout=0.2)
            self.norm = nn.LayerNorm(emb_dim)
        
        self.encoder = nn.Sequential(
            nn.Linear(configs.input_size + emb_dim, hidden),
            nn.Dropout(p=0.2),
            nn.GELU(),
            nn.Linear(hidden, hidden),
            nn.Dropout(p=0.2),
        )
        self.lstm = nn.LSTM(hidden, hidden, num_layers=3, batch_first=True, dropout=0.2)
        self.head = nn.Linear(hidden, configs.output_size)

        self.yearly_query_proj = nn.Linear(configs.input_size, emb_dim)
        self.query_proj = nn.Linear(configs.input_size + emb_dim, emb_dim)
        self.year_infiller = nn.MultiheadAttention(emb_dim, num_heads=8, batch_first=True, dropout=0.2)
        self.year_norm = nn.LayerNorm(emb_dim)
        self.out_dropout = nn.Dropout(p=0.2)
    
    def forward(self, x_features, pixel_embs, all_years_embs, flag=torch.tensor([False])):
        """
        x_features: [B, T, input_size]
        hidden_states: [B, T, hidden_size]
        pixel_embs: [B, 9, 64]
        all_years_embs: [B, 8, 9, 64]
        flag: [B] - indicates which samples have missing year embeddings
        """
        pixel_embs = pixel_embs.clone()
        if flag.any():
            sub_pixel_embs = pixel_embs[flag]  # [B_sub, 9, 64]
            sub_all_years_embs = all_years_embs[flag]  # [B_sub, 8, 9, 64]
            M, K, N, D = sub_all_years_embs.shape  # [B, 8, 9, 64]

            # environmental drivers as query
            query = x_features[flag].mean(dim=1)  # [B_sub, input_size]
            query = self.yearly_query_proj(query).unsqueeze(1).expand(-1, 9, -1).reshape(M * N, 1, D)  # [B_sub*9, 1, 64]

            # query = sub_pixel_embs.reshape(M * N, 1, D)  # [B_sub*9, 1, 64]
            kv = sub_all_years_embs.permute(0, 2, 1, 3).reshape(M * N, K, D)  # [B_sub*9, 8, 64]
            sub_pixel_embs, yearly_attn_weight = self.year_infiller(query, kv, kv)  # [B_sub*9, 64]
            sub_pixel_embs = sub_pixel_embs.reshape(M, N, D)  # [B_sub, 9, 64]
            sub_pixel_embs = self.year_norm(self.out_dropout(sub_pixel_embs))
            pixel_embs[flag] = sub_pixel_embs


        if self.use_spatial_attn:
            center_emb = pixel_embs[:, 4, :]  # [B, 64]
            env_feat = x_features.mean(dim=1)  # [B, input_size]
            q = self.query_proj(torch.cat([env_feat, center_emb], dim=-1))  # [B, emb_dim]
            q = q.unsqueeze(1) # [B, 1, emb_dim]
            emb, attn_weight = self.spatial_attn(q, pixel_embs, pixel_embs)
            emb = self.norm(emb.squeeze(1))  # [B, 64]
            emb_mean = pixel_embs.mean(dim=1)
            emb = 0.5 * emb + 0.5 * emb_mean  # simple fusion of attention and mean pooling
        else:
            emb = pixel_embs.mean(dim=1)  # [B, 64] baseline: mean pooling
        
        T = x_features.shape[1]
        emb_seq = emb.unsqueeze(1).expand(-1, T, -1)
        x = torch.cat([x_features, emb_seq], dim=-1)
        
        x = self.encoder(x)
        out, _ = self.lstm(x)
        pred = self.head(out).squeeze(-1)
        return out, pred


class LSTM_AlphaEarth_v3(nn.Module):
    def __init__(self, configs, use_spatial_attn=True):
        super().__init__()
        self.use_spatial_attn = use_spatial_attn
        emb_dim = 64
        self.driver_dim = configs.input_size
        hidden = configs.hidden_size

        if use_spatial_attn:
            self.spatial_attn = nn.MultiheadAttention(
                emb_dim, num_heads=4, batch_first=True, dropout=0.2
            )
            self.norm = nn.LayerNorm(emb_dim)

        self.encoder = nn.Sequential(
            nn.Linear(1 + emb_dim, hidden),
            nn.Dropout(p=0.2),
            nn.GELU(),
            nn.Linear(hidden, hidden),
            nn.Dropout(p=0.2),
        )
        self.lstm = nn.LSTM(
            hidden,
            hidden,
            num_layers=3,
            batch_first=True,
            dropout=0.2,
        )
        self.head = nn.Linear(hidden, configs.output_size)

        # At initialization raw_residual=0, hence final_prediction=Base exactly.
        nn.init.zeros_(self.head.weight)
        nn.init.zeros_(self.head.bias)

    def forward(self, base_prediction, pixel_embs, drivers=None):
        if pixel_embs.shape[1] == 1:
            emb = pixel_embs[:, 0, :]
        elif self.use_spatial_attn:
            center = pixel_embs.shape[1] // 2
            query = pixel_embs[:, center : center + 1, :]
            emb, _ = self.spatial_attn(query, pixel_embs, pixel_embs)
            emb = self.norm(emb.squeeze(1))
            emb = 0.5 * emb + 0.5 * pixel_embs.mean(dim=1)
        else:
            emb = pixel_embs.mean(dim=1)

        time_steps = base_prediction.shape[1]
        emb_seq = emb.unsqueeze(1).expand(-1, time_steps, -1)
        if drivers is not None:
            x = torch.cat([drivers, base_prediction.unsqueeze(-1), emb_seq], dim=-1)
            x = self.encoder(x)
        else:
            x = torch.cat([base_prediction.unsqueeze(-1), emb_seq], dim=-1)
            x = self.encoder(x)
        out, _ = self.lstm(x)
        raw_residual = self.head(out).squeeze(-1)
        return out, raw_residual


class LSTM_AlphaEarth_v4(nn.Module):
    def __init__(self, configs, use_spatial_attn=True):
        super().__init__()
        self.use_spatial_attn = use_spatial_attn
        emb_dim = 64
        hidden = configs.hidden_size
        self.driver_dim = configs.input_size

        if use_spatial_attn:
            self.spatial_attn = nn.MultiheadAttention(
                emb_dim, num_heads=4, batch_first=True, dropout=0.2
            )
            self.norm = nn.LayerNorm(emb_dim)

        self.encoder = nn.Sequential(
            nn.Linear(self.driver_dim, hidden),
            nn.Dropout(0.2),
            nn.GELU(),
            nn.Linear(hidden, hidden),
            nn.Dropout(0.2),
        )

        self.condition = nn.Linear(emb_dim, hidden * 2)
        nn.init.zeros_(self.condition.weight)
        nn.init.zeros_(self.condition.bias)

        self.lstm = nn.LSTM(
            hidden,
            hidden,
            num_layers=3,
            batch_first=True,
            dropout=0.2,
        )

        self.head = nn.Linear(hidden, configs.output_size)
        nn.init.zeros_(self.head.weight)
        nn.init.zeros_(self.head.bias)

    def forward(self, pixel_embs, drivers):
        if pixel_embs.shape[1] == 1:
            emb = pixel_embs[:, 0, :]
        elif self.use_spatial_attn:
            center = pixel_embs.shape[1] // 2
            query = pixel_embs[:, center:center + 1, :]
            emb, _ = self.spatial_attn(query, pixel_embs, pixel_embs)
            emb = self.norm(emb.squeeze(1))
            emb = 0.5 * emb + 0.5 * pixel_embs.mean(dim=1)
        else:
            emb = pixel_embs.mean(dim=1)


        x = drivers
        x = self.encoder(x)

        gamma, beta = self.condition(emb).chunk(2, dim=-1)
        gamma = torch.tanh(gamma).unsqueeze(1)
        beta = beta.unsqueeze(1)

        x = x * (1 + gamma) + beta

        out, _ = self.lstm(x)
        final_out = self.head(out).squeeze(-1)

        return out, final_out