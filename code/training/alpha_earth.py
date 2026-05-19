import torch
import torch.nn as nn

class TemporalEmbeddingInfiller(nn.Module):
    def __init__(self, emb_dim=64, n_heads=4, year_range=(1950, 2030)):
        super().__init__()
        self.year_embed = nn.Embedding(year_range[1] - year_range[0], emb_dim)
        self.year_offset = year_range[0]
        self.cross_attn = nn.MultiheadAttention(emb_dim, n_heads, batch_first=True)
        self.norm = nn.LayerNorm(emb_dim)

        # get 17-25 year embedding
        
    def forward(self, target_years, known_years, known_embs):
        """
        target_years: [B] — years to predict
        known_years: [B, K] — known years (K years)
        known_embs: [B, K, 64] — known embeddings
        """
        q = self.year_embed(target_years - self.year_offset).unsqueeze(1)  # [B,1,D]
        k_time = self.year_embed(known_years - self.year_offset)  # [B,K,D]
        
        # Key fuses temporal and embedding information
        kv = k_time + known_embs  # [B,K,D]
        
        out, attn_weights = self.cross_attn(q, kv, known_embs)  # value is still the original embedding
        return self.norm(out.squeeze(1))  # [B, 64]

class Base_LSTM(nn.Module):
    def __init__(self, configs):
        super().__init__()
        self.lstm = nn.LSTM(configs.input_size, configs.hidden_size, num_layers=3, batch_first=True, dropout=0.2)
        self.head = nn.Sequential(
            nn.Linear(configs.hidden_size, configs.hidden_size // 4),
            nn.GELU(),
            nn.Linear(configs.hidden_size // 4, configs.output_size)
        )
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
            self.spatial_attn = nn.MultiheadAttention(emb_dim, num_heads=4, batch_first=True)
            self.norm = nn.LayerNorm(emb_dim)
        
        self.encoder = nn.Sequential(
            nn.Linear(configs.hidden_size + emb_dim, hidden),
            nn.GELU(),
            nn.Linear(hidden, hidden)
        )
        self.lstm = nn.LSTM(hidden, hidden, num_layers=3, batch_first=True, dropout=0.2)
        self.head = nn.Sequential(
            nn.Linear(hidden, hidden // 4),
            nn.GELU(),
            nn.Linear(hidden // 4, configs.output_size)
        )

        self.yearly_query_proj = nn.Linear(configs.input_size, emb_dim)
        self.query_proj = nn.Linear(configs.input_size + emb_dim, emb_dim)
        self.year_infiller = nn.MultiheadAttention(emb_dim, num_heads=8, batch_first=True)
        self.year_norm = nn.LayerNorm(emb_dim)
    
    def forward(self, x_features, hidden_states, pixel_embs, all_years_embs, flag=torch.tensor([False])):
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
            sub_pixel_embs = self.year_norm(sub_pixel_embs)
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
        x = torch.cat([hidden_states, emb_seq], dim=-1)
        
        x = self.encoder(x)
        out, _ = self.lstm(x)
        pred = self.head(out).squeeze(-1)
        return out, pred