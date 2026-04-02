import torch
import torch.nn as nn

class TemporalEmbeddingInfiller(nn.Module):
    def __init__(self, emb_dim=64, n_heads=4, year_range=(1950, 2030)):
        super().__init__()
        self.year_embed = nn.Embedding(year_range[1] - year_range[0], emb_dim)
        self.year_offset = year_range[0]
        self.cross_attn = nn.MultiheadAttention(emb_dim, n_heads, batch_first=True)
        self.norm = nn.LayerNorm(emb_dim)
        
    def forward(self, target_years, known_years, known_embs):
        """
        target_years: [B] — 要预测的年份
        known_years: [B, K] — 已知年份 (K个)
        known_embs: [B, K, 64] — 已知embedding
        """
        q = self.year_embed(target_years - self.year_offset).unsqueeze(1)  # [B,1,D]
        k_time = self.year_embed(known_years - self.year_offset)  # [B,K,D]
        
        # Key融合时间信息和embedding信息
        kv = k_time + known_embs  # [B,K,D]
        
        out, attn_weights = self.cross_attn(q, kv, known_embs)  # value还是原始embedding
        return self.norm(out.squeeze(1))  # [B, 64]


class SpatialAttentionPooling(nn.Module):
    def __init__(self, emb_dim=64, n_heads=4):
        super().__init__()
        # 可学习的"chamber query"——代表chamber想关注什么
        self.chamber_query = nn.Parameter(torch.randn(1, 1, emb_dim))
        self.cross_attn = nn.MultiheadAttention(emb_dim, n_heads, batch_first=True)
        self.pos_encoder = nn.Linear(2, emb_dim)  # 像素相对位置编码
        self.norm = nn.LayerNorm(emb_dim)
        
    def forward(self, pixel_embs, pixel_positions):
        """
        pixel_embs: [B, N_pixels, 64] — 网格内所有像素的embedding
        pixel_positions: [B, N_pixels, 2] — 每个像素相对于chamber中心的(dx, dy)
        """
        B = pixel_embs.shape[0]
        pos_enc = self.pos_encoder(pixel_positions)  # [B, N, D]
        kv = pixel_embs + pos_enc  # 融合位置信息
        
        q = self.chamber_query.expand(B, -1, -1)  # [B, 1, D]
        out, attn_weights = self.cross_attn(q, kv, pixel_embs)
        return self.norm(out.squeeze(1)), attn_weights  # [B, 64], [B, 1, N]


class LSTM_AlphaEarth_v2(nn.Module):
    def __init__(self, configs, use_spatial_attn=False):
        super().__init__()
        self.use_spatial_attn = use_spatial_attn
        emb_dim = 64
        hidden = configs.hidden_size
        
        if use_spatial_attn:
            # 后续实验用
            self.spatial_attn = nn.MultiheadAttention(emb_dim, num_heads=4, batch_first=True)
            self.norm = nn.LayerNorm(emb_dim)
        
        self.encoder = nn.Sequential(
            nn.Linear(configs.input_size + emb_dim, hidden * 2),
            nn.GELU(),
            nn.Linear(hidden * 2, hidden)
        )
        self.lstm = nn.LSTM(hidden, hidden, num_layers=3, batch_first=True)
        self.head = nn.Sequential(
            nn.Linear(hidden, hidden // 4),
            nn.GELU(),
            nn.Linear(hidden // 4, configs.output_size)
        )

        self.query_proj = nn.Linear(configs.input_size + emb_dim, emb_dim)
    
    def forward(self, x_features, pixel_embs):
        """
        x_features: [B, T, input_size]
        pixel_embs: [B, 9, 64]
        """
        if self.use_spatial_attn:
            center_emb = pixel_embs[:, 4, :]  # [B, 64]
            env_feat = x_features.mean(dim=1)  # [B, input_size]
            q = self.query_proj(torch.cat([env_feat, center_emb], dim=-1))  # [B, emb_dim]
            q = q.unsqueeze(1) # [B, 1, emb_dim]
            emb, attn_weight = self.spatial_attn(q, pixel_embs, pixel_embs)
            emb = self.norm(emb.squeeze(1))  # [B, 64]
        else:
            emb = pixel_embs.mean(dim=1)  # [B, 64] baseline: mean pooling
        
        T = x_features.shape[1]
        emb_seq = emb.unsqueeze(1).expand(-1, T, -1)
        x = torch.cat([x_features, emb_seq], dim=-1)
        
        x = self.encoder(x)
        out, _ = self.lstm(x)
        pred = self.head(out).squeeze(-1)
        return out, pred