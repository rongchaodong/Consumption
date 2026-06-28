import os
import sys
import types

_BASELINE_DIR = os.path.dirname(__file__)
_TS_LIB_DIR = os.path.join(_BASELINE_DIR, "Time-Series-Library")
_TS_LAYERS_DIR = os.path.join(_TS_LIB_DIR, "layers")
_DUET_DIR = os.path.join(_BASELINE_DIR, "DUET")
for _path in (_BASELINE_DIR, _DUET_DIR, _TS_LIB_DIR, _TS_LAYERS_DIR):
    if _path in sys.path:
        sys.path.remove(_path)
    sys.path.insert(0, _path)

import torch
import torch.nn as nn
from torch.nn.utils import weight_norm
from typing import Tuple

if "reformer_pytorch" not in sys.modules:
    try:
        import reformer_pytorch  # noqa: F401
    except ModuleNotFoundError:
        _reformer_stub = types.ModuleType("reformer_pytorch")

        class _MissingLSHSelfAttention(nn.Module):
            def __init__(self, *args, **kwargs):
                super().__init__()
                raise ModuleNotFoundError("reformer_pytorch is required for LSHSelfAttention")

        _reformer_stub.LSHSelfAttention = _MissingLSHSelfAttention
        sys.modules["reformer_pytorch"] = _reformer_stub

_PROJECT_UTILS_MODULE = sys.modules.pop("utils", None)
try:
    from Transformer_EncDec import Encoder, EncoderLayer
    from SelfAttention_Family import FullAttention, AttentionLayer
    from Embed import DataEmbedding_inverted, PositionalEmbedding
finally:
    if _PROJECT_UTILS_MODULE is not None:
        sys.modules["utils"] = _PROJECT_UTILS_MODULE
    else:
        sys.modules.pop("utils", None)
from einops import rearrange
import torch.nn.functional as F

class LSTM(nn.Module):
    def __init__(self, input_size, hidden_size, num_layers, output_size):
        super(LSTM, self).__init__()
        self.hidden_size = hidden_size
        self.num_layers = num_layers
        self.lstm = nn.LSTM(input_size, hidden_size, num_layers=num_layers, batch_first=True, dropout=0.2)
        self.fc = nn.Linear(hidden_size, output_size)

    def forward(self, x):
        out, _ = self.lstm(x)  
        # final_out = self.head(out)
        final_out = self.fc(out)
        return final_out, final_out.squeeze(-1)


class Transformer(nn.Module):
    def __init__(self, input_size, hidden_size, num_layers, output_size):
        super(Transformer, self).__init__()
        self.embedding = nn.Linear(input_size, hidden_size)
        self.transformer = nn.TransformerEncoder(
            nn.TransformerEncoderLayer(d_model=hidden_size, nhead=4, batch_first=True, dropout=0.2),
            num_layers=num_layers
        )
        self.fc_out = nn.Linear(hidden_size, output_size)

    def make_mask(self, src):
        seq_len = src.shape[1]
        mask = torch.triu(torch.ones(seq_len, seq_len), diagonal=1)
        mask = mask.bool()
        return mask
    
    def forward(self, src):
        # print(src.shape)
        mask = self.make_mask(src).to(src.device)
        src_emb = self.embedding(src) 
        transformer_out = self.transformer(src_emb, mask=mask)
        output = self.fc_out(transformer_out) 
        # print(output.shape) 
        
        return output, output.squeeze(-1)
    
class iTransformer(nn.Module):
    """
    Paper link: https://arxiv.org/abs/2310.06625
    """

    def __init__(self, configs):
        super(iTransformer, self).__init__()
        self.configs = configs
        self.task_name = configs.task_name
        self.seq_len = configs.seq_len
        self.pred_len = configs.pred_len
        self.output_attention = configs.output_attention
        # Embedding
        self.enc_embedding = DataEmbedding_inverted(configs.seq_len, configs.d_model, configs.embed, configs.freq,
                                                    configs.dropout)
        # Encoder
        self.encoder = Encoder(
            [
                EncoderLayer(
                    AttentionLayer(
                        FullAttention(False, configs.factor, attention_dropout=configs.dropout,
                                      output_attention=configs.output_attention), configs.d_model, configs.n_heads),
                    configs.d_model,
                    configs.d_ff,
                    dropout=configs.dropout,
                    activation=configs.activation
                ) for l in range(configs.e_layers)
            ],
            norm_layer=torch.nn.LayerNorm(configs.d_model)
        )
        # Decoder
        if self.task_name == 'long_term_forecast' or self.task_name == 'short_term_forecast':
            self.projection = nn.Linear(
                configs.d_model, configs.pred_len, bias=True)
        # Linear layer
        self.linear = nn.Linear(configs.enc_in, configs.c_out)
        self.relu = nn.ReLU()

    def forward(self,  x):
        # Normalization from Non-stationary Transformer
        _, _, N = x.shape

        # Embedding
        dec_out = self.enc_embedding(x, x_mark=None)
        dec_out, attns = self.encoder(dec_out, attn_mask=None)

        dec_emb = self.projection(dec_out).permute(0, 2, 1)[:, :, :N]
        dec_out = self.linear(dec_emb)
        # dec_out = self.relu(dec_out[:,:,0])
        dec_out = self.relu(dec_out)
        return dec_emb, dec_out[:,:,0]



# implementation of TimeMixer model
from layers.Autoformer_EncDec import series_decomp
from layers.Embed import DataEmbedding_wo_pos
from layers.StandardNorm import Normalize


class DFT_series_decomp(nn.Module):
    """
    Series decomposition block
    """

    def __init__(self, top_k: int = 5):
        super(DFT_series_decomp, self).__init__()
        self.top_k = top_k

    def forward(self, x):
        xf = torch.fft.rfft(x)
        freq = abs(xf)
        freq[0] = 0
        top_k_freq, top_list = torch.topk(freq, k=self.top_k)
        xf[freq <= top_k_freq.min()] = 0
        x_season = torch.fft.irfft(xf)
        x_trend = x - x_season
        return x_season, x_trend


class MultiScaleSeasonMixing(nn.Module):
    """
    Bottom-up mixing season pattern
    """

    def __init__(self, configs):
        super(MultiScaleSeasonMixing, self).__init__()

        self.down_sampling_layers = torch.nn.ModuleList(
            [
                nn.Sequential(
                    torch.nn.Linear(
                        configs.seq_len // (configs.down_sampling_window ** i),
                        configs.seq_len // (configs.down_sampling_window ** (i + 1)),
                    ),
                    nn.GELU(),
                    torch.nn.Linear(
                        configs.seq_len // (configs.down_sampling_window ** (i + 1)),
                        configs.seq_len // (configs.down_sampling_window ** (i + 1)),
                    ),

                )
                for i in range(configs.down_sampling_layers)
            ]
        )

    def forward(self, season_list):

        # mixing high->low
        out_high = season_list[0]
        out_low = season_list[1]
        out_season_list = [out_high.permute(0, 2, 1)]

        for i in range(len(season_list) - 1):
            out_low_res = self.down_sampling_layers[i](out_high)
            out_low = out_low + out_low_res
            out_high = out_low
            if i + 2 <= len(season_list) - 1:
                out_low = season_list[i + 2]
            out_season_list.append(out_high.permute(0, 2, 1))

        return out_season_list


class MultiScaleTrendMixing(nn.Module):
    """
    Top-down mixing trend pattern
    """

    def __init__(self, configs):
        super(MultiScaleTrendMixing, self).__init__()

        self.up_sampling_layers = torch.nn.ModuleList(
            [
                nn.Sequential(
                    torch.nn.Linear(
                        configs.seq_len // (configs.down_sampling_window ** (i + 1)),
                        configs.seq_len // (configs.down_sampling_window ** i),
                    ),
                    nn.GELU(),
                    torch.nn.Linear(
                        configs.seq_len // (configs.down_sampling_window ** i),
                        configs.seq_len // (configs.down_sampling_window ** i),
                    ),
                )
                for i in reversed(range(configs.down_sampling_layers))
            ])

    def forward(self, trend_list):

        # mixing low->high
        trend_list_reverse = trend_list.copy()
        trend_list_reverse.reverse()
        out_low = trend_list_reverse[0]
        out_high = trend_list_reverse[1]
        out_trend_list = [out_low.permute(0, 2, 1)]

        for i in range(len(trend_list_reverse) - 1):
            out_high_res = self.up_sampling_layers[i](out_low)
            out_high = out_high + out_high_res
            out_low = out_high
            if i + 2 <= len(trend_list_reverse) - 1:
                out_high = trend_list_reverse[i + 2]
            out_trend_list.append(out_low.permute(0, 2, 1))

        out_trend_list.reverse()
        return out_trend_list


class PastDecomposableMixing(nn.Module):
    def __init__(self, configs):
        super(PastDecomposableMixing, self).__init__()
        self.seq_len = configs.seq_len
        self.pred_len = configs.pred_len
        self.down_sampling_window = configs.down_sampling_window

        self.layer_norm = nn.LayerNorm(configs.d_model)
        self.dropout = nn.Dropout(configs.dropout)
        self.channel_independence = configs.channel_independence

        if configs.decomp_method == 'moving_avg':
            self.decompsition = series_decomp(configs.moving_avg)
        elif configs.decomp_method == "dft_decomp":
            self.decompsition = DFT_series_decomp(configs.top_k)
        else:
            raise ValueError('decompsition is error')

        if not configs.channel_independence:
            self.cross_layer = nn.Sequential(
                nn.Linear(in_features=configs.d_model, out_features=configs.d_ff),
                nn.GELU(),
                nn.Linear(in_features=configs.d_ff, out_features=configs.d_model),
            )

        # Mixing season
        self.mixing_multi_scale_season = MultiScaleSeasonMixing(configs)

        # Mxing trend
        self.mixing_multi_scale_trend = MultiScaleTrendMixing(configs)

        self.out_cross_layer = nn.Sequential(
            nn.Linear(in_features=configs.d_model, out_features=configs.d_ff),
            nn.GELU(),
            nn.Linear(in_features=configs.d_ff, out_features=configs.d_model),
        )

    def forward(self, x_list):
        length_list = []
        for x in x_list:
            _, T, _ = x.size()
            length_list.append(T)

        # Decompose to obtain the season and trend
        season_list = []
        trend_list = []
        for x in x_list:
            season, trend = self.decompsition(x)
            if not self.channel_independence:
                season = self.cross_layer(season)
                trend = self.cross_layer(trend)
            season_list.append(season.permute(0, 2, 1))
            trend_list.append(trend.permute(0, 2, 1))

        # bottom-up season mixing
        out_season_list = self.mixing_multi_scale_season(season_list)
        # top-down trend mixing
        out_trend_list = self.mixing_multi_scale_trend(trend_list)

        out_list = []
        for ori, out_season, out_trend, length in zip(x_list, out_season_list, out_trend_list,
                                                      length_list):
            out = out_season + out_trend
            if self.channel_independence:
                out = ori + self.out_cross_layer(out)
            out_list.append(out[:, :length, :])
        return out_list


class TimeMixer(nn.Module):

    def __init__(self, configs):
        super(TimeMixer, self).__init__()
        self.configs = configs
        self.task_name = configs.task_name
        self.seq_len = configs.seq_len
        self.pred_len = configs.pred_len
        self.down_sampling_window = configs.down_sampling_window
        self.channel_independence = configs.channel_independence
        self.pdm_blocks = nn.ModuleList([PastDecomposableMixing(configs)
                                         for _ in range(configs.e_layers)])

        self.preprocess = series_decomp(configs.moving_avg)
        self.enc_in = configs.enc_in

        if self.channel_independence:
            self.enc_embedding = DataEmbedding_wo_pos(1, configs.d_model, configs.embed, configs.freq,
                                                      configs.dropout)
        else:
            self.enc_embedding = DataEmbedding_wo_pos(configs.enc_in, configs.d_model, configs.embed, configs.freq,
                                                      configs.dropout)

        self.layer = configs.e_layers

        self.normalize_layers = torch.nn.ModuleList(
            [
                Normalize(self.configs.enc_in, affine=True, non_norm=True if configs.use_norm == 0 else False)
                for i in range(configs.down_sampling_layers + 1)
            ]
        )

        if self.task_name == 'long_term_forecast' or self.task_name == 'short_term_forecast':
            self.predict_layers = torch.nn.ModuleList(
                [
                    torch.nn.Linear(
                        configs.seq_len // (configs.down_sampling_window ** i),
                        configs.pred_len,
                    )
                    for i in range(configs.down_sampling_layers + 1)
                ]
            )

            if self.channel_independence:
                self.projection_layer = nn.Linear(
                    configs.d_model, 1, bias=True)
            else:
                self.projection_layer = nn.Linear(
                    configs.d_model, configs.c_out, bias=True)

                self.out_res_layers = torch.nn.ModuleList([
                    torch.nn.Linear(
                        configs.seq_len // (configs.down_sampling_window ** i),
                        configs.seq_len // (configs.down_sampling_window ** i),
                    )
                    for i in range(configs.down_sampling_layers + 1)
                ])

                self.regression_layers = torch.nn.ModuleList(
                    [
                        torch.nn.Linear(
                            configs.seq_len // (configs.down_sampling_window ** i),
                            configs.pred_len,
                        )
                        for i in range(configs.down_sampling_layers + 1)
                    ]
                )
        self.final_layer = nn.Linear(configs.enc_in, configs.c_out)


    def out_projection(self, dec_out, i, out_res):
        dec_out = self.projection_layer(dec_out)
        out_res = out_res.permute(0, 2, 1)
        out_res = self.out_res_layers[i](out_res)
        out_res = self.regression_layers[i](out_res).permute(0, 2, 1)
        dec_out = dec_out + out_res
        return dec_out

    def pre_enc(self, x_list):
        if self.channel_independence:
            return (x_list, None)
        else:
            out1_list = []
            out2_list = []
            for x in x_list:
                x_1, x_2 = self.preprocess(x)
                out1_list.append(x_1)
                out2_list.append(x_2)
            return (out1_list, out2_list)

    def __multi_scale_process_inputs(self, x_enc, x_mark_enc):
        if self.configs.down_sampling_method == 'max':
            down_pool = torch.nn.MaxPool1d(self.configs.down_sampling_window, return_indices=False)
        elif self.configs.down_sampling_method == 'avg':
            down_pool = torch.nn.AvgPool1d(self.configs.down_sampling_window)
        elif self.configs.down_sampling_method == 'conv':
            padding = 1 if torch.__version__ >= '1.5.0' else 2
            down_pool = nn.Conv1d(in_channels=self.configs.enc_in, out_channels=self.configs.enc_in,
                                  kernel_size=3, padding=padding,
                                  stride=self.configs.down_sampling_window,
                                  padding_mode='circular',
                                  bias=False)
        else:
            return x_enc, x_mark_enc
        # B,T,C -> B,C,T
        x_enc = x_enc.permute(0, 2, 1)

        x_enc_ori = x_enc
        x_mark_enc_mark_ori = x_mark_enc

        x_enc_sampling_list = []
        x_mark_sampling_list = []
        x_enc_sampling_list.append(x_enc.permute(0, 2, 1))
        x_mark_sampling_list.append(x_mark_enc)

        for i in range(self.configs.down_sampling_layers):
            x_enc_sampling = down_pool(x_enc_ori)

            x_enc_sampling_list.append(x_enc_sampling.permute(0, 2, 1))
            x_enc_ori = x_enc_sampling

            if x_mark_enc is not None:
                x_mark_sampling_list.append(x_mark_enc_mark_ori[:, ::self.configs.down_sampling_window, :])
                x_mark_enc_mark_ori = x_mark_enc_mark_ori[:, ::self.configs.down_sampling_window, :]

        x_enc = x_enc_sampling_list
        x_mark_enc = x_mark_sampling_list if x_mark_enc is not None else None

        return x_enc, x_mark_enc

    def future_multi_mixing(self, B, enc_out_list, x_list):
        dec_out_list = []
        if self.channel_independence:
            x_list = x_list[0]
            for i, enc_out in zip(range(len(x_list)), enc_out_list):
                dec_out = self.predict_layers[i](enc_out.permute(0, 2, 1)).permute(
                    0, 2, 1)  # align temporal dimension
                dec_out = self.projection_layer(dec_out)
                dec_out = dec_out.reshape(B, self.configs.c_out, self.pred_len).permute(0, 2, 1).contiguous()
                dec_out_list.append(dec_out)

        else:
            for i, enc_out, out_res in zip(range(len(x_list[0])), enc_out_list, x_list[1]):
                dec_out = self.predict_layers[i](enc_out.permute(0, 2, 1)).permute(
                    0, 2, 1)  # align temporal dimension
                dec_out = self.out_projection(dec_out, i, out_res)
                dec_out_list.append(dec_out)

        return dec_out_list

    def forecast(self, x_enc, x_mark_enc=None):

        x_enc, x_mark_enc = self.__multi_scale_process_inputs(x_enc, x_mark_enc)

        x_list = []
        x_mark_list = []
        if x_mark_enc is not None:
            for i, x, x_mark in zip(range(len(x_enc)), x_enc, x_mark_enc):
                B, T, N = x.size()
                x = self.normalize_layers[i](x, 'norm')
                if self.channel_independence:
                    x = x.permute(0, 2, 1).contiguous().reshape(B * N, T, 1)
                    x_list.append(x)
                    x_mark = x_mark.repeat(N, 1, 1)
                    x_mark_list.append(x_mark)
                else:
                    x_list.append(x)
                    x_mark_list.append(x_mark)
        else:
            for i, x in zip(range(len(x_enc)), x_enc, ):
                B, T, N = x.size()
                x = self.normalize_layers[i](x, 'norm')
                if self.channel_independence:
                    x = x.permute(0, 2, 1).contiguous().reshape(B * N, T, 1)
                x_list.append(x)

        # embedding
        enc_out_list = []
        x_list = self.pre_enc(x_list)
        if x_mark_enc is not None:
            for i, x, x_mark in zip(range(len(x_list[0])), x_list[0], x_mark_list):
                enc_out = self.enc_embedding(x, x_mark)  # [B,T,C]
                enc_out_list.append(enc_out)
        else:
            for i, x in zip(range(len(x_list[0])), x_list[0]):
                enc_out = self.enc_embedding(x, None)  # [B,T,C]
                enc_out_list.append(enc_out)

        # Past Decomposable Mixing as encoder for past
        for i in range(self.layer):
            enc_out_list = self.pdm_blocks[i](enc_out_list)

        # Future Multipredictor Mixing as decoder for future
        dec_out_list = self.future_multi_mixing(B, enc_out_list, x_list)

        dec_out = torch.stack(dec_out_list, dim=-1).sum(-1)
        dec_out = self.normalize_layers[0](dec_out, 'denorm')
        return dec_out

    def forward(self, x_enc, x_mark_enc = None, mask=None):
        if self.task_name == 'long_term_forecast' or self.task_name == 'short_term_forecast':
            dec_out = self.forecast(x_enc, x_mark_enc)
            dec_out = self.final_layer(dec_out).squeeze(-1)
            # print('TimeMixer output shape:', dec_out.shape)
            return dec_out, dec_out
        else:
            raise ValueError('Other tasks implemented yet')



### implementation of DUET model

from DUET.ts_benchmark.baselines.duet.layers.linear_extractor_cluster import Linear_extractor_cluster
from DUET.ts_benchmark.baselines.duet.utils.masked_attention import (
    AttentionLayer as DUETAttentionLayer,
    Encoder as DUETEncoder,
    EncoderLayer as DUETEncoderLayer,
    FullAttention as DUETFullAttention,
    Mahalanobis_mask,
)


class DUET(nn.Module):
    def __init__(self, config):
        super(DUET, self).__init__()
        self.cluster = Linear_extractor_cluster(config)
        self.CI = config.CI
        self.n_vars = config.enc_in
        self.mask_generator = Mahalanobis_mask(config.seq_len)
        self.Channel_transformer = DUETEncoder(
            [
                DUETEncoderLayer(
                    DUETAttentionLayer(
                        DUETFullAttention(
                            True,
                            config.factor,
                            attention_dropout=config.dropout,
                            output_attention=config.output_attention,
                        ),
                        config.d_model,
                        config.n_heads,
                    ),
                    config.d_model,
                    config.d_ff,
                    dropout=config.dropout,
                    activation=config.activation,
                )
                for _ in range(config.e_layers)
            ],
            norm_layer=torch.nn.LayerNorm(config.d_model)
        )

        self.linear_head = nn.Sequential(nn.Linear(config.d_model, config.pred_len), nn.Dropout(config.fc_dropout))
        self.final_layer = nn.Linear(config.enc_in, config.c_out)

    def forward(self, input):
        # x: [batch_size, seq_len, n_vars]
        if self.CI:
            channel_independent_input = rearrange(input, 'b l n -> (b n) l 1')

            reshaped_output, L_importance = self.cluster(channel_independent_input)

            temporal_feature = rearrange(reshaped_output, '(b n) l 1 -> b l n', b=input.shape[0])

        else:
            temporal_feature, L_importance = self.cluster(input)

        # B x d_model x n_vars -> B x n_vars x d_model
        temporal_feature = rearrange(temporal_feature, 'b d n -> b n d')
        if self.n_vars > 1:
            changed_input = rearrange(input, 'b l n -> b n l')
            channel_mask = self.mask_generator(changed_input)

            channel_group_feature, attention = self.Channel_transformer(x=temporal_feature, attn_mask=channel_mask)

            output = self.linear_head(channel_group_feature)
        else:
            output = temporal_feature
            output = self.linear_head(output)

        output = rearrange(output, 'b n d -> b d n')
        output = self.cluster.revin(output, "denorm")
        output = self.final_layer(output).squeeze(-1)
        return L_importance, output



# implementation of TimeXer model
class FlattenHead(nn.Module):
    def __init__(self, n_vars, nf, target_window, head_dropout=0):
        super().__init__()
        self.n_vars = n_vars
        self.flatten = nn.Flatten(start_dim=-2)
        self.linear = nn.Linear(nf, target_window)
        self.dropout = nn.Dropout(head_dropout)

    def forward(self, x):  # x: [bs x nvars x d_model x patch_num]
        x = self.flatten(x)
        x = self.linear(x)
        x = self.dropout(x)
        return x


class EnEmbedding(nn.Module):
    def __init__(self, n_vars, d_model, patch_len, dropout):
        super(EnEmbedding, self).__init__()
        # Patching
        self.patch_len = patch_len

        self.value_embedding = nn.Linear(patch_len, d_model, bias=False)
        self.glb_token = nn.Parameter(torch.randn(1, n_vars, 1, d_model))
        self.position_embedding = PositionalEmbedding(d_model)

        self.dropout = nn.Dropout(dropout)

    def forward(self, x):
        # do patching
        n_vars = x.shape[1]
        glb = self.glb_token.repeat((x.shape[0], 1, 1, 1))

        x = x.unfold(dimension=-1, size=self.patch_len, step=self.patch_len)
        x = torch.reshape(x, (x.shape[0] * x.shape[1], x.shape[2], x.shape[3]))
        # Input encoding
        x = self.value_embedding(x) + self.position_embedding(x)
        x = torch.reshape(x, (-1, n_vars, x.shape[-2], x.shape[-1]))
        x = torch.cat([x, glb], dim=2)
        x = torch.reshape(x, (x.shape[0] * x.shape[1], x.shape[2], x.shape[3]))
        return self.dropout(x), n_vars


class TimeXerEncoder(nn.Module):
    def __init__(self, layers, norm_layer=None, projection=None):
        super(TimeXerEncoder, self).__init__()
        self.layers = nn.ModuleList(layers)
        self.norm = norm_layer
        self.projection = projection

    def forward(self, x, cross, x_mask=None, cross_mask=None, tau=None, delta=None):
        for layer in self.layers:
            x = layer(x, cross, x_mask=x_mask, cross_mask=cross_mask, tau=tau, delta=delta)

        if self.norm is not None:
            x = self.norm(x)

        if self.projection is not None:
            x = self.projection(x)
        return x


class TimeXerEncoderLayer(nn.Module):
    def __init__(self, self_attention, cross_attention, d_model, d_ff=None,
                 dropout=0.1, activation="relu"):
        super(TimeXerEncoderLayer, self).__init__()
        d_ff = d_ff or 4 * d_model
        self.self_attention = self_attention
        self.cross_attention = cross_attention
        self.conv1 = nn.Conv1d(in_channels=d_model, out_channels=d_ff, kernel_size=1)
        self.conv2 = nn.Conv1d(in_channels=d_ff, out_channels=d_model, kernel_size=1)
        self.norm1 = nn.LayerNorm(d_model)
        self.norm2 = nn.LayerNorm(d_model)
        self.norm3 = nn.LayerNorm(d_model)
        self.dropout = nn.Dropout(dropout)
        self.activation = F.relu if activation == "relu" else F.gelu

    def forward(self, x, cross, x_mask=None, cross_mask=None, tau=None, delta=None):
        B, L, D = cross.shape
        x = x + self.dropout(self.self_attention(
            x, x, x,
            attn_mask=x_mask,
            tau=tau, delta=None
        )[0])
        x = self.norm1(x)

        x_glb_ori = x[:, -1, :].unsqueeze(1)
        x_glb = torch.reshape(x_glb_ori, (B, -1, D))
        x_glb_attn = self.dropout(self.cross_attention(
            x_glb, cross, cross,
            attn_mask=cross_mask,
            tau=tau, delta=delta
        )[0])
        x_glb_attn = torch.reshape(x_glb_attn,
                                   (x_glb_attn.shape[0] * x_glb_attn.shape[1], x_glb_attn.shape[2])).unsqueeze(1)
        x_glb = x_glb_ori + x_glb_attn
        x_glb = self.norm2(x_glb)

        y = x = torch.cat([x[:, :-1, :], x_glb], dim=1)

        y = self.dropout(self.activation(self.conv1(y.transpose(-1, 1))))
        y = self.dropout(self.conv2(y).transpose(-1, 1))

        return self.norm3(x + y)


class TimeXer(nn.Module):

    def __init__(self, configs):
        super(TimeXer, self).__init__()
        self.task_name = configs.task_name
        self.features = configs.features
        self.seq_len = configs.seq_len
        self.pred_len = configs.pred_len
        self.use_norm = configs.use_norm
        self.patch_len = configs.patch_len
        self.patch_num = int(configs.seq_len // configs.patch_len)
        self.n_vars = 1 if configs.features == 'MS' else configs.enc_in
        # Embedding
        self.en_embedding = EnEmbedding(self.n_vars, configs.d_model, self.patch_len, configs.dropout)

        self.ex_embedding = DataEmbedding_inverted(configs.seq_len, configs.d_model, configs.embed, configs.freq,
                                                   configs.dropout)

        # Encoder-only architecture
        self.encoder = TimeXerEncoder(
            [
                TimeXerEncoderLayer(
                    AttentionLayer(
                        FullAttention(False, configs.factor, attention_dropout=configs.dropout,
                                      output_attention=False),
                        configs.d_model, configs.n_heads),
                    AttentionLayer(
                        FullAttention(False, configs.factor, attention_dropout=configs.dropout,
                                      output_attention=False),
                        configs.d_model, configs.n_heads),
                    configs.d_model,
                    configs.d_ff,
                    dropout=configs.dropout,
                    activation=configs.activation,
                )
                for l in range(configs.e_layers)
            ],
            norm_layer=torch.nn.LayerNorm(configs.d_model)
        )
        self.head_nf = configs.d_model * (self.patch_num + 1)
        self.head = FlattenHead(configs.enc_in, self.head_nf, configs.pred_len,
                                head_dropout=configs.dropout)
        self.final_layer = nn.Linear(self.n_vars, configs.c_out)

    def forecast(self, x_enc, x_mark_enc, x_dec, x_mark_dec):
        if self.use_norm:
            # Normalization from Non-stationary Transformer
            means = x_enc.mean(1, keepdim=True).detach()
            x_enc = x_enc - means
            stdev = torch.sqrt(torch.var(x_enc, dim=1, keepdim=True, unbiased=False) + 1e-5)
            x_enc /= stdev

        _, _, N = x_enc.shape

        en_embed, n_vars = self.en_embedding(x_enc[:, :, -1].unsqueeze(-1).permute(0, 2, 1))
        ex_embed = self.ex_embedding(x_enc[:, :, :-1], x_mark_enc)

        enc_out = self.encoder(en_embed, ex_embed)
        enc_out = torch.reshape(
            enc_out, (-1, n_vars, enc_out.shape[-2], enc_out.shape[-1]))
        # z: [bs x nvars x d_model x patch_num]
        enc_out = enc_out.permute(0, 1, 3, 2)

        dec_out = self.head(enc_out)  # z: [bs x nvars x target_window]
        dec_out = dec_out.permute(0, 2, 1)

        if self.use_norm:
            # De-Normalization from Non-stationary Transformer
            dec_out = dec_out * (stdev[:, 0, -1:].unsqueeze(1).repeat(1, self.pred_len, 1))
            dec_out = dec_out + (means[:, 0, -1:].unsqueeze(1).repeat(1, self.pred_len, 1))

        return dec_out


    def forecast_multi(self, x_enc, x_mark_enc, x_dec, x_mark_dec):
        if self.use_norm:
            # Normalization from Non-stationary Transformer
            means = x_enc.mean(1, keepdim=True).detach()
            x_enc = x_enc - means
            stdev = torch.sqrt(torch.var(x_enc, dim=1, keepdim=True, unbiased=False) + 1e-5)
            x_enc /= stdev

        _, _, N = x_enc.shape

        en_embed, n_vars = self.en_embedding(x_enc.permute(0, 2, 1))
        ex_embed = self.ex_embedding(x_enc, x_mark_enc)

        enc_out = self.encoder(en_embed, ex_embed)
        enc_out = torch.reshape(
            enc_out, (-1, n_vars, enc_out.shape[-2], enc_out.shape[-1]))
        # z: [bs x nvars x d_model x patch_num]
        enc_out = enc_out.permute(0, 1, 3, 2)

        dec_out = self.head(enc_out)  # z: [bs x nvars x target_window]
        dec_out = dec_out.permute(0, 2, 1)

        if self.use_norm:
            # De-Normalization from Non-stationary Transformer
            dec_out = dec_out * (stdev[:, 0, :].unsqueeze(1).repeat(1, self.pred_len, 1))
            dec_out = dec_out + (means[:, 0, :].unsqueeze(1).repeat(1, self.pred_len, 1))

        return dec_out

    def forward(self, x_enc, x_mark_enc=None, x_dec=None, x_mark_dec=None, mask=None):
        if self.task_name == 'long_term_forecast' or self.task_name == 'short_term_forecast':
            if self.features == 'M':
                dec_out = self.forecast_multi(x_enc, x_mark_enc, x_dec, x_mark_dec)
            else:
                dec_out = self.forecast(x_enc, x_mark_enc, x_dec, x_mark_dec)
            dec_out = self.final_layer(dec_out[:, -self.pred_len:, :])  # [B, L, c_out]
            return dec_out, dec_out.squeeze(-1)
        else:
            return None


class _STSSDLGraphConv(nn.Module):
    def __init__(self, dim_in, dim_out, cheb_k, num_support):
        super().__init__()
        self.cheb_k = cheb_k
        self.weights = nn.Parameter(torch.empty(num_support * cheb_k * dim_in, dim_out))
        self.bias = nn.Parameter(torch.empty(dim_out))
        nn.init.xavier_normal_(self.weights)
        nn.init.zeros_(self.bias)

    def forward(self, x, supports):
        graph_features = []
        for support in supports:
            if support.dim() == 2:
                support_ks = [torch.eye(support.shape[0], device=support.device), support]
                for _ in range(2, self.cheb_k):
                    support_ks.append(torch.matmul(2 * support, support_ks[-1]) - support_ks[-2])
                graph_features.extend(torch.einsum("nm,bmc->bnc", graph, x) for graph in support_ks[:self.cheb_k])
            else:
                eye = torch.eye(support.shape[1], device=support.device).repeat(support.shape[0], 1, 1)
                support_ks = [eye, support]
                for _ in range(2, self.cheb_k):
                    support_ks.append(torch.matmul(2 * support, support_ks[-1]) - support_ks[-2])
                graph_features.extend(torch.einsum("bnm,bmc->bnc", graph, x) for graph in support_ks[:self.cheb_k])

        x_g = torch.cat(graph_features, dim=-1)
        return torch.einsum("bni,io->bno", x_g, self.weights) + self.bias


class _STSSDLCell(nn.Module):
    def __init__(self, node_num, dim_in, dim_out, cheb_k, num_support):
        super().__init__()
        self.node_num = node_num
        self.hidden_dim = dim_out
        self.gate = _STSSDLGraphConv(dim_in + dim_out, 2 * dim_out, cheb_k, num_support)
        self.update = _STSSDLGraphConv(dim_in + dim_out, dim_out, cheb_k, num_support)

    def forward(self, x, state, supports):
        input_and_state = torch.cat((x, state), dim=-1)
        z_r = torch.sigmoid(self.gate(input_and_state, supports))
        z, r = torch.split(z_r, self.hidden_dim, dim=-1)
        candidate = torch.cat((x, z * state), dim=-1)
        hc = torch.tanh(self.update(candidate, supports))
        return r * state + (1 - r) * hc

    def init_hidden_state(self, batch_size, device):
        return torch.zeros(batch_size, self.node_num, self.hidden_dim, device=device)


class _STSSDLEncoder(nn.Module):
    def __init__(self, node_num, dim_in, dim_out, cheb_k, rnn_layers, num_support):
        super().__init__()
        self.node_num = node_num
        self.input_dim = dim_in
        self.rnn_layers = rnn_layers
        self.cells = nn.ModuleList()
        self.cells.append(_STSSDLCell(node_num, dim_in, dim_out, cheb_k, num_support))
        for _ in range(1, rnn_layers):
            self.cells.append(_STSSDLCell(node_num, dim_out, dim_out, cheb_k, num_support))

    def forward(self, x, init_state, supports):
        assert x.shape[2] == self.node_num and x.shape[3] == self.input_dim
        current_inputs = x
        output_hidden = []
        for i, cell in enumerate(self.cells):
            state = init_state[i]
            inner_states = []
            for t in range(x.shape[1]):
                state = cell(current_inputs[:, t, :, :], state, supports)
                inner_states.append(state)
            output_hidden.append(state)
            current_inputs = torch.stack(inner_states, dim=1)
        return current_inputs, output_hidden

    def init_hidden(self, batch_size, device):
        return [cell.init_hidden_state(batch_size, device) for cell in self.cells]


class _STSSDLDecoder(nn.Module):
    def __init__(self, node_num, dim_in, dim_out, cheb_k, rnn_layers, num_support):
        super().__init__()
        self.node_num = node_num
        self.input_dim = dim_in
        self.rnn_layers = rnn_layers
        self.cells = nn.ModuleList()
        self.cells.append(_STSSDLCell(node_num, dim_in, dim_out, cheb_k, num_support))
        for _ in range(1, rnn_layers):
            self.cells.append(_STSSDLCell(node_num, dim_out, dim_out, cheb_k, num_support))

    def forward(self, xt, init_state, supports):
        assert xt.shape[1] == self.node_num and xt.shape[2] == self.input_dim
        current_inputs = xt
        output_hidden = []
        for i, cell in enumerate(self.cells):
            state = cell(current_inputs, init_state[i], supports)
            output_hidden.append(state)
            current_inputs = state
        return current_inputs, output_hidden


class _STSSDLCore(nn.Module):
    def __init__(self, num_nodes, input_dim, output_dim, horizon, rnn_units, rnn_layers,
                 cheb_k=2, ycov_dim=1, prototype_num=20, prototype_dim=64, adj_mx=None):
        super().__init__()
        self.num_nodes = num_nodes
        self.output_dim = output_dim
        self.horizon = horizon
        self.rnn_layers = rnn_layers
        self.prototype_num = prototype_num
        self.prototype_dim = prototype_dim

        supports = self._prepare_supports(adj_mx, num_nodes)
        self.num_support = len(supports)
        for i, support in enumerate(supports):
            self.register_buffer(f"support_{i}", support)

        self.prototypes = nn.ParameterDict({
            "prototypes": nn.Parameter(torch.empty(prototype_num, prototype_dim)),
            "Wq": nn.Parameter(torch.empty(rnn_units, prototype_dim)),
        })
        for param in self.prototypes.values():
            nn.init.xavier_normal_(param)

        self.encoder = _STSSDLEncoder(num_nodes, input_dim, rnn_units, cheb_k, rnn_layers, self.num_support)
        self.decoder_dim = rnn_units + prototype_dim
        self.decoder = _STSSDLDecoder(num_nodes, output_dim + ycov_dim, self.decoder_dim, cheb_k, rnn_layers, 1)
        self.proj = nn.Linear(self.decoder_dim, output_dim)
        self.hypernet = nn.Linear(self.decoder_dim * 2, 10)

    @staticmethod
    def _prepare_supports(adj_mx, num_nodes):
        if adj_mx is None:
            return [torch.eye(num_nodes, dtype=torch.float32)]
        if isinstance(adj_mx, torch.Tensor):
            adj_mx = [adj_mx]

        supports = []
        for support in adj_mx:
            support = torch.as_tensor(support, dtype=torch.float32)
            if support.shape[-1] != num_nodes or support.shape[-2] != num_nodes:
                raise ValueError(f"Adjacency shape {tuple(support.shape)} does not match num_nodes={num_nodes}")
            supports.append(support)
        return supports

    def _supports(self, device):
        return [getattr(self, f"support_{i}").to(device) for i in range(self.num_support)]

    def _query_prototypes(self, h_t):
        query = torch.matmul(h_t, self.prototypes["Wq"])
        att_score = torch.softmax(torch.matmul(query, self.prototypes["prototypes"].t()), dim=-1)
        value = torch.matmul(att_score, self.prototypes["prototypes"])
        return value, query

    def forward(self, x, x_his, y_cov):
        supports_en = self._supports(x.device)
        init_state = self.encoder.init_hidden(x.shape[0], x.device)
        h_en, _ = self.encoder(x, init_state, supports_en)
        # For the node-free baseline wrapper, the historical sequence is the
        # same as the current sequence. Reusing h_en avoids a second encoder pass.
        if x_his is None:
            h_his_en = h_en
        else:
            h_his_en, _ = self.encoder(x_his, init_state, supports_en)

        h_t = h_en[:, -1, :, :]
        h_a = h_his_en[:, -1, :, :]
        v_t, q_t = self._query_prototypes(h_t)
        v_a, q_a = self._query_prototypes(h_a)

        h_de = torch.cat([h_t, v_t], dim=-1)
        h_aug = torch.cat([h_t, v_t, h_a, v_a], dim=-1)
        node_embeddings = self.hypernet(h_aug)
        support = F.softmax(F.relu(torch.einsum("bnc,bmc->bnm", node_embeddings, node_embeddings)), dim=-1)
        supports_de = [support]

        ht_list = [h_de] * self.rnn_layers
        go = torch.zeros((x.shape[0], self.num_nodes, self.output_dim), device=x.device)
        out = []
        for t in range(self.horizon):
            h_de, ht_list = self.decoder(torch.cat([go, y_cov[:, t, ...]], dim=-1), ht_list, supports_de)
            go = self.proj(h_de)
            out.append(go)

        latent_dis = torch.mean(torch.abs(q_t - q_a), dim=-1)
        return torch.stack(out, dim=1), latent_dis


class STSSDL(nn.Module):
    """
    ST-SSDL adapter for sequence baselines.

    The original model is graph-based ([B, T, N, C]); by default we run each
    sample as one independent node, so the project dataloaders can keep using
    [B, T, C].
    """
    def __init__(self, input_size, hidden_size=128, num_layers=1, output_size=1,
                 seq_len=12, pred_len=None, adj_mx=None, num_nodes=1, cheb_k=2,
                 ycov_dim=1, prototype_num=20, prototype_dim=64):
        super().__init__()
        self.seq_len = seq_len
        self.pred_len = pred_len or seq_len
        self.output_size = output_size
        self.ycov_dim = ycov_dim

        if adj_mx is not None:
            first_adj = adj_mx[0] if isinstance(adj_mx, (list, tuple)) else adj_mx
            num_nodes = int(torch.as_tensor(first_adj).shape[-1])

        self.core = _STSSDLCore(
            num_nodes=num_nodes,
            input_dim=input_size,
            output_dim=output_size,
            horizon=self.pred_len,
            rnn_units=hidden_size,
            rnn_layers=max(1, num_layers),
            cheb_k=cheb_k,
            ycov_dim=ycov_dim,
            prototype_num=prototype_num,
            prototype_dim=prototype_dim,
            adj_mx=adj_mx,
        )

    def forward(self, x):
        if x.dim() == 3:
            if self.core.num_nodes != 1:
                raise ValueError("STSSDL needs [B, T, N, C] input when num_nodes > 1")
            x_graph = x.unsqueeze(2)
        elif x.dim() == 4:
            x_graph = x
        else:
            raise ValueError(f"STSSDL expected [B, T, C] or [B, T, N, C], got {tuple(x.shape)}")

        batch_size, _, num_nodes, _ = x_graph.shape
        if num_nodes != self.core.num_nodes:
            raise ValueError(f"Input has {num_nodes} nodes, but model was built for {self.core.num_nodes}")

        month_cov = torch.linspace(0, 1, self.pred_len, device=x.device, dtype=x.dtype)
        y_cov = month_cov.view(1, self.pred_len, 1, 1).expand(batch_size, -1, num_nodes, self.ycov_dim)
        output, latent_dis = self.core(x_graph, None, y_cov)

        if output.shape[2] == 1:
            output = output.squeeze(2)
        return output, output.squeeze(-1)


class _FlowRevNorm(nn.Module):
    def __init__(self, feature_dim, axis=1, eps=1e-5, affine=True):
        super().__init__()
        self.axis = axis
        self.eps = eps
        self.affine = affine
        if affine:
            self.affine_weight = nn.Parameter(torch.ones(feature_dim))
            self.affine_bias = nn.Parameter(torch.zeros(feature_dim))
        self.mean = None
        self.stdev = None

    def forward(self, x, mode="norm"):
        if mode == "norm":
            self.mean = x.mean(dim=self.axis, keepdim=True).detach()
            var = x.var(dim=self.axis, keepdim=True, unbiased=False)
            self.stdev = torch.sqrt(var + self.eps).detach()
            x = (x - self.mean) / self.stdev
            if self.affine:
                x = x * self.affine_weight + self.affine_bias
            return x

        if self.affine:
            x = (x - self.affine_bias) / self.affine_weight
        return x * self.stdev + self.mean


class _FlowMixingModule(nn.Module):
    def __init__(self, seq_len, feature_dim):
        super().__init__()
        self.seq_len = seq_len
        self.feature_dim = feature_dim
        self.W = nn.Parameter(torch.empty(seq_len, seq_len))
        self.scale_t = nn.Parameter(torch.ones(1))
        self.scale_f = nn.Parameter(torch.ones(1))
        self.K = nn.Parameter(torch.empty(feature_dim, feature_dim))
        self.Q = nn.Parameter(torch.empty(feature_dim, feature_dim))
        nn.init.xavier_normal_(self.W)
        nn.init.orthogonal_(self.K)
        nn.init.orthogonal_(self.Q)
        self.register_buffer("identity_t", torch.eye(seq_len))
        self.register_buffer("identity_f", torch.eye(feature_dim))

    def forward(self, x):
        Wt = self.scale_t * self.identity_t + self.W * self.W
        attention = F.softmax(self.Q @ self.K.T / (self.feature_dim ** 0.5), dim=0)
        scale_factor = self.scale_f.pow(2)
        Wf_T = (self.identity_f + scale_factor * attention) / (1.0 + scale_factor)
        return torch.matmul(torch.matmul(Wt, x), Wf_T)


class FlowMixer(nn.Module):
    def __init__(self, input_size, hidden_size=128, num_layers=1, output_size=1,
                 seq_len=12, pred_len=None, dropout=0.2, revin=True):
        super().__init__()
        self.seq_len = seq_len
        self.pred_len = pred_len or seq_len
        self.revin = revin
        self.norm = _FlowRevNorm(input_size, axis=1) if revin else nn.Identity()
        self.dropout = nn.Dropout(dropout)
        self.mixer = _FlowMixingModule(seq_len, input_size)
        self.temporal_projection = (
            nn.Identity() if self.pred_len == seq_len else nn.Linear(seq_len, self.pred_len)
        )
        self.output_projection = nn.Linear(input_size, output_size)

    def forward(self, x):
        if x.shape[1] != self.seq_len:
            raise ValueError(f"FlowMixer was built for seq_len={self.seq_len}, got {x.shape[1]}")

        z = self.norm(x, mode="norm") if self.revin else x
        z = self.dropout(z)
        z = self.mixer(z)
        z = self.norm(z, mode="denorm") if self.revin else z
        z = self.temporal_projection(z.transpose(1, 2)).transpose(1, 2)
        output = self.output_projection(z)
        return output, output.squeeze(-1)
