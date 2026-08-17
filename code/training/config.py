import torch

class Config:
    def __init__(self, batch_size=128, enc_in=17, n_hidden=64, interpolation=False):
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.batch_size = batch_size
        self.interpolation = interpolation
        if self.interpolation:
            self.enc_in = 20  # 17 original features + 3 for lat, lon, and year
        else:
            self.enc_in = enc_in
        self.hidden_size = n_hidden
        self.batch_first = True 
        self.num_layers = 3
        self.input_size = self.enc_in
        self.output_size = 1
        self.seq_len = 12
        self.initial_forget_bias = 0
        self.input_size_dyn = 5
        self.input_size_stat = 10
        self.dropout = 0.2
        self.concat_static = False
        self.no_static = False
        # TCN
        self.num_channels = [1,1,1]
        self.kernel_size = 5
        # Transformer
        self.d_model = 64
        self.e_layers = 3
        self.d_layers = 1
        self.n_heads = 4
        self.factor = 3
        self.embed = "time"
        self.freq = 'd'
        self.d_ff = 4*self.d_model
        self.c_out = 1
        self.activation = 'relu'
        self.output_attention = False
        self.pred_len = 12
        self.task_name = 'long_term_forecast'

        # TimeMixer
        self.down_sampling_window = 2   # default is 2
        self.channel_independence = 0   # 0: False 17->1, 1: True 17->17, independent processing per channel
        self.moving_avg = 25            # daily data is 30 to divide the 365 into nearly 12 months
        
        self.down_sampling_layers = 3   # (365 -> 182 -> 91 -> 45)
        self.down_sampling_method = 'avg' # 'avg', 'max', 'conv', defalut 'avg'
        self.decomp_method = 'moving_avg' # 'moving_avg' or 'dft_decomp'
        self.use_norm = 1        # 1: use Normalize, 0: otherwise

        # P-sLSTM
        self.channel = enc_in
        self.conv1d_kernel_size = 4 # default 4 in the code
        self.patch_size = 3
        self.stride = 8         # default 8 in the code
        self.embedding_dim = self.d_model
        self.num_blocks = 2
        self.num_heads = 4

        # DUET
        self.CI = 0  # Channel Independence: 0->False, 1->True
        self.fc_dropout = 0.1
        self.num_experts = 2
        self.output_attention = False
        self.noisy_gating = True
        self.k = 1


        # --- Hierarchical Model Config ---
        self.max_num_years = 40  
        self.data_source = 'full'
        self.data_type = 'seq'

        self.num_context_years = 4

        # --- Constrained residual spatial downscaler ---
        # Disabled by default so every existing Base_LSTM/LSTM_AlphaEarth_v2
        # training and inference command keeps its current behavior.
        self.use_residual_unet = False
        self.base_lstm_ckpt = '../model_save/lstm/chamber_all_baseline.pth'
        self.freeze_base_lstm = True

        self.alphaearth_channels = 64
        self.residual_driver_channels = self.input_size
        self.residual_hidden = 64
        self.residual_depth = 3
        self.residual_norm = 'group'
        self.residual_activation = 'gelu'
        self.residual_gate_bias = -4.0
        self.residual_drivers_layout = 'nchw'
        self.residual_alphaearth_layout = 'nchw'

        # max_delta has the same units as base_hr/site_labels. The new pipeline
        # defaults to physical mg CH4 m-2 day-1 so this bound is month-invariant.
        self.residual_value_space = 'physical'
        self.max_delta = 0.25
        self.residual_base_reduction = 'month'  # month, mean, last, or none (T=1)
        # Nearest is a deliberate broadcast: with aligned integer-scale grids,
        # average-pooling base_hr exactly recovers the trusted coarse Base map.
        self.residual_upsample_mode = 'nearest'

        self.lambda_site = 1.0
        self.lambda_coarse = 1.0
        self.lambda_residual = 0.1
        self.lambda_tv = 0.01
        self.site_coords_normalized = False
        self.residual_require_site_supervision = True
