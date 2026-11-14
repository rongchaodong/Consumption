from pathlib import Path

import torch


MODEL_DIR = Path(__file__).resolve().parent.parent / "model_save"
BASE_CHECKPOINT = MODEL_DIR / "lstm/chamber_all_baseline_ynorm_new_data_all.pth"
REFERENCE_BASE_CHECKPOINT = MODEL_DIR / "lstm/chamber_all_baseline_ynorm.pth"
UNET_CHECKPOINT = (
    MODEL_DIR / "residual_unet/residual_downscaler_005deg_history_static_ae_new_data_all.pth"
)
DRIVER_NAMES = [
    "clelev", "Clay", "Sand", "Silt", "cltveg", "Ph", "Bd",
    "vegetation_type_11", "climatetype", "SOC", "PREC", "SOLR", "TAIR", "VAPR", "SM",
]


class Config:
    def __init__(self, batch_size=128, enc_in=15, n_hidden=64, interpolation=False):
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.batch_size = batch_size
        self.interpolation = interpolation
        if self.interpolation:
            self.enc_in = enc_in + 3  # drivers plus latitude, longitude and time
        else:
            self.enc_in = enc_in
        self.hidden_size = n_hidden
        self.batch_first = True 
        self.num_layers = 3
        self.bidirectional = True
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
        self.channel_independence = 0   # 0: joint processing, 1: independent processing per channel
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

        # Accepted all-chamber 15-driver, 12-month BiLSTM.
        self.base_epochs = 80
        self.base_train_batch_size = 8
        self.base_lr = 1e-3
        self.seed = 42
        self.num_threads = 4
        self.ale_batch_size = 64
        self.ale_num_bins = 20

        # Residual U-Net
        self.use_residual_unet = False
        self.base_lstm_ckpt = str(BASE_CHECKPOINT)
        self.residual_unet_ckpt = str(UNET_CHECKPOINT)
        self.freeze_base_lstm = True
        self.residual_tile_size = 256
        self.residual_batch_size = 1
        self.residual_epochs = 80
        self.residual_lr = 3e-5
        self.alphaearth_channels = 64
        self.residual_hidden = 64
        self.residual_depth = 3
        self.lambda_site = 1.0
        self.lambda_coarse = 1.0
        self.lambda_residual = 0.1
        self.lambda_tv = 0.01
