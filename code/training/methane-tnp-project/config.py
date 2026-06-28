from types import SimpleNamespace


def _choose_patch_len(seq_len):
    for patch_len in (4, 3, 2, 1):
        if seq_len % patch_len == 0:
            return patch_len
    return 1


def _choose_down_sampling_layers(seq_len, window=2, max_layers=3):
    layers = 0
    current_len = seq_len
    while layers < max_layers and current_len // window >= 1:
        layers += 1
        current_len //= window
    return layers


def make_baseline_config(input_size, hidden_size, num_layers, output_size,
                         seq_len=12, pred_len=12):
    """Shared config for imported time-series baseline backbones."""
    d_model = hidden_size
    down_sampling_window = 2
    return SimpleNamespace(
        # Common forecasting fields
        task_name="long_term_forecast",
        features="MS",
        seq_len=seq_len,
        pred_len=pred_len,
        enc_in=input_size,
        c_out=output_size,
        input_size=input_size,
        output_size=output_size,
        hidden_size=hidden_size,
        num_layers=num_layers,
        d_model=d_model,
        d_ff=4 * d_model,
        e_layers=max(1, num_layers),
        d_layers=1,
        n_heads=4,
        factor=3,
        dropout=0.2,
        activation="gelu",
        embed="timeF",
        freq="m",
        output_attention=False,
        use_norm=1,

        # TimeXer
        patch_len=_choose_patch_len(seq_len),

        # TimeMixer
        down_sampling_window=down_sampling_window,
        down_sampling_layers=_choose_down_sampling_layers(seq_len, down_sampling_window),
        down_sampling_method="avg",
        channel_independence=0,
        moving_avg=25,
        decomp_method="moving_avg",
        top_k=5,

        # DUET
        CI=0,
        fc_dropout=0.1,
        num_experts=2,
        noisy_gating=True,
        k=1,
    )
