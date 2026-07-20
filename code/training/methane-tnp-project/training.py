import argparse
import torch
import time
import os
from dataset import MethaneTNPDataGenerator
from PseudoTokenTNP import PseudoTokenTNP 
import logging
from utils import eval_temporal, time_feature_to_year_month, draw_training_curves
import numpy as np

parser = argparse.ArgumentParser(description="training model")
parser.add_argument("--task", type=str, help="temporal, spatial_random, spatial_region, or all")
parser.add_argument("--model", type=str, default="TNP", help="Model selection, TNP, LSTM, Transformer, iTransformer, TimeMixer, DUET, STSSDL, FlowMixer, TimeXer")
parser.add_argument("--with_env", action="store_true", help="Whether to include environmental variables as input")
parser.add_argument("--use_temporal", action="store_true", help="Enable temporal state updates in TNP")
parser.add_argument("--test", action="store_true", help="Run a quick test with reduced epochs and data for debugging")
parser.add_argument("--driver", action="store_true", help="Whether to include driver consistency loss in TNP")
parser.add_argument("--topk", type=int, default=50, help="Top-K attention for TNP (only applies to PseudoTokenTNP)")
parser.add_argument("--neighbor_k", type=int, default=1, help="Number of top-K neighbors to use in the decoder (only applies to PseudoTokenTNP)")
parser.add_argument("--q10", "--q10_grid", dest="q10", action="store_true", help="Whether to include a grid-level Q10 consistency loss in TNP (only applies to PseudoTokenTNP)")
parser.add_argument("--q10_target", action="store_true", help="Whether to include a Q10 constraint on the target predictions in TNP (only applies to PseudoTokenTNP)")
parser.add_argument("--grid_size", type=str, default="32x64", help="Pseudo-token grid size for TNP: e.g. 16x32, 32x64, 64x128, or full")
parser.add_argument("--temporal_update", choices=("ode", "gru"), default="ode", help="Temporal state update used by TNP when --use_temporal is set")
parser.add_argument("--batch_size", type=int, default=8, help="Override TNP batch size")
parser.add_argument("--run_id", type=str, default=None, help="Optional run id used to isolate logs and checkpoints")
parser.add_argument("--tem_y_input", action="store_true", help="Append same-grid TEM Y as an extra input feature for baseline models")
parser.add_argument("--driver_only", action="store_true", help="Use only the 17 environmental drivers as TNP inputs.")
parser.add_argument(
    "--use_embedding",
    action=argparse.BooleanOptionalAction,
    default=True,
    help="Use the time/lat/lon spatio-temporal embedding when those coordinates are present.",
)
args = parser.parse_args()
if args.q10 and args.q10_target:
    parser.error("--q10/--q10_grid and --q10_target are mutually exclusive")
if args.driver_only:
    args.with_env = True
    args.use_embedding = False


def parse_grid_size(grid_size: str):
    normalized = grid_size.strip().lower()
    if normalized == "full":
        return None
    if "x" in normalized:
        parts = normalized.split("x")
    elif "," in normalized:
        parts = normalized.split(",")
    else:
        raise ValueError(f"Invalid grid size '{grid_size}'. Use HxW, H,W, or full.")
    if len(parts) != 2:
        raise ValueError(f"Invalid grid size '{grid_size}'. Use HxW, H,W, or full.")
    h, w = (int(part) for part in parts)
    if h <= 0 or w <= 0:
        raise ValueError(f"Grid size must be positive, got '{grid_size}'.")
    return (h, w)


def format_grid_size(grid_shape) -> str:
    if grid_shape is None:
        return "full"
    return f"{grid_shape[0]}x{grid_shape[1]}"


def checkpoint_filename(scenario: str, with_env: str, use_temporal: bool, fold: int = 0) -> str:
    """Return a checkpoint filename that keeps spatial CV folds separate."""
    temporal_label = "temporal" if use_temporal else "spatial_only"
    fold_suffix = f"_fold{fold + 1}" if scenario == "spatial_random" else ""
    return f"TNP_model_{scenario}_{with_env}_{temporal_label}{fold_suffix}.pt"


def get_tnp_input_config(with_env: str):
    if args.driver_only:
        return slice(3, 20), 17, False
    if with_env == "with_vars":
        return slice(0, 20), 20, args.use_embedding
    return slice(0, 3), 3, args.use_embedding


def infer_temperature_feature_idx(input_dim: int):
    if input_dim == 17:
        return 14
    if input_dim > 17:
        return 17
    return None


def reset_cuda_peak_memory(device: torch.device):
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)


def format_cuda_peak_memory(device: torch.device) -> str:
    if device.type != "cuda":
        return "GPU peak alloc/reserved: n/a"
    allocated_gb = torch.cuda.max_memory_allocated(device) / 1024**3
    reserved_gb = torch.cuda.max_memory_reserved(device) / 1024**3
    return f"GPU peak alloc/reserved: {allocated_gb:.2f}/{reserved_gb:.2f} GB"


def train(logger: logging.Logger, scenario: str = 'temporal', with_env: str = 'no_vars', fold: int = 0, use_temporal: bool = False):
    # =============================================
    # Config
    # =============================================
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    # Data
    samples_per_epoch = 128 if use_temporal else 256
    default_batch_size = 8
    batch_size = args.batch_size or default_batch_size

    # Model
    tem_input_vars, d_x, use_spatiotemporal_embedding = get_tnp_input_config(with_env)
    temperature_feature_idx = infer_temperature_feature_idx(d_x)
    d_y = 1
    d_model = 128
    grid_shape = parse_grid_size(args.grid_size)
    temporal_update = args.temporal_update

    # Training
    num_epochs = 100
    lr = 5e-4
    grad_clip = 0.5
    log_interval = 10
    save_dir = os.environ.get("METHANE_CHECKPOINT_DIR", "./checkpoints")
    os.makedirs(save_dir, exist_ok=True)
    print("Loading data...")
    print(f"Batch size: {batch_size}")
    print(f"Grid size: {format_grid_size(grid_shape)}")
    print(f"Temporal update: {temporal_update}")
    print(f"Input features: {d_x} ({'drivers only' if args.driver_only else 'selected TEM inputs'})")
    print(f"Spatio-temporal embedding: {use_spatiotemporal_embedding}")
    logger.info(f"Batch size: {batch_size}")
    logger.info(f"Grid size: {format_grid_size(grid_shape)}")
    logger.info(f"Temporal update: {temporal_update}")
    logger.info(f"Input features: {d_x} ({'drivers only' if args.driver_only else 'selected TEM inputs'})")
    logger.info(f"Spatio-temporal embedding: {use_spatiotemporal_embedding}")

    # =============================================
    # Temporal Extrapolation
    # =============================================
    if scenario == 'temporal':
        training_generator = MethaneTNPDataGenerator(
            samples_per_epoch=samples_per_epoch, batch_size=batch_size,
            year_range=(1979, 2026),   # training: 1979-2026 data for TEM
            tem_input_vars=tem_input_vars,
            temporal_task='temporal_train',
        )
        normalization_stats = training_generator.get_normalization_stats()
        test_generator = MethaneTNPDataGenerator(
            samples_per_epoch=256, batch_size=batch_size,
            year_range=(1979, 2026), 
            tem_input_vars=tem_input_vars,
            temporal_task='temporal_test',
            normalization_stats=normalization_stats,  # use training stats for test set
        )
    elif scenario == 'spatial_random':
        # =============================================
        # Spatial Random Split
        # =============================================
        training_generator = MethaneTNPDataGenerator(
            samples_per_epoch=samples_per_epoch, batch_size=batch_size,
            temporal_task='spatial',
            spatial_split='random_train',
            spatial_seed=42,
            tem_input_vars=tem_input_vars,
            spatial_fold=fold, 
        )
        normalization_stats = training_generator.get_normalization_stats()
        test_generator = MethaneTNPDataGenerator(
            samples_per_epoch=256, batch_size=batch_size,
            temporal_task='spatial',
            spatial_split='random_test',
            spatial_seed=42,
            tem_input_vars=tem_input_vars,
            spatial_fold=fold, 
            normalization_stats=normalization_stats,  # use training stats for test set
        )
    elif scenario == 'spatial_region':
        # =============================================
        # Spatial Regional Split 
        # =============================================
        training_generator = MethaneTNPDataGenerator(
            samples_per_epoch=samples_per_epoch, batch_size=batch_size,
            temporal_task='spatial',
            spatial_split='region_train',
            test_region='europe',
            tem_input_vars=tem_input_vars,
        )
        normalization_stats = training_generator.get_normalization_stats()
        test_generator = MethaneTNPDataGenerator(
            samples_per_epoch=256, batch_size=batch_size,
            temporal_task='spatial',
            spatial_split='region_test',
            test_region='europe',
            tem_input_vars=tem_input_vars,
            normalization_stats=normalization_stats,  # use training stats for test set
        )
    elif scenario == 'all':
        # =============================================
        # All-data reference run
        # =============================================
        # Train and evaluate on the merged chamber train+test data. This is not a
        # held-out benchmark; it is a reference check that the model can learn the
        # available observations before PDP/spatial extrapolation analysis.
        training_generator = MethaneTNPDataGenerator(
            samples_per_epoch=samples_per_epoch, batch_size=batch_size,
            year_range=(1979, 2026),
            tem_input_vars=tem_input_vars,
            temporal_task='all',
        )
        normalization_stats = training_generator.get_normalization_stats()
        test_generator = training_generator
    else:
        raise ValueError("scenario must be 'temporal', 'spatial_random', 'spatial_region', or 'all'")

    train_gen = training_generator
    test_gen = test_generator

    model = PseudoTokenTNP(
        d_x=d_x,
        d_y=d_y,
        d_model=d_model,
        use_driver_consistency=False,  # Set to True to enable driver consistency loss
        use_temporal=use_temporal,
        driver_aware_search=args.driver,
        top_k=args.topk,
        top_k_neighbor=args.neighbor_k,
        q10_constraint=args.q10,
        target_q10_contraint=args.q10_target,
        enable_ode=temporal_update == "ode",
        grid_shape=grid_shape,
        use_spatiotemporal_embedding=use_spatiotemporal_embedding,
    ).to(device)

    num_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"Model parameters: {num_params / 1e6:.2f}M")
    logger.info(f"Model parameters: {num_params / 1e6:.2f}M")

    optimizer = torch.optim.AdamW(model.parameters(), lr=lr)

    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=num_epochs, eta_min=1e-5)

    scaler = torch.amp.GradScaler('cuda')

    if use_temporal:
        train_with_temporal(model, train_gen, test_gen, device, num_epochs, samples_per_epoch, batch_size, optimizer, scheduler, scaler, grad_clip, log_interval, save_dir, scenario, with_env, logger, temperature_feature_idx, fold=fold)
    else:
        spatial_train_only(train_gen, test_gen, device, model, num_epochs, optimizer, scheduler, scaler, grad_clip, log_interval, save_dir, scenario, with_env, logger, fold=fold)

    print("Evaluating on test set...")
    logger.info("Evaluating on test set...")
    model_path = checkpoint_filename(scenario, with_env, use_temporal, fold)
    model.load_state_dict(torch.load(os.path.join(save_dir, model_path), map_location=device, weights_only=True))

    rmse, r2 = eval_temporal(model, test_gen, train_gen, device, logger, use_temporal=use_temporal)
    logger.info("Evaluation complete.")
    print("Evaluation complete.")
    return rmse, r2

def _temperature_up10(x: torch.Tensor, scale: float, feature_idx: int = 17) -> torch.Tensor:
    if x.shape[-1] <= feature_idx:
        raise ValueError(
            f"Q10 requires the temperature feature at index {feature_idx}, "
            f"but input dimension is {x.shape[-1]}."
        )
    x_up10 = x.clone()
    x_up10[..., feature_idx] += 10 / scale
    return x_up10


def _move_month_to_device(month_data, device):
    return {
        key: value.to(device, non_blocking=True) if isinstance(value, torch.Tensor) else value
        for key, value in month_data.items()
    }


def sample_year_batch(
    gen,
    batch_size,
    device,
    min_pc=0.30,
    max_pc=0.50,
    include_q10_grid=False,
    include_q10_target=False,
    temperature_feature_idx=None,
):
    n_chamber = gen.n_chamber
    if (include_q10_grid or include_q10_target) and temperature_feature_idx is None:
        raise ValueError("Q10 requires temperature inputs. Use --with_env or --driver_only.")

    valid_sids_for_year = []
    max_chamber_year = 2024
    chamber_x_for_time = getattr(gen, "chamber_x_raw", gen.chamber_x)
    
    while len(valid_sids_for_year) < 2:
        yi = np.random.randint(gen.year_start, max_chamber_year + 1)
        valid_sids_for_year = []
        
        for sid in range(n_chamber):
            time_vals = chamber_x_for_time[sid, :, 0]
            first_valid = np.where(~np.isnan(time_vals))[0]
            if len(first_valid) > 0:
                y, _ = time_feature_to_year_month(time_vals[first_valid[0]])
                if y == yi:
                    valid_sids_for_year.append(sid)
                    
    valid_sids_for_year = np.array(valid_sids_for_year)

    if yi < gen.year_start:
        yi = gen.year_start
    if yi >= gen.year_end:
        yi = gen.year_end - 1
    tem_year_idx = yi - gen.year_start

    pc = np.random.uniform(min_pc, max_pc)

    months_data = []
    
    for month in range(12):
        xg = gen._norm_tem_x(gen.tem_x[tem_year_idx, :, :, month, :])       # (H, W, d_x)
        yg = gen._norm_tem_y(gen.tem_y[tem_year_idx, :, :, month]).unsqueeze(-1)  # (H, W, 1)
        
        xc_grid = xg.unsqueeze(0).expand(batch_size, -1, -1, -1).to(device)
        yc_grid = yg.unsqueeze(0).expand(batch_size, -1, -1, -1).to(device)
        xc_grid_up10 = (
            _temperature_up10(
                xc_grid,
                gen.tem_x_std[temperature_feature_idx],
                feature_idx=temperature_feature_idx,
            )
            if include_q10_grid else None
        )

        cx_month_all = gen.chamber_x[valid_sids_for_year, month, :]
        cy_month_all = gen.chamber_y[valid_sids_for_year, month]
        valid_mask = (~np.isnan(cx_month_all).any(axis=1)) & (~np.isnan(cy_month_all))
        
        valid_sids_this_month = valid_sids_for_year[valid_mask]
        n_valid_this_month = len(valid_sids_this_month)

        if n_valid_this_month < 2:
            # print(f"Warning: Year {yi} Month {month+1} has only {n_valid_this_month} valid stations. Using empty context/target.")
            d_x_feat = gen.chamber_x.shape[-1]
            months_data.append({
                'xc_grid': xc_grid, 'yc_grid': yc_grid,
                'xc_off': torch.zeros(batch_size, 0, d_x_feat, device=device),
                'yc_off': torch.zeros(batch_size, 0, 1, device=device),
                'xt': torch.zeros(batch_size, 0, d_x_feat, device=device),
                'yt': torch.zeros(batch_size, 0, 1, device=device),
                'vt': torch.zeros(batch_size, 0, dtype=torch.bool, device=device),
                'xc_grid_up10': xc_grid_up10,
                'xc_off_up10': torch.zeros(batch_size, 0, d_x_feat, device=device) if include_q10_grid else None,
                'xt_up10': torch.zeros(batch_size, 0, d_x_feat, device=device) if include_q10_target else None,
            })
            continue

        n_context = max(1, int(pc * n_valid_this_month))
        if n_context >= n_valid_this_month: 
            n_context = n_valid_this_month - 1
        n_target = n_valid_this_month - n_context

        batch_xc_off, batch_yc_off = [], []
        batch_xt, batch_yt, batch_vt = [], [], []

        for b in range(batch_size):
            perm = np.random.permutation(n_valid_this_month)
            context_idx = perm[:n_context]
            target_idx = perm[n_context:]

            sids_c = valid_sids_this_month[context_idx]
            sids_t = valid_sids_this_month[target_idx]

            cx_clean = gen.chamber_x[sids_c, month, :]
            cy_clean = gen.chamber_y[sids_c, month]
            batch_xc_off.append(gen._norm_chamber_x(cx_clean))
            batch_yc_off.append(gen._norm_chamber_y(cy_clean).unsqueeze(-1))

            tx_clean = gen.chamber_x[sids_t, month, :]
            ty_clean = gen.chamber_y[sids_t, month]
            batch_xt.append(gen._norm_chamber_x(tx_clean))
            batch_yt.append(gen._norm_chamber_y(ty_clean).unsqueeze(-1))
            
            batch_vt.append(torch.ones(n_target, dtype=torch.bool)) 

        xc_off = torch.stack(batch_xc_off).to(device)
        yc_off = torch.stack(batch_yc_off).to(device)
        xt = torch.stack(batch_xt).to(device)
        yt = torch.stack(batch_yt).to(device)
        vt = torch.stack(batch_vt).to(device)
        xc_off_up10 = (
            _temperature_up10(
                xc_off,
                gen.chamber_x_std[temperature_feature_idx],
                feature_idx=temperature_feature_idx,
            )
            if include_q10_grid else None
        )
        xt_up10 = (
            _temperature_up10(
                xt,
                gen.chamber_x_std[temperature_feature_idx],
                feature_idx=temperature_feature_idx,
            )
            if include_q10_target else None
        )
        months_data.append({
            'xc_grid': xc_grid,
            'yc_grid': yc_grid,
            'xc_off': xc_off,
            'yc_off': yc_off,
            'xt': xt,
            'yt': yt,
            'vt': vt,
            'xc_grid_up10': xc_grid_up10,
            'xc_off_up10': xc_off_up10,
            'xt_up10': xt_up10,
        })

    return months_data

def spatial_train_only(train_gen: MethaneTNPDataGenerator, test_gen: MethaneTNPDataGenerator, device: torch.device, model: PseudoTokenTNP, 
                       num_epochs: int, optimizer: torch.optim.Optimizer, scheduler: torch.optim.lr_scheduler._LRScheduler, scaler: torch.amp.GradScaler, grad_clip: float, log_interval: int, save_dir: str, scenario: str, with_env: str, logger: logging.Logger,
                       fold: int = 0):
    print("Starting training...")
    logger.info("Starting training...")

    losses = []
    r2s = []
    rmses = []

    for epoch in range(1, num_epochs + 1):
        model.train()
        reset_cuda_peak_memory(device)
        epoch_loss = 0.0
        epoch_batches = 0
        t0 = time.time()

        for batch in train_gen:
            # --- Move to device ---
            xc_grid = batch.xc_grid.to(device)   # (B, 278, 718, 3)
            yc_grid = batch.yc_grid.to(device)   # (B, 278, 718, 1)
            xc_off = batch.xc.to(device)          # (B, max_Nc, 3)
            yc_off = batch.yc.to(device)           # (B, max_Nc, 1)
            xt = batch.xt.to(device)               # (B, max_Nt, 3)
            yt = batch.yt.to(device)               # (B, max_Nt, 1)

            # --- Forward ---
            with torch.amp.autocast('cuda'):
                dist, driver_dist, methane_from_drivers = model(
                    xc_grid=xc_grid,
                    yc_grid=yc_grid,
                    xc_off=xc_off,
                    yc_off=yc_off,
                    xt=xt,
                )

                # --- NLL loss, masked over valid target positions ---
                log_probs = dist.log_prob(yt)  # (B, max_Nt, d_y)

                valid_mask = batch.vt.to(device)  # (B, max_Nt), True=valid
                valid_mask_expanded = valid_mask.unsqueeze(-1).expand_as(log_probs)

                n_valid = valid_mask_expanded.sum().clamp(min=1)
                main_nll = -(log_probs * valid_mask_expanded).sum() / n_valid

                if driver_dist is not None:
                    # ---Add driver loss ---
                    xt_drivers = xt[..., 3:] # (B, max_Nt, d_x-3=19)
                    driver_log_probs = driver_dist.log_prob(xt_drivers)  # (B, max_Nt, d_drivers)
                    driver_valid_exp = valid_mask.unsqueeze(-1).expand_as(driver_log_probs)
                    n_valid_d = driver_valid_exp.sum().clamp(min=1)
                    driver_nll = -(driver_log_probs * driver_valid_exp).sum() / n_valid_d

                    # ---add methane-from-driver loss ---
                    methane_log_probs = methane_from_drivers.log_prob(yt)  # (B, max_Nt, d_y)
                    methane_valid_exp = valid_mask.unsqueeze(-1).expand_as(methane_log_probs)
                    n_valid_m = methane_valid_exp.sum().clamp(min=1)
                    methane_nll = -(methane_log_probs * methane_valid_exp).sum() / n_valid_m

                    weight_driver_loss = 0.01
                    weight_methane_loss = 0.05
                    nll = main_nll + weight_driver_loss * driver_nll + weight_methane_loss * methane_nll
                else:
                    driver_nll = torch.tensor(0.0)
                    methane_nll = torch.tensor(0.0)
                    nll = main_nll

            # --- Backward ---
            optimizer.zero_grad()
            # nll.backward()
            scaler.scale(nll).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
            # optimizer.step()
            scaler.step(optimizer)
            scaler.update()

            epoch_loss += nll.item()
            epoch_batches += 1

        avg_loss = epoch_loss / max(epoch_batches, 1)
        if device.type == "cuda":
            torch.cuda.synchronize(device)
        elapsed = time.time() - t0
        memory_msg = format_cuda_peak_memory(device)

        scheduler.step()
        if epoch % log_interval == 0 or epoch == 1:
            print(
                f"Epoch {epoch:4d}/{num_epochs} | "
                f"NLL: {avg_loss:.4f} | "
                f'Methane NLL: {main_nll.item():.4f} | '
                f"Driver NLL: {driver_nll.item():.4f} | "
                f"predicted methane NLL: {methane_nll.item():.4f} | "
                f"{memory_msg} | "
                f"Time: {elapsed:.1f}s | "
                f"Batches: {epoch_batches}"
            )
        logger.info(
                f"Epoch {epoch:4d}/{num_epochs} | "
                f"NLL: {avg_loss:.4f} | "
                f'Methane NLL: {main_nll.item():.4f} | '
                f"Driver NLL: {driver_nll.item():.4f} | "
                f"predicted methane NLL: {methane_nll.item():.4f} | "
                f"{memory_msg} | "
                f"Time: {elapsed:.1f}s | "
                f"Batches: {epoch_batches}"
            )
    
    # TARGET: find the best running epochs
        if args.test:
            rmse, r2 = eval_temporal(model, test_gen, train_gen, device, logger, use_temporal=False)
            losses.append(avg_loss)
            r2s.append(r2)
            rmses.append(rmse)
    if args.test:
        draw_training_curves(losses, r2s, rmses, save_dir, scenario, with_env, logger, use_temporal=False)
        exit()

    # Save the last epoch model. Spatial-random folds must not overwrite one another.
    model_path = os.path.join(
        save_dir,
        checkpoint_filename(scenario, with_env, use_temporal=False, fold=fold),
    )
    torch.save(model.state_dict(), model_path)
    print(f"Saved checkpoint: {model_path}")
    logger.info(f"Saved checkpoint: {model_path}")

    print(f"\nTraining complete. Last NLL: {avg_loss:.4f}")
    logger.info(f"Training complete. Last NLL: {avg_loss:.4f}")


def train_with_temporal(model: PseudoTokenTNP, train_gen: MethaneTNPDataGenerator, test_gen: MethaneTNPDataGenerator, device: torch.device, num_epochs: int,
                         samples_per_epoch: int, batch_size: int,
                         optimizer: torch.optim.Optimizer, scheduler: torch.optim.lr_scheduler._LRScheduler, scaler: torch.amp.GradScaler, grad_clip: float, log_interval: int, save_dir: str, scenario: str, with_env: str, logger: logging.Logger,
                         temperature_feature_idx: int = None, fold: int = 0):
    print("Starting training...")
    logger.info("Starting training...")
    n_batches_per_epoch = samples_per_epoch // batch_size

    losses = []
    r2s = []
    rmses = []
    storage_device = torch.device("cpu") if device.type == "cuda" else device

    for epoch in range(1, num_epochs + 1):
        model.train()
        reset_cuda_peak_memory(device)
        epoch_loss = 0.0
        epoch_batches = 0
        t0 = time.time()

        for batch in range(n_batches_per_epoch):
            # Keep the 12-month batch on CPU and move one month at a time.
            months_data = sample_year_batch(
                train_gen,
                batch_size,
                storage_device,
                include_q10_grid=args.q10,
                include_q10_target=args.q10_target,
                temperature_feature_idx=temperature_feature_idx,
            )
            total_valid = sum(bool(md['vt'].any().item()) for md in months_data)
            if total_valid == 0:
                print(f"Warning: epoch {epoch} batch {batch} - No valid targets in this batch. Skipping backward step.")
                optimizer.zero_grad(set_to_none=True)
                continue

            optimizer.zero_grad(set_to_none=True)

            h = None # initial hidden state for each year
            z_current = None # initial latent embedding for each year (for potential Q10 constraint)
            q10_loss = torch.tensor(0.0, device=device) # initialize Q10 loss for this batch
            batch_nll = 0.0

            for month in range(12):
                md = _move_month_to_device(months_data[month], device)
                months_data[month] = None

                has_valid_targets = bool(md['vt'].any().item())
                with torch.amp.autocast('cuda'):
                    if z_current is not None:
                        z_current = z_current.detach()  # Detach to prevent gradients from flowing back through time indefinitely
                    if h is not None:
                        h = h.detach()
                    dist, driver_dist, methane_from_drivers, h, z_current, q10_loss = \
                        model.forward_single_month(
                            md['xc_grid'], md['yc_grid'],
                            md['xc_off'], md['yc_off'],
                            md['xt'], h_prev=h,
                            xc_grid_up10=md['xc_grid_up10'], xc_off_up10=md['xc_off_up10'], z_prev=z_current,
                            xt_up10=md['xt_up10'],
                        )

                    # --- NLL loss, masked over valid targets ---
                    log_probs = dist.log_prob(md['yt'])          # (B, Nt, d_y)
                    valid_mask = md['vt'].unsqueeze(-1).expand_as(log_probs)
                    n_valid = valid_mask.sum().clamp(min=1)
                    month_nll = -(log_probs * valid_mask).sum() / n_valid

                    if (args.q10 or args.q10_target) and q10_loss is not None:
                        q10_loss = 0.1 * q10_loss  # weight for Q10 loss
                        month_nll = month_nll + q10_loss 


                    if driver_dist is not None:
                        # ---Add driver loss ---
                        xt_drivers = md['xt'][..., 3:] # (B, max_Nt, d_x-3=19)
                        driver_log_probs = driver_dist.log_prob(xt_drivers)  # (B, max_Nt, d_drivers)
                        driver_valid_exp = valid_mask.unsqueeze(-1).expand_as(driver_log_probs)
                        n_valid_d = driver_valid_exp.sum().clamp(min=1)
                        driver_nll = -(driver_log_probs * driver_valid_exp).sum() / n_valid_d

                        # ---add methane-from-driver loss ---
                        methane_log_probs = methane_from_drivers.log_prob(md['yt'])  # (B, max_Nt, d_y)
                        methane_valid_exp = valid_mask.unsqueeze(-1).expand_as(methane_log_probs)
                        n_valid_m = methane_valid_exp.sum().clamp(min=1)
                        methane_nll = -(methane_log_probs * methane_valid_exp).sum() / n_valid_m

                        weight_driver_loss = 0.01
                        weight_methane_loss = 0.05
                        nll = month_nll + weight_driver_loss * driver_nll + weight_methane_loss * methane_nll
                    else:
                        driver_nll = torch.tensor(0.0)
                        methane_nll = torch.tensor(0.0)
                        nll = month_nll

                if has_valid_targets:
                    scaled_nll = nll / total_valid
                    scaler.scale(scaled_nll).backward()
                    batch_nll += scaled_nll.detach().float().item()

                if z_current is not None:
                    z_current = z_current.detach()
                if h is not None:
                    h = h.detach()

            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
            scaler.step(optimizer)
            scaler.update()

            epoch_loss += batch_nll
            epoch_batches += 1

        avg_loss = epoch_loss / max(epoch_batches, 1)
        if device.type == "cuda":
            torch.cuda.synchronize(device)
        elapsed = time.time() - t0
        memory_msg = format_cuda_peak_memory(device)

        scheduler.step()
        if epoch % log_interval == 0 or epoch == 1:
            print(
                f"Epoch {epoch:4d}/{num_epochs} | "
                f"NLL: {avg_loss:.4f} | "
                f"q10_loss: {q10_loss:.4f} | "
                f"{memory_msg} | "
                f"Time: {elapsed:.1f}s | "
                f"Batches: {epoch_batches}"
            )
        logger.info(
            f"Epoch {epoch:4d}/{num_epochs} | "
            f"NLL: {avg_loss:.4f} | "
            f"q10_loss: {q10_loss:.4f} | "
            f"{memory_msg} | "
            f"Time: {elapsed:.1f}s | "
            f"Batches: {epoch_batches}"
        )
    
    # TARGET: find the best running epochs 
        if args.test:
            rmse, r2 = eval_temporal(model, test_gen, train_gen, device, logger, use_temporal=True)
            losses.append(avg_loss)
            r2s.append(r2)
            rmses.append(rmse)
    if args.test:
        draw_training_curves(losses, r2s, rmses, save_dir, scenario, with_env, logger, use_temporal=True)
        exit()

    # Save the last epoch model. Spatial-random folds must not overwrite one another.
    model_path = os.path.join(
        save_dir,
        checkpoint_filename(scenario, with_env, use_temporal=True, fold=fold),
    )
    torch.save(model.state_dict(), model_path)
    print(f"Saved checkpoint: {model_path}")
    logger.info(f"Saved checkpoint: {model_path}")


if __name__ == "__main__":
    scenario = args.task
    env_flag = "with_vars" if args.with_env else "no_vars"
    usetemporal_flag = "temporal" if args.use_temporal else "spatial_only"
    tem_y_input_flag = "_tem_y_input" if args.tem_y_input else ""
    run_id = args.run_id or os.environ.get("METHANE_RUN_ID")
    log_dir = os.path.join("logs", run_id) if run_id else "logs"
    checkpoint_dir = os.path.join("checkpoints", run_id) if run_id else "checkpoints"
    os.makedirs(log_dir, exist_ok=True)
    os.makedirs(checkpoint_dir, exist_ok=True)
    os.environ["METHANE_CHECKPOINT_DIR"] = checkpoint_dir

    logging.basicConfig(
        filename=os.path.join(log_dir, f"{args.model}_{scenario}_{env_flag}_{usetemporal_flag}{tem_y_input_flag}.log") if scenario else os.path.join(log_dir, "training-unknown.log"),
        filemode="a",
        format="%(asctime)s - %(levelname)s - %(message)s",
        level=logging.INFO 
    )
    logger = logging.getLogger()
    model = args.model
    baseline_model_key = model.replace("-", "").replace("_", "").lower()
    if model == 'TNP':
        logger.info(f"Training PseudoTokenTNP on {scenario} scenario")
        if scenario in ('temporal', 'all'):
            train(logger=logger, scenario=scenario, with_env=env_flag, use_temporal=args.use_temporal)
        elif scenario in ('spatial_random', 'spatial_region'):
            rmses = []
            r2s = []
            for fold in range(5):
                logger.info(f"Starting fold {fold+1} for spatial scenario")
                rmse, r2 = train(logger=logger, scenario=scenario, with_env=env_flag, fold=fold, use_temporal=args.use_temporal)
                rmses.append(rmse)
                r2s.append(r2)
            avg_rmse = np.mean(rmses)
            avg_r2 = np.mean(r2s)
            print(f"Average across folds | RMSE: {avg_rmse:.4f} | R2: {avg_r2:.4f}")
            logger.info(f"Average across folds | RMSE: {avg_rmse:.4f} | R2: {avg_r2:.4f}")
        else:
            raise ValueError("scenario must be 'temporal', 'spatial_random', 'spatial_region', or 'all'")
    elif baseline_model_key in ('lstm', 'transformer', 'itransformer', 'timemixer', 'duet', 'stssdl', 'flowmixer', 'timexer'):
        from train_baseline import train_baseline
        logger.info(f"Training {model} on {scenario} scenario")
        if scenario == 'temporal':
            train_baseline(
                logger=logger, scenario=scenario, model_name=model,
                include_tem_y_input=args.tem_y_input,
            )
        elif scenario in ('spatial_random', 'spatial_region'):
            rmses = []
            r2s = []
            for fold in range(5):
                logger.info(f"Starting fold {fold+1} for spatial scenario")
                rmse, r2 = train_baseline(
                    logger=logger, scenario=scenario, model_name=model, fold=fold,
                    include_tem_y_input=args.tem_y_input,
                )
                rmses.append(rmse)
                r2s.append(r2)
            avg_rmse = np.mean(rmses)
            avg_r2 = np.mean(r2s)
            print(f"Average across folds | RMSE: {avg_rmse:.4f} | R2: {avg_r2:.4f}")
            logger.info(f"Average across folds | RMSE: {avg_rmse:.4f} | R2: {avg_r2:.4f}")
        else:
            raise ValueError("Baseline all-data training is not wired here; use --model TNP --task all.")
