import torch
import time
import os
from dataset import MethaneTNPDataGenerator
from PseudoTokenTNP import PseudoTokenTNP 


def train():
    # =============================================
    # Config
    # =============================================
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    # Data
    samples_per_epoch = 1024
    batch_size = 4  
    min_pc = 0.0001
    max_pc = 0.30
    pt = 1.0

    # Model
    d_x = 3           # (time, lat, lon) shared
    d_y = 1
    d_model = 128
    coarse_grid_shape = (32, 64)

    # Training
    num_epochs = 200
    lr = 5e-4
    grad_clip = 0.5
    log_interval = 5
    save_dir = "./checkpoints"
    os.makedirs(save_dir, exist_ok=True)

    # =============================================
    # Data
    # =============================================
    print("Loading data...")

    # =============================================
    # 实验1: Temporal Extrapolation
    # =============================================
    train_gen_temporal = MethaneTNPDataGenerator(
        samples_per_epoch=1024, batch_size=4,
        year_range=(1979, 2014),   # 训练: 1979-2013
    )
    test_gen_temporal = MethaneTNPDataGenerator(
        samples_per_epoch=256, batch_size=4,
        year_range=(2014, 2019),   # 测试: 2014-2018
    )

    # =============================================
    # 实验2: Spatial Random Split
    # =============================================
    train_gen_spatial_rand = MethaneTNPDataGenerator(
        samples_per_epoch=1024, batch_size=4,
        spatial_split='random_train',
        spatial_seed=42,
        spatial_train_ratio=0.8,
    )
    test_gen_spatial_rand = MethaneTNPDataGenerator(
        samples_per_epoch=256, batch_size=4,
        spatial_split='random_test',
        spatial_seed=42,           # 必须跟train一样的seed
        spatial_train_ratio=0.8,
    )

    # =============================================
    # 实验3: Spatial Regional Split (比如留出欧洲)
    # =============================================
    train_gen_spatial_region = MethaneTNPDataGenerator(
        samples_per_epoch=1024, batch_size=4,
        spatial_split='region_train',
        test_region='europe',
    )
    test_gen_spatial_region = MethaneTNPDataGenerator(
        samples_per_epoch=256, batch_size=4,
        spatial_split='region_test',
        test_region='europe',
    )

    # train_gen = MethaneTNPDataGenerator(
    #     samples_per_epoch=samples_per_epoch,
    #     batch_size=batch_size,
    #     min_pc=min_pc,
    #     max_pc=max_pc,
    #     pt=pt,
    #     chamber_dir="../../../data_processed/chamber/all/",
    #     tem_dir="../../../data_processed/TEM/full/",
    #     tem_input_vars=slice(0, 3),
    # )
    train_gen = train_gen_spatial_region

    # =============================================
    # Model
    # =============================================
    model = PseudoTokenTNP(
        d_x=d_x,
        d_y=d_y,
        d_model=d_model,
    ).to(device)

    num_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"Model parameters: {num_params / 1e6:.2f}M")

    optimizer = torch.optim.AdamW(model.parameters(), lr=lr)

    scaler = torch.amp.GradScaler('cuda')

    # =============================================
    # Training loop
    # =============================================
    best_loss = float("inf")

    for epoch in range(1, num_epochs + 1):
        model.train()
        epoch_loss = 0.0
        epoch_batches = 0
        t0 = time.time()

        for batch in train_gen:
            # --- Move to device ---
            xc_grid = batch.xc_grid.to(device)   # (B, 278, 718, 3)
            yc_grid = batch.yc_grid.to(device)   # (B, 278, 718, 1)
            xc_off = batch.xc.to(device)          # (B, max_Nc, V)
            yc_off = batch.yc.to(device)           # (B, max_Nc, 1)
            xt = batch.xt.to(device)               # (B, max_Nt, V)
            yt = batch.yt.to(device)               # (B, max_Nt, 1)

            # --- Padding mask for off-grid (padded positions are all zeros) ---
            off_padding_mask = (xc_off.abs().sum(dim=-1) == 0)   # (B, max_Nc), True=padding
            target_padding_mask = (xt.abs().sum(dim=-1) == 0)     # (B, max_Nt), True=padding

            # --- Forward ---
            # model.forward 现在返回 td.Normal distribution
            with torch.amp.autocast('cuda'):
                dist = model(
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
                nll = -(log_probs * valid_mask_expanded).sum() / n_valid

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
        elapsed = time.time() - t0

        if epoch % log_interval == 0 or epoch == 1:
            print(
                f"Epoch {epoch:4d}/{num_epochs} | "
                f"NLL: {avg_loss:.4f} | "
                f"Time: {elapsed:.1f}s | "
                f"Batches: {epoch_batches}"
            )

        # Save best
        if avg_loss < best_loss:
            best_loss = avg_loss
            torch.save(model.state_dict(), os.path.join(save_dir, "best_model.pt"))

        # Periodic save
        if epoch % 50 == 0:
            torch.save({
                "epoch": epoch,
                "model_state_dict": model.state_dict(),
                "optimizer_state_dict": optimizer.state_dict(),
                "loss": avg_loss,
            }, os.path.join(save_dir, f"checkpoint_epoch{epoch}.pt"))

    print(f"\nTraining complete. Best NLL: {best_loss:.4f}")


if __name__ == "__main__":
    train()