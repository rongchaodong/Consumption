"""Shared Base LSTM training loop for temporal, spatial and all-data fits."""

import logging
import os

import torch
import torch.nn.functional as F


def train_base(model, loader, config, args, checkpoint):
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=args.epoch, eta_min=1e-6
    )

    history = []
    for epoch in range(args.epoch):
        model.train()
        running_loss = 0.0
        samples, steps = 0, 0
        for x, target in loader:
            x = x.to(config.device)
            target = target.to(config.device)
            if torch.isnan(x).any():
                continue

            _, pred = model(x)
            mask = ~torch.isnan(target)
            loss = F.mse_loss(pred[mask], target[mask])

            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            running_loss += loss.item()
            samples += len(x)
            steps += 1

        scheduler.step()
        message = (
            f"Base epoch {epoch + 1}/{args.epoch}, "
            f"loss={running_loss / len(loader):.6f}, samples={samples}, optimizer_steps={steps}"
        )
        print(message)
        logging.info(message)
        history.append(dict(epoch=epoch + 1, training_loss=running_loss / len(loader),
                            samples=samples, optimizer_steps=steps))

    os.makedirs(os.path.dirname(checkpoint), exist_ok=True)
    torch.save(model.state_dict(), checkpoint)
    return history
