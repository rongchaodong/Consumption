import torch
import torch.nn as nn
from torch.utils.data import DataLoader
import torch.optim as optim
from config import Config
from INR import INRDataset, FourierFeatureMLP, SIREN

from torch.amp import autocast, GradScaler

config = Config()
device = config.device

if __name__ == "__main__":
    train_years = list(range(1979, 1980))
    train_dataset = INRDataset(config, years=train_years, train=True)

    train_loader = DataLoader(
        dataset=train_dataset, 
        batch_size=4096, 
        shuffle=True,
        num_workers=4,
        pin_memory=True
        )

    model = FourierFeatureMLP(
        in_features=4,       
        hidden_features=256, 
        hidden_layers=4, 
        out_features=2, 
        ).to(device)
    
    # model = SIREN(in_features=4, hidden_features=256).to(device)

    criterion = nn.MSELoss()

    optimizer = optim.Adam(model.parameters(), lr=1e-3)
    # scaler = GradScaler()

    num_epochs = 30
    best_loss = float('inf')

    for epoch in range(num_epochs):
        model.train()
        running_loss = 0.0

        for batch_idx, (inputs, targets) in enumerate(train_loader):

            inputs = inputs.to(device)
            targets = targets.to(device)
            
            optimizer.zero_grad()
            
            # with autocast('cuda'):
            predictions = model(inputs) # shape: (Batch, 2)
            # print(predictions[0], targets[0])
            # print(predictions[0].detach().cpu().numpy().reshape(-1) * train_dataset.std + train_dataset.mean, targets[0].detach().cpu().numpy().reshape(-1) * train_dataset.std + train_dataset.mean)
            # exit()
            
            loss = criterion(predictions, targets)
            
            loss.backward()
            # scaler.scale(loss).backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()
            # scaler.step(optimizer)
            # scaler.update()
            
            running_loss += loss.item()
            
        epoch_loss = running_loss / len(train_loader)
        if epoch_loss < best_loss:
            best_loss = epoch_loss
            torch.save(model.state_dict(), 'best_inr_fourier_mlp.pth')
        print(f"===> Epoch {epoch+1} Complete | Average Loss: {epoch_loss:.6f}")
