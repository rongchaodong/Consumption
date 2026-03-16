import torch
from torch import nn
from torch.utils.data import DataLoader
from training.datasets.methane_dataset import MethaneDataset
from training.models.tnp import TNPModel
from training.utils.preprocessing import preprocess_data

def train_model(model, dataloader, criterion, optimizer, num_epochs):
    model.train()
    for epoch in range(num_epochs):
        for batch in dataloader:
            inputs, targets = batch
            inputs = preprocess_data(inputs)  # Preprocess the inputs

            optimizer.zero_grad()
            outputs = model(inputs)
            loss = criterion(outputs, targets)
            loss.backward()
            optimizer.step()

            print(f'Epoch [{epoch+1}/{num_epochs}], Loss: {loss.item():.4f}')

def main():
    # Hyperparameters
    num_epochs = 50
    batch_size = 32
    learning_rate = 0.001

    # Load dataset
    dataset = MethaneDataset()
    dataloader = DataLoader(dataset, batch_size=batch_size, shuffle=True)

    # Initialize model, criterion, and optimizer
    model = TNPModel()
    criterion = nn.MSELoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=learning_rate)

    # Train the model
    train_model(model, dataloader, criterion, optimizer, num_epochs)

if __name__ == "__main__":
    main()