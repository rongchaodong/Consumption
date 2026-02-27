import os, time
import numpy as np
import torch
import torch.nn as nn
import argparse
from torch.utils.data import DataLoader
import math
import logging
from sklearn.metrics import mean_squared_error, r2_score
from config import Config
from model import LSTM, Transformer, iTransformer, Pyraformer, TSMixer, TimeMixer, PatchTST, P_sLSTM, DUET
from dataset import ChamberInterpolationDataset
from interpolation import Interpolation


config = Config(interpolation=True)
criterion = nn.MSELoss()

parser = argparse.ArgumentParser(description="training base model for methane dataset")
parser.add_argument("--dataset", type=str, help="Dataset selection: FLUXNET or chamber")
parser.add_argument("--model", type=str, help="Model selection")
parser.add_argument("--interpolate", type=str, default="interpolate", help="Model selection: interpolate, or copy")
parser.add_argument("--epoch", type=int, default=1000, help="Training epoches")
parser.add_argument("--lr", type=float, default=0.005, help="Learning rate")
args = parser.parse_args()


logging.basicConfig(
    filename=f"log/inter_{args.dataset}_{args.model}.log" , 
    filemode="a",
    format="%(asctime)s - %(levelname)s - %(message)s",
    level=logging.INFO 
)

logger = logging.getLogger()

#model selection
if args.model == 'lstm':
    model = LSTM(config).to(config.device)
elif args.model == 'transformer':
    model = Transformer(config).to(config.device)
elif args.model == 'itransformer':
    model = iTransformer(config).to(config.device)
elif args.model == 'pyraformer':
    model = Pyraformer(config).to(config.device)
elif args.model == 'tsmixer':
    model = TSMixer(config).to(config.device)
elif args.model == 'timemixer':
    model = TimeMixer(config).to(config.device)
elif args.model == 'patchtst':
    model = PatchTST(config).to(config.device)
elif args.model == 'pslstm':
    model = P_sLSTM(config).to(config.device)
elif args.model == 'duet':
    model = DUET(config).to(config.device)
elif args.model == 'interpolation':
    model = Interpolation().to(config.device)


optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)

# total_params = sum(p.numel() for p in model.parameters())
# print(f"Model {args.model} has: {total_params} parameters.")

def obs_train(epoches : int, train_dataloader: DataLoader, test_dataloader: DataLoader):
    #hyperparameter

    patience = 100
    min_delta = 1e-5
    wait = 0
    r2_max = -10.0

    for epoch in range(epoches):
        logger.info(f'Epoch {epoch}: Training start.')
        running_loss = 0.0
        model.train()
        for batch_X, batch_y in train_dataloader:
            batch_X = batch_X.to(config.device)
            batch_y = batch_y.to(config.device)
            # if torch.isnan(batch_X).any():
            #     continue
            # print("batch_X shape:", batch_X)
            # print("batch_y shape:", batch_y)
            # exit()
            fined_input, prediction = model(batch_X)
            # print("prediction shape:", prediction)
            # exit()

            # add masking for missing values in observed data, it should not affect simulated data
            batch_y = batch_y.squeeze(-1)
            mask = ~torch.isnan(batch_y)
            if prediction.shape != mask.shape:
                prediction = prediction.unsqueeze(0)
            loss = criterion(prediction[mask], batch_y[mask])
            # print("loss:", loss.item())

            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()

            running_loss += loss.item()
            # print("running_loss:", running_loss)

        avg_loss = math.sqrt(running_loss / len(train_dataloader))
        # print("avg_loss:", avg_loss)
        # exit()
        logger.info(f'Epoch {epoch}: Training loss {avg_loss*23:.4f}')

        model.eval()
        logger.info(f'Epoch {epoch}: eval start.')
        all_predictions = []
        all_targets = []
        with torch.no_grad():
            for batch_X, batch_y in test_dataloader:
                batch_X = batch_X.to(config.device)
                batch_y = batch_y.to(config.device)
                final_input, prediction = model(batch_X)
                all_predictions.append(prediction.cpu().numpy().reshape(-1))
                all_targets.append(batch_y.cpu().numpy().reshape(-1))
                # print("trained input:", final_input[0])
                # print("original center input:", batch_X[0, 4,:, :])

        all_predictions = np.concatenate(all_predictions, axis=0)
        all_targets = np.concatenate(all_targets, axis=0)
        mask = ~np.isnan(all_targets)
        prediction_mask = ~np.isnan(all_predictions)
        mask = mask & prediction_mask

        rmse = np.sqrt(mean_squared_error(all_targets[mask], all_predictions[mask]))
        nrmse = rmse / np.mean(all_targets[mask])
        r2 = r2_score(all_targets[mask], all_predictions[mask])

        logger.info(f'testing rmse {rmse:.4f}, nrmse {nrmse:.4f}, r2 score {r2:.4f}')

        # early stopping check
        if r2 > r2_max + min_delta:
            r2_max = r2
            wait = 0
            record_param = model.state_dict()
            best_nrmse = nrmse
            best_r2 = r2
            output_dir = f'../model_save/{args.model}'
            os.makedirs(output_dir, exist_ok=True)
            time.sleep(1)
            torch.save(record_param, f'../model_save/{args.model}/inter_{args.dataset}.pth')
            logger.info(f"New best model saved at epoch {epoch} with R2 = {r2:.4f}")

        else:
            wait += 1
            logger.info(f"No improvement in R2 for {wait} epoch(s)")

        if wait >= patience:
            logger.info(f"Early stopping triggered at epoch {epoch}")
            break
    
    return best_nrmse, best_r2

def main():
    if args.dataset == "FLUXNET":
        train_dataset = FluxnetBaselineDataset(config, mode='train')
        train_dataloader = DataLoader(train_dataset, batch_size=4, shuffle=True)
        test_dataset = FluxnetBaselineDataset(config, mode='test')
        test_dataset.mean_vals = train_dataset.mean_vals
        test_dataset.std_vals = train_dataset.std_vals
        test_dataloader = DataLoader(test_dataset, batch_size=4, shuffle=False)
        best_nrmse, best_r2 = obs_train(args.epoch, train_dataloader, test_dataloader)
    elif args.dataset == "chamber":
        train_dataset = ChamberInterpolationDataset(config, mode='train', processing_method=args.interpolate)
        train_dataloader = DataLoader(train_dataset, batch_size=4, shuffle=True)
        test_dataset = ChamberInterpolationDataset(config, mode='test', processing_method=args.interpolate)
        test_dataset.mean_vals = train_dataset.mean_vals
        test_dataset.std_vals = train_dataset.std_vals
        test_dataloader = DataLoader(test_dataset, batch_size=4, shuffle=False)
        best_nrmse, best_r2 = obs_train(args.epoch, train_dataloader, test_dataloader)
if __name__ == "__main__":
    main()