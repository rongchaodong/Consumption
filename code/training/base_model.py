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
from dataset import TEMTemporalDataset, MeMoTemporalDataset, FluxnetBaselineDataset, ChamberBaselineDataset, ChamberAllDataset
from alpha_earth import LSTM_AlphaEarth_v2


config = Config()
criterion = nn.MSELoss()

parser = argparse.ArgumentParser(description="training base model for methane dataset")
parser.add_argument("--simulated", action="store_true", help="training simulated data or observed data")
parser.add_argument("--model", type=str, help="Model selection")
parser.add_argument("--data_type", type=str, default="seq", help="Model selection: random, or seq")
parser.add_argument("--epoch", type=int, default=300, help="Training epoches")
parser.add_argument("--lr", type=float, default=0.001, help="Learning rate")
parser.add_argument("--context", type=int, default=4, help="Length of context year as prior knowledge used in hierarchy model")
parser.add_argument("--dataset", type=str, default="TEM", help="Dataset selection: TEM or MeMo")
parser.add_argument("--task", type=str, default="temporal", help="Task selection for chamber dataset: temporal or spatial")
parser.add_argument("--random_seed", type=int, default=42, help="Random seed for spatial split in chamber dataset")
args = parser.parse_args()

config.num_context_years = args.context


logging.basicConfig(
    filename=f"log/{args.dataset}_{args.data_type}_{args.model}.log" if args.simulated else f"log/{args.dataset}_{args.model}_{args.task}.log", 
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
elif args.model == 'lstm_alphaearth':
    model = LSTM_AlphaEarth_v2(config, use_spatial_attn=False).to(config.device)
if args.model == 'hierarchy' and args.data_type == "random" and not args.simulated:
    print("cannot train hierarchy model in random dataset!")
    exit(-1)

optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)

# total_params = sum(p.numel() for p in model.parameters())
# print(f"Model {args.model} has: {total_params} parameters.")

def obs_train(epoches : int, train_dataloader: DataLoader, test_dataloader: DataLoader):
    #hyperparameter
    if args.simulated:
        patience = 10
        min_delta = 1e-4
    else:
        patience = 50
        min_delta = 1e-5
    wait = 0
    r2_max = -10.0

    for epoch in range(epoches):
        logger.info(f'Epoch {epoch}: Training start.')
        running_loss = 0.0
        model.train()
        for batch_X, pixel_emb, all_years_embs, flag, batch_y in train_dataloader:
            batch_X = batch_X.to(config.device)
            pixel_emb = pixel_emb.to(config.device)
            all_years_embs = all_years_embs.to(config.device)
            flag = flag.to(config.device)
            batch_y = batch_y.to(config.device)
            if torch.isnan(batch_X).any():
                continue
            # print("batch_X shape:", batch_X.shape)
            if args.model == 'lstm_alphaearth':
                _, prediction = model(batch_X, pixel_emb, all_years_embs, flag)
            else:
                _, prediction = model(batch_X)
            # print("prediction shape:", prediction.shape)
            # exit()

            # add masking for missing values in observed data, it should not affect simulated data
            if not args.simulated:
                batch_y = batch_y.squeeze(-1)
                mask = ~torch.isnan(batch_y)
                if prediction.shape != mask.shape:
                    prediction = prediction.unsqueeze(0)
                loss = criterion(prediction[mask], batch_y[mask])
            else:
                loss = criterion(prediction, batch_y)

            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()

            running_loss += loss.item()

        avg_loss = math.sqrt(running_loss / len(train_dataloader))
        logger.info(f'Epoch {epoch}: Training loss {avg_loss*23:.4f}')

        model.eval()
        logger.info(f'Epoch {epoch}: eval start.')
        all_predictions = []
        all_targets = []
        with torch.no_grad():
            for batch_X, pixel_emb, all_years_embs, flag, batch_y in test_dataloader:
                batch_X = batch_X.to(config.device)
                pixel_emb = pixel_emb.to(config.device)
                all_years_embs = all_years_embs.to(config.device)
                flag = flag.to(config.device)
                batch_y = batch_y.to(config.device)
                if args.model == 'lstm_alphaearth':
                    _, prediction = model(batch_X, pixel_emb, all_years_embs, flag)
                else:
                    _, prediction = model(batch_X)
                all_predictions.append(prediction.cpu().numpy().reshape(-1))
                all_targets.append(batch_y.cpu().numpy().reshape(-1))

        all_predictions = np.concatenate(all_predictions, axis=0)
        all_targets = np.concatenate(all_targets, axis=0)
        mask = ~np.isnan(all_targets)

        rmse = np.sqrt(mean_squared_error(all_targets[mask], all_predictions[mask]))
        # nrmse = rmse / np.mean(all_targets[mask])
        r2 = r2_score(all_targets[mask], all_predictions[mask])

        logger.info(f'testing rmse {rmse:.4f}, r2 score {r2:.4f}')

        # early stopping check
        if r2 > r2_max + min_delta:
            r2_max = r2
            wait = 0
            record_param = model.state_dict()
            best_rmse = rmse
            best_r2 = r2
            output_dir = f'../model_save/{args.model}'
            os.makedirs(output_dir, exist_ok=True)
            if args.simulated:
                torch.save(record_param, f'../model_save/{args.model}/{args.dataset}_base.pth')
                logger.info(f"New best model saved at epoch {epoch} with R2 = {r2:.4f}")
            else:
                time.sleep(1)
                torch.save(record_param, f'../model_save/{args.model}/{args.dataset}_{args.task}_obs.pth')
                logger.info(f"New best model saved at epoch {epoch} with R2 = {r2:.4f}")

        else:
            wait += 1
            logger.info(f"No improvement in R2 for {wait} epoch(s)")

        if wait >= patience:
            logger.info(f"Early stopping triggered at epoch {epoch}")
            break
    
    return best_rmse, best_r2

def main():
    if args.simulated:
        if args.dataset == "TEM":
            train_years = range(1979, 1999)
            train_dataset = TEMTemporalDataset(config, train_years, train=True)
            train_dataloader = DataLoader(train_dataset, batch_size=512, shuffle=True, num_workers=4, persistent_workers=True)
            test_years = range(1999, 2019)
            test_dataset = TEMTemporalDataset(config, test_years, train=False)
            test_dataset.mean_vals = train_dataset.mean_vals
            test_dataset.std_vals = train_dataset.std_vals
            test_dataloader = DataLoader(test_dataset, batch_size=512, shuffle=False, num_workers=2, persistent_workers=True)
            obs_train(args.epoch, train_dataloader, test_dataloader)
        elif args.dataset == "MeMo":
            train_years = range(1990, 2000)
            train_dataset = MeMoTemporalDataset(config, train_years, train=True)
            train_dataloader = DataLoader(train_dataset, batch_size=512, shuffle=True, num_workers=8)
            test_years = range(2000, 2010)
            test_dataset = MeMoTemporalDataset(config, test_years, train=False)
            test_dataset.mean_vals = train_dataset.mean_vals
            test_dataset.std_vals = train_dataset.std_vals
            test_dataloader = DataLoader(test_dataset, batch_size=512, shuffle=False, num_workers=8)
            obs_train(args.epoch, train_dataloader, test_dataloader)
    else: # observed data training
        if args.dataset == "FLUXNET":
            train_dataset = FluxnetBaselineDataset(config, mode='train')
            train_dataloader = DataLoader(train_dataset, batch_size=4, shuffle=True)
            test_dataset = FluxnetBaselineDataset(config, mode='test')
            test_dataset.mean_vals = train_dataset.mean_vals
            test_dataset.std_vals = train_dataset.std_vals
            test_dataloader = DataLoader(test_dataset, batch_size=4, shuffle=False)
            best_rmse, best_r2 = obs_train(args.epoch, train_dataloader, test_dataloader)
        elif args.dataset == "chamber":
            # train_dataset = ChamberBaselineDataset(config, mode='train')
            # train_dataloader = DataLoader(train_dataset, batch_size=4, shuffle=True)
            # test_dataset = ChamberBaselineDataset(config, mode='test')
            if args.task == "temporal":
                train_dataset = ChamberAllDataset(config, mode='train')
                train_dataloader = DataLoader(train_dataset, batch_size=4, shuffle=True)
                test_dataset = ChamberAllDataset(config, mode='test')
                test_dataset.mean_vals = train_dataset.mean_vals
                test_dataset.std_vals = train_dataset.std_vals
                test_dataloader = DataLoader(test_dataset, batch_size=4, shuffle=False)
                best_rmse, best_r2 = obs_train(args.epoch, train_dataloader, test_dataloader)
                print(f"temporal Best RMSE: {best_rmse:.4f}, Best R2: {best_r2:.4f}")
            elif args.task == "spatial":
                all_fold_metrics = []
                for fold in range(5): 
                    seed = 42
                    train_dataset = ChamberAllDataset(config, mode='train', task_type='spatial', random_seed=seed, fold=fold)
                    test_dataset = ChamberAllDataset(config, mode='test', task_type='spatial', random_seed=seed, fold=fold)
                    train_dataloader = DataLoader(train_dataset, batch_size=4, shuffle=True)
                    test_dataloader = DataLoader(test_dataset, batch_size=4, shuffle=False)
                    test_dataset.mean_vals = train_dataset.mean_vals
                    test_dataset.std_vals = train_dataset.std_vals
                    global model, optimizer
                    if args.model == 'lstm_alphaearth':
                        model = LSTM_AlphaEarth_v2(config, use_spatial_attn=True).to(config.device)
                    else:
                        model = LSTM(config).to(config.device)
                    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)
                    best_rmse, best_r2 = obs_train(args.epoch, train_dataloader, test_dataloader)
                    all_fold_metrics.append((best_rmse, best_r2))
                    logger.info(f"Random seed {seed}, fold {fold} | Best RMSE: {best_rmse:.4f}, Best R2: {best_r2:.4f}")
                    print(f"Random seed {seed}, fold {fold} | Best RMSE: {best_rmse:.4f}, Best R2: {best_r2:.4f}")
                avg_rmse = np.mean([m[0] for m in all_fold_metrics])
                avg_r2 = np.mean([m[1] for m in all_fold_metrics])
                logger.info(f"Average across 5 folds | Best RMSE: {avg_rmse:.4f}, Best R2: {avg_r2:.4f}")
                print(f"Average across 5 folds | Best RMSE: {avg_rmse:.4f}, Best R2: {avg_r2:.4f}")
if __name__ == "__main__":
    main()