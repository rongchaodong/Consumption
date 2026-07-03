import os, time
import numpy as np
import torch
import torch.nn as nn
import argparse
from torch.utils.data import DataLoader
import math
import logging
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.metrics import mean_squared_error, r2_score
from config import Config
from dataset import ChamberAllDataset, TEMTemporalDataset
from alpha_earth import Base_LSTM, LSTM_AlphaEarth_v2


config = Config()
criterion = nn.MSELoss()

parser = argparse.ArgumentParser(description="training base model for methane dataset")
parser.add_argument("--epoch", type=int, default=100, help="Training epoches")
parser.add_argument("--lr", type=float, default=0.001, help="Learning rate")
parser.add_argument("--dataset", type=str, default="TEM", help="Dataset selection: TEM or MeMo")
parser.add_argument("--task", type=str, default="temporal", help="Task selection for chamber dataset: temporal or spatial")
parser.add_argument("--model", type=str, default="lstm", help="Model selection: lstm or transformer")
parser.add_argument("--random_seed", type=int, default=42, help="Random seed for spatial split in chamber dataset")
args = parser.parse_args()


if args.model != 'lstm' and args.model != 'transformer':
    args.model = 'alpha'

logging.basicConfig(
    filename=f"log/{args.dataset}_{args.model}_{args.task}.log", 
    filemode="a",
    format="%(asctime)s - %(levelname)s - %(message)s",
    level=logging.INFO 
)

logger = logging.getLogger()

base_model = Base_LSTM(config).to(config.device)
residual_model = LSTM_AlphaEarth_v2(config, use_spatial_attn=False).to(config.device)


# total_params = sum(p.numel() for p in model.parameters())
# print(f"Model {args.model} has: {total_params} parameters.")

def train_baseline_model(epoches: int, train_dataloader: DataLoader, test_dataloader: DataLoader = None, fold: int = 0, y_mean=None, y_std=None):
    
    model = base_model
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epoches, eta_min=1e-6)
    for epoch in range(epoches):
        logger.info(f'Training Base Model Epoch {epoch}: Training start.')
        running_loss = 0.0
        model.train()
        
        for batch_idx, (batch_X, pixel_emb, all_years_embs, flag, batch_y) in enumerate(train_dataloader):
            batch_X = batch_X.to(config.device)
            batch_y = batch_y.to(config.device).squeeze(-1)
            
            if torch.isnan(batch_X).any():
                continue
            
            _, pred = model(batch_X)
            
            # Add masking for missing values
            mask = ~torch.isnan(batch_y)
            if pred.shape != mask.shape:
                pred = pred.unsqueeze(0)
            
            if batch_y[mask].numel() == 0:
                continue
            
            loss = criterion(pred[mask], batch_y[mask])
            
            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()
            
            running_loss += loss.item()
        
        avg_train_loss = running_loss / len(train_dataloader)
        logger.info(f'Baseline Model Epoch {epoch}: Training loss {avg_train_loss:.6f}')

        scheduler.step()
        current_lr = scheduler.get_last_lr()[0]
        logger.info(f'Epoch {epoch}: Training loss {avg_train_loss:.6f}')

    record_param = model.state_dict().copy()
    
    output_dir = f'../model_save/{args.model}'
    os.makedirs(output_dir, exist_ok=True)
    if fold > 0:
        torch.save(record_param, f'../model_save/{args.model}/{args.dataset}_{args.task}_baseline_fold{fold}.pth')
        logger.info(f"baseline model saved at epoch {epoch} with training loss = {avg_train_loss:.6f} for fold {fold}")
    else:
        torch.save(record_param, f'../model_save/{args.model}/{args.dataset}_{args.task}_baseline.pth')
        logger.info(f"baseline model saved at epoch {epoch} with training loss = {avg_train_loss:.6f}")
    
    # eval test set
    model.eval()
    with torch.no_grad():
        all_predictions = []
        all_targets = []
        for batch_X, pixel_emb, all_years_embs, flag, batch_y in test_dataloader:
            batch_X = batch_X.to(config.device)
            batch_y = batch_y.to(config.device).squeeze(-1)
            
            _, pred = model(batch_X)

            batch_y = (batch_y.cpu().numpy() * y_std) + y_mean
            pred = (pred.cpu().numpy() * y_std) + y_mean
            
            all_predictions.append(pred.reshape(-1))
            all_targets.append(batch_y.reshape(-1))
        all_predictions = np.concatenate(all_predictions, axis=0)
        all_targets = np.concatenate(all_targets, axis=0)
        mask = ~np.isnan(all_targets)
        rmse = np.sqrt(mean_squared_error(all_targets[mask], all_predictions[mask]))
        r2 = r2_score(all_targets[mask], all_predictions[mask])
        if fold > 0:
            logger.info(f'Baseline Model Fold {fold} Test Set Performance | RMSE: {rmse:.4f}, R2: {r2:.4f}')
            print(f'Baseline Model Fold {fold} Test Set Performance | RMSE: {rmse:.4f}, R2: {r2:.4f}')
        else:
            logger.info(f'Baseline Model Test Set Performance | RMSE: {rmse:.4f}, R2: {r2:.4f}')
            print(f'Baseline Model Test Set Performance | RMSE: {rmse:.4f}, R2: {r2:.4f}')
    
    return rmse, r2

def train_base_model(epoches: int, train_dataloader: DataLoader, test_dataloader: DataLoader = None, fold: int = 0):
    
    model = base_model
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epoches, eta_min=1e-6)
    for epoch in range(epoches):
        logger.info(f'Training Base Model Epoch {epoch}: Training start.')
        running_loss = 0.0
        model.train()
        
        for batch_X, batch_y in train_dataloader:
            batch_X = batch_X.to(config.device)
            batch_y = batch_y.to(config.device).squeeze(-1)
            
            if torch.isnan(batch_X).any():
                continue
            
            hidden_states, prediction = model(batch_X[:, :, 3:])
            
            # Add masking for missing values
            mask = ~torch.isnan(batch_y)
            if prediction.shape != mask.shape:
                prediction = prediction.unsqueeze(0)
            
            if batch_y[mask].numel() == 0:
                continue
            
            loss = criterion(prediction[mask], batch_y[mask])
            
            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()
            
            running_loss += loss.item()
        
        avg_train_loss = running_loss / len(train_dataloader)
        logger.info(f'Base Model Epoch {epoch}: Training loss {avg_train_loss:.6f}')

        scheduler.step()
        current_lr = scheduler.get_last_lr()[0]
        logger.info(f'Epoch {epoch}: Training loss {avg_train_loss:.6f}, LR: {current_lr:.6e}')

    record_param = model.state_dict().copy()
    
    output_dir = f'../model_save/{args.model}'
    os.makedirs(output_dir, exist_ok=True)
    time.sleep(1)
    if fold > 0:
        torch.save(record_param, f'../model_save/{args.model}/{args.dataset}_{args.task}_base_fold{fold}.pth')
        logger.info(f"base model saved at epoch {epoch} with training loss = {avg_train_loss:.6f} for fold {fold}")
    else:
        torch.save(record_param, f'../model_save/{args.model}/{args.dataset}_{args.task}_base.pth')
        logger.info(f"base model saved at epoch {epoch} with training loss = {avg_train_loss:.6f}")
    return model


def train_residual_model(epoches: int, train_dataloader: DataLoader, test_dataloader: DataLoader = None, fold: int = 0):
    
    # Freeze base model
    # base_model.eval()
    # for param in base_model.parameters():
    #     param.requires_grad = False
    
    model = residual_model
    # combined_parameters = list(base_model.parameters()) + list(residual_model.parameters())

    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epoches, eta_min=1e-6)
    
    for epoch in range(epoches):
        logger.info(f'Training Residual Model Epoch {epoch}: Training start.')
        running_loss = 0.0
        model.train()
        
        for batch_idx, (batch_X, pixel_emb, all_years_embs, flag, batch_y) in enumerate(train_dataloader):
            batch_X = batch_X.to(config.device)
            pixel_emb = pixel_emb.to(config.device)
            all_years_embs = all_years_embs.to(config.device)
            flag = flag.to(config.device)
            batch_y = batch_y.to(config.device).squeeze(-1)
            
            if torch.isnan(batch_X).any():
                continue
            
            # Step 1: Get base model predictions (no gradient flow)
            # with torch.no_grad():
            #     base_hidden, base_pred = base_model(batch_X)
            # base_hidden, base_pred = base_model(batch_X)
            
            # Step 2: Calculate residual target (true value - base prediction)
            residual_target = batch_y
            
            # Step 4: Get residual model predictions
            _, residual_pred = model(batch_X, pixel_emb, all_years_embs, flag)
            
            # Calculate loss on residual prediction vs residual target
            mask = ~torch.isnan(residual_target)
            if residual_pred.shape != mask.shape:
                residual_pred = residual_pred.unsqueeze(0)
            
            if residual_target[mask].numel() == 0:
                continue
            loss = criterion(residual_pred[mask], residual_target[mask])
            
            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()
            
            running_loss += loss.item()
        
        avg_train_loss = running_loss / len(train_dataloader)

        scheduler.step()
        current_lr = scheduler.get_last_lr()[0]
        logger.info(f'Residual Model Epoch {epoch}: Training loss {avg_train_loss:.6f}, LR: {current_lr:.6e}')
    
    record_param = model.state_dict().copy()
    output_dir = f'../model_save/alpha'
    os.makedirs(output_dir, exist_ok=True)
    time.sleep(1)
    if fold > 0:
        torch.save(record_param, f'../model_save/alpha/{args.dataset}_{args.task}_residual_fold{fold}.pth')
        logger.info(f"residual model saved at epoch {epoch} with training loss = {avg_train_loss:.6f} for fold {fold}")
    elif args.task == 'all':
        torch.save(record_param, f'../model_save/alpha/{args.dataset}_{args.task}_norm_allneg.pth')
        logger.info(f"residual model saved at epoch {epoch} with training loss = {avg_train_loss:.6f}")
    else:
        torch.save(record_param, f'../model_save/alpha/{args.dataset}_{args.task}_residual.pth')
        logger.info(f"residual model saved at epoch {epoch} with training loss = {avg_train_loss:.6f}")
    return model


def evaluate_on_test(base_model_eval: nn.Module, residual_model_eval: nn.Module, test_dataloader: DataLoader, y_mean, y_std):
    """Evaluate both models on test set and compute combined metrics."""
    
    base_model_eval.eval()
    residual_model_eval.eval()
    
    all_base_predictions = []
    all_residual_predictions = []
    all_targets = []
    
    with torch.no_grad():
        for batch_X, pixel_emb, all_years_embs, flag, batch_y in test_dataloader:
            batch_X = batch_X.to(config.device)
            pixel_emb = pixel_emb.to(config.device)
            all_years_embs = all_years_embs.to(config.device)
            flag = flag.to(config.device)
            batch_y = batch_y.to(config.device).squeeze(-1)
            
            # Get base model predictions and hidden states
            # base_hidden, base_pred = base_model_eval(batch_X)
            
            # Get residual model predictions using concatenated features
            _, residual_pred = residual_model_eval(batch_X, pixel_emb, all_years_embs, flag)

            batch_y = (batch_y.cpu().numpy() * y_std) + y_mean
            residual_pred = (residual_pred.cpu().numpy() * y_std) + y_mean

            # all_base_predictions.append(base_pred.cpu().numpy().reshape(-1))
            all_residual_predictions.append(residual_pred.reshape(-1))
            all_targets.append(batch_y.reshape(-1))
    
    # all_base_predictions = np.concatenate(all_base_predictions, axis=0)
    all_residual_predictions = np.concatenate(all_residual_predictions, axis=0)
    all_targets = np.concatenate(all_targets, axis=0)
    
    # Combine predictions
    final_predictions = all_residual_predictions
    
    mask = ~np.isnan(all_targets)
    rmse = np.sqrt(mean_squared_error(all_targets[mask], final_predictions[mask]))
    r2 = r2_score(all_targets[mask], final_predictions[mask])
    
    return rmse, r2


def main():
    global base_model, residual_model
    if args.model == 'lstm' or args.model == 'transformer':
        if args.task == "temporal":
            train_dataset = ChamberAllDataset(config, mode='train')
            train_dataloader = DataLoader(train_dataset, batch_size=4, shuffle=True)
            test_dataset = ChamberAllDataset(config, mode='test')
            test_dataset.mean_vals = train_dataset.mean_vals
            test_dataset.std_vals = train_dataset.std_vals
            test_dataloader = DataLoader(test_dataset, batch_size=4, shuffle=False)
            
            train_baseline_model(args.epoch, train_dataloader, test_dataloader, y_mean=train_dataset.y_mean, y_std=train_dataset.y_std)
            
        elif args.task == "spatial":
            all_fold_metrics = []
            for fold in range(5): 
                seed = 42
                
                # Reinitialize models for each fold to ensure independence
                base_model = Base_LSTM(config).to(config.device)
                
                train_dataset = ChamberAllDataset(config, mode='train', task_type='spatial', random_seed=seed, fold=fold)
                test_dataset = ChamberAllDataset(config, mode='test', task_type='spatial', random_seed=seed, fold=fold)
                train_dataloader = DataLoader(train_dataset, batch_size=4, shuffle=True)
                test_dataloader = DataLoader(test_dataset, batch_size=4, shuffle=False)
                test_dataset.mean_vals = train_dataset.mean_vals
                test_dataset.std_vals = train_dataset.std_vals
                
                logger.info("=" * 50)
                logger.info(f"Fold {fold+1}: Starting Base Model Training")
                logger.info("=" * 50)
                rmse, r2 = train_baseline_model(args.epoch, train_dataloader, test_dataloader, fold=fold+1)
                all_fold_metrics.append((rmse, r2))
            
            avg_rmse = np.mean([m[0] for m in all_fold_metrics])
            avg_r2 = np.mean([m[1] for m in all_fold_metrics])
            logger.info(f"Average across 5 folds | RMSE: {avg_rmse:.4f}, R2: {avg_r2:.4f}")
            print(f"Average across 5 folds | RMSE: {avg_rmse:.4f}, R2: {avg_r2:.4f}")
        elif args.task == "all":
            train_dataset = ChamberAllDataset(config, mode='train', task_type='all')
            train_dataloader = DataLoader(train_dataset, batch_size=4, shuffle=True)
            test_dataset = train_dataset
            test_dataset.mean_vals = train_dataset.mean_vals
            test_dataset.std_vals = train_dataset.std_vals
            test_dataloader = DataLoader(test_dataset, batch_size=4, shuffle=False)
            
            train_baseline_model(args.epoch, train_dataloader, test_dataloader, y_mean=train_dataset.y_mean, y_std=train_dataset.y_std)
        exit(0)
    if args.dataset == "chamber":

        # base_train_years = range(1979, 2026)
        # base_train_dataset = TEMTemporalDataset(config, base_train_years, train=True)
        # base_train_dataloader = DataLoader(base_train_dataset, batch_size=512, shuffle=True, num_workers=4, persistent_workers=True)
        # base_test_years = range(1999, 2019)
        # base_test_dataset = TEMTemporalDataset(config, base_test_years, train=False)
        # base_test_dataset.mean_vals = base_train_dataset.mean_vals
        # base_test_dataset.std_vals = base_train_dataset.std_vals
        # base_test_dataloader = DataLoader(base_test_dataset, batch_size=512, shuffle=False, num_workers=4, persistent_workers=True)
        if args.task == "temporal":
            train_dataset = ChamberAllDataset(config, mode='train')
            train_dataloader = DataLoader(train_dataset, batch_size=4, shuffle=True)
            test_dataset = ChamberAllDataset(config, mode='test')
            test_dataset.mean_vals = train_dataset.mean_vals
            test_dataset.std_vals = train_dataset.std_vals
            test_dataloader = DataLoader(test_dataset, batch_size=4, shuffle=False)
            
            # Step 1: Train base model
            # logger.info("=" * 50)
            # logger.info("Starting Base Model Training")
            # logger.info("=" * 50)
            # train_base_model(args.epoch, base_train_dataloader)
            
            # Step 2: Train residual model with base model frozen
            logger.info("=" * 50)
            logger.info("Starting Residual Model Training")
            logger.info("=" * 50)
            train_residual_model(args.epoch, train_dataloader, test_dataloader)
            
            # Step 3: Evaluate combined model on test set
            logger.info("=" * 50)
            logger.info("Evaluating Combined Model on Test Set")
            logger.info("=" * 50)
            best_rmse, best_r2 = evaluate_on_test(base_model, residual_model, test_dataloader)
            logger.info(f"temporal Best RMSE: {best_rmse:.4f}, Best R2: {best_r2:.4f}")
            print(f"temporal Best RMSE: {best_rmse:.4f}, Best R2: {best_r2:.4f}")
            
        elif args.task == "spatial":
            all_fold_metrics = []
            for fold in range(5): 
                seed = 42
                
                # Reinitialize models for each fold to ensure independence
                base_model = Base_LSTM(config).to(config.device)
                residual_model = LSTM_AlphaEarth_v2(config, use_spatial_attn=False).to(config.device)
                
                train_dataset = ChamberAllDataset(config, mode='train', task_type='spatial', random_seed=seed, fold=fold)
                test_dataset = ChamberAllDataset(config, mode='test', task_type='spatial', random_seed=seed, fold=fold)
                train_dataloader = DataLoader(train_dataset, batch_size=4, shuffle=True)
                test_dataloader = DataLoader(test_dataset, batch_size=4, shuffle=False)
                test_dataset.mean_vals = train_dataset.mean_vals
                test_dataset.std_vals = train_dataset.std_vals
                
                # logger.info("=" * 50)
                # logger.info(f"Fold {fold+1}: Starting Base Model Training")
                # logger.info("=" * 50)
                # train_base_model(args.epoch, base_train_dataloader, fold=fold+1)
                
                logger.info("=" * 50)
                logger.info(f"Fold {fold+1}: Starting Residual Model Training")
                logger.info("=" * 50)
                train_residual_model(args.epoch, train_dataloader, test_dataloader, fold=fold+1)
                
                logger.info("=" * 50)
                logger.info(f"Fold {fold+1}: Evaluating Combined Model on Test Set")
                logger.info("=" * 50)
                best_rmse, best_r2 = evaluate_on_test(base_model, residual_model, test_dataloader)
                
                all_fold_metrics.append((best_rmse, best_r2))
                logger.info(f"Random seed {seed}, fold {fold+1} | Best RMSE: {best_rmse:.4f}, Best R2: {best_r2:.4f}")
                print(f"Random seed {seed}, fold {fold+1} | Best RMSE: {best_rmse:.4f}, Best R2: {best_r2:.4f}")
            
            avg_rmse = np.mean([m[0] for m in all_fold_metrics])
            avg_r2 = np.mean([m[1] for m in all_fold_metrics])
            logger.info(f"Average across 5 folds | Best RMSE: {avg_rmse:.4f}, Best R2: {avg_r2:.4f}")
            print(f"Average across 5 folds | Best RMSE: {avg_rmse:.4f}, Best R2: {avg_r2:.4f}")
        elif args.task == "all":
            train_dataset = ChamberAllDataset(config, mode='train', task_type='all')
            train_dataloader = DataLoader(train_dataset, batch_size=4, shuffle=True)
            test_dataset = train_dataset
            test_dataset.mean_vals = train_dataset.mean_vals
            test_dataset.std_vals = train_dataset.std_vals
            test_dataloader = DataLoader(test_dataset, batch_size=4, shuffle=False)
            
            
            # Step 2: Train residual model with base model frozen
            logger.info("=" * 50)
            logger.info("Starting Residual Model Training")
            logger.info("=" * 50)
            train_residual_model(args.epoch, train_dataloader, test_dataloader)
            
            # Step 3: Evaluate combined model on test set
            logger.info("=" * 50)
            logger.info("Evaluating Combined Model on Test Set")
            logger.info("=" * 50)
            best_rmse, best_r2 = evaluate_on_test(base_model, residual_model, test_dataloader, train_dataset.y_mean, train_dataset.y_std)
            logger.info(f"temporal Best RMSE: {best_rmse:.4f}, Best R2: {best_r2:.4f}")
            print(f"temporal Best RMSE: {best_rmse:.4f}, Best R2: {best_r2:.4f}")
if __name__ == "__main__":
    main()