import numpy as np
import torch
import torch.nn as nn
import argparse
from torch.utils.data import DataLoader
from config import Config
from model import LSTM, Transformer, iTransformer, Pyraformer, TSMixer, TimeMixer, PatchTST, P_sLSTM, DUET
from dataset import FluxnetBaselineDataset, ChamberBaselineDataset
from learnable_hierarchical import LearnableHierarchicalWrapper
from dataset import FluxnetHierarchicalDataset, ChamberHierarchicalDataset

config = Config()
criterion = nn.MSELoss()
config.num_context_years = 1

parser = argparse.ArgumentParser(description="training base model for methane dataset")
parser.add_argument("--model", type=str, help="Model selection")
parser.add_argument("--context", type=int, default=4, help="Length of context year as prior knowledge used in hierarchy model")
parser.add_argument("--dataset", type=str, default="chamber", help="Dataset selection: chamber or fluxnet")
args = parser.parse_args()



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
elif args.model == 'hierarchical':
    train_dataset = ChamberHierarchicalDataset(config, mode='train')
    test_dataset = ChamberHierarchicalDataset(config, mode='test')
    test_dataset.mean_vals = train_dataset.mean_vals
    test_dataset.std_vals = train_dataset.std_vals
    model = LearnableHierarchicalWrapper(
            input_dim=config.input_size,  # 15 features
            annual_hidden_dim=args.annual_hidden_size,
            daily_hidden_dim=args.daily_hidden_size,
            output_dim=config.output_size,
            inner_loss_weight=args.inner_loss_weight,
            enable_contrastive=False,
            dataset=train_dataset
        ).to(config.device)

path = f'../model_save/{args.model}/TEM_base.pth'
model.load_state_dict(torch.load(path, weights_only=True, map_location=config.device))
# total_params = sum(p.numel() for p in model.parameters())
# print(f"Model {args.model} has: {total_params} parameters.")

def calculate_permutation_importance(model, X_test, y_test, criterion, feature_names):
    model.eval()
    
    with torch.no_grad():
        _, original_pred = model(X_test)
        y_test = y_test.squeeze(-1)
        mask = ~torch.isnan(y_test)
        if original_pred.shape != mask.shape:
            original_pred = original_pred.unsqueeze(0)
        loss = criterion(original_pred[mask], y_test[mask])
        baseline_loss = loss.item()
    
    importances = {}
    
    num_features = X_test.shape[2]
    
    for i in range(num_features):
        X_temp = X_test.clone()
        
        shuffled_idx = torch.randperm(X_temp.shape[0])
        X_temp[:, :, i] = X_temp[shuffled_idx, :, i]
        
        with torch.no_grad():
            _, shuffled_pred = model(X_temp)
            if shuffled_pred.shape != mask.shape:
                shuffled_pred = shuffled_pred.unsqueeze(0)
            shuffled_loss = criterion(shuffled_pred[mask], y_test[mask]).item()
        
        importances[feature_names[i]] = shuffled_loss - baseline_loss

    sorted_importances = sorted(importances.items(), key=lambda x: x[1], reverse=True)
    
    # print(f"Base Loss: {baseline_loss:.6f}")
    # print("Feature Importance (Loss Increase):")
    # for name, imp in sorted_importances:
    #     print(f"{name}: {imp:.6f}")
        
    return sorted_importances

def main():
    feature_names = ['clelev', 'clay', 'sand', 'silt','cltveg', 'phh2o', 'topsoil_bulk_density', 'vegetation_type_11', 'climatetype', 'ch4','co2', 'prec', 'solr', 'tair', 'vapr', 'lai', 'npp']
    if args.dataset == "chamber":
        test_dataset = ChamberBaselineDataset(config, mode='test')
        train_dataset = ChamberBaselineDataset(config, mode='train')
    else:
        test_dataset = FluxnetBaselineDataset(config, mode='test')
        train_dataset = FluxnetBaselineDataset(config, mode='train')
    test_dataset.mean_vals = train_dataset.mean_vals
    test_dataset.std_vals = train_dataset.std_vals
    train_dataloader = DataLoader(train_dataset, batch_size=4, shuffle=True)
    test_dataloader = DataLoader(test_dataset, batch_size=4, shuffle=False)
    with torch.no_grad():
        batch_X_all = []
        batch_y_all = []
        for batch_X, batch_y in test_dataloader:
            assert batch_X.shape[2] == len(feature_names), "Feature names length does not match input features"
            batch_X_all.append(batch_X)
            batch_y_all.append(batch_y)
        
        batch_X = torch.cat(batch_X_all, dim=0)
        batch_y = torch.cat(batch_y_all, dim=0)
        print(batch_X.shape, batch_y.shape)

        importances_list = []

        for i in range(20):
            importances = calculate_permutation_importance(
                model, batch_X, batch_y, criterion, feature_names
            )
            importances_list.append(importances)
        avg_importances = {}
        for imp in importances_list:
            for name, value in imp:
                if name not in avg_importances:
                    avg_importances[name] = 0
                avg_importances[name] += value
        for name in avg_importances:
            avg_importances[name] /= len(importances_list)
        print("Average Feature Importances (Loss Increase):")
        for name, imp in sorted(avg_importances.items(), key=lambda x: x[1], reverse=True):
            print(f"{name}: {imp:.6f}")
            
if __name__ == "__main__":
    main()

