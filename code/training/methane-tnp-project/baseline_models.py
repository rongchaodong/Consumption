import sys
import torch
import torch.nn as nn
from typing import Tuple

class LSTM(nn.Module):
    def __init__(self, input_size, hidden_size, num_layers, output_size):
        super(LSTM, self).__init__()
        self.hidden_size = hidden_size
        self.num_layers = num_layers
        self.lstm = nn.LSTM(input_size, hidden_size, num_layers=num_layers, batch_first=True, dropout=0.2)

        # self.head = nn.Sequential(
        #     nn.Linear(hidden_size, hidden_size * 4),
        #     nn.GELU(),
        #     nn.Linear(hidden_size * 4, output_size)
        # )
        self.fc = nn.Linear(hidden_size, output_size)
    
    def forward(self, x):
        out, _ = self.lstm(x)  
        # final_out = self.head(out)
        final_out = self.fc(out)  
        return final_out, final_out.squeeze(-1)
    

class Transformer(nn.Module):
    def __init__(self, input_size, hidden_size, num_layers, output_size):
        super(Transformer, self).__init__()
        self.embedding = nn.Linear(input_size, hidden_size)  
        self.transformer = nn.TransformerEncoder(
            nn.TransformerEncoderLayer(d_model=hidden_size, nhead=4, batch_first=True, dropout=0.2), 
            num_layers=num_layers
        )
        self.fc_out = nn.Linear(hidden_size, output_size) 

    def make_mask(self, src):
        seq_len = src.shape[1]
        mask = torch.triu(torch.ones(seq_len, seq_len), diagonal=1)
        mask = mask.bool()
        return mask
    
    def forward(self, src):
        # print(src.shape)
        mask = self.make_mask(src).to(src.device)
        src_emb = self.embedding(src) 
        transformer_out = self.transformer(src_emb, mask=mask)
        output = self.fc_out(transformer_out) 
        # print(output.shape) 
        
        return output, output.squeeze(-1)
    