import torch
import torch.nn as nn

class Transformer(nn.Module):
    def __init__(self, config):
        super(Transformer, self).__init__()
        self.embedding = nn.Linear(config.input_size, config.hidden_size)  
        self.transformer = nn.TransformerEncoder(
            nn.TransformerEncoderLayer(d_model=config.hidden_size, nhead=4, batch_first=True), 
            num_layers=config.num_layers
        )
        self.fc_out = nn.Linear(config.hidden_size, config.output_size) 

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
        
        return transformer_out, output.squeeze(2)