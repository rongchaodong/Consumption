import torch
import torch.nn as nn

class LSTM(nn.Module):
    def __init__(self, configs):
        super(LSTM, self).__init__()
        self.hidden_size = configs.hidden_size
        self.num_layers = configs.num_layers
        self.lstm = nn.LSTM(configs.input_size, configs.hidden_size, num_layers=3, batch_first=True)

        # self.head = nn.Sequential(
        #     nn.Linear(configs.hidden_size, configs.hidden_size * 4),
        #     nn.GELU(),
        #     nn.Linear(configs.hidden_size * 4, configs.output_size)
        # )
        self.fc = nn.Linear(configs.hidden_size, configs.output_size)
    
    def forward(self, x):
        out, _ = self.lstm(x)  
        # final_out = self.head(out)
        final_out = self.fc(out)  
        return out, final_out.squeeze()