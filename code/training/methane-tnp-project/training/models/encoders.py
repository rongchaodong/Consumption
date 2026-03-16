class SpatialTemporalEncoder(nn.Module):
    def __init__(self, input_dim: int, hidden_dim: int, output_dim: int):
        super(SpatialTemporalEncoder, self).__init__()
        self.fc1 = nn.Linear(input_dim, hidden_dim)
        self.fc2 = nn.Linear(hidden_dim, output_dim)
        self.relu = nn.ReLU()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.relu(self.fc1(x))
        x = self.fc2(x)
        return x


class FeatureEncoder(nn.Module):
    def __init__(self, input_dim: int, hidden_dim: int, output_dim: int):
        super(FeatureEncoder, self).__init__()
        self.fc1 = nn.Linear(input_dim, hidden_dim)
        self.fc2 = nn.Linear(hidden_dim, output_dim)
        self.relu = nn.ReLU()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.relu(self.fc1(x))
        x = self.fc2(x)
        return x


class CombinedEncoder(nn.Module):
    def __init__(self, spatial_encoder: SpatialTemporalEncoder, feature_encoder: FeatureEncoder):
        super(CombinedEncoder, self).__init__()
        self.spatial_encoder = spatial_encoder
        self.feature_encoder = feature_encoder

    def forward(self, spatial_data: torch.Tensor, feature_data: torch.Tensor) -> torch.Tensor:
        spatial_encoded = self.spatial_encoder(spatial_data)
        feature_encoded = self.feature_encoder(feature_data)
        combined = torch.cat((spatial_encoded, feature_encoded), dim=-1)
        return combined