class TNPDecoder(nn.Module):
    def __init__(self, output_dim: int):
        super().__init__()
        self.output_dim = output_dim
        self.fc = nn.Linear(output_dim, output_dim)

    def forward(self, zt: torch.Tensor) -> torch.Tensor:
        # Decode the latent representation back to the output space
        output = self.fc(zt)
        return output

class MultiModalTNPDecoder(nn.Module):
    def __init__(self, output_dims: Dict[str, int]):
        super().__init__()
        self.decoders = nn.ModuleDict({
            mode: nn.Linear(output_dim, output_dim) for mode, output_dim in output_dims.items()
        })

    def forward(self, zt: Dict[str, torch.Tensor]) -> Dict[str, torch.Tensor]:
        outputs = {}
        for mode, zt_mode in zt.items():
            outputs[mode] = self.decoders[mode](zt_mode)
        return outputs

class OOTGTNPDecoder(nn.Module):
    def __init__(self, output_dim: int):
        super().__init__()
        self.output_dim = output_dim
        self.fc = nn.Linear(output_dim, output_dim)

    def forward(self, zt: torch.Tensor, additional_info: Optional[torch.Tensor] = None) -> torch.Tensor:
        # Decode the latent representation with optional additional information
        output = self.fc(zt)
        if additional_info is not None:
            output += additional_info  # Combine with additional information if provided
        return output