import torch
import torch.nn as nn
import numpy as np
import math
from typing import Tuple


class SphericalHarmonicEmbedding(nn.Module):
    """
    Stable sinusoidal positional embedding for (lat, lon).
    
    Instead of full spherical harmonics (numerically unstable at high degrees),
    uses sinusoidal encoding of 3D Cartesian coordinates on the unit sphere,
    following Rußwurm et al. 2024's SirenNet approach.
    
    (lat, lon) → (x, y, z) on unit sphere → sinusoidal encoding
    
    This is numerically stable and captures smooth spatial patterns.
    
    Input:  (..., 2) where last dim is (lat_deg, lon_deg)
    Output: (..., output_dim)
    """
    
    def __init__(self, embed_dim: int = 64, max_freq: int = 10):
        super().__init__()
        self.embed_dim = embed_dim
        self.max_freq = max_freq
        # 3 Cartesian coords × max_freq frequencies × 2 (sin+cos) = output
        self._output_dim = 3 * max_freq * 2
        
    @property
    def output_dim(self):
        return self._output_dim
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        x: (..., 2) — (lat_degrees, lon_degrees)
        Returns: (..., 3 * max_freq * 2)
        """
        lat_rad = x[..., 0] * math.pi / 180.0
        lon_rad = x[..., 1] * math.pi / 180.0
        
        # Convert to 3D Cartesian on unit sphere
        cos_lat = torch.cos(lat_rad)
        cart_x = cos_lat * torch.cos(lon_rad)
        cart_y = cos_lat * torch.sin(lon_rad)
        cart_z = torch.sin(lat_rad)
        
        # Stack: (..., 3)
        cart = torch.stack([cart_x, cart_y, cart_z], dim=-1)
        
        # Sinusoidal encoding at multiple frequencies
        # freq_bands: 2^0, 2^1, ..., 2^(max_freq-1)
        freq_bands = 2.0 ** torch.arange(
            self.max_freq, device=x.device, dtype=x.dtype
        )  # (max_freq,)
        
        # (..., 3, 1) * (max_freq,) → (..., 3, max_freq)
        angles = cart.unsqueeze(-1) * freq_bands * math.pi
        
        # (..., 3, max_freq) → sin and cos → (..., 3, max_freq * 2)
        encoded = torch.cat([torch.sin(angles), torch.cos(angles)], dim=-1)
        
        # Flatten last two dims: (..., 3 * max_freq * 2)
        return encoded.flatten(-2, -1)


class FourierTimeEmbedding(nn.Module):
    """
    Fourier embedding for temporal coordinate.
    Following the gridded TNP paper (Appendix G, Eq. 24).
    
    Emb(t) = [cos(2πt/λ_i), sin(2πt/λ_i)] for log-spaced λ_i
    
    Input:  (..., 1) or (...,) — time value
    Output: (..., 2*L)
    """
    
    def __init__(self, L: int = 10, lambda_min: float = 1.0, lambda_max: float = 8760.0):
        """
        Args:
            L: number of frequency pairs (output dim = 2*L)
            lambda_min: minimum wavelength (1 = 1 month resolution)
            lambda_max: maximum wavelength (8760 hours = 1 year, 
                        or 12 months if using month-based time)
        """
        super().__init__()
        self.L = L
        # Log-spaced wavelengths
        lambdas = torch.exp(torch.linspace(
            math.log(lambda_min), math.log(lambda_max), L
        ))
        self.register_buffer('lambdas', lambdas)  # (L,)
    
    @property
    def output_dim(self):
        return 2 * self.L
    
    def forward(self, t: torch.Tensor) -> torch.Tensor:
        """
        t: (...,) or (..., 1) — time value
        Returns: (..., 2*L)
        """
        if t.dim() > 0 and t.shape[-1] == 1:
            t = t.squeeze(-1)
        
        # (..., L)
        angles = 2 * math.pi * t.unsqueeze(-1) / self.lambdas
        
        # (..., 2*L)
        return torch.cat([torch.cos(angles), torch.sin(angles)], dim=-1)


class SpatioTemporalEmbedding(nn.Module):
    """
    Combined embedding for (time, lat, lon) coordinates.
    
    - time → Fourier embedding → 2*L dims
    - (lat, lon) → Spherical harmonic embedding → (max_degree+1)^2 dims
    - Concatenate → total_dim
    - Optional: project through MLP to d_model
    
    Input:  (..., 3) where last dim is (time, lat, lon)
    Output: (..., output_dim)
    """
    
    def __init__(self, d_model: int = 128, spatial_max_freq: int = 10,
                 fourier_L: int = 10, lambda_min: float = 1.0, lambda_max: float = 480.0):
        """
        Args:
            d_model: output dimension
            spatial_max_freq: number of frequency bands for spatial encoding
            fourier_L: number of Fourier frequency pairs for time
            lambda_min: min wavelength for time (1 month)
            lambda_max: max wavelength for time (480 months = 40 years)
        """
        super().__init__()
        
        self.time_embedding = FourierTimeEmbedding(
            L=fourier_L, lambda_min=lambda_min, lambda_max=lambda_max
        )
        self.spatial_embedding = SphericalHarmonicEmbedding(max_freq=spatial_max_freq)
        
        raw_dim = self.time_embedding.output_dim + self.spatial_embedding.output_dim
        
        self.projection = nn.Sequential(
            nn.Linear(raw_dim, d_model),
            nn.ReLU(),
            nn.Linear(d_model, d_model),
        )
        
        self._output_dim = d_model
    
    @property
    def output_dim(self):
        return self._output_dim
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        x: (..., 3) — (time, lat, lon)
        Returns: (..., d_model)
        """
        original_shape = x.shape[:-1]  # remember shape excluding last dimension
        
        time_feat = x[..., 0:1]    # (..., 1) — keep dimension from being reduced
        spatial_feat = x[..., 1:3]  # (..., 2) = (lat, lon)
        
        time_emb = self.time_embedding(time_feat)        # (..., 2*L)
        spatial_emb = self.spatial_embedding(spatial_feat) # (..., n_spatial)
        
        combined = torch.cat([time_emb, spatial_emb], dim=-1)  # (..., raw_dim)
        
        return self.projection(combined)  # (..., d_model)