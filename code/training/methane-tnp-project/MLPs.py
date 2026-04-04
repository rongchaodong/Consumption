import torch
import torch.nn as nn
import numpy as np
import math
from typing import Tuple


class SphericalHarmonicEmbedding(nn.Module):
    """
    Spherical harmonic embedding for (lat, lon) coordinates.
    Following Rußwurm et al. 2024 and the gridded TNP paper (Appendix G).
    
    Uses associated Legendre polynomials to embed lat/lon into a
    higher-dimensional representation that captures smooth spatial patterns
    on the sphere.
    
    Input:  (..., 2) where last dim is (lat_deg, lon_deg) in degrees
    Output: (..., n_harmonics) 
    """
    
    def __init__(self, max_degree: int = 10):
        super().__init__()
        self.max_degree = max_degree
        # Total number of harmonics: sum_{l=0}^{L} (2l+1) = (L+1)^2
        self.n_harmonics = (max_degree + 1) ** 2
        
    @property
    def output_dim(self):
        return self.n_harmonics
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        x: (..., 2) — (lat_degrees, lon_degrees)
        Returns: (..., n_harmonics)
        """
        lat_deg = x[..., 0]  # latitude in degrees
        lon_deg = x[..., 1]  # longitude in degrees
        
        # Convert to radians
        # theta = colatitude (0 at north pole, pi at south pole)
        # phi = longitude (-pi to pi)
        theta = (90.0 - lat_deg) * math.pi / 180.0  # colatitude
        phi = lon_deg * math.pi / 180.0
        
        cos_theta = torch.cos(theta)
        
        harmonics = []
        
        for l in range(self.max_degree + 1):
            for m in range(-l, l + 1):
                if m == 0:
                    # Y_l^0 = P_l(cos_theta)
                    P_l = self._legendre_polynomial(l, cos_theta)
                    harmonics.append(P_l)
                elif m > 0:
                    # Y_l^m ~ P_l^m(cos_theta) * cos(m*phi)
                    P_lm = self._associated_legendre(l, m, cos_theta)
                    harmonics.append(P_lm * torch.cos(m * phi))
                else:
                    # Y_l^{-m} ~ P_l^m(cos_theta) * sin(m*phi)
                    P_lm = self._associated_legendre(l, -m, cos_theta)
                    harmonics.append(P_lm * torch.sin(-m * phi))
        
        return torch.stack(harmonics, dim=-1)  # (..., n_harmonics)
    
    @staticmethod
    def _legendre_polynomial(l: int, x: torch.Tensor) -> torch.Tensor:
        """Compute Legendre polynomial P_l(x) using recurrence."""
        if l == 0:
            return torch.ones_like(x)
        elif l == 1:
            return x
        else:
            P_prev2 = torch.ones_like(x)   # P_0
            P_prev1 = x                     # P_1
            for k in range(2, l + 1):
                P_curr = ((2 * k - 1) * x * P_prev1 - (k - 1) * P_prev2) / k
                P_prev2 = P_prev1
                P_prev1 = P_curr
            return P_prev1
    
    @staticmethod
    def _associated_legendre(l: int, m: int, x: torch.Tensor) -> torch.Tensor:
        """Compute associated Legendre polynomial P_l^m(x)."""
        assert m >= 0
        # Start with P_m^m
        pmm = torch.ones_like(x)
        if m > 0:
            sin_theta = torch.sqrt((1 - x * x).clamp(min=1e-8))
            for i in range(1, m + 1):
                pmm = pmm * (-(2 * i - 1)) * sin_theta
        
        if l == m:
            return pmm
        
        # P_{m+1}^m
        pmm1 = x * (2 * m + 1) * pmm
        if l == m + 1:
            return pmm1
        
        # Recurrence for l > m+1
        for k in range(m + 2, l + 1):
            pll = (x * (2 * k - 1) * pmm1 - (k + m - 1) * pmm) / (k - m)
            pmm = pmm1
            pmm1 = pll
        
        return pmm1


class FourierTimeEmbedding(nn.Module):
    """
    Fourier embedding for temporal coordinate.
    Following the gridded TNP paper (Appendix G, Eq. 24).
    
    Emb(t) = [cos(2πt/λ_i), sin(2πt/λ_i)] for log-spaced λ_i
    
    Input:  (..., 1) or (...,) — time value
    Output: (..., 2*L)
    """
    
    def __init__(self, L: int = 10, lambda_min: float = 1.0, lambda_max: float = 12.0):
        """
        Args:
            L: number of frequency pairs (output dim = 2*L)
            lambda_min: minimum wavelength (1 = 1 month resolution)
            lambda_max: maximum wavelength (12 months if using month-based time)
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
    
    def __init__(self, d_model: int = 128, max_degree: int = 10, 
                 fourier_L: int = 10, lambda_min: float = 1.0, lambda_max: float = 480.0):
        """
        Args:
            d_model: output dimension
            max_degree: max degree for spherical harmonics
            fourier_L: number of Fourier frequency pairs for time
            lambda_min: min wavelength for time (1 month)
            lambda_max: max wavelength for time (480 months = 40 years)
        """
        super().__init__()
        
        self.time_embedding = FourierTimeEmbedding(
            L=fourier_L, lambda_min=lambda_min, lambda_max=lambda_max
        )
        self.spatial_embedding = SphericalHarmonicEmbedding(max_degree=max_degree)
        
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
        time_feat = x[..., 0]      # (...,)
        spatial_feat = x[..., 1:3]  # (..., 2) = (lat, lon)
        
        time_emb = self.time_embedding(time_feat)        # (..., 2*L)
        spatial_emb = self.spatial_embedding(spatial_feat) # (..., n_harmonics)
        
        combined = torch.cat([time_emb, spatial_emb], dim=-1)  # (..., raw_dim)
        
        return self.projection(combined)  # (..., d_model)