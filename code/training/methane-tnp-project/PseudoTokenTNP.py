from abc import ABC
import torch
import torch.nn as nn
from typing import Callable, Iterable, List, Tuple, Union, Optional
import einops
import itertools
import math
import torch.distributions as td
import torch.nn.functional as F
from utils import SwinAttentionLayer
from torchdiffeq import odeint

class MLP(nn.Module):
    def __init__(self, in_dim, out_dim, hidden_dim=128, layers=2, dropout: float = 0.0):
        super().__init__()
        net = []
        for i in range(layers):
            d_in = in_dim if i == 0 else hidden_dim
            d_out = out_dim if i == layers - 1 else hidden_dim
            net.append(nn.Linear(d_in, d_out))
            if i < layers - 1:
                net.append(nn.ReLU())
                if dropout > 0:
                    net.append(nn.Dropout(dropout))
        self.net = nn.Sequential(*net)

    def forward(self, x):
        return self.net(x)

class MHCALayer(nn.Module):
    """Multi-Head Cross-Attention: query attends to key/value."""

    def __init__(self, d_model: int, n_heads: int = 8, dropout: float = 0.0):
        super().__init__()
        self.mhca = nn.MultiheadAttention(
            embed_dim=d_model, num_heads=n_heads,
            dropout=dropout, batch_first=True,
        )
        self.norm_q = nn.LayerNorm(d_model)
        self.norm_kv = nn.LayerNorm(d_model)
        self.norm2 = nn.LayerNorm(d_model)
        self.attn_dropout = nn.Dropout(dropout)
        self.ffn = nn.Sequential(
            nn.Linear(d_model, d_model * 4),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_model * 4, d_model),
        )
        self.ffn_dropout = nn.Dropout(dropout)

    def forward(
        self,
        query: torch.Tensor,
        kv: torch.Tensor,
        key_padding_mask: torch.Tensor = None,
    ) -> torch.Tensor:
        """
        query: (B, N_q, D)
        kv:    (B, N_kv, D)
        key_padding_mask: (B, N_kv) bool, True = ignore
        """
        q_norm = self.norm_q(query)
        kv_norm = self.norm_kv(kv) 
        attn_out, _ = self.mhca(
            q_norm, kv_norm, kv_norm,
            key_padding_mask=key_padding_mask,
            need_weights=False,
        )
        query = query + self.attn_dropout(attn_out)
        query = query + self.ffn_dropout(self.ffn(self.norm2(query)))
        return query


class TopKMultiHeadAttention(nn.Module):
    """
    Custom Multi-Head Self-Attention with dynamic Top-K masking.
    Restricts attention to the most relevant K tokens to prevent weight dilution.
    """
    def __init__(
        self,
        d_model: int,
        n_heads: int,
        k: int,
        dropout: float = 0.0,
        chunk_size: int = 256,
    ):
        super().__init__()
        assert d_model % n_heads == 0, "d_model must be divisible by n_heads"
        
        self.d_model = d_model
        self.n_heads = n_heads
        self.k = k
        self.d_k = d_model // n_heads
        self.chunk_size = chunk_size
        
        # Linear projections for Query, Key, and Value
        self.q_proj = nn.Linear(d_model, d_model)
        self.k_proj = nn.Linear(d_model, d_model)
        self.v_proj = nn.Linear(d_model, d_model)
        
        self.out_proj = nn.Linear(d_model, d_model)
        self.dropout = nn.Dropout(dropout)

    def forward(self, q: torch.Tensor, k: torch.Tensor, v: torch.Tensor) -> torch.Tensor:
        # q, k, v shape: [Batch_size, Seq_len, d_model]
        B, L_q, _ = q.shape
        L_k = k.shape[1]
        
        # 1. Project and reshape into [Batch_size, n_heads, Seq_len, d_k]
        q_states = self.q_proj(q).view(B, L_q, self.n_heads, self.d_k).transpose(1, 2)
        k_states = self.k_proj(k).view(B, L_k, self.n_heads, self.d_k).transpose(1, 2)
        v_states = self.v_proj(v).view(B, L_k, self.n_heads, self.d_k).transpose(1, 2)

        # Compute attention in query chunks so we never materialize the full
        # (B, heads, L, L) matrix. This keeps the top-k path genuinely sparse.
        scale = 1.0 / math.sqrt(self.d_k)
        k_states_t = k_states.transpose(-2, -1)
        context_chunks = []
        chunk_size = min(self.chunk_size, L_q)
        for start in range(0, L_q, chunk_size):
            end = min(start + chunk_size, L_q)
            q_chunk = q_states[:, :, start:end, :]
            scores = torch.matmul(q_chunk, k_states_t) * scale

            if self.k < L_k:
                topk_scores, topk_idx = torch.topk(scores, self.k, dim=-1)
                attn_weights = F.softmax(topk_scores, dim=-1)
                attn_weights = self.dropout(attn_weights)

                query_len = end - start
                gather_idx = topk_idx.unsqueeze(-1).expand(
                    -1, -1, -1, -1, self.d_k
                )
                selected_v = torch.gather(
                    v_states.unsqueeze(2).expand(-1, -1, query_len, -1, -1),
                    dim=3,
                    index=gather_idx,
                )
                context = torch.sum(attn_weights.unsqueeze(-1) * selected_v, dim=-2)
            else:
                attn_weights = F.softmax(scores, dim=-1)
                attn_weights = self.dropout(attn_weights)
                context = torch.matmul(attn_weights, v_states)

            context_chunks.append(context)
        
        # context shape: [Batch_size, n_heads, Seq_len, d_k]
        context = torch.cat(context_chunks, dim=2)
        
        # 6. Recombine heads and project to original dimension
        context = context.transpose(1, 2).contiguous().view(B, L_q, self.d_model)
        output = self.out_proj(context)
        
        return output, None

class MHSALayer(nn.Module):
    """Multi-Head Self-Attention block."""

    def __init__(self, d_model: int, n_heads: int = 8, top_k: int = 100, dropout: float = 0.0):
        super().__init__()
        # self.mhsa = nn.MultiheadAttention(
        #     embed_dim=d_model, num_heads=n_heads,
        #     dropout=dropout, batch_first=True,
        # )
        self.mhsa = TopKMultiHeadAttention(d_model=d_model, n_heads=n_heads, k=top_k, dropout=dropout)
        self.norm1 = nn.LayerNorm(d_model)
        self.norm2 = nn.LayerNorm(d_model)
        self.attn_dropout = nn.Dropout(dropout)
        self.ffn = nn.Sequential(
            nn.Linear(d_model, d_model * 4),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_model * 4, d_model),
        )
        self.ffn_dropout = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x_norm = self.norm1(x)
        attn_out, _ = self.mhsa(x_norm, x_norm, x_norm)
        x = x + self.attn_dropout(attn_out)
        x = x + self.ffn_dropout(self.ffn(self.norm2(x)))
        return x

class MHCAGridDecoder(nn.Module):
    def __init__(
        self,
        mhca_layer: nn.Module,
        top_k_ctot: Optional[int] = 3,
        roll_dims: Optional[Tuple[int, ...]] = None,
        spatial_dims: Optional[Tuple[int, ...]] = None,
        driver_aware_search=False,
    ):
        super().__init__()

        self.mhca_layer = mhca_layer
        self.top_k_ctot = top_k_ctot
        self.roll_dims = roll_dims
        self.spatial_dims = spatial_dims
        self.driver_aware_search = driver_aware_search
        self.driver_dims = len(spatial_dims) if driver_aware_search and spatial_dims is not None else 17

        self.projection = nn.Linear(self.driver_dims, self.driver_dims) if driver_aware_search and spatial_dims is not None and len(spatial_dims) > 4 else None

    def forward(
        self, xc: torch.Tensor, zc: torch.Tensor, xt: torch.Tensor, zt: torch.Tensor
    ) -> torch.Tensor:

        zc_flat, _ = flatten_grid(zc)
        if self.top_k_ctot is not None:
            num_batches, nt = zt.shape[:2]

            # (batch_size, n, k).
            # select useful drivers to find the useful neighbors
            if self.driver_aware_search:
                assert self.spatial_dims is not None, "Must specify spatial_dims for driver-aware search."
                # print("Using spatial_dims for nearest neighbor search:", spatial_dims)
                xc_flat, _ = flatten_grid(xc)  # (B, M, d_x)
                spatial_dims_list = list(self.spatial_dims)

                if len(spatial_dims_list) > 4:
                    grid_feats = xc_flat[..., spatial_dims_list]  # (B, M, len(spatial_dims))
                    target_feats = xt[..., spatial_dims_list]  # (B, Nt, len(spatial_dims))
                    grid_feats = self.projection(grid_feats)
                    target_feats = self.projection(target_feats)
                else:
                    grid_feats = xc_flat[..., spatial_dims_list]  # (B, M, len(spatial_dims))
                    target_feats = xt[..., spatial_dims_list]  # (B, Nt, len(spatial_dims))

                distances = torch.cdist(target_feats, grid_feats)  # (B, Nt, M)
                _, top_k_idx = torch.topk(distances, k=self.top_k_ctot, dim=-1, largest=False)  # (B, Nt, top_k_ctot)
                nearest_idx = top_k_idx
                mask = torch.ones_like(nearest_idx, dtype=torch.bool)
            else: 
                nearest_idx, mask = nearest_gridded_neighbours(
                    xt,
                    xc,
                    k=self.top_k_ctot,
                    roll_dims=self.roll_dims,
                )

            batch_idx = (
                torch.arange(num_batches, device=nearest_idx.device)
                .unsqueeze(-1)
                .unsqueeze(-1)
                .expand(-1, nt, nearest_idx.shape[-1])
            )

            nearest_zc = zc_flat[
                batch_idx,
                nearest_idx,
            ]

            # Rearrange tokens.
            zt = einops.rearrange(zt, "b n e -> (b n) 1 e")
            nearest_zc = einops.rearrange(nearest_zc, "b n k e -> (b n) k e")
            if mask is not None:
                mask = einops.rearrange(mask, "b n e -> (b n) 1 e") 
                key_padding_mask = ~mask.squeeze(1)
            else:
                key_padding_mask = None

            # Do the MHCA operation, reshape and return.
            for layer in self.mhca_layer:
                zt = layer(zt, nearest_zc, key_padding_mask=key_padding_mask)

            zt = einops.rearrange(zt, "(b n) 1 e -> b n e", b=num_batches)
        else:
            zt = self.mhca_layer(zt, zc_flat)

        return zt

def preprocess_observations(
    xt: torch.Tensor,
    yc: torch.Tensor,
) -> Tuple[torch.Tensor, torch.Tensor]:
    yt = torch.zeros(xt.shape[:-1] + yc.shape[-1:]).to(yc)
    yc = torch.cat((yc, torch.zeros(yc.shape[:-1] + (1,)).to(yc)), dim=-1)
    yt = torch.cat((yt, torch.ones(yt.shape[:-1] + (1,)).to(yt)), dim=-1)

    return yc, yt

def construct_grid(
    grid_range: Tuple[Tuple[float, float], ...],
    points_per_dim: Tuple[int, ...],
) -> torch.Tensor:
    grid_range_ = torch.as_tensor(grid_range)
    grid = torch.stack(
        torch.meshgrid(
            *[
                torch.linspace(
                    grid_range_[i, 0],
                    grid_range_[i, 1],
                    steps=points_per_dim[i],
                    dtype=torch.float,
                )
                for i in range(len(grid_range))
            ]
        ),
        dim=-1,
    )

    return grid

def flatten_grid(
    x: torch.Tensor,
) -> Tuple[torch.Tensor, Callable[[torch.Tensor], torch.Tensor]]:
    grid_shape = x.shape[1:-1]
    n_strings = [f"n{i}" for i in range(len(grid_shape))]
    grid_pattern = f"b {' '.join(n_strings)} e"
    flat_pattern = f"b ({' '.join(n_strings)}) e"
    grid_to_flat = grid_pattern + " -> " + flat_pattern
    flat_to_grid = flat_pattern + " -> " + grid_pattern
    reshape_vars = dict(zip(n_strings, grid_shape))

    def grid_to_flat_fn(x: torch.Tensor) -> torch.Tensor:
        return einops.rearrange(x, grid_to_flat)

    def flat_to_grid_fn(x: torch.Tensor) -> torch.Tensor:
        return einops.rearrange(x, flat_to_grid, **reshape_vars)

    return grid_to_flat_fn(x), flat_to_grid_fn

def coarsen_grid(
    grid: torch.Tensor,
    output_grid: Optional[Tuple[int, ...]] = None,
    coarsen_factors: Optional[Tuple[int, ...]] = None,
    ignore_dims: Optional[Tuple[int, ...]] = None,
) -> torch.Tensor:

    # dim = grid.ndim - 2
    assert (
        output_grid is not None or coarsen_factors is not None
    ), "Must specify either output_grid or coarsen_factors."

    grid_shape = torch.as_tensor(grid.shape[1:-1])
    if ignore_dims is not None:
        # Make ignore_dims positive indexes.
        ignore_dims = tuple(
            dim + len(grid_shape) if dim < 0 else dim for dim in ignore_dims
        )
        # Modify output_grid to account for ignored dimensions.
        if output_grid is not None:
            output_grid = tuple(
                output_grid[i] for i in range(len(output_grid)) if i not in ignore_dims
            )
        if coarsen_factors is not None:
            coarsen_factors = tuple(
                coarsen_factors[i]
                for i in range(len(coarsen_factors))
                if i not in ignore_dims
            )

        # Merge ignored dimension with batch dimension.
        ignore_dims_vars = dict(
            zip(
                [f"d{i}" for i in ignore_dims],
                [grid_shape[i] for i in ignore_dims],
            )
        )
        original_pattern = (
            "m " + " ".join([f"d{i}" for i in range(len(grid.shape[1:-1]))]) + " d"
        )
        merged_pattern = (
            "(m "
            + " ".join([f"d{i}" for i in ignore_dims])
            + ") "
            + " ".join(
                [f"d{i}" for i in range(len(grid.shape[1:-1])) if i not in ignore_dims]
            )
            + " d"
        )
        # So original grid is not modified.
        grid_ = einops.rearrange(grid, original_pattern + " -> " + merged_pattern)
    else:
        grid_ = grid

    # Coarsen inputs using interpolation.
    coarse_grid = torch.nn.functional.interpolate(
        grid_.movedim(-1, 1),
        size=output_grid,
        scale_factor=coarsen_factors,
        mode="bilinear",
        align_corners=False,
    )
    coarse_grid = coarse_grid.movedim(1, -1)

    # Unmerge ignored dimensions.
    if ignore_dims is not None:
        coarse_grid = einops.rearrange(
            coarse_grid, merged_pattern + " -> " + original_pattern, **ignore_dims_vars
        )

    return coarse_grid

def nearest_gridded_neighbours(
    x: torch.Tensor,
    x_grid: torch.Tensor,
    k: int = 1,
    roll_dims: Optional[Tuple[int, ...]] = None,
    spatial_dims: Optional[Tuple[int, ...]] = (1, 2),
) -> Tuple[torch.Tensor, torch.Tensor]:
    grid_shape = torch.as_tensor(x_grid.shape[1:-1], device=x.device)
    x_grid_flat, _ = flatten_grid(x_grid)

    num_grid_dims = len(grid_shape)  # (lat, lon)
    coord_dims = x.shape[-1]     

    if spatial_dims is not None:
        x_spatial = x[..., list(spatial_dims)]
        x_grid_flat_spatial = x_grid_flat[..., list(spatial_dims)]
    elif coord_dims > num_grid_dims:
        x_spatial = x[..., -num_grid_dims:]
        x_grid_flat_spatial = x_grid_flat[..., -num_grid_dims:]
    else:
        x_spatial = x
        x_grid_flat_spatial = x_grid_flat

    # Use a large enough centered stencil to retain k unique points even at a
    # clamped grid corner, then select the nearest k points below.
    dim_x = x_spatial.shape[-1]
    neighbor_radius = math.ceil(k ** (1 / dim_x)) - 1
    num_candidates = (2 * neighbor_radius + 1) ** dim_x

    # Set roll_dims to the actual index if they are specified as (-x, )
    num_dims = len(grid_shape)
    if roll_dims is not None:
        roll_dims = tuple(roll_dim % num_dims for roll_dim in roll_dims)

    # Quick calculation of nearest grid neighbour.
    x_grid_min = x_grid_flat_spatial.amin(dim=1)
    x_grid_max = x_grid_flat_spatial.amax(dim=1)
    x_grid_spacing = (x_grid_max - x_grid_min) / (grid_shape - 1)

    nearest_multi_idx = (
        x_spatial - x_grid_min[:, None, :] + x_grid_spacing[:, None, :] / 2
    ) // x_grid_spacing[:, None, :]

    # Generate a base grid for combinations of grid_spacing offsets from main neighbor.
    base_grid = torch.tensor(
        list(
            itertools.product(
                torch.arange(
                    -neighbor_radius,
                    neighbor_radius + 1,
                ),
                repeat=dim_x,
            )
        ),
        device=x.device,
    ).float()

    # Reshape and expand the base grid
    base_grid = base_grid.view(1, 1, -1, dim_x).expand(
        *nearest_multi_idx.shape[:-1], -1, -1
    )
    # Expand the indices of nearest neighbors to account for more than 1.
    nearest_multi_idx_expanded = nearest_multi_idx.unsqueeze(2).expand(
        -1, -1, num_candidates, -1
    )
    # Generate all combinations by adding the offsets to the main neighbor.
    nearest_multi_idx = nearest_multi_idx_expanded + base_grid
    if k != 1:
        distance_multi_idx = torch.cat(
            [
                (
                    nearest_multi_idx[..., i]
                    if i in (roll_dims or ())
                    else nearest_multi_idx[..., i].clamp(0, grid_shape[i] - 1)
                ).unsqueeze(-1)
                for i in range(num_dims)
            ],
            dim=-1,
        )

    # If not rolling_dims, do not allow neighbors to go off-grid.
    # Otherwise, roll the grid along the specified dimension.
    if roll_dims is None:
        nearest_multi_idx = torch.max(
            torch.min(nearest_multi_idx, grid_shape - 1), torch.zeros_like(grid_shape)
        ).squeeze(-2)
    else:
        nearest_multi_idx = torch.cat(
            [
                (
                    torch.max(
                        torch.min(nearest_multi_idx[..., i], grid_shape[i] - 1),
                        torch.tensor(0),
                    ).unsqueeze(-1)
                    if (i not in roll_dims)
                    # else (nearest_multi_idx[..., i] % grid_shape[i]).unsqueeze(-1)
                    else (
                        (nearest_multi_idx[..., i] % grid_shape[i])
                        + (nearest_multi_idx[..., i] // grid_shape[i])
                    ).unsqueeze(-1)
                )
                for i in range(num_dims)
            ],
            dim=-1,
        ).squeeze(-2)

    # Get strides.
    strides = torch.flip(
        torch.cumprod(
            torch.cat(
                (
                    torch.ones((1,), device=grid_shape.device),
                    torch.flip(grid_shape, dims=(0,)),
                ),
                dim=0,
            ),
            dim=0,
        )[:-1],
        dims=(0,),
    )

    # (batch_size, nt, num_neighbors).
    if k == 1:
        nearest_idx = (
            (nearest_multi_idx * strides).sum(dim=-1).type(torch.int).unsqueeze(-1)
        )
    else:
        nearest_idx = (
            (nearest_multi_idx * strides).sum(dim=-1).type(torch.int).unsqueeze(-1)
        ).squeeze(-1)

    if k != 1:
        # Get mask for MHCA.
        mask = torch.ones_like(nearest_idx, dtype=torch.bool)

        # Sort nearest_idx.
        sorted_nearest_idx, indices = torch.sort(nearest_idx, dim=-1, stable=True)

        # Find first occurence where consecutive elements are different.
        first_occurrence = torch.ones_like(sorted_nearest_idx, dtype=torch.bool)
        first_occurrence[..., 1:] = (
            sorted_nearest_idx[..., 1:] != sorted_nearest_idx[..., :-1]
        )

        # Back to the original shape.
        original_indices = torch.argsort(indices, dim=-1)
        mask = torch.gather(first_occurrence, dim=-1, index=original_indices)

        # Keep only the k candidates closest to the target. Rolled dimensions
        # use their unwrapped local coordinates so the grid seam stays local.
        candidate_spatial = (
            x_grid_min[:, None, None, :]
            + distance_multi_idx * x_grid_spacing[:, None, None, :]
        )
        candidate_distance = (
            candidate_spatial - x_spatial.unsqueeze(-2)
        ).square().sum(dim=-1)
        candidate_distance = candidate_distance.masked_fill(~mask, float("inf"))
        top_k_positions = torch.argsort(
            candidate_distance, dim=-1, stable=True
        )[..., :k]
        top_k_mask = torch.zeros_like(mask)
        top_k_mask.scatter_(-1, top_k_positions, True)
        mask &= top_k_mask
    else:
        mask = None

    return nearest_idx, mask

def complex_log(float_input: torch.Tensor, eps=1e-6) -> torch.ComplexType:
    eps = float_input.new_tensor(eps)
    real = float_input.abs().maximum(eps).log()
    imag = (float_input < 0).to(float_input.dtype) * torch.pi

    return torch.complex(real, imag)


def associative_scan(
    values: torch.Tensor, coeffs: torch.Tensor, dim: int
) -> torch.Tensor:
    log_values = complex_log(values.float())
    log_coeffs = complex_log(coeffs.float())
    a_star = torch.cumsum(log_coeffs, dim=dim)
    log_x0_plus_b_star = torch.logcumsumexp(log_values - a_star, dim=dim)
    log_x = a_star + log_x0_plus_b_star

    return torch.exp(log_x).real

def compute_cumcount_idx(nearest_idx: torch.Tensor) -> torch.Tensor:

    _, inverse_indices = torch.unique(nearest_idx, return_inverse=True)

    sorted_indices = nearest_idx.argsort(dim=1, stable=True)
    inverse_indices_sorted = inverse_indices.gather(1, sorted_indices).type(torch.long)
    unsorted_indices = sorted_indices.argsort(dim=1, stable=True)

    # Store changes in value.
    inverse_indices_diff = inverse_indices_sorted - inverse_indices_sorted.roll(
        1, dims=1
    )
    inverse_indices_diff = torch.where(
        inverse_indices_diff == 0,
        torch.ones_like(inverse_indices_diff),
        torch.zeros_like(inverse_indices_diff),
    )
    inverse_indices_diff[:, 0] = torch.zeros_like(inverse_indices_diff[:, 0])

    adjusted_cumsum = associative_scan(
        inverse_indices_diff, inverse_indices_diff, dim=1
    )
    adjusted_cumsum = adjusted_cumsum.round().int()
    cumcount_idx = adjusted_cumsum.gather(1, unsorted_indices)

    return cumcount_idx


def construct_nearest_neighbour_matrix(
    nearest_idx: torch.Tensor,
    cumcount_idx: torch.Tensor,
    x: torch.Tensor,
    x_grid: Optional[torch.Tensor] = None,
    num_grid_points: Optional[int] = None,
    concatenate_x_grid: bool = False,
):
    num_batches, num_points = x.shape[:2]

    # Flatten grid.
    if x_grid is not None:
        x_grid_flat, _ = flatten_grid(x_grid)
    else:
        assert concatenate_x_grid == False

    # For constructing tensors later on.
    n_batch_idx = torch.arange(num_batches).unsqueeze(-1).repeat(1, num_points)
    n_range_idx = torch.arange(num_points).repeat(num_batches, 1)
    m_batch_idx_flat = torch.arange(num_batches).repeat_interleave(num_grid_points)
    m_range_idx_flat = torch.arange(num_grid_points).repeat(num_batches)

    # Max patch size.
    max_patch = cumcount_idx.amax() + (2 if concatenate_x_grid else 1)

    # Create tensor with for each grid-token all nearest off-grid + itself in third axis.
    joint_grid = torch.full(
        (num_batches * num_grid_points, max_patch, x.shape[-1]),
        -torch.inf,
        device=x.device,
        dtype=x.dtype,
    )

    # Add nearest off the grid points to each on_the_grid point.
    idx_shifter = torch.arange(
        0, num_batches * num_grid_points, num_grid_points, device=x.device
    ).repeat_interleave(num_points)
    joint_grid[nearest_idx.flatten() + idx_shifter, cumcount_idx.flatten()] = x[
        n_batch_idx.flatten(), n_range_idx.flatten()
    ]

    if concatenate_x_grid:
        joint_grid[torch.arange(num_batches * num_grid_points), -1] = x_grid_flat[
            m_batch_idx_flat, m_range_idx_flat
        ]

    # Mask out fake values and replace with value that won't overflow.
    att_mask = torch.ones(
        num_batches * num_grid_points, 1, max_patch, device=x.device, dtype=torch.bool
    )
    att_mask[(joint_grid.sum(-1) == -float("inf")).unsqueeze(1)] = False
    joint_grid = torch.masked_fill(joint_grid, joint_grid == -float("inf"), 0.0)

    return joint_grid, att_mask

def mhca_to_grid(
    x: torch.Tensor,
    z: torch.Tensor,
    x_grid: torch.Tensor,
    z_grid: torch.Tensor,
    z0_grid: torch.Tensor,
    mhca: nn.Module,
) -> torch.Tensor:
    # Get number of grid points.
    x_grid_flat, _ = flatten_grid(x_grid)
    num_grid_points = x_grid_flat.shape[1]

    # (batch_size, k)
    nearest_idx, _ = nearest_gridded_neighbours(x, x_grid, k=1)
    nearest_idx = nearest_idx[..., 0]

    # Cumulative count.
    cumcount_idx = compute_cumcount_idx(nearest_idx)

    joint_grid, att_mask = construct_nearest_neighbour_matrix(
        nearest_idx, cumcount_idx, z, z_grid, num_grid_points, concatenate_x_grid=True
    )

    key_padding_mask = ~att_mask.squeeze(1)

    # Rearrange latents.
    z0_grid_flat, flat_to_grid_fn = flatten_grid(z0_grid)
    z0_grid_flat = einops.rearrange(z0_grid_flat, "b m e -> (b m) 1 e")

    # Finally! Do the MHCA operation.
    z_out = z0_grid_flat
    for layer in mhca:
        z_out = layer(z_out, joint_grid, key_padding_mask=key_padding_mask)
    z_grid = z_out

    # Reshape output.
    z_grid = einops.rearrange(z_grid, "(b s) 1 e -> b s e", b=x.shape[0])

    # Unflatten and return.
    z_grid = flat_to_grid_fn(z_grid)

    return z_grid

class PseudoTokenGridEncoder(nn.Module):
    def __init__(self, d_model=128, num_heads=8, num_layers=3, coarsen_fn: Callable = coarsen_grid, grid_shape: Optional[Tuple[int, ...]] = None, dropout: float = 0.0):
        super().__init__()

        if grid_shape is None:
            # Construct pseudo-tokens shared for each grid point.
            self.latent = nn.Parameter(torch.randn(d_model), requires_grad=True)
        else:
            self.latent = nn.Parameter(
                torch.randn(*grid_shape, d_model), requires_grad=True
            )

        self.grid_shape = tuple(grid_shape) if grid_shape is not None else None
        self.coarsen_fn = coarsen_fn

        self.transformer_encoder = nn.ModuleList([
            MHCALayer(d_model, num_heads, dropout=dropout) for _ in range(num_layers)
        ])

    def forward(
        self,
        x: torch.Tensor,
        z: torch.Tensor,
        x_grid: torch.Tensor,
        z_grid: Optional[torch.Tensor] = None,
    ):

        # Check whether to coarsen grid.
        if self.grid_shape is not None:
            # Do not concatenate original grid to off-grid!
            # Instead: first coarsen the original grid tokens as initial pseudo-token values
            
            # Coarsen coordinate grid → (B, 32, 64, 3)
            x_grid = self.coarsen_fn(x_grid, output_grid=self.grid_shape)
            
            # Coarsen z_grid as initial pseudo-token values → (B, 32, 64, D)
            if z_grid is not None:
                z0_grid = self.coarsen_fn(z_grid, output_grid=self.grid_shape)
            else:
                z0_grid = einops.repeat(
                    self.latent,
                    "n0 n1 e -> b n0 n1 e",
                    b=x.shape[0],
                )
            
            # Add learnable latent (residual connection)
            z0_grid = z0_grid + einops.repeat(
                self.latent,
                "n0 n1 e -> b n0 n1 e",
                b=x.shape[0],
            )
        else:
            grid_shape = x_grid.shape[1:-1]
            grid_str = " ".join([f"n{i}" for i in range(len(grid_shape))])
            grid_pattern = grid_str + " e"
            grid_vars = {f"n{i}": dim for i, dim in enumerate(grid_shape)}
            z0_grid = einops.repeat(
                self.latent, "e -> b " + grid_pattern, b=x.shape[0], **grid_vars
            )
            if z_grid is None:
                z_grid = z0_grid

        if x.shape[1] == 0:
            # for inference when there are no off-grid points, skip MHCA and return initial grid tokens
            return x_grid, z0_grid
        # Now x only has off-grid points (a few hundred chamber stations), not 200,000
        # mhca_to_grid: each coarsened grid token attends to the nearest off-grid points
        z_grid = mhca_to_grid(x, z, x_grid, z_grid, z0_grid, self.transformer_encoder)

        return x_grid, z_grid

class TemporalGridGRU(nn.Module):
    def __init__(self, d_model: int, num_layers: int = 1):
        super().__init__()
        self.gru = nn.GRU(
            input_size=d_model,
            hidden_size=d_model,
            num_layers=num_layers,
            batch_first=True,
        )
        self.norm = nn.LayerNorm(d_model)

    def forward(
        self,
        z_grid_flat: torch.Tensor,
        h: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Args:
            z_grid_flat: (B, N_grid, d_model) — one month's grid tokens after MHSA
            h:           (num_layers, B*N_grid, d_model) — hidden state from the
                         previous month.  Pass None for the first month of a year.

        Returns:
            z_out:  (B, N_grid, d_model) — temporally enriched grid tokens
            h_new:  (num_layers, B*N_grid, d_model) — carry this to the next month
        """
        B, N, D = z_grid_flat.shape

        # Treat each grid cell as an independent length-1 sequence
        z = z_grid_flat.reshape(B * N, 1, D)          # (B*N, 1, D)
        out, h_new = self.gru(z, h)                    # out: (B*N, 1, D)
        out = out.reshape(B, N, D)                     # (B, N, D)

        # Residual connection + layer norm
        z_out = self.norm(z_grid_flat + out)
        return z_out, h_new

class SimpleODE(nn.Module):
    def __init__(self, d_model: int):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(d_model*2, d_model),
            nn.Tanh(),
            nn.Linear(d_model, d_model),
        )
        self.current_context = None # is should be the current context of encoded environmental Z, where temperature is set into one value, e.g., real temp or real temp + 10 degree. we use this to learn the learning rate of the Q10

    def forward(self, t: torch.Tensor, z: torch.Tensor) -> torch.Tensor:
        # Z is the historial states over time, which is the previous step's output. We concatenate it with the current context to learn the change rate of Z.
        if self.current_context is None:
            raise ValueError("Current context is not set for ODE. Please set it before calling forward.")
        concat_z = torch.cat((z, self.current_context), dim=-1)
        dz_dt = self.net(concat_z)
        return dz_dt


class PseudoTokenTNP(nn.Module):
    def __init__(
        self,
        d_x=3,
        d_y=1,
        d_model=128,
        use_spatiotemporal_embedding=True,
        top_k=50,
        top_k_neighbor=1,
        driver_aware_search=False,
        use_driver_consistency=False,
        use_temporal=False,
        dropout: float = 0.2,
        q10_constraint=False,
        enable_ode=True,
        target_q10_contraint=False,
        grid_shape: Optional[Tuple[int, int]] = (32, 64),
    ):
        super().__init__()
        self.use_driver_consistency = use_driver_consistency
        self.use_temporal = use_temporal
        self.use_spatiotemporal_embedding = use_spatiotemporal_embedding
        window_size = 4
        # Shift size is strictly half of the window size
        shift_size = window_size // 2
        self.x_encoder_dropout = nn.Dropout(dropout)
        self.q10_constraint = q10_constraint
        self.target_q10_contraint = target_q10_contraint
        self.d_x = d_x
        self.driver_input_dim = max(0, d_x - 3)
        # encoding: point-wise MLP model
        if use_spatiotemporal_embedding:
            from MLPs import SpatioTemporalEmbedding
            self.x_encoder = SpatioTemporalEmbedding(d_model=d_model)
            if self.driver_input_dim > 0:
                self.driver_x_encoder = MLP(
                    self.driver_input_dim,
                    d_model,
                    hidden_dim=d_model,
                    layers=2,
                    dropout=dropout,
                )
                self.x_fusion = MLP(
                    2 * d_model,
                    d_model,
                    hidden_dim=d_model,
                    layers=2,
                    dropout=dropout,
                )
            else:
                self.driver_x_encoder = None
                self.x_fusion = None
        else:
            self.x_encoder = MLP(d_x, d_model, dropout=dropout)
            self.driver_x_encoder = None
            self.x_fusion = None
        self.y_encoder = MLP(d_y + 1, d_model, dropout=dropout)
        self.xy_encoder = MLP(2 * d_model, d_model, dropout=dropout)
        # TODO:define gridded y's dim
        grid_dim_y = d_y
        self.y_grid_encoder = MLP(grid_dim_y, d_model, dropout=dropout)
        self.xy_grid_encoder = MLP(2 * d_model, d_model, dropout=dropout)

        self.grid_encoder = PseudoTokenGridEncoder(
            d_model=d_model,
            num_heads=8,
            num_layers=3,
            grid_shape=grid_shape,
            dropout=dropout,
        )
        
        self.MHSA_encoder = nn.ModuleList([
            MHSALayer(d_model, n_heads = 8, top_k=top_k, dropout=dropout) for _ in range(3) # num_layers = 3
        ])

        # self.MHSA_encoder = nn.ModuleList([
        #     SwinAttentionLayer(d_model=d_model, n_heads=8, window_size=window_size, shift_size=0, dropout=dropout),
        #     SwinAttentionLayer(d_model=d_model, n_heads=8, window_size=window_size, shift_size=shift_size, dropout=dropout),
        #     SwinAttentionLayer(d_model=d_model, n_heads=8, window_size=window_size, shift_size=0, dropout=dropout),
        # ])

        self.mhca_layers = nn.ModuleList([
            MHCALayer(d_model, n_heads = 8, dropout=dropout) for _ in range(3) # num_layers = 3
        ])
        
        # change MLP into Linear, due to negtive Y values
        self.output_head = nn.Linear(d_model, 2 * d_y)
        self.d_drivers = 17
        self.driver_head = MLP(d_model, 2 * self.d_drivers, hidden_dim=d_model, layers=2, dropout=dropout)
        self.driver_to_methane_head = nn.Linear(self.d_drivers, 2 * d_y)
        # soil/dynamic related features = (4, 5, 6, 8, 9, 12, 15, 17, 19) 'Clay', 'Sand', 'Silt', 'Ph', 'Bd', 'SOC', 'PREC', 'TAIR', 'SM'
        # testing: 'sand', 'PREC', 'TAIR', bad results
        # testing: sand and SM: no good
        # tesging: vegetation type, tair, sm: no good
        # testing: try all 17 drivers with a linear projection: no good
        # try with topk: k = 2, 3, 4: no good..., which is reasonable
        if driver_aware_search:
            spatial_dims = tuple(range(3, d_x)) if d_x > 17 else tuple(range(d_x))
            self.decoder = MHCAGridDecoder(self.mhca_layers, top_k_ctot=top_k_neighbor, spatial_dims=spatial_dims, driver_aware_search=driver_aware_search)
        else:
            # spatial_dims = (1, 2)  # lat, lon
            self.decoder = MHCAGridDecoder(self.mhca_layers, top_k_ctot=top_k_neighbor, roll_dims=(-1,))

        self.likehood = HeteroscedasticNormalLikelihood()
        
        if use_temporal:
            self.temporal_gru = TemporalGridGRU(d_model, num_layers=1)

        self.q10_decider = 12 # lat, lon, static features
        self.q10_feature_slice = slice(1, 13) if d_x > 17 else slice(0, 12)
        self.q10_generator = MLP(self.q10_decider, 1, hidden_dim=d_model, layers=2, dropout=dropout)

        self.enable_ode = enable_ode
        if self.enable_ode:
            self.ode_func = SimpleODE(d_model)

    def encode_x(self, x: torch.Tensor) -> torch.Tensor:
        x_encoded = self.x_encoder(x)

        if self.use_spatiotemporal_embedding and self.driver_x_encoder is not None:
            if x.shape[-1] < 3 + self.driver_input_dim:
                raise ValueError(
                    f"Expected at least {3 + self.driver_input_dim} input features, "
                    f"got {x.shape[-1]}."
                )
            driver_features = x[..., 3:3 + self.driver_input_dim]
            driver_encoded = self.driver_x_encoder(driver_features)
            x_encoded = self.x_fusion(torch.cat((x_encoded, driver_encoded), dim=-1))

        if self.use_spatiotemporal_embedding:
            x_encoded = self.x_encoder_dropout(x_encoded)
        return x_encoded

    def select_q10_features(self, x: torch.Tensor) -> torch.Tensor:
        q10_features = x[..., self.q10_feature_slice]
        if q10_features.shape[-1] != self.q10_decider:
            raise ValueError(
                f"Q10 requires {self.q10_decider} auxiliary input features, "
                f"got {q10_features.shape[-1]} from input dimension {x.shape[-1]}."
            )
        return q10_features

    def forward_single_month(self, xc_grid, yc_grid, xc_off, yc_off, xt, h_prev=None, xc_grid_up10=None, xc_off_up10=None, z_prev=None, xt_up10=None):
        yc_off, yt = preprocess_observations(xt, yc_off)
        
        # point-wise encoding for xc, xt, yc, yt, xc_grid, yc_grid
        x = torch.cat((xc_off, xt), dim=1)
        x_encoded = self.encode_x(x)
        xc_encoded, xt_encoded = x_encoded.split((xc_off.shape[1], xt.shape[1]), dim=1)

        y = torch.cat((yc_off, yt), dim=1)
        y_encoded = self.y_encoder(y)
        yc_encoded, yt_encoded = y_encoded.split((yc_off.shape[1], yt.shape[1]), dim=1)

        xc_grid_encoded = self.encode_x(xc_grid)
        yc_grid_encoded = self.y_grid_encoder(yc_grid)

        zc = torch.cat((xc_encoded, yc_encoded), dim=-1)
        zt = torch.cat((xt_encoded, yt_encoded), dim=-1)
        zc = self.xy_encoder(zc)
        zt = self.xy_encoder(zt)

        zc_grid = torch.cat((xc_grid_encoded, yc_grid_encoded), dim=-1)
        zc_grid = self.xy_grid_encoder(zc_grid)

        # encode off and gridded into xc, zc, perform cross attention to absorb off-grid into grid
        xc_grid, zc_grid = self.grid_encoder(xc_off, zc, xc_grid, zc_grid)

        if self.use_temporal:
            h_new = None
            if z_prev is None:
                z_prev = torch.zeros_like(zc_grid)
            if not self.enable_ode:
                zc_grid_flat, unflatten_fn = flatten_grid(zc_grid)
                zc_grid_flat, h_new = self.temporal_gru(zc_grid_flat, h_prev)
                zc_grid = unflatten_fn(zc_grid_flat)

        q10_loss = zc_grid.new_tensor(0.0)
        # z_current = zc_grid
        if self.q10_constraint and xc_grid_up10 is not None and xc_off_up10 is not None and z_prev is not None:
            xc_grid_up10_encoded = self.encode_x(xc_grid_up10)
            xc_off_up10_encoded = self.encode_x(xc_off_up10)
            zc_up10 = torch.cat((xc_off_up10_encoded, yc_encoded), dim=-1)
            zc_grid_up10 = torch.cat((xc_grid_up10_encoded, yc_grid_encoded), dim=-1)
            zc_up10 = self.xy_encoder(zc_up10)
            zc_grid_up10 = self.xy_grid_encoder(zc_grid_up10)
            _, zc_grid_up10 = self.grid_encoder(xc_off_up10, zc_up10, xc_grid_up10, zc_grid_up10)

            if self.use_temporal:
                if not self.enable_ode:
                    zc_grid_up10_flat, _ = flatten_grid(zc_grid_up10)
                    zc_grid_up10_flat, _ = self.temporal_gru(zc_grid_up10_flat, h_prev)
                    zc_grid_up10 = unflatten_fn(zc_grid_up10_flat) # z_t(T+10)
            
            q10_grid = self.q10_generator(self.select_q10_features(xc_grid))  # (B, 32, 64, 1)
            q10_diagonal = 1.2 + (2.5 - 1.2) * torch.sigmoid(q10_grid)

            if self.enable_ode:
                self.ode_func.current_context = zc_grid
                dz_dt_temp = self.ode_func(t = 0.0, z = z_prev)

                self.ode_func.current_context = zc_grid_up10
                dz_dt_temp_up10 = self.ode_func(t = 0.0, z = z_prev)

                q10_loss = torch.nn.functional.mse_loss(dz_dt_temp_up10, dz_dt_temp * q10_diagonal)
            else:
                dz_dt_temp = zc_grid - z_prev
                dz_dt_temp_up10 = zc_grid_up10 - z_prev

                q10_loss = torch.nn.functional.mse_loss(dz_dt_temp_up10, dz_dt_temp * q10_diagonal)


        if self.enable_ode and z_prev is not None:
            self.ode_func.current_context = zc_grid
            t_span = torch.tensor([0.0, 1.0], device=zc_grid.device)
            zc_grid_ode = odeint(self.ode_func, z_prev, t_span, method='rk4')[-1]
            # it should be the same residual solution in theratically continous time, so I remove residual connection here 
            zc_grid = zc_grid_ode
        z_current = zc_grid
        # transformer encoder: do the MHSA magic
        zc_grid_flat, unflatten_fn = flatten_grid(zc_grid)
        for layer in self.MHSA_encoder:
            zc_grid_flat = layer(zc_grid_flat)
        zc_grid = unflatten_fn(zc_grid_flat)

        # decode to target locations
        if xt.shape[1] > 0:
            zt = self.decoder(xc_grid, zc_grid, xt, zt)
        if self.target_q10_contraint and xt_up10 is not None and xt.shape[1] > 0:
            xt_up10_encoded = self.encode_x(xt_up10)
            zt_up10 = torch.cat((xt_up10_encoded, yt_encoded), dim=-1)
            zt_up10 = self.xy_encoder(zt_up10)

            zt_up10 = self.decoder(xc_grid, zc_grid, xt_up10, zt_up10) # counterfactual prediction at T+10

            q10_target = self.q10_generator(self.select_q10_features(xt))  # (B, Nt, 1)
            q10_target_diagonal = 1.2 + (2.5 - 1.2) * torch.sigmoid(q10_target)

            # compute the changing rate
            # print("zt shape:", zt.shape)
            # print("z_prev shape:", zt_prev.shape)
            # dz_dt_temp = zt - zt_prev
            # dz_dt_temp_up10 = zt_up10 - zt_prev

            q10_loss = torch.nn.functional.mse_loss(zt_up10, zt * q10_target_diagonal)


        distribution = self.likehood(self.output_head(zt))

        if self.use_driver_consistency:
            driver_distribution = self.likehood(self.driver_head(zt))
            predicted_drivers = driver_distribution.loc  # (B, Nt, 19)
            methane_from_drivers = self.likehood(self.driver_to_methane_head(predicted_drivers))
            return distribution, driver_distribution, methane_from_drivers, h_new, z_current, q10_loss
        
        return distribution, None, None, h_new, z_current, q10_loss

    def forward(self, xc_grid, yc_grid, xc_off, yc_off, xt):
        yc_off, yt = preprocess_observations(xt, yc_off)
        
        # point-wise encoding for xc, xt, yc, yt, xc_grid, yc_grid
        # 1.1 x input encoding
        # print("xc_off shape:", xc_off.shape)
        # print("xt shape:", xt.shape)
        # exit()
        x = torch.cat((xc_off, xt), dim=1)
        x_encoded = self.encode_x(x)
        xc_encoded, xt_encoded = x_encoded.split((xc_off.shape[1], xt.shape[1]), dim=1)

        y = torch.cat((yc_off, yt), dim=1)
        y_encoded = self.y_encoder(y)
        yc_encoded, yt_encoded = y_encoded.split((yc_off.shape[1], yt.shape[1]), dim=1)

        xc_grid_encoded = self.encode_x(xc_grid)
        yc_grid_encoded = self.y_grid_encoder(yc_grid)

        # 1.2 concat them together and encode using xy_encoder to mix x and y 
        zc = torch.cat((xc_encoded, yc_encoded), dim=-1)
        zt = torch.cat((xt_encoded, yt_encoded), dim=-1)
        zc = self.xy_encoder(zc)
        zt = self.xy_encoder(zt)

        zc_grid = torch.cat((xc_grid_encoded, yc_grid_encoded), dim=-1)
        zc_grid = self.xy_grid_encoder(zc_grid)

        # 2. encode off and gridded into xc, zc, perform cross attention to absorb off-grid into grid
        xc_grid, zc_grid = self.grid_encoder(xc_off, zc, xc_grid, zc_grid)

        # 3. transformer encoder: do the MHSA magic
        # zt = self.MHSA_encoder(zc_grid)
        zc_grid_flat, unflatten_fn = flatten_grid(zc_grid)
        for layer in self.MHSA_encoder:
            zc_grid_flat = layer(zc_grid_flat)
        zc_grid = unflatten_fn(zc_grid_flat)

        # 4. decode to target locations
        # zt = zt[..., -xt.shape[-2] :, :]
        if xt.shape[1] > 0:
            zt = self.decoder(xc_grid, zc_grid, xt, zt)
        distribution = self.likehood(self.output_head(zt))

        if self.use_driver_consistency:
            driver_distribution = self.likehood(self.driver_head(zt))
            predicted_drivers = driver_distribution.loc  # (B, Nt, 19)
            methane_from_drivers = self.likehood(self.driver_to_methane_head(predicted_drivers))
            
            return distribution, driver_distribution, methane_from_drivers
    
        return distribution, None, None
    
class Likelihood(nn.Module):
    def forward(self, x: torch.Tensor) -> td.Distribution:
        raise NotImplementedError
    
class HeteroscedasticNormalLikelihood(Likelihood):
    def __init__(self, min_noise: float = 0.0):
        super().__init__()

        self.min_noise = min_noise

    def forward(self, x: torch.Tensor) -> td.Normal:
        assert x.shape[-1] % 2 == 0

        loc, log_var = x[..., : x.shape[-1] // 2], x[..., x.shape[-1] // 2 :]
        scale = (
            nn.functional.softplus(log_var) ** 0.5  # pylint: disable=not-callable
            + self.min_noise
        )
        return td.Normal(loc, scale)


class Embedding(nn.Module, ABC):
    def __init__(self, active_dims: Tuple[int, ...]):
        super().__init__()

        # Which dimensions to apply the embedding to.
        self.active_dims = active_dims

class MLPWithEmbedding(MLP):
    def __init__(
        self,
        embeddings: Union[Embedding, Tuple[nn.Embedding, ...]],
        **kwargs,
    ):
        super().__init__(**kwargs)

        if not isinstance(embeddings, Iterable):
            embeddings = (embeddings,)

        self.embeddings = nn.ModuleList(embeddings)

    def forward(self, x: torch.Tensor) -> torch.Tensor:

        # Embed the input.
        embedded_dims: List[int] = []
        embeddings: List[torch.Tensor] = []
        for embedding in self.embeddings:
            embedded_dims.extend(embedding.active_dims)
            embeddings.append(embedding(x[..., embedding.active_dims]))

        embedded_dims = [
            dim if dim >= 0 else x.shape[-1] + dim for dim in embedded_dims
        ]
        non_embedded_dims = [
            dim for dim in range(x.shape[-1]) if dim not in embedded_dims
        ]
        x_non_embedded = x[..., non_embedded_dims]
        x = torch.cat((x_non_embedded, *embeddings), dim=-1)
        out = super().forward(x)
        return out
