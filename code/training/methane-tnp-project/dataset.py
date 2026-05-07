import os
import numpy as np
import torch
from torch.utils.data import IterableDataset
from typing import Dict, List, Optional, Tuple
from dataclasses import dataclass

def time_feature_to_year(time_val):
    """Convert time feature back to year and month."""
    month_total = np.asarray(time_val, dtype=int) # 1-based month count from 1950-01
    year = 1950 + (month_total - 1) // 12
    return year

# ============================================================
# Batch dataclass
# ============================================================
@dataclass
class OOTGBatch:
    x: torch.Tensor
    y: torch.Tensor
    xc: torch.Tensor
    yc: torch.Tensor
    xt: torch.Tensor
    yt: torch.Tensor
    xc_grid: torch.Tensor    # (B, N_lat, N_lon, d_x) — 2D grid coordinates
    yc_grid: torch.Tensor    # (B, N_lat, N_lon, d_y) — 2D grid values
    grid_mask: torch.Tensor  # (B, N_lat, N_lon) — True = valid land point
    vc: torch.Tensor   # (B, max_Nc) context valid mask
    vt: torch.Tensor   # (B, max_Nt) target valid mask


# ============================================================
# Data Generator
# ============================================================

class MethaneTNPDataGenerator(IterableDataset):
    """
    Methane TNP data generator with 2D regular grid for TEM data.

    TEM grid is reconstructed into a regular (N_lat, N_lon) grid with
    NaN positions filled with 0 and marked by a validity mask.
    Chamber data is treated as off-grid station observations.
    """

    def __init__(
        self,
        *,
        samples_per_epoch: int = 1024,
        batch_size: int = 16,
        min_pc: float = 0.0001,
        max_pc: float = 0.30,
        pt: float = 1.0,
        deterministic: bool = False,
        deterministic_seed: int = 0,
        chamber_dir: str = "../../../data_processed/chamber/all/",
        tem_dir: str = "../../../data_processed/TEM/full/",
        tem_input_vars: slice = slice(0, 3),  # first 3 vars: time, lat, lon
        # === Experiment split settings ===
        year_range: tuple = (1979, 2019),       # TEM year range [start, end)
        station_indices: np.ndarray = None,      # if provided, only use these station indices
        spatial_split: str = None,               # 'random_train', 'random_test', 'region_train', 'region_test'
        spatial_seed: int = 42,                  # seed for random spatial split
        spatial_train_ratio: float = 0.8,        # ratio for random spatial split
        test_region: str = None,                 # region name for regional split: 'europe', 'asia', 'north_america', etc.
    ):
        super().__init__()

        self.samples_per_epoch = samples_per_epoch
        self.batch_size = batch_size
        self.num_batches = samples_per_epoch // batch_size
        self.batch_counter = 0

        self.min_pc = min_pc
        self.max_pc = max_pc
        self.pc_dist = torch.distributions.Uniform(min_pc, max_pc)
        self.pt = pt

        self.deterministic = deterministic
        self.deterministic_seed = deterministic_seed
        self.batches = None

        self.tem_input_vars = tem_input_vars

        # -------------------------------------------------------
        # 1. Load Chamber data (merge train + test)
        # -------------------------------------------------------
        train_x = np.load(os.path.join(chamber_dir, "train_data_x.npy"))
        train_y = np.load(os.path.join(chamber_dir, "train_data_y.npy"))
        test_x = np.load(os.path.join(chamber_dir, "test_data_x.npy"))
        test_y = np.load(os.path.join(chamber_dir, "test_data_y.npy"))

        self.chamber_x = np.concatenate([train_x, test_x], axis=0)  # (N, 12, V)
        self.chamber_y = np.concatenate([train_y, test_y], axis=0)   # (N, 12)
        self.n_chamber = self.chamber_x.shape[0]
        self.chamber_x = self.chamber_x[:, :, self.tem_input_vars]  # only keep time, lat, lon

        print(f"Chamber data merged: {self.chamber_x.shape}, {self.chamber_y.shape}")

        # -------------------------------------------------------
        # 1b. Filter chamber stations by spatial split
        # -------------------------------------------------------
        all_n_stations = self.chamber_x.shape[0]

        # Get lat/lon for each station (first valid month)
        station_lats = np.full(all_n_stations, np.nan)
        station_lons = np.full(all_n_stations, np.nan)
        for sid in range(all_n_stations):
            for m in range(12):
                if not np.isnan(self.chamber_x[sid, m, 1]):
                    station_lats[sid] = self.chamber_x[sid, m, 1]
                    station_lons[sid] = self.chamber_x[sid, m, 2]
                    break

        # Define region boundaries
        regions = {
            'north_america': ((15, 75), (-170, -50)),
            'south_america': ((-60, 15), (-90, -30)),
            'europe':        ((35, 72), (-15, 45)),
            'africa':        ((-40, 38), (-20, 55)),
            'asia':          ((0, 75), (45, 180)),
            'oceania':       ((-50, 0), (100, 180)),
        }

        if spatial_split is not None:
            if 'random' in spatial_split:
                # Random 80/20 split with fixed seed
                rng = np.random.RandomState(spatial_seed)
                perm = rng.permutation(all_n_stations)
                n_train = int(spatial_train_ratio * all_n_stations)
                train_idx = np.sort(perm[:n_train])
                test_idx = np.sort(perm[n_train:])

                if spatial_split == 'random_train':
                    keep_idx = train_idx
                    print(f"Spatial random split: TRAIN {len(keep_idx)} stations")
                else:
                    keep_idx = test_idx
                    print(f"Spatial random split: TEST {len(keep_idx)} stations")

            elif 'region' in spatial_split:
                assert test_region is not None, "Must specify test_region for regional split"
                assert test_region in regions, f"Unknown region: {test_region}. Choose from {list(regions.keys())}"

                lat_range, lon_range = regions[test_region]
                in_region = (
                    (station_lats >= lat_range[0]) & (station_lats <= lat_range[1]) &
                    (station_lons >= lon_range[0]) & (station_lons <= lon_range[1])
                )

                if spatial_split == 'region_train':
                    keep_idx = np.where(~in_region)[0]
                    print(f"Regional split: TRAIN {len(keep_idx)} stations (excluding {test_region}: {in_region.sum()} stations)")
                else:
                    keep_idx = np.where(in_region)[0]
                    print(f"Regional split: TEST {len(keep_idx)} stations (region: {test_region})")
            else:
                raise ValueError(f"Unknown spatial_split: {spatial_split}")

            self.chamber_x = self.chamber_x[keep_idx]
            self.chamber_y = self.chamber_y[keep_idx]

        # If explicit station_indices provided, override
        if station_indices is not None:
            self.chamber_x = self.chamber_x[station_indices]
            self.chamber_y = self.chamber_y[station_indices]
            print(f"Using {len(station_indices)} specified station indices")

        self.n_chamber = self.chamber_x.shape[0]
        print(f"Final chamber stations: {self.n_chamber}")
        
        self.year_start = year_range[0]
        self.year_end = year_range[1]  # exclusive
        # temporal filtering of chamber data
        chamber_years = self.chamber_x[:, 0, 0]  # (N,) in years
        chamber_years = time_feature_to_year(chamber_years)  # extract year
        temporal_mask = (chamber_years >= self.year_start) & (chamber_years < self.year_end)
        self.chamber_x = self.chamber_x[temporal_mask]
        self.chamber_y = self.chamber_y[temporal_mask]
        self.n_chamber = self.chamber_x.shape[0]
        print(f"Chamber stations after temporal filtering: {self.n_chamber}") 
        
        # -------------------------------------------------------
        # 2. Load TEM data and reconstruct 2D regular grid
        # -------------------------------------------------------

        tem_inputs_raw = []
        tem_outputs_raw = []
        for year in range(self.year_start, self.year_end):
            xi = np.load(os.path.join(tem_dir, f"input_{year}.npy"))   # (N_grid, 12, V)
            yi = np.load(os.path.join(tem_dir, f"output_{year}.npy"))  # (N_grid, 12)
            tem_inputs_raw.append(xi)
            tem_outputs_raw.append(yi)

        # Stack: (N_years, N_grid, 12, V) and (N_years, N_grid, 12)
        tem_x_raw = np.stack(tem_inputs_raw, axis=0)
        tem_y_raw = np.stack(tem_outputs_raw, axis=0)
        self.n_years = tem_x_raw.shape[0]

        print(f"TEM raw loaded: x={tem_x_raw.shape}, y={tem_y_raw.shape}")

        # --- Build the regular 2D grid ---
        # Use first year, first month to get the lat/lon coordinates
        sample_coords = tem_x_raw[0, :, 0, :]  # (N_grid, V)
        lats = sample_coords[:, 1]  # index 1 = lat
        lons = sample_coords[:, 2]  # index 2 = lon

        # Define the full regular grid
        self.unique_lats = np.arange(-55.5, 83.0 + 0.25, 0.5)  # 278 values
        self.unique_lons = np.arange(-179.5, 179.0 + 0.25, 0.5)  # 718 values
        self.n_lat = len(self.unique_lats)
        self.n_lon = len(self.unique_lons)

        print(f"Regular grid: {self.n_lat} x {self.n_lon} = {self.n_lat * self.n_lon}")

        # Build lookup: for each raw point, find its (i_lat, i_lon) in the grid
        lat_indices = np.searchsorted(self.unique_lats, lats)
        lon_indices = np.searchsorted(self.unique_lons, lons)

        # Validity mask: (N_lat, N_lon), True = has land data
        self.grid_mask = np.zeros((self.n_lat, self.n_lon), dtype=bool)
        self.grid_mask[lat_indices, lon_indices] = True

        n_valid = self.grid_mask.sum()
        print(f"Valid grid points: {n_valid} / {self.n_lat * self.n_lon} "
              f"({100 * n_valid / (self.n_lat * self.n_lon):.1f}%)")

        # Reconstruct TEM into regular grids
        # tem_x: (N_years, N_lat, N_lon, 12, n_input_vars)
        n_input_vars = tem_x_raw[:, :, :, self.tem_input_vars].shape[-1]
        self.tem_x = np.zeros(
            (self.n_years, self.n_lat, self.n_lon, 12, n_input_vars), dtype=np.float32
        )
        self.tem_y = np.zeros(
            (self.n_years, self.n_lat, self.n_lon, 12), dtype=np.float32
        )

        for yr in range(self.n_years):
            self.tem_x[yr, lat_indices, lon_indices, :, :] = \
                tem_x_raw[yr, :, :, self.tem_input_vars]
            self.tem_y[yr, lat_indices, lon_indices, :] = tem_y_raw[yr, :, :]

        print(f"TEM 2D grid: x={self.tem_x.shape}, y={self.tem_y.shape}")

        # -------------------------------------------------------
        # 3. Pre-build the 2D coordinate grid (lat, lon)
        #    This is shared across all years/months for xc_grid
        # -------------------------------------------------------
        # (N_lat, N_lon, 2) — just lat and lon, time added per-sample
        lat_grid, lon_grid = np.meshgrid(self.unique_lats, self.unique_lons, indexing='ij')
        self.coord_grid = np.stack([lat_grid, lon_grid], axis=-1).astype(np.float32)

        # -------------------------------------------------------
        # 4. Compute normalisation stats
        # -------------------------------------------------------
        # Chamber x stats
        cx_flat = self.chamber_x.reshape(-1, self.chamber_x.shape[-1])
        self.chamber_x_mean = np.nanmean(cx_flat, axis=0).astype(np.float32)
        self.chamber_x_std = (np.nanstd(cx_flat, axis=0) + 1e-8).astype(np.float32)

        # Chamber y stats
        cy_flat = self.chamber_y.reshape(-1)
        self.chamber_y_mean = np.nanmean(cy_flat).astype(np.float32)
        self.chamber_y_std = (np.nanstd(cy_flat) + 1e-8).astype(np.float32)

        # TEM x stats (only over valid points)
        # Flatten valid points across years and months
        valid_mask_expanded = self.grid_mask[None, :, :, None, None]  # broadcast
        tem_x_valid = self.tem_x[np.broadcast_to(
            valid_mask_expanded,
            self.tem_x.shape
        )].reshape(-1, n_input_vars)
        self.tem_x_mean = tem_x_valid.mean(axis=0).astype(np.float32)
        self.tem_x_std = (tem_x_valid.std(axis=0) + 1e-8).astype(np.float32)

        # TEM y stats (only over valid points)
        valid_mask_y = self.grid_mask[None, :, :, None]
        tem_y_valid = self.tem_y[np.broadcast_to(
            valid_mask_y,
            self.tem_y.shape
        )].reshape(-1)
        self.tem_y_mean = tem_y_valid.mean().astype(np.float32)
        self.tem_y_std = (tem_y_valid.std() + 1e-8).astype(np.float32)

        print(f"Normalization stats computed.")
        print(f"  TEM x mean: {self.tem_x_mean}, std: {self.tem_x_std}")
        print(f"  TEM y mean: {self.tem_y_mean:.4f}, std: {self.tem_y_std:.4f}")

        print("Pre-caching normalized TEM grids...")
        self.tem_x_normed = torch.as_tensor(
            (self.tem_x - self.tem_x_mean) / self.tem_x_std, 
            dtype=torch.float32
        )  # (40, 278, 718, 12, 3)
        self.tem_y_normed = torch.as_tensor(
            (self.tem_y - self.tem_y_mean) / self.tem_y_std,
            dtype=torch.float32
        )  # (40, 278, 718, 12)

        chamber_x_clean = np.nan_to_num(self.chamber_x, nan=0.0)
        chamber_y_clean = np.nan_to_num(self.chamber_y, nan=0.0)
        self.chamber_x_normed = torch.as_tensor(
            (chamber_x_clean - self.chamber_x_mean) / self.chamber_x_std,
            dtype=torch.float32
        )  # (1682, 12, 3)
        self.chamber_y_normed = torch.as_tensor(
            (chamber_y_clean - self.chamber_y_mean) / self.chamber_y_std,
            dtype=torch.float32
        )  # (1682, 12)

        self.chamber_valid = torch.as_tensor(
            ~np.isnan(self.chamber_x).any(axis=2) & ~np.isnan(self.chamber_y),
            dtype=torch.bool
        )  # (1682, 12)

    # ----------------------------------------------------------
    # Normalisation helpers
    # ----------------------------------------------------------
    def _norm_chamber_x(self, x: np.ndarray) -> torch.Tensor:
        return torch.as_tensor(
            (x - self.chamber_x_mean) / self.chamber_x_std, dtype=torch.float32
        )

    def _norm_chamber_y(self, y: np.ndarray) -> torch.Tensor:
        return torch.as_tensor(
            (y - self.chamber_y_mean) / self.chamber_y_std, dtype=torch.float32
        )

    def _norm_tem_x(self, x: np.ndarray) -> torch.Tensor:
        return torch.as_tensor(
            (x - self.tem_x_mean) / self.tem_x_std, dtype=torch.float32
        )

    def _norm_tem_y(self, y: np.ndarray) -> torch.Tensor:
        return torch.as_tensor(
            (y - self.tem_y_mean) / self.tem_y_std, dtype=torch.float32
        )

    # ----------------------------------------------------------
    # Iterator protocol
    # ----------------------------------------------------------
    def __iter__(self):
        if self.deterministic and self.batches is None:
            current_seed = torch.seed()
            torch.manual_seed(self.deterministic_seed)
            self.batches = [self.generate_batch() for _ in range(self.num_batches)]
            torch.manual_seed(current_seed)

        self.batch_counter = 0
        return self

    def __next__(self) -> OOTGBatch:
        if self.batch_counter >= self.num_batches:
            raise StopIteration

        if self.deterministic and self.batches is not None:
            batch = self.batches[self.batch_counter]
        else:
            batch = self.generate_batch()

        self.batch_counter += 1
        return batch

    # ----------------------------------------------------------
    # Core: generate one batch
    # ----------------------------------------------------------
    def generate_batch(self) -> OOTGBatch:
        bs = self.batch_size
        pc = self.pc_dist.sample().item()

        xc_grid_list = []
        yc_grid_list = []
        xc_list = []
        yc_list = []
        xt_list = []
        yt_list = []
        vc_list = []
        vt_list = []

        # Grid mask is the same for all samples (shared across batch)
        grid_mask_t = torch.as_tensor(self.grid_mask, dtype=torch.bool)  # (N_lat, N_lon)

        for _ in range(bs):
            year_idx = torch.randint(0, self.n_years, (1,)).item()
            month_idx = torch.randint(0, 12, (1,)).item()

            # ================================
            # Gridded context: TEM (2D grid)
            # ================================
            # x_grid: (N_lat, N_lon, n_vars) for this year/month
            xc_grid_i = self.tem_x_normed[year_idx, :, :, month_idx, :] # (N_lat, N_lon, 3)
            yc_grid_i = self.tem_y_normed[year_idx, :, :, month_idx].unsqueeze(-1) # (N_lat, N_lon, 1)

            # ================================
            # Non-gridded: Chamber (stations)
            # ================================
            flux_x = self.chamber_x_normed[:, month_idx, :] # (N_chamber, V)
            flux_y = self.chamber_y_normed[:, month_idx].unsqueeze(-1) # (N_chamber, 1)
            valid_flags = self.chamber_valid[:, month_idx] # (N_chamber,) bool

            n_stations = flux_x.shape[0]

            # Station-style split
            nc = max(1, int(pc * n_stations))
            perm = torch.randperm(n_stations)

            c_idx = perm[:nc]
            xc_i = flux_x[c_idx]
            yc_i = flux_y[c_idx]
            vc_i = valid_flags[c_idx] # (nc,) bool, True=valid station, False=padded

            if self.pt >= 1.0:
                t_idx = perm[nc:]
            else:
                nt = max(1, int(self.pt * n_stations))
                t_idx = perm[nc:nc + nt]

            xt_i = flux_x[t_idx]
            yt_i = flux_y[t_idx]
            vt_i = valid_flags[t_idx]

            xc_grid_list.append(xc_grid_i)
            yc_grid_list.append(yc_grid_i)
            xc_list.append(xc_i)
            yc_list.append(yc_i)
            xt_list.append(xt_i)
            yt_list.append(yt_i)
            vc_list.append(vc_i)
            vt_list.append(vt_i)

        # ----------------------------------------------------------
        # Stack grids (fixed size, no padding needed)
        # ----------------------------------------------------------
        xc_grid = torch.stack(xc_grid_list, dim=0)  # (B, N_lat, N_lon, 3)
        yc_grid = torch.stack(yc_grid_list, dim=0)  # (B, N_lat, N_lon, 1)
        grid_mask = grid_mask_t.unsqueeze(0).expand(bs, -1, -1)  # (B, N_lat, N_lon)

        # ----------------------------------------------------------
        # Pad variable-length off-grid sequences
        # ----------------------------------------------------------
        xc, yc = self._pad_and_stack(xc_list, yc_list)
        xt, yt = self._pad_and_stack(xt_list, yt_list)

        x = torch.cat([xc, xt], dim=1)
        y = torch.cat([yc, yt], dim=1)
        
        vc = self._pad_mask_and_stack(vc_list, xc.shape[1])
        vt = self._pad_mask_and_stack(vt_list, xt.shape[1])

        return OOTGBatch(
            x=x,
            y=y,
            xc=xc,
            yc=yc,
            xt=xt,
            yt=yt,
            xc_grid=xc_grid,
            yc_grid=yc_grid,
            grid_mask=grid_mask,
            vc=vc,
            vt=vt,
        )

    # ----------------------------------------------------------
    # Utility: pad variable-length tensors and stack
    # ----------------------------------------------------------
    @staticmethod
    def _pad_and_stack(
        x_list: List[torch.Tensor], y_list: List[torch.Tensor]
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        max_n = max(t.shape[0] for t in x_list)
        d_x = x_list[0].shape[-1]
        d_y = y_list[0].shape[-1]
        bs = len(x_list)

        x_padded = torch.zeros(bs, max_n, d_x)
        y_padded = torch.zeros(bs, max_n, d_y)

        for i in range(bs):
            n = x_list[i].shape[0]
            x_padded[i, :n] = x_list[i]
            y_padded[i, :n] = y_list[i]

        return x_padded, y_padded
    
    @staticmethod
    def _pad_mask_and_stack(mask_list: List[torch.Tensor], max_n: int) -> torch.Tensor:
        bs = len(mask_list)
        padded = torch.zeros(bs, max_n, dtype=torch.bool)
        for i in range(bs):
            n = mask_list[i].shape[0]
            padded[i, :n] = mask_list[i]
        return padded


# ============================================================
# Quick test
# ============================================================
if __name__ == "__main__":
    gen = MethaneTNPDataGenerator(
        samples_per_epoch=32,
        batch_size=4,
        min_pc=0.0001,
        max_pc=0.30,
        pt=1.0,
        chamber_dir="../../../data_processed/chamber/all/",
        tem_dir="../../../data_processed/TEM/full/",
        tem_input_vars=slice(0, 3),
        year_range=(1979, 2019),
    )

    import numpy as np
    import matplotlib.pyplot as plt
    # Get lat/lon for all stations (using the first valid month)
    lats = []
    lons = []
    for sid in range(gen.n_chamber):
        for m in range(12):
            if not np.isnan(gen.chamber_x[sid, m, 1]):
                lats.append(gen.chamber_x[sid, m, 1])
                lons.append(gen.chamber_x[sid, m, 2])
                break

    lats = np.array(lats)
    lons = np.array(lons)

    fig, ax = plt.subplots(figsize=(14, 6))
    ax.scatter(lons, lats, s=5, alpha=0.6)
    ax.set_xlabel('Longitude')
    ax.set_ylabel('Latitude')
    ax.set_title(f'Chamber Station Distribution ({len(lats)} stations)')
    ax.grid(True, alpha=0.3)

    # Annotate station counts per region
    for name, lat_range, lon_range in [
        ('North America', (15, 75), (-170, -50)),
        ('South America', (-60, 15), (-90, -30)),
        ('Europe', (35, 72), (-15, 45)),
        ('Africa', (-40, 38), (-20, 55)),
        ('Asia', (0, 75), (45, 180)),
        ('Oceania', (-50, 0), (100, 180)),
    ]:
        mask = (lats >= lat_range[0]) & (lats <= lat_range[1]) & \
            (lons >= lon_range[0]) & (lons <= lon_range[1])
        print(f"{name}: {mask.sum()} stations")

    plt.tight_layout()
    plt.savefig('station_distribution.png', dpi=150)
    plt.show()