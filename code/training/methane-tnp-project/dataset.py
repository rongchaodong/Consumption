import os
import numpy as np
import torch
from torch.utils.data import IterableDataset
from typing import Dict, List, Optional, Tuple
from dataclasses import dataclass

os.environ.setdefault("MPLCONFIGDIR", os.path.join(os.environ.get("TMPDIR", "/tmp"), "matplotlib"))

from utils import spatial_kfold_split

def time_feature_to_year(time_val):
    """Convert time feature back to year and month."""
    month_total = np.asarray(time_val, dtype=int) # 1-based month count from 1950-01
    year = 1950 + (month_total - 1) // 12
    return year

def time_feature_to_year_month(time_val):
    """Convert time feature to year and zero-based month index."""
    month_total = np.rint(np.asarray(time_val)).astype(int)
    year = 1950 + (month_total - 1) // 12
    month = (month_total - 1) % 12
    return year, month

def _as_3d_feature_array(x: np.ndarray) -> np.ndarray:
    if x.ndim == 2:
        return x[..., None]
    return x

def build_tem_grid_lookup(tem_dir: str, reference_year: int = 1979):
    """Build lookup tables from TEM raw point order to the regular half-degree grid."""
    sample_x = np.load(os.path.join(tem_dir, f"input_{reference_year}.npy"))
    lats = sample_x[:, 0, 1]
    lons = sample_x[:, 0, 2]

    unique_lats = np.arange(-55.5, 83.0 + 0.25, 0.5)
    unique_lons = np.arange(-179.5, 179.0 + 0.25, 0.5)
    n_lat = len(unique_lats)
    n_lon = len(unique_lons)

    lat_indices = np.round((lats - unique_lats[0]) / 0.5).astype(int)
    lon_indices = np.round((lons - unique_lons[0]) / 0.5).astype(int)
    lat_indices = np.clip(lat_indices, 0, n_lat - 1)
    lon_indices = np.clip(lon_indices, 0, n_lon - 1)

    grid_to_raw = np.full((n_lat, n_lon), -1, dtype=np.int64)
    grid_to_raw[lat_indices, lon_indices] = np.arange(sample_x.shape[0])
    valid_grid = grid_to_raw >= 0
    return unique_lats, unique_lons, grid_to_raw, valid_grid

def map_chamber_sites_to_tem_raw_indices(chamber_x_raw: np.ndarray, tem_dir: str, reference_year: int = 1979):
    """Map each chamber sample to the nearest valid TEM grid point raw index."""
    unique_lats, unique_lons, grid_to_raw, valid_grid = build_tem_grid_lookup(tem_dir, reference_year)
    n_lat, n_lon = valid_grid.shape

    station_lats = np.full(chamber_x_raw.shape[0], np.nan)
    station_lons = np.full(chamber_x_raw.shape[0], np.nan)
    for sid in range(chamber_x_raw.shape[0]):
        for month in range(chamber_x_raw.shape[1]):
            if not np.isnan(chamber_x_raw[sid, month, 1]):
                station_lats[sid] = chamber_x_raw[sid, month, 1]
                station_lons[sid] = chamber_x_raw[sid, month, 2]
                break

    lat_idx = np.round((station_lats - unique_lats[0]) / 0.5).astype(int)
    lon_idx = np.round((station_lons - unique_lons[0]) / 0.5).astype(int)
    lat_idx = np.clip(lat_idx, 0, n_lat - 1)
    lon_idx = np.clip(lon_idx, 0, n_lon - 1)

    raw_indices = grid_to_raw[lat_idx, lon_idx].copy()
    missing = raw_indices < 0
    if np.any(missing):
        valid_lat_idx, valid_lon_idx = np.where(valid_grid)
        valid_lats = unique_lats[valid_lat_idx]
        valid_lons = unique_lons[valid_lon_idx]
        for sid in np.where(missing)[0]:
            distances = (valid_lats - station_lats[sid]) ** 2 + (valid_lons - station_lons[sid]) ** 2
            nearest = np.argmin(distances)
            raw_indices[sid] = grid_to_raw[valid_lat_idx[nearest], valid_lon_idx[nearest]]

    if np.any(raw_indices < 0):
        raise ValueError("Failed to map one or more chamber stations to valid TEM grid points.")
    return raw_indices

def get_chamber_tem_y_feature(
    chamber_x_raw: np.ndarray,
    tem_dir: str,
    year_range: tuple = (1979, 2026),
    reference_year: Optional[int] = None,
) -> np.ndarray:
    """Return TEM output y at each chamber sample's nearest TEM grid point and month."""
    reference_year = year_range[0] if reference_year is None else reference_year
    station_raw_indices = map_chamber_sites_to_tem_raw_indices(chamber_x_raw, tem_dir, reference_year)
    years, months = time_feature_to_year_month(chamber_x_raw[:, :, 0])

    min_year = int(np.nanmin(years))
    max_year = int(np.nanmax(years))
    if min_year < year_range[0] or max_year >= year_range[1]:
        raise ValueError(
            f"Chamber years [{min_year}, {max_year}] are outside TEM year_range {year_range}."
        )

    tem_y_feature = np.full(chamber_x_raw.shape[:2], np.nan, dtype=np.float32)
    for year in np.unique(years):
        year = int(year)
        year_mask = years == year
        row_idx, month_pos = np.where(year_mask)
        tem_y = np.load(os.path.join(tem_dir, f"output_{year}.npy"))
        tem_y_feature[row_idx, month_pos] = tem_y[station_raw_indices[row_idx], months[row_idx, month_pos]]

    return tem_y_feature[..., None]

def append_tem_y_to_chamber_inputs(
    chamber_x_raw: np.ndarray,
    tem_dir: str,
    input_vars=slice(0, 3),
    year_range: tuple = (1979, 2026),
    reference_year: Optional[int] = None,
) -> np.ndarray:
    """Select chamber inputs and append the corresponding TEM grid y as the last feature."""
    selected_x = _as_3d_feature_array(chamber_x_raw[:, :, input_vars])
    tem_y_feature = get_chamber_tem_y_feature(
        chamber_x_raw,
        tem_dir,
        year_range=year_range,
        reference_year=reference_year,
    )
    return np.concatenate([selected_x, tem_y_feature], axis=-1)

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
    xc_grid_up10: Optional[torch.Tensor]  # (B, N_lat, N_lon) temperature +10 degrees
    xc_off_up10: Optional[torch.Tensor]  # (B, max_Nc) temperature +10 degrees for station data
    xt_up10: Optional[torch.Tensor]  # (B, max_Nt) temperature +10 degrees for target stations

@dataclass
class normalization_stats:
    chamber_x_mean: torch.Tensor
    chamber_x_std: torch.Tensor
    chamber_y_mean: torch.Tensor
    chamber_y_std: torch.Tensor
    tem_x_mean: torch.Tensor
    tem_x_std: torch.Tensor
    tem_y_mean: torch.Tensor
    tem_y_std: torch.Tensor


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
        chamber_dir: str = "../../../data_processed/chamber/all/",
        tem_dir: str = "../../../data_processed/TEM/full/",
        tem_input_vars: slice = slice(0, 3),  # first 3 vars: time, lat, lon
        temporal_task: str = 'temporal_train',  # 'temporal_train', 'temporal_test', 'all'
        # === Experiment split settings ===
        year_range: tuple = (1979, 2026),       # TEM year range [start, end)
        station_indices: np.ndarray = None,      # if provided, only use these station indices
        spatial_split: str = None,               # 'random_train', 'random_test', 'region_train', 'region_test'
        spatial_seed: int = 42,                  # seed for random spatial split
        spatial_fold: int = 0,                  # fold index for spatial k-fold split
        test_region: str = None,                 # region name for regional split: 'europe', 'asia', 'north_america', etc.
        normalization_stats: Optional[normalization_stats] = None,  # if provided, use these stats instead of computing from data
        include_q10_inputs: bool = False,
        include_tem_y_input: bool = False,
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

        self.batches = None

        self.tem_input_vars = tem_input_vars
        self.temporal_task = temporal_task
        self.normalization_stats = normalization_stats
        self.include_q10_inputs = include_q10_inputs
        self.include_tem_y_input = include_tem_y_input

        # -------------------------------------------------------
        # 1. Load Chamber data (merge train + test)
        # -------------------------------------------------------
        train_x = np.load(os.path.join(chamber_dir, "train_data_x.npy"))
        train_y = np.load(os.path.join(chamber_dir, "train_data_y.npy"))
        test_x = np.load(os.path.join(chamber_dir, "test_data_x.npy"))
        test_y = np.load(os.path.join(chamber_dir, "test_data_y.npy"))

        if self.temporal_task == 'temporal_train':
            self.chamber_x = train_x
            self.chamber_y = train_y
        elif self.temporal_task == 'temporal_test':
            self.chamber_x = test_x
            self.chamber_y = test_y
        elif self.temporal_task == 'all':
            self.chamber_x = np.concatenate([train_x, test_x], axis=0)
            self.chamber_y = np.concatenate([train_y, test_y], axis=0)
        elif spatial_split is not None or station_indices is not None: # spatial extrapolation, spilt is applied later
            self.chamber_x = np.concatenate([train_x, test_x], axis=0)  # (N, 12, V)
            self.chamber_y = np.concatenate([train_y, test_y], axis=0)   # (N, 12)
        else:
            raise ValueError(f"Invalid temporal_task: {self.temporal_task}. Must be 'temporal_train', 'temporal_test', 'all', or specify spatial_split/station_indices for spatial extrapolation.")
        self.chamber_x_raw = self.chamber_x

        print(f"Chamber raw data loaded: {self.chamber_x_raw.shape}, {self.chamber_y.shape}")

        # -------------------------------------------------------
        # 1b. Filter chamber stations by spatial split if needed
        # -------------------------------------------------------
        all_n_stations = self.chamber_x_raw.shape[0]

        # Get lat/lon for each datapoint (first valid month)
        station_lats = np.full(all_n_stations, np.nan)
        station_lons = np.full(all_n_stations, np.nan)
        for sid in range(all_n_stations):
            for m in range(12):
                if not np.isnan(self.chamber_x_raw[sid, m, 1]):
                    station_lats[sid] = self.chamber_x_raw[sid, m, 1]
                    station_lons[sid] = self.chamber_x_raw[sid, m, 2]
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
                sample_sites = []
                for i in range(len(self.chamber_x_raw)):
                    lat = self.chamber_x_raw[i, 0, 1]
                    lon = self.chamber_x_raw[i, 0, 2]
                    sample_sites.append(f"{lat:.4f}_{lon:.4f}")
                
                unique_sites = sorted(set(sample_sites))
                site_to_idx = {s: i for i, s in enumerate(unique_sites)}
                sample_site_ids = np.array([site_to_idx[s] for s in sample_sites])  # (N_samples,)

                spatial_splits = spatial_kfold_split(len(unique_sites), n_splits=5, spatial_seed=spatial_seed)
                (train_idx, test_idx) = spatial_splits[spatial_fold]
                
                # speedup by converting train/test site ids to sets for O(1) lookup
                train_site_set = set(train_idx.tolist())
                test_site_set = set(test_idx.tolist())
                
                train_mask = np.array([sample_site_ids[i] in train_site_set for i in range(len(self.chamber_x_raw))])
                test_mask = np.array([sample_site_ids[i] in test_site_set for i in range(len(self.chamber_x_raw))])

                train_sites = set(np.array(unique_sites)[train_idx])
                test_sites = set(np.array(unique_sites)[test_idx])
                assert len(train_sites & test_sites) == 0, "DATA LEAKAGE: overlapping sites!"

                print(f"Spatial split (seed={spatial_seed}): fold {spatial_fold+1}/5, "
                    f"{len(unique_sites)} sites -> {len(train_idx)} train, {len(test_idx)} test")
                if spatial_split == 'random_train':
                    keep_idx = train_mask
                else:
                    keep_idx = test_mask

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
                    print(f"Regional split: TRAIN {len(keep_idx)} datapoints (excluding {test_region}: {in_region.sum()} datapoints)")
                else:
                    keep_idx = np.where(in_region)[0]
                    print(f"Regional split: TEST {len(keep_idx)} datapoints (region: {test_region})")
            else:
                raise ValueError(f"Unknown spatial_split: {spatial_split}")

            self.chamber_x_raw = self.chamber_x_raw[keep_idx]
            self.chamber_y = self.chamber_y[keep_idx]

        # If explicit station_indices provided, override
        if station_indices is not None:
            self.chamber_x_raw = self.chamber_x_raw[station_indices]
            self.chamber_y = self.chamber_y[station_indices]
            print(f"Using {len(station_indices)} specified station indices")

        self.n_chamber = self.chamber_x_raw.shape[0]
        print(f"Final chamber datapoints: {self.n_chamber}")
        
        self.year_start = year_range[0]
        self.year_end = year_range[1]  # exclusive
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

        # Define the full regular grid manually
        self.unique_lats = np.arange(-55.5, 83.0 + 0.25, 0.5)  # 278 values
        self.unique_lons = np.arange(-179.5, 179.0 + 0.25, 0.5)  # 718 values
        self.n_lat = len(self.unique_lats)
        self.n_lon = len(self.unique_lons)

        print(f"Regular grid: {self.n_lat} x {self.n_lon} = {self.n_lat * self.n_lon}")

        # Build lookup: for each raw point, find its (i_lat, i_lon) in the grid
        lat_indices = np.round((lats - (-55.5)) / 0.5).astype(int)
        lon_indices = np.round((lons - (-179.5)) / 0.5).astype(int)

        lat_indices = np.clip(lat_indices, 0, self.n_lat - 1)
        lon_indices = np.clip(lon_indices, 0, self.n_lon - 1)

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
            self.tem_x[yr, lat_indices, lon_indices, :, :] = tem_x_raw[yr, :, :, self.tem_input_vars]
            self.tem_y[yr, lat_indices, lon_indices, :] = tem_y_raw[yr, :, :]

        if self.include_tem_y_input:
            self.tem_x = np.concatenate([self.tem_x, self.tem_y[..., None]], axis=-1)
            self.chamber_x = append_tem_y_to_chamber_inputs(
                self.chamber_x_raw,
                tem_dir,
                input_vars=self.tem_input_vars,
                year_range=year_range,
            )
            n_input_vars = self.tem_x.shape[-1]
        else:
            self.chamber_x = _as_3d_feature_array(self.chamber_x_raw[:, :, self.tem_input_vars])

        print(f"TEM 2D grid: x={self.tem_x.shape}, y={self.tem_y.shape}")
        print(f"Final chamber inputs: {self.chamber_x.shape}")

        # -------------------------------------------------------
        # 3. Compute normalization stats
        # -------------------------------------------------------
        # Chamber x stats
        if 'train' in self.temporal_task or self.temporal_task == 'all' or (spatial_split is not None and 'train' in spatial_split):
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
        elif self.normalization_stats is not None: # test set normalization: use pre-computed stats
            self.chamber_x_mean, self.chamber_x_std = self.normalization_stats.chamber_x_mean, self.normalization_stats.chamber_x_std
            self.chamber_y_mean, self.chamber_y_std = self.normalization_stats.chamber_y_mean, self.normalization_stats.chamber_y_std

            self.tem_x_mean, self.tem_x_std = self.normalization_stats.tem_x_mean, self.normalization_stats.tem_x_std
            self.tem_y_mean, self.tem_y_std = self.normalization_stats.tem_y_mean, self.normalization_stats.tem_y_std
        else:
            raise ValueError("Normalization stats is not provided. Please provide pre-computed stats from the training set.")

        print("Pre-caching normalized data grids...")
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
        )  # (V, 12, 3)
        self.chamber_y_normed = torch.as_tensor(
            (chamber_y_clean - self.chamber_y_mean) / self.chamber_y_std,
            dtype=torch.float32
        )  # (V, 12)

        self.chamber_valid = torch.as_tensor(
            ~np.isnan(self.chamber_x).any(axis=2) & ~np.isnan(self.chamber_y),
            dtype=torch.bool
        )  # (V, 12)

        print("Data generator initialized.")

    # ----------------------------------------------------------
    # NormaliZation helpers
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
        self.batch_counter = 0
        return self

    def __next__(self) -> OOTGBatch:
        if self.batch_counter >= self.num_batches:
            raise StopIteration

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

        if self.include_q10_inputs:
            if xc_grid.shape[-1] <= 17:
                raise ValueError("Q10 inputs require the TAIR feature at index 17.")
            xc_grid_up10 = xc_grid.clone()
            xc_grid_up10[:, :, :, 17] += 10 / self.tem_x_std[17]  # raise 10 degrees for the temperature variable (index 17 in original tem_x)
            xc_off_up10 = xc.clone()
            xc_off_up10[:, :, 17] += 10 / self.chamber_x_std[17]
            xt_up10 = xt.clone()
            xt_up10[:, :, 17] += 10 / self.chamber_x_std[17]
        else:
            xc_grid_up10 = None
            xc_off_up10 = None
            xt_up10 = None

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
            xc_grid_up10=xc_grid_up10,
            xc_off_up10=xc_off_up10,
            xt_up10=xt_up10,
        )

    def get_normalization_stats(self) -> normalization_stats:
        return normalization_stats(
            chamber_x_mean=self.chamber_x_mean,
            chamber_x_std=self.chamber_x_std,
            chamber_y_mean=self.chamber_y_mean,
            chamber_y_std=self.chamber_y_std,
            tem_x_mean=self.tem_x_mean,
            tem_x_std=self.tem_x_std,
            tem_y_mean=self.tem_y_mean,
            tem_y_std=self.tem_y_std,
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
    # t_gen = MethaneTNPDataGenerator(
    #     samples_per_epoch=32,
    #     batch_size=4,
    #     min_pc=0.0001,
    #     max_pc=0.30,
    #     pt=1.0,
    #     chamber_dir="../../../data_processed/chamber/all/",
    #     tem_dir="../../../data_processed/TEM/full/",
    #     tem_input_vars=slice(0, 3),
    #     year_range=(1979, 2019),
    #     temporal_task='temporal_train',
    # )
    # normalization_stats = normalization_stats(
    #     chamber_x_mean=t_gen.chamber_x_mean,
    #     chamber_x_std=t_gen.chamber_x_std,
    #     chamber_y_mean=t_gen.chamber_y_mean,
    #     chamber_y_std=t_gen.chamber_y_std,
    #     tem_x_mean=t_gen.tem_x_mean,
    #     tem_x_std=t_gen.tem_x_std,
    #     tem_y_mean=t_gen.tem_y_mean,
    #     tem_y_std=t_gen.tem_y_std,
    # )

    # gen = MethaneTNPDataGenerator(
    #     samples_per_epoch=32,
    #     batch_size=4,
    #     min_pc=0.0001,
    #     max_pc=0.30,
    #     pt=1.0,
    #     chamber_dir="../../../data_processed/chamber/all/",
    #     tem_dir="../../../data_processed/TEM/full/",
    #     tem_input_vars=slice(0, 3),
    #     year_range=(1979, 2019),
    #     temporal_task='temporal_test',
    #     normalization_stats=normalization_stats,  # use training stats for test set
    # )

    t_gen = MethaneTNPDataGenerator(
        samples_per_epoch=32,
        batch_size=4,
        min_pc=0.0001,
        max_pc=0.30,
        pt=1.0,
        chamber_dir="../../../data_processed/chamber/all/",
        tem_dir="../../../data_processed/TEM/full/",
        tem_input_vars=slice(0, 3),
        year_range=(1979, 2019),
        temporal_task='spatial',
        spatial_split='random_train',
        spatial_seed=42,
        spatial_fold=1,
    )

    normalization_stats = normalization_stats(
        chamber_x_mean=t_gen.chamber_x_mean,
        chamber_x_std=t_gen.chamber_x_std,
        chamber_y_mean=t_gen.chamber_y_mean,
        chamber_y_std=t_gen.chamber_y_std,
        tem_x_mean=t_gen.tem_x_mean,
        tem_x_std=t_gen.tem_x_std,
        tem_y_mean=t_gen.tem_y_mean,
        tem_y_std=t_gen.tem_y_std,
    )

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
        temporal_task='spatial',
        spatial_split='random_test',
        spatial_seed=42,
        spatial_fold=1,
        normalization_stats=normalization_stats,  # use training stats for test set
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
    ax.set_title(f'Chamber Datapoint Distribution ({len(lats)} datapoints)')
    ax.grid(True, alpha=0.3)

    # Annotate datapoint counts per region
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
        print(f"{name}: {mask.sum()} datapoints")

    plt.tight_layout()
    plt.savefig('datapoint_distribution.png', dpi=150)
    plt.show()
