# Global monthly upland soil methane uptake

This project estimates methane (CH₄) uptake by upland soils on a global 0.05° grid from 1979 through 2025. The model combines chamber flux observations, environmental drivers, and AlphaEarth embeddings.

## Model overview

![Workflow showing input preparation, the temporal baseline, spatial residual refinement, and global product generation](overview.png)

*Figure 1. Workflow for training and global inference. The three-layer LSTM in panel B is implemented as a bidirectional LSTM (BiLSTM).* [Download the original PDF](overview.pdf)

## Methods

### Observations and drivers

Upland chamber measurements were quality-controlled and combined into weighted monthly means for each site and year. Monthly means outside ±10 mg CH₄ m⁻² day⁻¹ were excluded, and positive means within that range were set to zero for training the uptake model. The production used 16,050 measurements from 964 coordinate-defined sites.

The model uses ten static drivers describing terrain, soils, vegetation, and climate class. The five monthly drivers come from ERA5 at 0.5° and include precipitation, solar radiation, air temperature, vapour pressure, and soil moisture. The chamber sequences use site air temperature where available. The global grids use ERA5 air temperature.

### Stage 1 · Temporal baseline at 0.5°

A three-layer BiLSTM with 64 hidden units per direction and 0.2 dropout maps each January–December sequence of 15 drivers to 12 monthly flux estimates. The baseline is trained by minimizing mean squared error over observed chamber months, with flux targets standardized separately for each calendar month. Its weights are then frozen for spatial refinement.

### Stage 2 · Spatial refinement at 0.05°

A three-level residual U-Net with bilinear upsampling processes each month as a spatial map. Each fine cell receives the baseline estimate and 15 drivers from its 0.5° parent cell, plus 64 AlphaEarth embedding channels. The annual embeddings are averaged from 10 m to 0.05°. Predictions before 2017 use the fixed 2017–2025 mean embedding, and predictions from 2017 onward use the embedding for the corresponding year.

The U-Net adds a learned residual scaled by a sigmoid gate to the baseline. The loss combines mean squared error at observed fine cells (weighted by the number of chamber labels), a penalty on the mean residual within each 0.5° parent cell, a penalty on residual magnitude, and spatial total variation, with weights of 1, 1, 0.1, and 0.01, respectively.

### Global inference and post-processing

The refined predictions are converted back to physical units using the calendar-month means and standard deviations. The flux in each 0.05° cell is then multiplied by two fractions.

- **Annual upland fraction.** The share of valid 30 m pixels classified as upland in GWL_FCS30D. The 2000 map is used before 2000 and the 2022 map is used after 2022.
- **Static non-hyper-arid fraction.** The area-weighted share of valid source pixels with an aridity index of at least 0.03 in the Global Aridity Index v3.1 climatology (1970–2000).

Multiplying the two fractions approximates the area satisfying both conditions. The adjusted tiles are assembled into the global monthly product.

## Validation

Temporal evaluation held out later years within sites. Spatial evaluation used fivefold cross-validation grouped by site coordinates. Different folds can contain distinct sites observed in the same 0.05° cell and month. Both model stages and their normalization statistics were fitted on the corresponding training split. For the production fit, both stages were trained on all available chamber targets for 80 epochs with random seed 42.

## Data product

| Property | Specification |
| --- | --- |
| Files | `005deg_residual_YYYY.tif`, one GeoTIFF per year |
| Coverage | January 1979 through December 2025 (47 files) |
| Grid | Global 0.05° grid, 3,600 rows × 7,200 columns, WGS 84 (EPSG:4326) |
| Bands | 12 float32 bands per file in January–December order |
| Units | mg CH₄ m⁻² day⁻¹, expressed as the mean daily flux for each month |
| Sign | Negative values indicate uptake. Positive values indicate emission. |
| NoData | NaN where model inputs or fractions are missing. Zero is a valid value. |

To calculate a regional or annual total, multiply each monthly band by the actual number of days in the month and by grid-cell area before summing the signed contributions.

## Data and code availability

| Resource | URL |
| --- | --- |
| Zenodo data record and dataset DOI | `[ZENODO_DOI_URL](https://zenodo.org/records/24837603)` |
| GitHub source repository | `https://github.com/rongchaodong/Consumption/tree/main` |

The scripts in `code/preprocessing/` harmonize chamber observations, prepare gridded inputs, and derive the two fractions. In `code/training/`, `train_all_base_ale.pbs` launches the baseline fit, `train_residual_downscaler.py` implements spatial refinement, and `extrapolation_005deg.py` writes the monthly product. The PBS scripts record the original HPC configuration and expect local paths to the model inputs.

Running the production training and global inference workflow requires a CUDA-capable GPU.
