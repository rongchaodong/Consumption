#!/bin/bash
# Finish all Base folds, then submit independent U-Net folds.
set -euo pipefail
cd "$(dirname "$0")"
mkdir -p log
base_job=$(qsub train_spatial_base.pbs)
printf 'Base folds 1-5: %s\n' "$base_job"
dependency=afterok
for fold in 1 2 3 4 5; do
    job=$(qsub -W "depend=afterok:${base_job}" -N "spatial_unet_fold${fold}" \
        -v "FOLD=${fold}" -o "$PWD/log/spatial_new_data_fold${fold}.pbs.log" \
        train_spatial_residual_005deg.pbs)
    printf 'U-Net fold %s: %s (after %s)\n' "$fold" "$job" "$base_job"
    dependency="${dependency}:${job}"
done
qsub -W "depend=${dependency}" summarize_spatial_residual_005deg.pbs
