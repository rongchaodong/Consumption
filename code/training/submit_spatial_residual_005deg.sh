#!/bin/bash
# Finish all Base folds, then train U-Net folds in order with matching weights.
set -euo pipefail
cd "$(dirname "$0")"
mkdir -p log
previous=$(qsub train_spatial_base.pbs)
printf 'Base folds 1-5: %s\n' "$previous"
for fold in 1 2 3 4 5; do
    job=$(qsub -W "depend=afterok:${previous}" -N "spatial_unet_fold${fold}" \
        -v "FOLD=${fold}" -o "$PWD/log/spatial_new_data_fold${fold}.pbs.log" \
        train_spatial_residual_005deg.pbs)
    printf 'U-Net fold %s: %s (after %s)\n' "$fold" "$job" "$previous"
    previous="$job"
done
qsub -W "depend=afterok:${previous}" summarize_spatial_residual_005deg.pbs
