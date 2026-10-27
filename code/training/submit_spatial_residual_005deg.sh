#!/bin/bash
# Submit independent folds, then summarize only after all five succeed.
set -e
cd "$(dirname "$0")"
mkdir -p log
dependency=afterok
for fold in 1 2 3 4 5; do
    job=$(qsub -N "spatial_fold${fold}" -v "FOLD=${fold}" \
        -o "$PWD/log/spatial_005deg_fold${fold}.pbs.log" train_spatial_residual_005deg.pbs)
    echo "Fold ${fold}: ${job}"
    dependency="${dependency}:${job}"
done
qsub -W "depend=${dependency}" summarize_spatial_residual_005deg.pbs
