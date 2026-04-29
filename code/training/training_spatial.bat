@echo off
set MODELS=lstm_alphaearth
set SEEDS=42 123 456

for %%m in (%MODELS%) do (
    for %%s in (%SEEDS%) do (
        echo ----------------------------------------------------------------
        echo Training model: %%m, Seed: %%s
        echo ----------------------------------------------------------------
        python .\base_model.py --model %%m --dataset chamber --task spatial --random_seed %%s
        echo.
    )
)