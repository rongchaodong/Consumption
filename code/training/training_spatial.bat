@echo off
@REM set MODELS=lstm_alphaearth
@REM set SEEDS=42 123 456

@REM for %%m in (%MODELS%) do (
@REM     for %%s in (%SEEDS%) do (
@REM         echo ----------------------------------------------------------------
@REM         echo Training model: %%m, Seed: %%s
@REM         echo ----------------------------------------------------------------
@REM         python .\base_model.py --model %%m --dataset chamber --task spatial --random_seed %%s
@REM         echo.
@REM     )
@REM )
python .\train_residual.py --dataset chamber --task temporal --epoch 50 --model alpha
python .\train_residual.py --dataset chamber --task spatial --epoch 50 --model alpha

@REM python .\train_residual.py --dataset chamber --task temporal --epoch 50 --model lstm
@REM python .\train_residual.py --dataset chamber --task spatial --epoch 50 --model lstm