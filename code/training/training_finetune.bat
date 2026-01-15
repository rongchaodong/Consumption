echo activating conda 'consumption'...
call conda activate consumption

if %errorlevel% neq 0 (
    echo.
    echo activating conda consumption failed!
    goto :eof
)
echo activating done.
echo.

set RUNS=3

set DATASETS=MeMo TEM

set MODELS=lstm pslstm transformer pyraformer itransformer tsmixer timemixer duet patchtst

for %%d in (%DATASETS%) do (
    for %%m in (%MODELS%) do (
        echo ----------------------------------------------------------------
        echo Training model: %%m | Dataset: %%d | Loops: %RUNS%
        echo ----------------------------------------------------------------
        
        for /L %%i in (1,1,%RUNS%) do (
            echo Run %%i of %RUNS% ...
            python .\base_model_finetune.py --model %%m
        )
        echo.
    )
)

for /L %%i in (1,1,%RUNS%) do (
    echo Run %%i of %RUNS% ...
    python .\train_learnable_hierarchical_fluxnet.py --pretrained
)
echo.
call conda deactivate