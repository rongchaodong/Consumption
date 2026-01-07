echo activating conda 'consumption'...
call conda activate consumption

if %errorlevel% neq 0 (
    echo.
    echo activating conda consumption failed!
    goto :eof
)
echo activating done.
echo.

echo training hierarchy ---
python train_learnable_hierarchical.py --type temporal --simulated --data_type seq --epoch 200 --context_years 2
echo.

echo training hierarchy ---
python train_learnable_hierarchical.py --type temporal --simulated --data_type seq --epoch 200 --context_years 4
echo.

echo training hierarchy ---
python train_learnable_hierarchical.py --type temporal --simulated --data_type seq --epoch 200 --context_years 6
echo.

echo training hierarchy ---
python train_learnable_hierarchical.py --type temporal --simulated --data_type seq --epoch 200 --context_years 8
echo.

echo training hierarchy ---
python train_learnable_hierarchical.py --data_set MeMo--type temporal --simulated --data_type seq --epoch 200 --context_years 1
echo.

echo training hierarchy ---
python train_learnable_hierarchical.py --data_set MeMo --type temporal --simulated --data_type seq --epoch 200 --context_years 2
echo.

echo training hierarchy ---
python train_learnable_hierarchical.py --data_set MeMo--type temporal --simulated --data_type seq --epoch 200 --context_years 3
echo.

echo training hierarchy ---
python train_learnable_hierarchical.py --data_set MeMo --type temporal --simulated --data_type seq --epoch 200 --context_years 4
echo.

call conda deactivate