echo activating conda 'consumption'...
call conda activate consumption

if %errorlevel% neq 0 (
    echo.
    echo activating conda consumption failed!
    goto :eof
)
echo activating done.
echo.

echo training lstm ---
python .\base_model.py --simulated --model lstm --epoch 200
echo.

echo training pslstm ---
python .\base_model.py --simulated --model pslstm --epoch 200 --dataset MeMo
echo.

echo training transformer ---
python .\base_model.py  --simulated --model transformer --epoch 200 --dataset MeMo
echo.


echo training pyraformer ---
python .\base_model.py --simulated --model pyraformer --epoch 200 --dataset MeMo
echo.

echo training itransformer ---
python .\base_model.py --simulated --model itransformer --epoch 200 --dataset MeMo
echo.

echo training tsmixer ---
python .\base_model.py --simulated --model tsmixer --epoch 200 --dataset MeMo
echo.

echo training timemixer ---
python .\base_model.py --simulated --model timemixer --epoch 200 --dataset MeMo
echo.

echo training duet ---
python .\base_model.py --simulated --model duet --epoch 200 --dataset MeMo
echo.

echo training patchtst ---
python .\base_model.py --simulated --model patchtst --epoch 200 --dataset MeMo
echo.

call conda deactivate