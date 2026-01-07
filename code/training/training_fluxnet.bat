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
python .\base_model.py --model lstm --dataset FLUXNET --epoch 1000
echo.

echo training pslstm ---
python .\base_model.py --model pslstm --epoch 1000 --dataset FLUXNET
echo.

echo training transformer ---
python .\base_model.py  --model transformer --epoch 1000 --dataset FLUXNET
echo.


echo training pyraformer ---
python .\base_model.py --model pyraformer --epoch 1000 --dataset FLUXNET
echo.

echo training itransformer ---
python .\base_model.py --model itransformer --epoch 1000 --dataset FLUXNET
echo.

echo training tsmixer ---
python .\base_model.py --model tsmixer --epoch 1000 --dataset FLUXNET
echo.

echo training timemixer ---
python .\base_model.py --model timemixer --epoch 1000 --dataset FLUXNET
echo.

echo training duet ---
python .\base_model.py --model duet --epoch 1000 --dataset FLUXNET
echo.

echo training patchtst ---
python .\base_model.py --model patchtst --epoch 1000 --dataset FLUXNET
echo.

call conda deactivate