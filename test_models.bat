@echo off
echo AI Task Manager - Model Verification
echo ====================================
echo.

echo Checking if models exist and can be loaded...
python check_models.py

echo.
echo Running quick demo with trained models...
python demo.py

echo.
echo If you encountered any issues, please run:
echo train_real_models.bat
pause
