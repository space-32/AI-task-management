@echo off
echo AI Task Manager - Training High-Quality Models
echo ===============================================
echo.

echo Installing required packages...
pip install numpy pandas scikit-learn joblib

echo.
echo Training high-quality ML models with synthetic data...
python train_models.py

echo.
echo If the models were created successfully, you can now run the Streamlit app:
echo run_streamlit.bat
pause
