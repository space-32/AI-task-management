@echo off
echo AI Task Manager - Training Data Generator
echo ===========================================
echo.

echo Installing required packages...
pip install numpy pandas scikit-learn xgboost matplotlib seaborn joblib tqdm

echo.
echo Generating high-quality training data and ML models...
python generate_training_data.py

echo.
echo If the models were created successfully, you can now run the Streamlit app:
echo run_streamlit.bat
pause
