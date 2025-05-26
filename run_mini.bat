@echo off
echo Running AI Task Manager Mini Demo
echo ================================
echo.

echo Installing core dependencies...
pip install numpy pandas scikit-learn

echo.
echo Running demo script...
python demo.py

echo.
echo If you want the full experience with visualizations, run:
echo pip install -r requirements.txt
echo.
echo Then run run_streamlit.bat to launch the full UI
pause
