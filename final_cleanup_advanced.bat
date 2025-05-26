@echo off
echo Advanced Cleanup for AI Task Manager
echo ====================================
echo.

echo This script will remove remaining unnecessary files and directories.
echo The consolidated app.py file contains all required functionality.
echo.
echo Press any key to continue or CTRL+C to cancel...
pause > nul

echo.
echo 1. Removing unnecessary source files...
rd /s /q src

echo.
echo 2. Removing test directory (tests no longer needed)...
rd /s /q tests

echo.
echo 3. Removing setup.py (not needed with consolidated application)...
del setup.py

echo.
echo 4. Removing __pycache__ directory...
rd /s /q __pycache__

echo.
echo 5. Removing generate_training_data.py (functionality now in app.py)...
del generate_training_data.py

echo.
echo 6. Removing old documentation files...
del INSTRUCTIONS.md
del TROUBLESHOOTING.md

echo.
echo 7. Removing backup requirements file...
del requirements.txt.bak

echo.
echo 8. Removing old cleanup scripts...
del cleanup.bat
del final_cleanup.bat

echo.
echo Cleanup complete! Your project structure is now simplified:
echo - app.py: All application code
echo - run.bat: Easy launcher
echo - requirements.txt: Minimal dependencies
echo - data/: For application data
echo - models/: For trained ML models
echo - results/: For visualizations
echo.
echo You can now run the AI Task Manager with:
echo   run.bat
echo   or
echo   streamlit run app.py
echo.
echo Exiting cleanup script...

pause
del "%~f0"
