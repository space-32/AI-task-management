@echo off
REM filepath: d:\MLDL-Pro\Infotact Intern\AI_Task_Manager\run.bat
REM This script will install dependencies from requirements.txt and then run the Streamlit application.

echo Starting AI-Powered Task Management System...

REM Get the directory of the batch script
set SCRIPT_DIR=%~dp0

REM Activate virtual environment if it exists and is configured (optional)
REM IF EXIST "%SCRIPT_DIR%venv\Scripts\activate.bat" (
REM     echo Activating virtual environment...
REM     call "%SCRIPT_DIR%venv\Scripts\activate.bat"
REM ) ELSE (
REM     echo Virtual environment not found or not configured at "%SCRIPT_DIR%venv". 
REM     echo Make sure to set up a virtual environment for consistent dependency management.
REM )

echo Installing dependencies from requirements.txt...
REM Navigate to the script's directory to ensure requirements.txt is found
cd /D "%SCRIPT_DIR%"
pip install -r requirements.txt

if errorlevel 1 (
    echo ERROR: Failed to install dependencies from requirements.txt.
    echo Please check your requirements.txt file and internet connection.
    pause
    exit /b 1
)

echo All dependencies installed successfully.
echo.
echo Launching Streamlit application...
streamlit run app.py

REM Deactivate virtual environment (if activated)
REM IF DEFINED VIRTUAL_ENV (
REM     echo Deactivating virtual environment...
REM     call "%SCRIPT_DIR%venv\Scripts\deactivate.bat"
REM )

echo.
echo Application stopped or window closed.
pause
