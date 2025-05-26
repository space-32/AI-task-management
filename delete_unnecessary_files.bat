@echo off

echo Starting cleanup of unnecessary files and directories...

REM Cache and OS files
echo Deleting __pycache__ directory...
if exist "__pycache__" ( RMDIR /S /Q "__pycache__" && echo    Successfully deleted __pycache__ ) else ( echo    __pycache__ not found. )

echo Deleting desktop.ini...
if exist "desktop.ini" ( DEL /F /Q "desktop.ini" && echo    Successfully deleted desktop.ini ) else ( echo    desktop.ini not found. )

REM Temporary and Obsolete Code
echo Deleting temp_markers.txt...
if exist "temp_markers.txt" ( DEL /F /Q "temp_markers.txt" && echo    Successfully deleted temp_markers.txt ) else ( echo    temp_markers.txt not found. )

echo Deleting fixed_functions.py...
if exist "fixed_functions.py" ( DEL /F /Q "fixed_functions.py" && echo    Successfully deleted fixed_functions.py ) else ( echo    fixed_functions.py not found. )

echo Deleting fixed_render_analysis.py...
if exist "fixed_render_analysis.py" ( DEL /F /Q "fixed_render_analysis.py" && echo    Successfully deleted fixed_render_analysis.py ) else ( echo    fixed_render_analysis.py not found. )

echo Deleting fixed_render_tasks.py...
if exist "fixed_render_tasks.py" ( DEL /F /Q "fixed_render_tasks.py" && echo    Successfully deleted fixed_render_tasks.py ) else ( echo    fixed_render_tasks.py not found. )

REM Development/Utility Scripts
echo Deleting check_models.py...
if exist "check_models.py" ( DEL /F /Q "check_models.py" && echo    Successfully deleted check_models.py ) else ( echo    check_models.py not found. )

echo Deleting demo.py...
if exist "demo.py" ( DEL /F /Q "demo.py" && echo    Successfully deleted demo.py ) else ( echo    demo.py not found. )

echo Deleting generate_dummy_models.py...
if exist "generate_dummy_models.py" ( DEL /F /Q "generate_dummy_models.py" && echo    Successfully deleted generate_dummy_models.py ) else ( echo    generate_dummy_models.py not found. )

echo Deleting generate_dummy_models.bat...
if exist "generate_dummy_models.bat" ( DEL /F /Q "generate_dummy_models.bat" && echo    Successfully deleted generate_dummy_models.bat ) else ( echo    generate_dummy_models.bat not found. )

echo Deleting run_debug.py...
if exist "run_debug.py" ( DEL /F /Q "run_debug.py" && echo    Successfully deleted run_debug.py ) else ( echo    run_debug.py not found. )

echo Deleting train_models.py (root level)...
if exist "train_models.py" ( DEL /F /Q "train_models.py" && echo    Successfully deleted train_models.py ) else ( echo    train_models.py not found. )

echo Deleting run_pipeline.py (root level)...
if exist "run_pipeline.py" ( DEL /F /Q "run_pipeline.py" && echo    Successfully deleted run_pipeline.py ) else ( echo    run_pipeline.py not found. )

REM Redundant Cleanup Scripts (assuming final_cleanup_advanced.bat is kept)
echo Deleting cleanup.bat...
if exist "cleanup.bat" ( DEL /F /Q "cleanup.bat" && echo    Successfully deleted cleanup.bat ) else ( echo    cleanup.bat not found. )

echo Deleting final_cleanup.bat...
if exist "final_cleanup.bat" ( DEL /F /Q "final_cleanup.bat" && echo    Successfully deleted final_cleanup.bat ) else ( echo    final_cleanup.bat not found. )

REM Potentially Unused src/ Directory and setup.py
echo Deleting src directory...
echo IMPORTANT: This assumes the main app.py in the root does not use the src/ directory.
if exist "src" ( RMDIR /S /Q "src" && echo    Successfully deleted src directory ) else ( echo    src directory not found. )

echo Deleting setup.py...
echo IMPORTANT: This assumes setup.py is not needed if src/ is removed and not packaging.
if exist "setup.py" ( DEL /F /Q "setup.py" && echo    Successfully deleted setup.py ) else ( echo    setup.py not found. )

echo.
echo Cleanup script finished.
echo Please review the output above for any errors or messages.
pause
