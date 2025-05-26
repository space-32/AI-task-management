@echo off
REM Script to backup the AI_Task_Manager project

echo Creating backup of the AI_Task_Manager project...

REM Get current date and time for the backup folder name
REM Format: YYYYMMDD_HHMMSS
for /f "tokens=2 delims==" %%I in ('wmic os get LocalDateTime /format:list') do set datetime=%%I
set DATE_TIME=%datetime:~0,8%_%datetime:~8,6%

set PROJECT_DIR="d:\MLDL-Pro\Infotact Intern\AI_Task_Manager"
set BACKUP_PARENT_DIR="d:\MLDL-Pro\Infotact Intern"
set BACKUP_DIR_NAME="AI_Task_Manager_Backup_%DATE_TIME%"
set FULL_BACKUP_PATH=%BACKUP_PARENT_DIR%\%BACKUP_DIR_NAME%

echo Project directory: %PROJECT_DIR%
echo Backup will be created at: %FULL_BACKUP_PATH%

REM Create the backup directory
mkdir %FULL_BACKUP_PATH%
if errorlevel 1 (
    echo Failed to create backup directory: %FULL_BACKUP_PATH%
    echo Please check permissions or if the directory already exists with a similar name.
    goto :eof
)

echo Copying project files to backup location...
REM Use xcopy to copy all files and subdirectories, including empty ones
xcopy %PROJECT_DIR% %FULL_BACKUP_PATH% /E /H /I /Y

if errorlevel 1 (
    echo ERROR: Backup process failed.
    echo Please check the output above for any specific xcopy errors.
) else (
    echo Backup completed successfully!
    echo Project backed up to: %FULL_BACKUP_PATH%
)

echo.
pause
