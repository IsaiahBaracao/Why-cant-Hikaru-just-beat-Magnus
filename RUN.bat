
@echo off
setlocal
cd /d "%~dp0"

echo ==========================================
echo     MAGNUS VS HIKARU ANALYTICS
echo ==========================================
echo.

REM Find Python
where py >nul 2>nul
if not errorlevel 1 (
    set "PYTHON=py -3"
) else (
    where python >nul 2>nul
    if errorlevel 1 (
        echo ERROR: Python 3.10 or newer is required.
        echo Install Python from https://www.python.org/downloads/
        pause
        exit /b 1
    )
    set "PYTHON=python"
)

REM Create virtual environment if needed
if not exist ".venv\Scripts\python.exe" (
    echo Creating private Python environment...
    %PYTHON% -m venv .venv
    if errorlevel 1 goto setup_error
)

REM Install or update required packages
echo.
echo Checking and installing required packages...
".venv\Scripts\python.exe" -m pip install --upgrade pip
if errorlevel 1 goto setup_error

".venv\Scripts\python.exe" -m pip install -r requirements.txt
if errorlevel 1 goto setup_error

REM Launch application
echo.
echo Starting Magnus vs Hikaru Analytics...
echo.
".venv\Scripts\python.exe" -u main.py %*
set "EXIT_CODE=%ERRORLEVEL%"

echo.
if not "%EXIT_CODE%"=="0" (
    echo Program exited with error code %EXIT_CODE%.
)
pause
exit /b %EXIT_CODE%

:setup_error
echo.
echo SETUP FAILED. Check your internet connection and Python installation.
pause
exit /b 1
