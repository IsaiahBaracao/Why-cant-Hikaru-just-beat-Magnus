@echo off
setlocal
cd /d "%~dp0"
echo Starting Magnus vs Hikaru Analytics...
echo The first launch will automatically create a private environment and install required packages.
echo.
where py >nul 2>nul
if %errorlevel%==0 (
    py -3 main.py %*
) else (
    python main.py %*
)
if errorlevel 1 (
    echo.
    echo The program stopped because setup or execution failed. See the message above.
)
pause
