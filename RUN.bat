@echo off
setlocal
cd /d "%~dp0"
echo Starting Magnus vs Hikaru Analytics...
echo The first launch will automatically create a private environment and install required packages.
echo.

REM Use the project's environment directly after it has been created.
if exist ".venv\Scripts\python.exe" (
    ".venv\Scripts\python.exe" -u "main.py" %*
) else (
    where py >nul 2>nul
    if not errorlevel 1 (
        py -3 -u "main.py" %*
    ) else (
        python -u "main.py" %*
    )
)

set "EXIT_CODE=%ERRORLEVEL%"
echo.
if not "%EXIT_CODE%"=="0" (
    echo The program exited with an error code %EXIT_CODE%.
    echo Please keep this window open and share the error message above.
)
echo.
pause
exit /b %EXIT_CODE%
