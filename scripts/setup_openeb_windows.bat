@echo off
setlocal
echo Starting Prophesee OpenEB 5.2.0 Windows Setup...
powershell.exe -NoProfile -ExecutionPolicy Bypass -File "%~dp0setup_openeb_windows.ps1" %*
set "EXIT_CODE=%ERRORLEVEL%"
if not "%EXIT_CODE%"=="0" (
    echo.
    echo [ERROR] Setup exited with code %EXIT_CODE%.
    pause
    exit /b %EXIT_CODE%
)
echo.
pause
exit /b 0
