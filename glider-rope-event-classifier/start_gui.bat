@echo off
setlocal
cd /d "%~dp0"

set "PYW_CAM=C:\tmp\prophesee\py3venv\Scripts\pythonw.exe"
set "PY_CAM=C:\tmp\prophesee\py3venv\Scripts\python.exe"
set "PYW_ML=%~dp0.venv\Scripts\pythonw.exe"
set "PY_ML=%~dp0.venv\Scripts\python.exe"

if exist "%PYW_CAM%" (
    start "" "%PYW_CAM%" "%~dp0gui.py"
    exit /b 0
)
if exist "%PYW_ML%" (
    start "" "%PYW_ML%" "%~dp0gui.py"
    exit /b 0
)
if exist "%PY_CAM%" (
    "%PY_CAM%" "%~dp0gui.py"
    exit /b %ERRORLEVEL%
)
if exist "%PY_ML%" (
    "%PY_ML%" "%~dp0gui.py"
    exit /b %ERRORLEVEL%
)

python "%~dp0gui.py"
