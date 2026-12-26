@echo off
setlocal EnableExtensions
chcp 65001 >nul
cd /d "%~dp0"

set "PY=.\.venv\Scripts\python.exe"

if not exist "%PY%" (
    echo [LOI] Chua co moi truong ao .venv. Hay tao bang 3 lenh sau:
    echo   py -3.12 -m venv .venv
    echo   .\.venv\Scripts\python.exe -m pip install -r requirements.txt
    echo   .\.venv\Scripts\python.exe -m pip install torch --index-url https://download.pytorch.org/whl/cpu
    pause
    exit /b 1
)

"%PY%" ev_monitor\launcher.py
set "EXIT_CODE=%ERRORLEVEL%"

if not "%EXIT_CODE%"=="0" (
    echo [LOI] Ung dung ket thuc voi ma loi %EXIT_CODE%.
    pause
)

exit /b %EXIT_CODE%
