@echo off
setlocal
cd /d "%~dp0"

set "PY="
if exist ".venv\Scripts\python.exe" set "PY=.venv\Scripts\python.exe"
if not defined PY if exist "venv\Scripts\python.exe" set "PY=venv\Scripts\python.exe"
if not defined PY (
    where python >nul 2>&1
    if errorlevel 1 (
        echo [ERROR] Python not found. Install Python 3.11+ or create .venv first.
        if /i not "%~1"=="--check" pause
        exit /b 1
    )
    set "PY=python"
)

if not exist "web\index.html" (
    echo [ERROR] web\index.html not found.
    if /i not "%~1"=="--check" pause
    exit /b 1
)

if /i "%~1"=="--check" (
    if not exist "src\local_web.py" (
        echo [ERROR] src\local_web.py not found.
        exit /b 1
    )
    echo LAUNCH_CHECK_OK
    exit /b 0
)

"%PY%" -c "import socket; s=socket.create_connection(('127.0.0.1', 8501), timeout=0.15); s.close()" >nul 2>&1
if not errorlevel 1 (
    echo Breast Ultrasound Screening is already running at http://localhost:8501
    start "" "http://localhost:8501"
    exit /b 0
)

"%PY%" -m src.local_web --port 8501 --open
if errorlevel 1 (
    echo.
    echo [ERROR] Web launcher exited with an error.
    pause
    exit /b 1
)
exit /b 0
