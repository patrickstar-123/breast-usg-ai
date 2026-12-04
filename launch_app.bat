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

"%PY%" -c "import streamlit" >nul 2>&1
if errorlevel 1 (
    echo [ERROR] Streamlit is not installed for %PY%.
    echo Run: "%PY%" -m pip install -r requirements.txt
    if /i not "%~1"=="--check" pause
    exit /b 1
)

if /i "%~1"=="--check" (
    if not exist "app.py" (
        echo [ERROR] app.py not found.
        exit /b 1
    )
    echo LAUNCH_CHECK_OK
    exit /b 0
)

"%PY%" -c "import urllib.request; r = urllib.request.urlopen('http://127.0.0.1:8501/_stcore/health', timeout=1); exit(0 if r.status == 200 else 1)" >nul 2>&1
if not errorlevel 1 (
    echo BUSI Screening is already running at http://localhost:8501
    start "" "http://localhost:8501"
    exit /b 0
)

echo Starting BUSI Screening web app...
"%PY%" -m streamlit run app.py --server.port 8501
if errorlevel 1 (
    echo.
    echo [ERROR] Streamlit exited with an error.
    pause
    exit /b 1
)
exit /b 0
