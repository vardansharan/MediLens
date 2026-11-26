# Vision Lab — CIFAR-10 Classifier
# One-click Windows launcher
#
# Double-click this file to:
#   1. Install / update dependencies into the local .venv
#   2. Start the Streamlit dashboard in your browser
#
# Requirements: Python must be on PATH (run `py --version` to check).

@echo off
setlocal

set "SCRIPT_DIR=%~dp0"
set "VENV=%SCRIPT_DIR%.venv"
set "PY=%VENV%\Scripts\python.exe"
set "PIP=%VENV%\Scripts\pip.exe"
set "ST=%VENV%\Scripts\streamlit.exe"

echo.
echo ============================================================
echo  Vision Lab ^| CIFAR-10 Image Classifier
echo ============================================================
echo.

:: Create venv if it doesn't exist
if not exist "%PY%" (
    echo [1/3] Creating virtual environment ...
    py -m venv "%VENV%"
    if errorlevel 1 (
        echo ERROR: Could not create virtual environment.
        echo Make sure Python is installed: https://www.python.org/downloads/
        pause & exit /b 1
    )
) else (
    echo [1/3] Virtual environment found.
)

:: Install / upgrade dependencies
echo [2/3] Installing dependencies (this may take a minute on first run) ...
"%PIP%" install --upgrade pip --quiet
"%PIP%" install -r "%SCRIPT_DIR%requirements.txt" --quiet
if errorlevel 1 (
    echo ERROR: pip install failed. Check your internet connection and try again.
    pause & exit /b 1
)

:: Launch Streamlit
echo [3/3] Starting the app at http://localhost:8501
echo        Press Ctrl+C in this window to stop.
echo.
"%ST%" run "%SCRIPT_DIR%app.py"

pause
