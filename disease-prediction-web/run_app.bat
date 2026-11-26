@echo off
cd /d "%~dp0"
echo Starting MedLens AI Disease Prediction Website at http://127.0.0.1:8000
"..\.venv\Scripts\python.exe" app.py
pause
