@echo off
cd /d %~dp0

if not exist .venv (
    echo Creating virtual environment...
    python -m venv .venv
)

echo Activating project environment...
call .venv\Scripts\activate.bat

echo Installing project dependencies...
.venv\Scripts\python.exe -m pip install -r requirements.txt

if errorlevel 1 (
    echo.
    echo Dependency installation failed.
    pause
    exit /b 1
)

echo.
echo Starting Streamlit...
.venv\Scripts\python.exe -m streamlit run app.py

pause
